"""
pipeline.py
===========
Orquestador END-TO-END de desidentificacion de imagen medica.

Flujo (todas las capas, "defense in depth"):

  IMAGEN
    |-- (1) DETECCION  : YOLO localiza y TIPIFICA el texto PII
    |                    (name/id/age/date/time) -> robusto a escala/ruido.
    |-- (2) OCR        : se lee el texto de cada region (para auditoria) y,
    |                    como RED DE SEGURIDAD, se hace OCR de toda la imagen
    |                    para cazar texto que el detector pudiera omitir.
    |-- (3) DECISION   : se decide que es sensible (PII) y que es informacion
    |                    clinica a conservar (lista blanca) -> utilidad clinica.
    |-- (4) ANONIMIZADO: se oculta cada region sensible (blackbox/blur/...).
    |__ SALIDA         : imagen anonimizada + registro de auditoria (JSON) +
                         visual comparativo opcional.

El registro de auditoria guarda un HASH del texto leido (no el texto en claro)
para no reintroducir PII en los logs, en linea con el principio del propio
de-identificador de metadatos del reto.
"""
from __future__ import annotations
import json
import hashlib
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
import cv2

from policy import decide_yolo, classify_text, transform_value
from anonymize import apply_redactions

# Sal criptografica para pseudonimizacion/date-shifting. En produccion debe
# inyectarse desde un secreto fuera del codigo; aqui un valor por defecto.
DEID_SALT = b"deid-rx-hackathon-salt-v1"


# ----------------------------- utilidades -----------------------------------
def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter)


def _covers(a, b, thr=0.45) -> bool:
    """True si la caja 'b' (OCR) ya esta cubierta por la caja 'a' (YOLO)."""
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(a[0], bx1), max(a[1], by1)
    ix2, iy2 = min(a[2], bx2), min(a[3], by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return (inter / area_b) >= thr or _iou(a, b) >= thr


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16] if text else ""


@dataclass
class Region:
    bbox: List[int]              # [x1,y1,x2,y2] en pixeles
    source: str                  # "yolo" | "ocr"
    pii_type: str                # name/id/age/date/time/unknown/clinical...
    sensitive: bool
    det_conf: float              # confianza del detector
    ocr_text_hash: str           # hash del texto leido (no PII en claro)
    ocr_conf: float
    reason: str
    review: bool = False                  # texto ambiguo marcado para revision humana
    transform: Optional[dict] = None      # accion estructurada (date_shift/90+/pseudo-id)
    ocr_text_plain: Optional[str] = None  # solo si reveal=True


@dataclass
class DeidResult:
    image: str
    width: int
    height: int
    method: str
    n_sensitive: int
    n_preserved: int
    regions: List[Region] = field(default_factory=list)

    def to_json(self) -> dict:
        d = asdict(self)
        return d


# ------------------------------ pipeline ------------------------------------
class DeidPipeline:
    def __init__(
        self,
        model_path: str,
        use_ocr: bool = True,
        device=0,
        det_conf: float = 0.25,
    ):
        from ultralytics import YOLO
        self.model = YOLO(str(model_path))
        self.names = self.model.names  # {id: name}
        self.device = device
        self.det_conf = det_conf
        self.ocr = None
        if use_ocr:
            from ocr import OCREngine
            gpu = not (isinstance(device, str) and device == "cpu")
            self.ocr = OCREngine(languages=("en",), gpu=gpu)

    # -- carga de imagen robusta (rutas unicode en Windows) --
    @staticmethod
    def _imread(path: str) -> np.ndarray:
        data = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"no se pudo leer la imagen: {path}")
        return img

    @staticmethod
    def _imwrite(path: str, img: np.ndarray) -> None:
        ext = Path(path).suffix or ".png"
        ok, buf = cv2.imencode(ext, img)
        if ok:
            buf.tofile(path)

    def process_image(
        self,
        image_path: str,
        method: str = "blackbox",
        ocr_safety_net: bool = True,
        reveal: bool = False,
    ) -> Tuple[np.ndarray, DeidResult]:
        img = self._imread(image_path)
        H, W = img.shape[:2]
        regions: List[Region] = []
        # Clave de paciente para date-shifting/pseudonimizacion consistentes.
        # Idealmente subject_id (MIMIC); aqui se usa el stem (dicom_id) como proxy.
        patient_key = Path(image_path).stem

        # (1) DETECCION YOLO
        det = self.model.predict(img, conf=self.det_conf, device=self.device,
                                 verbose=False)[0]
        yolo_boxes = []
        for b in det.boxes:
            x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
            cls = self.names[int(b.cls[0])]
            conf = float(b.conf[0])
            yolo_boxes.append((x1, y1, x2, y2))
            dec = decide_yolo(cls)

            # (2) OCR de la region (auditoria)
            otext, oconf = "", 0.0
            if self.ocr is not None:
                r = self.ocr.read_crop(img[y1:y2, x1:x2])
                otext, oconf = r.text, r.confidence

            tf = transform_value(dec.pii_type, otext, patient_key, DEID_SALT) if otext else None
            regions.append(Region(
                bbox=[x1, y1, x2, y2], source="yolo", pii_type=dec.pii_type,
                sensitive=dec.sensitive, det_conf=conf,
                ocr_text_hash=_sha(otext), ocr_conf=oconf, reason=dec.reason,
                review=dec.review, transform=tf,
                ocr_text_plain=(otext if reveal else None),
            ))

        # (2b) RED DE SEGURIDAD: OCR de toda la imagen -> texto no detectado
        if ocr_safety_net and self.ocr is not None:
            for bbox, text, conf in self.ocr.read_full_image(img):
                if any(_covers(yb, bbox) for yb in yolo_boxes):
                    continue  # ya cubierto por YOLO
                dec = classify_text(text)
                tf = transform_value(dec.pii_type, text, patient_key, DEID_SALT) if dec.sensitive else None
                regions.append(Region(
                    bbox=bbox, source="ocr", pii_type=dec.pii_type,
                    sensitive=dec.sensitive, det_conf=0.0,
                    ocr_text_hash=_sha(text), ocr_conf=conf, reason=dec.reason,
                    review=dec.review, transform=tf,
                    ocr_text_plain=(text if reveal else None),
                ))

        # (3) DECISION -> cajas a ocultar
        sens_boxes = [tuple(r.bbox) for r in regions if r.sensitive]
        n_sens = sum(1 for r in regions if r.sensitive)
        n_keep = sum(1 for r in regions if not r.sensitive)

        # (4) ANONIMIZADO
        out = apply_redactions(img, sens_boxes, method=method)

        result = DeidResult(
            image=str(image_path), width=W, height=H, method=method,
            n_sensitive=n_sens, n_preserved=n_keep, regions=regions,
        )
        return out, result

    def process_path(
        self,
        input_path: str,
        out_dir: str,
        method: str = "blackbox",
        ocr_safety_net: bool = True,
        reveal: bool = False,
        save_compare: bool = True,
    ) -> List[DeidResult]:
        in_path = Path(input_path)
        out_dir = Path(out_dir)
        (out_dir / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / "audit").mkdir(parents=True, exist_ok=True)
        if save_compare:
            (out_dir / "compare").mkdir(parents=True, exist_ok=True)

        if in_path.is_dir():
            files = sorted([p for p in in_path.glob("*")
                            if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")])
        else:
            files = [in_path]

        results = []
        for i, f in enumerate(files, 1):
            out_img, res = self.process_image(
                str(f), method=method, ocr_safety_net=ocr_safety_net, reveal=reveal)
            stem = f.stem
            self._imwrite(str(out_dir / "images" / f"{stem}_deid.png"), out_img)
            (out_dir / "audit" / f"{stem}.json").write_text(
                json.dumps(res.to_json(), indent=2, ensure_ascii=False), encoding="utf-8")
            if save_compare:
                orig = self._imread(str(f))
                comp = self._side_by_side(orig, out_img)
                self._imwrite(str(out_dir / "compare" / f"{stem}_compare.png"), comp)
            print(f"[{i}/{len(files)}] {f.name}: "
                  f"{res.n_sensitive} ocultadas / {res.n_preserved} conservadas")
            results.append(res)

        # resumen agregado
        summary = {
            "n_images": len(results),
            "total_sensitive_redacted": sum(r.n_sensitive for r in results),
            "total_preserved": sum(r.n_preserved for r in results),
            "method": method,
        }
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nResumen: {summary}")
        return results

    @staticmethod
    def _side_by_side(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        h = max(a.shape[0], b.shape[0])
        def fit(x):
            if x.shape[0] != h:
                x = cv2.resize(x, (int(x.shape[1] * h / x.shape[0]), h))
            return x
        a, b = fit(a), fit(b)
        sep = np.full((h, 6, 3), 255, np.uint8)
        return np.hstack([a, sep, b])


# -------------------------------- CLI ---------------------------------------
def main():
    import argparse
    here = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(
        description="Desidentificacion automatica de texto incrustado en imagen medica")
    ap.add_argument("input", help="imagen o carpeta de imagenes")
    ap.add_argument("-o", "--out", default=str(here / "outputs" / "run"),
                    help="carpeta de salida")
    ap.add_argument("-m", "--model", default=str(here / "models" / "deid_yolo_best.pt"))
    ap.add_argument("--method", default="blackbox",
                    choices=["blackbox", "blur", "pixelate", "inpaint"])
    ap.add_argument("--conf", type=float, default=0.25, help="umbral de confianza YOLO")
    ap.add_argument("--no-ocr", action="store_true",
                    help="desactiva OCR (sin auditoria de texto ni red de seguridad)")
    ap.add_argument("--no-safety-net", action="store_true",
                    help="usa YOLO+OCR de region pero sin OCR de imagen completa")
    ap.add_argument("--reveal", action="store_true",
                    help="incluye el texto en claro en la auditoria (debug; reintroduce PII)")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    device = "cpu" if args.cpu else 0
    pipe = DeidPipeline(model_path=args.model, use_ocr=not args.no_ocr,
                        device=device, det_conf=args.conf)
    pipe.process_path(
        args.input, args.out, method=args.method,
        ocr_safety_net=not args.no_safety_net, reveal=args.reveal,
    )


if __name__ == "__main__":
    main()
