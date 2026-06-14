"""
adversarial_leak.py
===================
Test de FUGA ADVERSARIAL (corrige la circularidad del test original).

Problema del test original: medir la fuga con el MISMO motor EasyOCR que usa el
pipeline (y ademas en su modo sin preprocesar) es auto-confirmatorio. Un atacante
real usa OCR distinto, mas fuerte, y tecnicas de recuperacion.

Aqui la fuga se mide con un PANEL DE ATACANTES INDEPENDIENTES y se reporta el
PEOR caso (maxima recuperacion sobre todos los atacantes):

  Atacante 1: TrOCR (microsoft/trocr) -> arquitectura TRANSFORMER, totalmente
              distinta del CNN+BiLSTM de EasyOCR. Adversario independiente real.
  Atacante 2: EasyOCR en modo FUERTE (CLAHE+Otsu+upscale x3), no el modo debil.
  + Ataque de SUPER-RESOLUCION (x4) aplicado antes de leer (relevante para
    metodos no-blackbox: blur/pixelate pueden ser parcialmente recuperables).

Metrica: FUGA A NIVEL DE CARACTER. Para cada region PII (caja GT) se obtiene el
texto "secreto" (OCR fuerte del recorte ORIGINAL) y se mide que fraccion de sus
caracteres alfanumericos recupera el atacante sobre la imagen ANONIMIZADA
(distancia de edicion / subsecuencia). Se evaluan los 4 metodos de ocultacion
para demostrar empiricamente cuales son seguros (blackbox) y cuales NO
(blur/pixelate/inpaint), en vez de afirmarlo.
"""
from __future__ import annotations
import sys
import json
from pathlib import Path
from typing import List, Dict
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from pipeline import DeidPipeline          # noqa: E402
from anonymize import apply_redactions     # noqa: E402
from ocr import _preprocess_variants       # noqa: E402
import Levenshtein                          # noqa: E402


def _alnum(s: str) -> str:
    return "".join(c for c in (s or "").upper() if c.isalnum())


def char_recovery(reference: str, recovered: str) -> float:
    """Fraccion de caracteres alfanumericos de 'reference' presentes en
    'recovered', via la subsecuencia comun mas larga (robusta a basura extra)."""
    r, g = _alnum(reference), _alnum(recovered)
    if not r:
        return 0.0
    # LCS via Levenshtein (matching blocks)
    blocks = Levenshtein.matching_blocks(Levenshtein.editops(r, g), r, g)
    lcs = sum(b[2] for b in blocks)
    return lcs / len(r)


def super_resolve(crop: np.ndarray, scale: int = 4) -> np.ndarray:
    if crop.size == 0:
        return crop
    h, w = crop.shape[:2]
    up = cv2.resize(crop, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
    # unsharp mask
    blur = cv2.GaussianBlur(up, (0, 0), 3)
    return cv2.addWeighted(up, 1.5, blur, -0.5, 0)


class TrOCRAttacker:
    """Atacante OCR independiente basado en transformers (arquitectura distinta)."""
    def __init__(self, model_name: str = "microsoft/trocr-base-printed", device=0):
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        self.torch = torch
        self.device = "cuda" if (device != "cpu" and torch.cuda.is_available()) else "cpu"
        self.processor = TrOCRProcessor.from_pretrained(model_name)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_name).to(self.device).eval()

    def read(self, crop_bgr: np.ndarray) -> str:
        if crop_bgr.size == 0:
            return ""
        from PIL import Image
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        pix = self.processor(images=img, return_tensors="pt").pixel_values.to(self.device)
        with self.torch.no_grad():
            ids = self.model.generate(pix, max_new_tokens=40)
        return self.processor.batch_decode(ids, skip_special_tokens=True)[0]


class StrongEasyAttacker:
    """EasyOCR en modo fuerte (con preprocesado), independiente del modo debil
    que usa la red de seguridad para leer la imagen completa."""
    def __init__(self, reader):
        self.reader = reader

    def read(self, crop_bgr: np.ndarray) -> str:
        best = ""
        for var in _preprocess_variants(crop_bgr, upscale=3):
            res = self.reader.readtext(var, detail=1, paragraph=False)
            txt = " ".join(r[1] for r in res if r[1].strip())
            if len(_alnum(txt)) > len(_alnum(best)):
                best = txt
        return best


def yolo_to_xyxy(line, W, H):
    c, xc, yc, w, h = line.split()[:5]
    xc, yc, w, h = float(xc) * W, float(yc) * H, float(w) * W, float(h) * H
    return [int(xc - w / 2), int(yc - h / 2), int(xc + w / 2), int(yc + h / 2)]


def evaluate(model_path: Path, img_dir: Path, lbl_dir: Path, out_dir: Path,
             methods=("blackbox", "blur", "pixelate", "inpaint"),
             use_trocr: bool = True, max_images: int | None = None):
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe = DeidPipeline(model_path=str(model_path), use_ocr=True, device=0)

    attackers: Dict[str, object] = {"easyocr_strong": StrongEasyAttacker(pipe.ocr.reader)}
    if use_trocr:
        try:
            attackers["trocr"] = TrOCRAttacker(device=0)
        except Exception as e:
            print(f"[WARN] TrOCR no disponible: {e}")

    imgs = sorted(img_dir.glob("*.png"))
    if max_images:
        imgs = imgs[:max_images]

    # acumuladores por metodo
    agg = {m: {"box_recoveries": [], "boxes_with_leak": 0, "boxes": 0} for m in methods}
    THRESH = 0.30  # se considera "fuga" si se recupera >=30% de los caracteres PII

    for f in imgs:
        orig = pipe._imread(str(f))
        H, W = orig.shape[:2]
        lbl = lbl_dir / f"{f.stem}.txt"
        if not lbl.exists():
            continue
        gts = [yolo_to_xyxy(l, W, H) for l in lbl.read_text().splitlines() if l.strip()]

        # texto "secreto" de referencia: OCR FUERTE del recorte original
        refs = []
        for b in gts:
            crop = orig[max(0, b[1]):b[3], max(0, b[0]):b[2]]
            ref = attackers["easyocr_strong"].read(crop)
            refs.append(ref)

        # cajas a ocultar segun el pipeline real (deteccion real)
        _, res = pipe.process_image(str(f), method="blackbox", ocr_safety_net=True)
        red_boxes = [tuple(r.bbox) for r in res.regions if r.sensitive]

        for m in methods:
            anon = apply_redactions(orig, red_boxes, method=m)
            for b, ref in zip(gts, refs):
                if len(_alnum(ref)) < 2:
                    continue  # nada legible que filtrar
                agg[m]["boxes"] += 1
                crop = anon[max(0, b[1]):b[3], max(0, b[0]):b[2]]
                # cortocircuito: si el recorte es uniforme (p.ej. blackbox a 0),
                # no hay informacion recuperable -> fuga 0 sin llamar al OCR.
                if crop.size == 0 or float(crop.std()) < 1.0:
                    agg[m]["box_recoveries"].append(0.0)
                    continue
                worst = 0.0
                for atk in attackers.values():
                    worst = max(worst, char_recovery(ref, atk.read(crop)))
                    worst = max(worst, char_recovery(ref, atk.read(super_resolve(crop))))
                agg[m]["box_recoveries"].append(worst)
                if worst >= THRESH:
                    agg[m]["boxes_with_leak"] += 1

    # resumen
    report = {"attackers": list(attackers), "leak_threshold_char_recall": THRESH,
              "n_images": len(imgs), "by_method": {}}
    for m in methods:
        rec = agg[m]["box_recoveries"]
        n = agg[m]["boxes"]
        report["by_method"][m] = {
            "pii_boxes_evaluated": n,
            "mean_char_recovery": round(float(np.mean(rec)), 4) if rec else 0.0,
            "max_char_recovery": round(float(np.max(rec)), 4) if rec else 0.0,
            "boxes_with_leak": agg[m]["boxes_with_leak"],
            "leak_rate": round(agg[m]["boxes_with_leak"] / max(1, n), 4),
        }
    (out_dir / "adversarial_leak.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "deid_yolo_best.pt"))
    ap.add_argument("--img", default=str(ROOT / "dataset" / "images" / "test"))
    ap.add_argument("--lbl", default=str(ROOT / "dataset" / "labels" / "test"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "evaluation"))
    ap.add_argument("--no-trocr", action="store_true")
    ap.add_argument("--max-images", type=int, default=None)
    args = ap.parse_args()
    evaluate(Path(args.model), Path(args.img), Path(args.lbl), Path(args.out),
             use_trocr=not args.no_trocr, max_images=args.max_images)
