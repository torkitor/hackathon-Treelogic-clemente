"""
ablation.py
===========
Baselines + ablations sobre el split TEST. Aisla la contribucion de cada
componente del pipeline para poder ATRIBUIR el merito (requisito de revision).

Configuraciones comparadas:
  A) ocr_redact_all   : SIN detector. OCR de imagen completa y se oculta TODA
                        caja de texto (sin lista blanca). Mide el coste de
                        utilidad de no discriminar PII vs clinico.
  B) ocr_whitelist    : SIN detector. OCR + decision por reglas/lista blanca.
  C) yolo_only        : Detector YOLO sin red de seguridad OCR.
  D) yolo_safetynet   : Detector + red de seguridad OCR (sin lista blanca extra).
  E) full             : Pipeline completo (D + lista blanca clinica).

Metricas por configuracion:
  - privacy:  PII recall @cov>=0.5 y estricto @cov>=0.95
  - utility:  SSIM fuera de PII, y "clinico borrado" (marcadores AP/PA/L/R...
              ocultados por error) -> error de utilidad clinica.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from pipeline import DeidPipeline           # noqa: E402
from policy import classify_text            # noqa: E402
from anonymize import apply_redactions      # noqa: E402
from evaluate import yolo_to_xyxy, coverage # noqa: E402

try:
    from skimage.metrics import structural_similarity as ssim_fn
    _HAS_SSIM = True
except Exception:
    _HAS_SSIM = False


def _alnum_len(s):
    return sum(c.isalnum() for c in (s or ""))


def redaction_boxes(pipe, img, cfg):
    """Devuelve (cajas_a_ocultar, cajas_clinicas_preservadas) segun config."""
    H, W = img.shape[:2]
    if cfg in ("ocr_redact_all", "ocr_whitelist"):
        boxes, clinical = [], []
        for bbox, text, conf in pipe.ocr.read_full_image(img):
            if _alnum_len(text) < 2:
                continue
            if cfg == "ocr_redact_all":
                boxes.append(tuple(bbox))
            else:  # ocr_whitelist
                dec = classify_text(text)
                (boxes if dec.sensitive else clinical).append(tuple(bbox))
        return boxes, clinical
    # configs con detector
    safety = cfg in ("yolo_safetynet", "full")
    det = pipe.model.predict(img, conf=pipe.det_conf, device=pipe.device, verbose=False)[0]
    yolo_boxes = [tuple(int(v) for v in b.xyxy[0].tolist()) for b in det.boxes]
    boxes = list(yolo_boxes)
    clinical = []
    if safety:
        for bbox, text, conf in pipe.ocr.read_full_image(img):
            if any(coverage([bbox[0], bbox[1], bbox[2], bbox[3]], [yb]) >= 0.45 for yb in yolo_boxes):
                continue
            if _alnum_len(text) < 2:
                continue
            if cfg == "full":
                dec = classify_text(text)
                (boxes if dec.sensitive else clinical).append(tuple(bbox))
            else:  # yolo_safetynet: sin lista blanca -> oculta todo texto extra
                boxes.append(tuple(bbox))
    return boxes, clinical


# marcadores clinicos sinteticos para medir "clinico borrado": usamos las
# lecturas OCR clasificadas como clinicas en el ORIGINAL como referencia.
def clinical_regions(pipe, img):
    """Regiones del original que son MARCADORES CLINICOS reconocidos (no ruido):
    solo pii_type=='clinical' (AP/PA/L/R/PORTABLE/mediciones...). Asi la metrica
    de 'clinico borrado' mide perdida de utilidad real, no lecturas OCR basura."""
    out = []
    for bbox, text, conf in pipe.ocr.read_full_image(img):
        if _alnum_len(text) < 1:
            continue
        dec = classify_text(text)
        if (not dec.sensitive) and dec.pii_type == "clinical":
            out.append(tuple(bbox))
    return out


def evaluate_configs(model_path, img_dir, lbl_dir, out_dir,
                     configs=("ocr_redact_all", "ocr_whitelist", "yolo_only",
                              "yolo_safetynet", "full")):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    pipe = DeidPipeline(model_path=str(model_path), use_ocr=True, device=0)
    imgs = sorted(Path(img_dir).glob("*.png"))

    acc = {c: {"cov50": 0, "cov95": 0, "gt": 0, "clin_erased": 0, "clin_total": 0,
               "ssim": []} for c in configs}

    for f in imgs:
        img = pipe._imread(str(f)); H, W = img.shape[:2]
        lbl = Path(lbl_dir) / f"{f.stem}.txt"
        gts = [yolo_to_xyxy(l, W, H)[1] for l in lbl.read_text().splitlines() if l.strip()] if lbl.exists() else []
        clin_ref = clinical_regions(pipe, img)  # marcadores clinicos en el original

        for c in configs:
            boxes, _ = redaction_boxes(pipe, img, c)
            for gb in gts:
                acc[c]["gt"] += 1
                cv = coverage(gb, boxes)
                if cv >= 0.5: acc[c]["cov50"] += 1
                if cv >= 0.95: acc[c]["cov95"] += 1
            # clinico borrado: marcador clinico del original cubierto por una redaccion
            for cb in clin_ref:
                acc[c]["clin_total"] += 1
                if coverage(cb, boxes) >= 0.5:
                    acc[c]["clin_erased"] += 1
            if _HAS_SSIM:
                anon = apply_redactions(img, boxes, method="blackbox")
                gt_mask = np.zeros((H, W), np.uint8)
                for gb in gts:
                    gt_mask[max(0, gb[1]):gb[3], max(0, gb[0]):gb[2]] = 1
                if (gt_mask == 0).sum() > 0:
                    _, smap = ssim_fn(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                                      cv2.cvtColor(anon, cv2.COLOR_BGR2GRAY), full=True)
                    acc[c]["ssim"].append(float(smap[gt_mask == 0].mean()))

    table = {}
    for c in configs:
        a = acc[c]
        table[c] = {
            "pii_recall_cov50": round(a["cov50"] / max(1, a["gt"]), 4),
            "pii_recall_strict_cov95": round(a["cov95"] / max(1, a["gt"]), 4),
            "clinical_erased_rate": round(a["clin_erased"] / max(1, a["clin_total"]), 4),
            "background_ssim": round(float(np.mean(a["ssim"])), 5) if a["ssim"] else None,
        }
    report = {"n_images": len(imgs), "configs": table,
              "legend": {
                  "ocr_redact_all": "OCR, oculta todo texto (sin whitelist)",
                  "ocr_whitelist": "OCR + decision con whitelist",
                  "yolo_only": "Detector solo",
                  "yolo_safetynet": "Detector + red de seguridad (sin whitelist)",
                  "full": "Pipeline completo (detector + safety-net + whitelist)"}}
    (out_dir / "ablation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                           encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "deid_yolo_best.pt"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "evaluation"))
    args = ap.parse_args()
    evaluate_configs(args.model, ROOT / "dataset" / "images" / args.split,
                     ROOT / "dataset" / "labels" / args.split, args.out)
