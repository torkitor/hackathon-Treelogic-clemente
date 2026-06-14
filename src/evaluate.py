"""
evaluate.py  (v2 - evaluacion honesta sobre TEST con estadistica)
=================================================================
Evaluacion del pipeline sobre el split TEST independiente (nunca usado para
entrenar ni ajustar umbrales), con rigor estadistico:

  PRIVACIDAD
    - mAP50/precision/recall del detector (ultralytics val, split=test).
    - PII Recall (cobertura) con CURVA vs umbral (0.1..1.0) y definicion
      ESTRICTA (>=0.95) como metrica principal.
    - Intervalos de confianza BOOTSTRAP (remuestreo a nivel de imagen) e
      intervalo de Wilson para la proporcion de cobertura.
    - Test de fuga "auto-OCR" (sanity). El test de fuga ADVERSARIAL real, con
      OCR independiente (TrOCR) + super-resolucion, esta en adversarial_leak.py.

  UTILIDAD CLINICA
    - SSIM fuera de PII (con IC bootstrap).
    - Sobre-ocultacion DESCOMPUESTA: para cada region ocultada fuera del GT se
      re-OCR del recorte original y se clasifica -> "PII no etiquetado
      capturado" (acierto, GT incompleto) vs "clinico/anatomia borrado" (error).

Nota: este modulo reporta el PIPELINE COMPLETO. Baselines/ablations -> ablation.py;
utilidad downstream (CheXpert) -> downstream_chexpert.py; robustez -> robustness.py.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from pipeline import DeidPipeline      # noqa: E402
from policy import classify_text       # noqa: E402

try:
    from skimage.metrics import structural_similarity as ssim_fn
    _HAS_SSIM = True
except Exception:
    _HAS_SSIM = False


def yolo_to_xyxy(line, W, H):
    c, xc, yc, w, h = line.split()[:5]
    xc, yc, w, h = float(xc) * W, float(yc) * H, float(w) * W, float(h) * H
    return int(c), [int(xc - w / 2), int(yc - h / 2), int(xc + w / 2), int(yc + h / 2)]


def coverage(gt, reds):
    gx1, gy1, gx2, gy2 = gt
    area = max(1, (gx2 - gx1) * (gy2 - gy1))
    best = 0.0
    for r in reds:
        ix1, iy1 = max(gx1, r[0]), max(gy1, r[1])
        ix2, iy2 = min(gx2, r[2]), min(gy2, r[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        best = max(best, inter / area)
    return best


def wilson(k, n, z=1.96):
    """Intervalo de confianza de Wilson para una proporcion."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - h) / d), min(1.0, (c + h) / d))


def bootstrap_ci(per_image_num, per_image_den, reps=2000, seed=0):
    """IC95 bootstrap para una razon agregada (suma_num/suma_den) remuestreando
    imagenes. per_image_* son listas alineadas por imagen."""
    rng = np.random.RandomState(seed)
    num = np.array(per_image_num, float)
    den = np.array(per_image_den, float)
    n = len(num)
    if n == 0:
        return (None, None)
    vals = []
    for _ in range(reps):
        idx = rng.randint(0, n, n)
        d = den[idx].sum()
        vals.append(num[idx].sum() / d if d > 0 else 0.0)
    return (round(float(np.percentile(vals, 2.5)), 4),
            round(float(np.percentile(vals, 97.5)), 4))


def bootstrap_mean_ci(values, reps=2000, seed=0):
    rng = np.random.RandomState(seed)
    v = np.array(values, float)
    if len(v) == 0:
        return (None, None)
    means = [v[rng.randint(0, len(v), len(v))].mean() for _ in range(reps)]
    return (round(float(np.percentile(means, 2.5)), 5),
            round(float(np.percentile(means, 97.5)), 5))


def evaluate(model_path, data_yaml, img_dir, lbl_dir, out_dir,
             method="blackbox", split_name="test"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = {0: "name", 1: "id", 2: "age", 3: "date", 4: "time"}

    # 1) metricas del detector sobre TEST
    det_metrics = {}
    try:
        from ultralytics import YOLO
        vr = YOLO(str(model_path)).val(data=str(data_yaml), split=split_name,
                                       verbose=False, project=str(out_dir),
                                       name="yolo_test", exist_ok=True)
        det_metrics = {"mAP50": float(vr.box.map50), "mAP50_95": float(vr.box.map),
                       "precision": float(vr.box.mp), "recall": float(vr.box.mr)}
    except Exception as e:
        det_metrics = {"error": str(e)}

    # 2) pipeline completo
    pipe = DeidPipeline(model_path=str(model_path), use_ocr=True, device=0)
    imgs = sorted(Path(img_dir).glob("*.png"))

    thresholds = [round(t, 2) for t in np.arange(0.1, 1.001, 0.1)]
    cov_curve_num = {t: [] for t in thresholds}   # por imagen: nº GT cubiertos
    per_img_covered_50, per_img_covered_95, per_img_total = [], [], []
    per_class_tot = {k: 0 for k in names}
    per_class_cov = {k: 0 for k in names}
    ssim_vals, leak_self = [], 0
    overred_unlabeled_pii, overred_clinical, overred_total = 0, 0, 0

    for f in imgs:
        out_img, res = pipe.process_image(str(f), method=method,
                                          ocr_safety_net=True, reveal=True)
        orig = pipe._imread(str(f)); H, W = orig.shape[:2]
        reds = [tuple(r.bbox) for r in res.regions if r.sensitive]
        gts = []
        lbl = Path(lbl_dir) / f"{f.stem}.txt"
        if lbl.exists():
            gts = [yolo_to_xyxy(l, W, H) for l in lbl.read_text().splitlines() if l.strip()]

        covered50 = covered95 = 0
        for c, box in gts:
            per_class_tot[c] += 1
            cov = coverage(box, reds)
            if cov >= 0.5:
                covered50 += 1; per_class_cov[c] += 1
            if cov >= 0.95:
                covered95 += 1
        # curva: nº cubiertos por umbral (por imagen)
        for t in thresholds:
            cov_curve_num[t].append(sum(1 for _, b in gts if coverage(b, reds) >= t))
        per_img_covered_50.append(covered50)
        per_img_covered_95.append(covered95)
        per_img_total.append(len(gts))

        # fuga auto-OCR (sanity)
        if pipe.ocr is not None and gts:
            after = pipe.ocr.read_full_image(out_img)
            for _, gb in gts:
                if any(len(t.strip()) >= 3 and coverage(gb, [bb]) >= 0.3 and cf >= 0.3
                       for bb, t, cf in after):
                    leak_self += 1

        # SSIM fuera de PII
        gt_mask = np.zeros((H, W), np.uint8)
        for _, box in gts:
            gt_mask[max(0, box[1]):box[3], max(0, box[0]):box[2]] = 1
        if _HAS_SSIM and (gt_mask == 0).sum() > 0:
            g1 = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)
            g2 = cv2.cvtColor(out_img, cv2.COLOR_BGR2GRAY)
            _, smap = ssim_fn(g1, g2, full=True)
            ssim_vals.append(float(smap[gt_mask == 0].mean()))

        # sobre-ocultacion DESCOMPUESTA
        for r in res.regions:
            if not r.sensitive:
                continue
            if coverage(r.bbox, [b for _, b in gts]) >= 0.3:
                continue  # solapa PII real -> no es sobre-ocultacion
            overred_total += 1
            # re-OCR del recorte original para clasificar la naturaleza
            x1, y1, x2, y2 = r.bbox
            crop = orig[max(0, y1):y2, max(0, x1):x2]
            txt = pipe.ocr.read_crop(crop).text if pipe.ocr is not None else ""
            dec = classify_text(txt)
            if dec.sensitive and dec.pii_type in ("name", "id", "age", "date", "time"):
                overred_unlabeled_pii += 1   # acierto: PII que el GT no etiqueto
            elif dec.pii_type == "clinical":
                overred_clinical += 1        # error real de utilidad
            # 'review'/'noise' no se cuentan como error claro

    n_gt = sum(per_img_total)
    cov50 = sum(per_img_covered_50)
    cov95 = sum(per_img_covered_95)

    metrics = {
        "split": split_name,
        "detector": det_metrics,
        "privacy": {
            "pii_recall_cov50": round(cov50 / max(1, n_gt), 4),
            "pii_recall_cov50_ci95_bootstrap": bootstrap_ci(per_img_covered_50, per_img_total),
            "pii_recall_cov50_ci95_wilson": [round(x, 4) for x in wilson(cov50, n_gt)],
            "pii_recall_strict_cov95": round(cov95 / max(1, n_gt), 4),
            "pii_recall_strict_cov95_ci95_wilson": [round(x, 4) for x in wilson(cov95, n_gt)],
            "coverage_curve": {str(t): round(sum(cov_curve_num[t]) / max(1, n_gt), 4)
                               for t in thresholds},
            "pii_boxes_total": n_gt,
            "self_ocr_leak_regions": leak_self,
            "per_class_recall_cov50": {names[k]: round(per_class_cov[k] / per_class_tot[k], 4)
                                       if per_class_tot[k] else None for k in names},
            "note": "Fuga ADVERSARIAL (OCR independiente) en adversarial_leak.json",
        },
        "clinical_utility": {
            "background_ssim_outside_pii": round(float(np.mean(ssim_vals)), 5) if ssim_vals else None,
            "background_ssim_ci95": bootstrap_mean_ci(ssim_vals),
            "over_redaction_decomposed": {
                "total_regions_outside_gt": overred_total,
                "unlabeled_pii_captured": overred_unlabeled_pii,
                "clinical_erased_ERROR": overred_clinical,
                "clinical_error_rate": round(overred_clinical / max(1, n_gt), 5),
            },
        },
        "config": {"method": method, "n_images": len(imgs), "bootstrap_reps": 2000},
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return metrics


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "deid_yolo_best.pt"))
    ap.add_argument("--data", default=str(ROOT / "dataset" / "data.yaml"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "evaluation"))
    ap.add_argument("--method", default="blackbox")
    args = ap.parse_args()
    img_dir = ROOT / "dataset" / "images" / args.split
    lbl_dir = ROOT / "dataset" / "labels" / args.split
    evaluate(args.model, args.data, img_dir, lbl_dir, args.out,
             method=args.method, split_name=args.split)
