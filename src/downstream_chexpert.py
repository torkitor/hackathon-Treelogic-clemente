"""
downstream_chexpert.py
======================
UTILIDAD CLINICA medida por TAREA DOWNSTREAM (no solo SSIM).

Idea: si la desidentificacion preserva el contenido diagnostico, un modelo de
deteccion de patologia toracica preentrenado debe predecir lo MISMO sobre la
imagen original y sobre la anonimizada. Usamos torchxrayvision (DenseNet121
entrenado en multiples datasets, incl. MIMIC-CXR) y comparamos sus 18 salidas
de patologia en original vs anonimizada.

Metricas:
  - delta medio/maximo de probabilidad por patologia (idealmente ~0),
  - correlacion de las 18 probabilidades (idealmente ~1),
  - % de imagenes donde cambia la patologia mas probable (idealmente 0%),
  - concordancia de etiquetas binarias (umbral 0.5): acuerdo / kappa.

Como la ocultacion solo afecta a la banda de texto (no al pulmon/mediastino),
se espera delta ~0: evidencia objetiva de utilidad clinica preservada.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from pipeline import DeidPipeline   # noqa: E402


def _prep(img_gray_uint8, xrv, transform):
    img = xrv.datasets.normalize(img_gray_uint8.astype(np.float32), 255)  # -> [-1024,1024]
    img = img[None, ...]            # canal
    img = transform(img)
    return img


def evaluate(model_path, img_dir, out_dir, method="blackbox",
             weights="densenet121-res224-all"):
    import torch
    import torchxrayvision as xrv
    import torchvision
    import cv2

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clf = xrv.models.DenseNet(weights=weights).to(device).eval()
    transform = torchvision.transforms.Compose(
        [xrv.datasets.XRayCenterCrop(), xrv.datasets.XRayResizer(224)])
    pathologies = clf.pathologies

    pipe = DeidPipeline(model_path=str(model_path), use_ocr=True, device=0)
    imgs = sorted(Path(img_dir).glob("*.png"))

    deltas = []           # |p_orig - p_anon| por imagen (vector 18)
    top_changed = 0
    bin_agree = []        # acuerdo de etiquetas binarias por imagen
    corrs = []
    for f in imgs:
        anon, _ = pipe.process_image(str(f), method=method, ocr_safety_net=True)
        orig = pipe._imread(str(f))
        go = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)
        ga = cv2.cvtColor(anon, cv2.COLOR_BGR2GRAY)
        with torch.no_grad():
            to = torch.from_numpy(_prep(go, xrv, transform)).unsqueeze(0).to(device)
            ta = torch.from_numpy(_prep(ga, xrv, transform)).unsqueeze(0).to(device)
            po = clf(to)[0].cpu().numpy()
            pa = clf(ta)[0].cpu().numpy()
        deltas.append(np.abs(po - pa))
        if np.argmax(po) != np.argmax(pa):
            top_changed += 1
        bin_agree.append(float(np.mean((po >= 0.5) == (pa >= 0.5))))
        if po.std() > 0 and pa.std() > 0:
            corrs.append(float(np.corrcoef(po, pa)[0, 1]))

    deltas = np.array(deltas)  # N x 18
    per_path = {pathologies[i]: round(float(deltas[:, i].mean()), 5)
                for i in range(len(pathologies))}
    report = {
        "weights": weights,
        "n_images": len(imgs),
        "mean_abs_delta_prob": round(float(deltas.mean()), 6),
        "max_abs_delta_prob": round(float(deltas.max()), 6),
        "mean_pathology_corr_orig_vs_anon": round(float(np.mean(corrs)), 5) if corrs else None,
        "pct_images_top_pathology_changed": round(100 * top_changed / max(1, len(imgs)), 3),
        "mean_binary_label_agreement": round(float(np.mean(bin_agree)), 5) if bin_agree else None,
        "per_pathology_mean_abs_delta": per_path,
    }
    (out_dir / "downstream_chexpert.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_pathology_mean_abs_delta"},
                     indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "deid_yolo_best.pt"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "evaluation"))
    args = ap.parse_args()
    evaluate(args.model, ROOT / "dataset" / "images" / args.split, args.out)
