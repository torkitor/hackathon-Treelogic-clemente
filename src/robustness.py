"""
robustness.py
=============
Evaluacion de ROBUSTEZ del pipeline a degradaciones realistas de la imagen.
Un revisor de computer vision exige saber como cae el rendimiento bajo:

  - ruido gaussiano (sigma)
  - compresion JPEG (calidad)
  - cambio de gamma/brillo
  - desenfoque gaussiano (kernel)
  - reescalado (down->up: perdida de resolucion)
  - rotacion (+/- grados; tambien se rotan las cajas GT para puntuar)

Para cada perturbacion y severidad se re-corre el pipeline COMPLETO sobre el
TEST y se reporta el PII-recall (cobertura de cajas GT). El resultado son curvas
de degradacion que sustituyen la afirmacion "robusto" por evidencia.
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
from evaluate import yolo_to_xyxy, coverage  # noqa: E402


# ---- perturbaciones (img BGR uint8) ----
def p_noise(img, sigma):
    n = np.random.normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)


def p_jpeg(img, quality):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def p_gamma(img, g):
    lut = np.array([((i / 255.0) ** (1.0 / g)) * 255 for i in range(256)]).astype(np.uint8)
    return cv2.LUT(img, lut)


def p_blur(img, k):
    k = int(k) | 1
    return cv2.GaussianBlur(img, (k, k), 0)


def p_scale(img, factor):
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, int(w * factor)), max(1, int(h * factor))))
    return cv2.resize(small, (w, h))


def rotate_image_and_boxes(img, boxes, deg):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    rimg = cv2.warpAffine(img, M, (w, h), borderValue=(0, 0, 0))
    rboxes = []
    for (x1, y1, x2, y2) in boxes:
        pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
        ones = np.ones((4, 1), np.float32)
        rp = (M @ np.hstack([pts, ones]).T).T
        rboxes.append([int(rp[:, 0].min()), int(rp[:, 1].min()),
                       int(rp[:, 0].max()), int(rp[:, 1].max())])
    return rimg, rboxes


PERTURB = {
    "noise_sigma":  (p_noise,  [5, 10, 20, 40]),
    "jpeg_quality": (p_jpeg,   [90, 70, 50, 30, 20]),
    "gamma":        (p_gamma,  [0.5, 0.7, 1.5, 2.0]),
    "blur_kernel":  (p_blur,   [3, 5, 7, 9]),
    "scale_factor": (p_scale,  [0.75, 0.5, 0.35, 0.25]),
    "rotate_deg":   (None,     [2, 5, 10]),
}


def recall_for(pipe, img, gt_boxes, thr=0.5):
    det = pipe.model.predict(img, conf=pipe.det_conf, device=pipe.device, verbose=False)[0]
    yolo = [tuple(int(v) for v in b.xyxy[0].tolist()) for b in det.boxes]
    reds = list(yolo)
    if pipe.ocr is not None:
        from policy import classify_text
        for bbox, text, conf in pipe.ocr.read_full_image(img):
            if any(coverage(list(bbox), [y]) >= 0.45 for y in yolo):
                continue
            if sum(c.isalnum() for c in text) >= 2 and classify_text(text).sensitive:
                reds.append(tuple(bbox))
    if not gt_boxes:
        return None
    cov = sum(1 for b in gt_boxes if coverage(b, reds) >= thr)
    return cov, len(gt_boxes)


def evaluate(model_path, img_dir, lbl_dir, out_dir, max_images=40, seed=0):
    np.random.seed(seed)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    pipe = DeidPipeline(model_path=str(model_path), use_ocr=True, device=0)
    imgs = sorted(Path(img_dir).glob("*.png"))[:max_images]
    data = []
    for f in imgs:
        img = pipe._imread(str(f)); H, W = img.shape[:2]
        lbl = Path(lbl_dir) / f"{f.stem}.txt"
        boxes = [yolo_to_xyxy(l, W, H)[1] for l in lbl.read_text().splitlines() if l.strip()] if lbl.exists() else []
        data.append((img, boxes))

    # baseline (sin perturbar)
    def agg(fn_img_boxes):
        cov = tot = 0
        for img, boxes in data:
            pimg, pboxes = fn_img_boxes(img, boxes)
            r = recall_for(pipe, pimg, pboxes)
            if r:
                cov += r[0]; tot += r[1]
        return round(cov / max(1, tot), 4)

    report = {"baseline_recall": agg(lambda im, bx: (im, bx)), "curves": {}}
    for name, (fn, sevs) in PERTURB.items():
        report["curves"][name] = {}
        for s in sevs:
            if name == "rotate_deg":
                report["curves"][name][str(s)] = agg(
                    lambda im, bx, s=s: rotate_image_and_boxes(im, bx, s))
            else:
                report["curves"][name][str(s)] = agg(
                    lambda im, bx, fn=fn, s=s: (fn(im, s), bx))
        print(f"  {name}: {report['curves'][name]}")

    (out_dir / "robustness.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
    print("baseline:", report["baseline_recall"])
    return report


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "deid_yolo_best.pt"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "evaluation"))
    ap.add_argument("--max-images", type=int, default=40)
    args = ap.parse_args()
    evaluate(args.model, ROOT / "dataset" / "images" / args.split,
             ROOT / "dataset" / "labels" / args.split, args.out, max_images=args.max_images)
