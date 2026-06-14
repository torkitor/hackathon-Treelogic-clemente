"""
make_figures.py
===============
Genera figuras para el informe tecnico: para cada imagen de ejemplo crea un
panel  [ORIGINAL | DETECCION | ANONIMIZADA]  y las apila en una rejilla.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from pipeline import DeidPipeline  # noqa: E402

COLORS = {  # BGR por tipo
    "name": (0, 0, 255), "id": (0, 165, 255), "age": (0, 255, 255),
    "date": (255, 0, 0), "time": (255, 0, 255), "unknown": (0, 0, 200),
    "clinical": (0, 255, 0),
}


def panel(pipe, img_path, method="blackbox"):
    out, res = pipe.process_image(str(img_path), method=method,
                                  ocr_safety_net=True, reveal=False)
    orig = pipe._imread(str(img_path))
    det = orig.copy()
    for r in res.regions:
        x1, y1, x2, y2 = r.bbox
        col = COLORS.get(r.pii_type, (200, 200, 200))
        cv2.rectangle(det, (x1, y1), (x2, y2), col, 2)
        cv2.putText(det, r.pii_type, (x1, max(10, y1 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)

    def label(img, txt):
        img = img.copy()
        cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1)
        cv2.putText(img, txt, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        return img

    sep = np.full((orig.shape[0], 4, 3), 255, np.uint8)
    return np.hstack([label(orig, "ORIGINAL"), sep,
                      label(det, "DETECCION (tipo PII)"), sep,
                      label(out, "ANONIMIZADA")])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "deid_yolo_best.pt"))
    ap.add_argument("--img-dir", default=str(ROOT / "dataset" / "images" / "val"))
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--out", default=str(ROOT / "report" / "figures" / "examples_grid.png"))
    args = ap.parse_args()

    pipe = DeidPipeline(model_path=args.model, use_ocr=True, device=0)
    imgs = sorted(Path(args.img_dir).glob("*.png"))[: args.n]
    rows = [panel(pipe, f) for f in imgs]
    w = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 0, 0, w - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]
    gap = np.full((6, w, 3), 255, np.uint8)
    grid = rows[0]
    for r in rows[1:]:
        grid = np.vstack([grid, gap, r])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", grid)
    if ok:
        buf.tofile(args.out)
    print(f"figura -> {args.out}  ({len(imgs)} ejemplos)")


if __name__ == "__main__":
    main()
