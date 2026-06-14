"""
make_slide_assets.py
====================
Genera imagenes-resumen para las diapositivas:
  - slide_demo.png   : [ORIGINAL | DETECCION tipificada | ANONIMIZADA] + tabla de
                       auditoria con las transformaciones (date-shift, pseudo-ID).
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from pipeline import DeidPipeline  # noqa: E402

COLORS = {"name": (0, 0, 255), "id": (0, 165, 255), "age": (0, 255, 255),
          "date": (255, 0, 0), "time": (255, 0, 255), "review": (0, 0, 160)}


def label(img, txt):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (30, 30, 30), -1)
    cv2.putText(img, txt, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    pipe = DeidPipeline(model_path=str(ROOT / "models" / "deid_yolo_best.pt"),
                        use_ocr=True, device=0)
    # imagen con fecha parseable (muestra date-shift)
    cands = sorted((ROOT / "dataset" / "images" / "test").glob("*.png"))
    pick = cands[0]
    for f in cands:
        out, res = pipe.process_image(str(f), method="blackbox", reveal=True)
        if any(r.transform and r.transform.get("action") == "date_shift" for r in res.regions):
            pick = f
            break
    out, res = pipe.process_image(str(pick), method="blackbox", reveal=True)
    orig = pipe._imread(str(pick))
    det = orig.copy()
    for r in res.regions:
        x1, y1, x2, y2 = r.bbox
        col = COLORS.get(r.pii_type, (180, 180, 180))
        cv2.rectangle(det, (x1, y1), (x2, y2), col, 2)

    # panel superior: 3 imagenes
    H = orig.shape[0]
    sep = np.full((H, 6, 3), 255, np.uint8)
    top = np.hstack([label(orig, "1. ORIGINAL"), sep,
                     label(det, "2. DETECCION (color = tipo de PHI)"), sep,
                     label(out, "3. ANONIMIZADA")])

    # panel inferior: tabla de auditoria
    rows = [("TIPO", "TEXTO LEIDO", "ACCION", "VALOR")]
    for r in res.regions:
        if not r.sensitive:
            continue
        tf = r.transform or {}
        rows.append((r.pii_type, (r.ocr_text_plain or "")[:16],
                     tf.get("action", "redact"), str(tf.get("value", ""))[:18]))
    rowh = 30
    tbl = np.full((rowh * len(rows) + 10, top.shape[1], 3), 255, np.uint8)
    cols = [20, 180, 470, 760]
    for ri, row in enumerate(rows):
        y = 24 + ri * rowh
        head = ri == 0
        if head:
            cv2.rectangle(tbl, (0, ri * rowh + 4), (tbl.shape[1], ri * rowh + rowh + 4), (11, 61, 145), -1)
        for ci, cell in enumerate(row):
            color = (255, 255, 255) if head else (20, 20, 20)
            cv2.putText(tbl, cell, (cols[ci], y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, color, 2 if head else 1, cv2.LINE_AA)

    gap = np.full((10, top.shape[1], 3), 255, np.uint8)
    full = np.vstack([top, gap, tbl])
    out_path = ROOT / "report" / "figures" / "slide_demo.png"
    cv2.imencode(".png", full)[1].tofile(str(out_path))
    print(f"slide_demo.png -> {out_path}  ({full.shape[1]}x{full.shape[0]})  imagen={pick.name}")


if __name__ == "__main__":
    main()
