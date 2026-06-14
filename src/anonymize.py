"""
anonymize.py
============
Aplicacion de la ocultacion sobre las regiones decididas como sensibles.

Metodos disponibles:
  - "blackbox"  (por defecto): rectangulo negro solido. IRREVERSIBLE y verificable.
  - "blur"      : desenfoque gaussiano fuerte. Visualmente menos intrusivo.
  - "pixelate"  : mosaico/pixelado.
  - "inpaint"   : rellena la zona con el contexto (Telea), util si el texto
                  esta sobre anatomia, pero menos seguro que blackbox.

Para PRIVACIDAD se recomienda "blackbox": elimina por completo la informacion
(no es recuperable ni por super-resolucion) y es trivial de auditar.
Cada caja se expande un margen ("padding") para cubrir restos de antialiasing.
"""
from __future__ import annotations
from typing import List, Tuple
import numpy as np
import cv2


def _expand(box, pad, W, H):
    x1, y1, x2, y2 = box
    x1 = max(0, int(x1) - pad)
    y1 = max(0, int(y1) - pad)
    x2 = min(W, int(x2) + pad)
    y2 = min(H, int(y2) + pad)
    return x1, y1, x2, y2


def apply_redactions(
    image_bgr: np.ndarray,
    boxes_xyxy: List[Tuple[int, int, int, int]],
    method: str = "blackbox",
    pad: int = 3,
) -> np.ndarray:
    """Devuelve una copia de la imagen con las cajas ocultadas."""
    out = image_bgr.copy()
    H, W = out.shape[:2]
    for box in boxes_xyxy:
        x1, y1, x2, y2 = _expand(box, pad, W, H)
        if x2 <= x1 or y2 <= y1:
            continue
        roi = out[y1:y2, x1:x2]
        if method == "blackbox":
            out[y1:y2, x1:x2] = 0
        elif method == "blur":
            k = max(15, (min(roi.shape[:2]) // 2) * 2 + 1)
            out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
        elif method == "pixelate":
            ph, pw = max(1, roi.shape[0] // 8), max(1, roi.shape[1] // 8)
            small = cv2.resize(roi, (pw, ph), interpolation=cv2.INTER_LINEAR)
            out[y1:y2, x1:x2] = cv2.resize(small, (roi.shape[1], roi.shape[0]),
                                           interpolation=cv2.INTER_NEAREST)
        elif method == "inpaint":
            mask = np.zeros((H, W), np.uint8)
            mask[y1:y2, x1:x2] = 255
            out = cv2.inpaint(out, mask, 3, cv2.INPAINT_TELEA)
        else:
            raise ValueError(f"metodo desconocido: {method}")
    return out
