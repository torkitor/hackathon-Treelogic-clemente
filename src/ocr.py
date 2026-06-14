"""
ocr.py
======
Lectura de texto (OCR) sobre las regiones detectadas.

Motor: EasyOCR (acelerado por GPU usando el mismo torch+CUDA del detector).
No requiere binarios del sistema (a diferencia de Tesseract), lo que hace el
pipeline reproducible en Windows sin instalaciones externas.

Para texto medico incrustado, muy pequeno y de bajo contraste, el OCR directo
falla a menudo. Por eso cada region se PRE-PROCESA antes de leerla:
  - recorte con margen,
  - escalado x N (super-sampling) -> el texto pequeno se vuelve legible,
  - escala de grises + CLAHE (realce de contraste local),
  - binarizacion Otsu (texto claro sobre fondo oscuro y viceversa).

La clase carga el modelo una sola vez (es costoso) y se reutiliza.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional
import numpy as np
import cv2


@dataclass
class OcrResult:
    text: str
    confidence: float


def _preprocess_variants(crop_bgr: np.ndarray, upscale: int = 3) -> List[np.ndarray]:
    """Devuelve varias variantes preprocesadas del recorte para dar mas
    oportunidades al OCR (se queda con la lectura de mayor confianza)."""
    if crop_bgr.size == 0:
        return []
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr

    h, w = gray.shape[:2]
    if max(h, w) < 400:  # super-sampling solo si es pequeno
        gray = cv2.resize(gray, (w * upscale, h * upscale), interpolation=cv2.INTER_CUBIC)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)

    variants = [gray, clahe]
    # Binarizacion Otsu en ambos sentidos (texto blanco o negro)
    _, otsu = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(otsu)
    variants.append(cv2.bitwise_not(otsu))
    # a 3 canales para EasyOCR
    return [cv2.cvtColor(v, cv2.COLOR_GRAY2BGR) for v in variants]


class OCREngine:
    def __init__(self, languages=("en",), gpu: bool = True):
        import easyocr  # import perezoso (carga pesada)
        self.reader = easyocr.Reader(list(languages), gpu=gpu, verbose=False)

    def read_crop(self, crop_bgr: np.ndarray, upscale: int = 3) -> OcrResult:
        """OCR sobre un recorte ya localizado. Prueba varias variantes y
        devuelve la concatenacion de la mejor lectura."""
        best_text, best_conf = "", 0.0
        for var in _preprocess_variants(crop_bgr, upscale=upscale):
            # detail=1 -> [(bbox, text, conf), ...]
            res = self.reader.readtext(var, detail=1, paragraph=False)
            if not res:
                continue
            texts = [r[1] for r in res]
            confs = [float(r[2]) for r in res]
            joined = " ".join(t.strip() for t in texts if t.strip())
            mean_conf = float(np.mean(confs)) if confs else 0.0
            # preferimos lecturas con mas texto y mas confianza
            score = mean_conf * (1 + 0.15 * len(joined))
            if score > best_conf and joined:
                best_conf, best_text = score, joined
        # normaliza conf de vuelta a [0,1] aprox (era un score)
        conf = min(1.0, best_conf)
        return OcrResult(text=best_text.strip(), confidence=conf)

    def read_full_image(self, image_bgr: np.ndarray):
        """OCR de la imagen completa. Usado por la red de seguridad (fallback)
        para encontrar texto que el detector YOLO pudiera haber omitido.
        Devuelve lista de (bbox_xyxy, text, conf)."""
        res = self.reader.readtext(image_bgr, detail=1, paragraph=False)
        out = []
        for bbox, text, conf in res:
            xs = [p[0] for p in bbox]
            ys = [p[1] for p in bbox]
            out.append((
                [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))],
                text.strip(),
                float(conf),
            ))
        return out
