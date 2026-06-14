# Respuesta a la auditoría — de pipeline funcional a solución research-grade

Se realizó una **auditoría adversarial multidimensional** (7 ejes: privacidad,
metodología ML, OCR/robustez, validez clínica, estadística, reproducibilidad,
posicionamiento científico). Cada hallazgo fue **verificado de forma
adversarial** contra el código. De 67 hallazgos, **61 se confirmaron** como
huecos reales. Esta tabla mapea los 7 problemas raíz a la corrección aplicada.

| # | Problema raíz (auditoría) | Corrección implementada |
|---|---------------------------|-------------------------|
| 1 | **Sin test independiente:** `val` se usaba para early-stopping *y* para reportar (sesgo optimista) | Split **train/val/test 240/80/80** con **TEST bloqueado** (`prepare_dataset.py`, listas de IDs versionadas). Todas las métricas finales se reportan en TEST. |
| 2 | **Test de fuga circular:** mismo EasyOCR (y sin preprocesar) que el pipeline | `adversarial_leak.py`: panel **OCR independiente (TrOCR, transformer)** + EasyOCR-fuerte + **super-resolución ×4**, fuga a **nivel de carácter**, peor-caso sobre el panel, evaluando los 4 métodos de ocultación. |
| 3 | **Sin baselines ni ablations** | `ablation.py`: tabla de 5 configuraciones (OCR-solo, OCR+whitelist, YOLO-solo, YOLO+safety-net, completo) → aísla la contribución de detección, red de seguridad y lista blanca. |
| 4 | **Cero robustez** (perturbaciones, multi-resolución n=1) | `robustness.py`: barrido de ruido/JPEG/gamma/blur/escala/rotación con curvas de degradación del PII-recall. |
| 5 | **Sin estadística; utilidad solo SSIM** | **IC bootstrap** (2000 reps) + intervalo de Wilson en todas las métricas de privacidad; **utilidad downstream** con clasificador CheXpert (`downstream_chexpert.py`). |
| 6 | **Capa de decisión no evaluada;** `len≤1→clínico` (agujero); `unknown→ocultar` borra anotaciones | `policy.py`: cierre del agujero (solo {L,R} monocaracter clínico); patrones de **medición/factores técnicos** preservados; `unknown` se oculta pero **se marca para revisión**; sobre-ocultación **descompuesta** (PII no etiquetado vs clínico borrado). |
| 7 | **Sin posicionamiento científico** (modelo de amenaza, related work, gobernanza) | `THREAT_MODEL.md`, *Related Work* con citas (Presidio, MIDI-B, MIMIC-CXR), `MODEL_CARD.md`, `DATASHEET.md` con gobernanza MIMIC/PhysioNet, `LICENSE`, dependencias fijadas, tests unitarios. |

### Decisiones clínicas incorporadas (validadas por radiólogo)
- **Estándar:** HIPAA Safe Harbor + mapeo GDPR.
- **Fechas:** date-shifting consistente por paciente (preserva intervalos).
- **Edad:** se conserva, agregando >89 → "90+".
- **Hard-preserve (seguridad/clínica):** lateralidad L/R, proyección/técnica,
  anotaciones del radiólogo (mediciones, flechas/ROI), factores técnicos kVp/mAs.

El detalle completo de los 61 hallazgos está en `report/audit_findings.json`.
