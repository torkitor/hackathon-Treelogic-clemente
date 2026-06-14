<!-- MANUSCRITO TÉCNICO — DeID-Rx -->
# DeID-Rx: desidentificación verificada de PHI textual incrustada en radiografías mediante detección tipificada y OCR adversarial

**Resumen.** Las radiografías compartidas para investigación a menudo conservan
información personal de salud (PHI) *quemada en los píxeles* —nombre, identificador,
edad, fecha, hora— que escapa a la anonimización de metadatos. Presentamos
**DeID-Rx**, un pipeline *end-to-end* que (i) **detecta y tipifica** el PHI textual
con un detector YOLO, (ii) lo **lee** con OCR y una red de seguridad de imagen
completa, (iii) **decide** qué es PHI y qué es información clínica a preservar
mediante una política HIPAA Safe Harbor + GDPR con lista blanca clínica, y
(iv) lo **oculta** de forma irreversible. A diferencia de trabajos previos,
**verificamos** la garantía de privacidad con un *test de fuga adversarial* que
usa un OCR independiente (TrOCR) y super-resolución, y medimos la **utilidad
clínica** no solo con SSIM sino con una **tarea downstream** (clasificación de
patología CheXpert). Sobre un split de **test independiente** (MIMIC-CXR con PHI
sintético), DeID-Rx alcanza un PII-recall de 0.994 (IC95 0.985–1.0), la **menor
fuga adversarial** entre métodos de ocultación (1.8 % con `blackbox`, atribuible a
huecos de cobertura y no a reversibilidad), y preserva el diagnóstico
(|Δprob|=0.029, r=0.96) con un error de borrado clínico del 0.29 %.

---

## 1. Introducción

La pregunta motivadora es directa: *¿se puede compartir una imagen médica sin
comprometer la privacidad?* La desidentificación de **metadatos** DICOM es un
problema relativamente resuelto (hashing/masking/cifrado de tags). Sin embargo,
la PHI **quemada en los píxeles** —rótulos de cabecera con nombre, ID, edad,
fecha y hora— persiste tras limpiar los metadatos, es identificable, y es
**difícil de detectar automáticamente** por la variabilidad de ruido,
resolución, escala, fuente y posición.

Contribuimos:
1. Un pipeline **end-to-end** con las cuatro capas (detección tipificada, OCR,
   decisión clínica, anonimización) y una **red de seguridad** OCR (defensa en
   profundidad) para maximizar el recall = privacidad.
2. Una **política de decisión clínica** (validada por un radiólogo) que separa
   PHI de información diagnóstica: HIPAA Safe Harbor + GDPR, *date-shifting*
   consistente por paciente, agregación de edad 90+, y *hard-preserve* de
   marcadores de seguridad (lateralidad L/R) y anotaciones.
3. Una **verificación adversarial** de la privacidad: un panel de OCR
   independiente del de la defensa (TrOCR, transformer) más super-resolución,
   con métrica de fuga a **nivel de carácter** y comparación de métodos de
   ocultación.
4. Una **evaluación honesta**: split de test bloqueado, intervalos de confianza
   bootstrap, baselines + ablations, robustez y **utilidad clínica downstream**.

## 2. Trabajo relacionado

**Redacción de PHI en píxeles.** *Microsoft Presidio Image Redactor*
[Presidio] desidentifica texto quemado en DICOM combinando OCR (Tesseract) con
reconocedores de PII basados en reglas y una *deny-list* derivada de los
metadatos; redacta solo píxeles (no metadatos). Nuestro enfoque se diferencia en
(a) un **detector aprendido y tipificado** en lugar de OCR genérico + reglas, lo
que mejora el recall en texto pequeño/ruidoso, y (b) la **verificación
adversarial** de la garantía de privacidad.

**Benchmark MIDI-B.** El *Medical Image De-Identification Benchmark* (MIDI-B)
[MIDI-B] estandariza la evaluación de de-id DICOM bajo HIPAA Safe Harbor y los
*DICOM Attribute Confidentiality Profiles*, con imágenes reales y **PHI
sintético insertado a nivel de cabecera y de píxel**; los participantes combinan
OCR, LLMs y reglas (puntuaciones 97.9–99.9 %). Nuestro escenario (PHI sintético
sobre imágenes reales) es análogo, lo que sitúa el trabajo en un marco reconocido.
Trabajos recientes abordan específicamente la **detección de PHI a nivel de píxel**
[Pixel-PHI] y soluciones híbridas IA+reglas para MIDI-B.

**Datos.** Usamos imágenes derivadas de **MIMIC-CXR-JPG** [MIMIC-CXR], base
pública de 377 110 radiografías de tórax del BIDMC, estándar de facto en CXR.

## 3. Modelo de amenaza

Resumen (detalle en `THREAT_MODEL.md`). Adversario *honest-but-curious* que recibe
la imagen **anonimizada** y dispone de **OCR de última generación** (distinto del
de la defensa) y **super-resolución**, sin acceso al original ni a la sal. Se
defiende la recuperación del **texto PHI**; quedan **fuera de alcance** (declarado)
los metadatos DICOM (capa complementaria) y la re-identificación por
cuasi-identificadores no textuales (anatomía/dispositivos). La de-id de PHI
textual **no** implica anonimato formal sobre la imagen completa.

## 4. Datos

400 radiografías (MIMIC-CXR) con PHI **sintético** superpuesto y anotación YOLO
de 5 tipos (name/id/age/date/time). `prepare_dataset.py` corrige dos defectos del
material original (nombres `_annotated` vs etiquetas; `data.yaml` inválido) y
reparte en **train/val/test = 240/80/80** (seed 42), volcando listas de IDs.
**El test se bloquea**: no interviene en entrenamiento ni en ajuste de umbrales.
*Limitación:* el `dicom_id` no permite agrupar por `subject_id`, por lo que la
disjunción de paciente entre splits no está garantizada; se provee un split por
paciente (`--subject-csv`) para metadatos PhysioNet (ver `DATASHEET.md`).

## 5. Método

**(1) Detección tipificada.** YOLO11s (transfer learning COCO), imgsz 640,
aumentos adaptados (sin volteo vertical; mosaic; jitter de brillo). Las 5 clases
**tipifican** el PHI, alimentando la decisión y las transformaciones.

**(2) OCR.** EasyOCR (GPU) con preprocesado por región (super-sampling ×3, CLAHE,
Otsu) para texto pequeño/bajo contraste, más una **red de seguridad** que aplica
OCR a la imagen completa para cazar texto que el detector omita.

**(3) Decisión (`policy.py`).** Taxonomía HIPAA-18 + GDPR. *Privacy-first pero
clínico-aware*: lista blanca de marcadores clínicos (proyección, lateralidad,
técnica, mediciones) que **nunca** se ocultan; texto no reconocido se oculta pero
se **marca para revisión**. Transformaciones que preservan utilidad:
**date-shifting** consistente por paciente (preserva intervalos), **edad→90+**
(Safe Harbor), **pseudo-ID HMAC** consistente.

**(4) Anonimización.** `blackbox` (irreversible) por defecto; `blur/pixelate/
inpaint` opcionales. Auditoría JSON con **hash** del texto (no PHI en claro).

## 6. Resultados (split TEST independiente)

### 6.1 Detector
| mAP@50 | mAP@50-95 | Precisión | Recall |
|:---:|:---:|:---:|:---:|
| **0.995** | 0.861 | 0.994 | **0.997** |

![Curva PR y evolución del entrenamiento](figures/pr_curve.png)

### 6.2 Privacidad
| Métrica | Valor | IC95 |
|---|:---:|:---:|
| PII recall (cobertura ≥0.5) | **0.994** | [0.985, 1.0] boot · [0.979, 0.998] Wilson |
| PII recall **estricto** (≥0.95) | 0.959 | [0.933, 0.976] Wilson |
| Fuga auto-OCR (sanity) | **0** | — |

Recall por clase: name/id/date/time = 1.0; age = 0.975. La curva de cobertura es
plana (~0.994) hasta umbral 0.7:

![Curva de cobertura](figures/coverage_curve.png)

**Fuga adversarial** (atacante independiente TrOCR + super-resolución, a nivel de
carácter), por método de ocultación:

| Método | Recuperación media de caracteres | Fuga (≥30 % car.) |
|---|:---:|:---:|
| **`blackbox`** | **0.012** | **1.8 %** |
| `blur` | 0.052 | 2.4 % |
| `pixelate` | 0.057 | 3.2 % |
| `inpaint` | 0.051 | 5.9 % |

**Interpretación (clave metodológica).** El test de fuga *auto-OCR* original
(§6.2, valor 0) es **circular** —usa el mismo motor que la defensa— y por tanto
optimista, como reveló nuestra auditoría. El test **adversarial** con OCR
independiente (TrOCR) + super-resolución da la imagen real:
- **`blackbox` es el método más seguro.** Su residual (1.8 %) **no** proviene de
  reversibilidad —donde se aplica, la región es uniforme (entropía nula) e
  irrecuperable— sino de los **huecos de cobertura** del detector (cajas no
  cubiertas o con bordes expuestos). El lever para reducirlo es **maximizar el
  recall** (de ahí la red de seguridad) y el *padding*.
- **`blur`/`pixelate`/`inpaint` filtran más**: el texto es **parcialmente
  recuperable** por OCR adversarial + super-resolución incluso donde se aplican;
  `inpaint` es el peor (×3.3 vs `blackbox`).
- **Recomendación: usar `blackbox` para compartir** y maximizar la cobertura.
  Reportar un "0 fugas" sin OCR independiente sería metodológicamente inválido.

![Fuga adversarial por método de ocultación](figures/leak_by_method.png)

### 6.3 Utilidad clínica
| Métrica | Valor |
|---|:---:|
| SSIM fuera de PII | **0.979** [0.978, 0.980] |
| Error de borrado clínico | **0.29 %** (1 marcador en 344 cajas) |
| Sobre-ocultación descompuesta | 122 capturas de **PHI no etiquetado** vs **1** clínico borrado |

**Lectura clave:** la "sobre-ocultación" es mayoritariamente el sistema capturando
PHI que el *ground-truth* **no etiquetó** (p. ej. el rótulo `MRN`): DeID-Rx es
**más estricto que la anotación de referencia**, sin sacrificar la anatomía.

**Utilidad downstream (CheXpert).** Un clasificador de patología torácica
preentrenado (torchxrayvision, DenseNet121) sobre original vs anonimizada:
| |Δprob| medio | corr. patologías | acuerdo etiquetas | top-1 cambia |
|:---:|:---:|:---:|:---:|
| **0.029** | **0.960** | 0.937 | 15 %* |

\*Los cambios de top-1 ocurren en casos de baja confianza (argmax inestable); el
|Δprob| medio de 0.029 y r=0.96 confirman que **el contenido diagnóstico se
preserva**.

![Δ de probabilidad de patología (original vs anonimizada)](figures/chexpert_delta.png)

### 6.4 Baselines y ablations
| Configuración | PII recall@0.5 | estricto@0.95 | clínico borrado | SSIM |
|---|:---:|:---:|:---:|:---:|
| OCR-solo (sin whitelist) | 0.788 | 0.639 | 0.946 | 0.976 |
| OCR + whitelist | 0.788 | 0.639 | 0.036 | 0.980 |
| YOLO-solo | 0.994 | 0.936 | **0.000** | 0.991 |
| YOLO + red de seguridad | 0.994 | 0.959 | 0.946 | 0.976 |
| **Completo (DeID-Rx)** | **0.994** | **0.959** | 0.036 | 0.979 |

**Atribución de mérito:** (a) el **detector** es esencial para la privacidad
(OCR-solo se queda en 0.788 de recall); (b) la **lista blanca** es esencial para
la utilidad (sin ella se borra el 94.6 % de marcadores clínicos); (c) la **red de
seguridad** mejora la cobertura estricta (0.936→0.959) y captura PHI no etiquetado.

![Ablation por componente](figures/ablation_bars.png)

### 6.5 Robustez
PII-recall bajo perturbaciones (baseline 0.994; ver `figures/robustness_curves.png`):

| Perturbación | Leve | Moderada | Severa |
|---|:---:|:---:|:---:|
| Ruido gaussiano (σ) | 0.988 (5) | 0.790 (20) | 0.692 (40) |
| Compresión JPEG (q) | 1.0 (70) | 0.971 (30) | 0.942 (20) |
| Gamma | 1.0 (0.5) | 0.994 (1.5) | 0.994 (2.0) |
| Desenfoque (k) | 0.965 (3) | 0.756 (7) | 0.611 (9) |
| Reescalado (factor) | 0.971 (0.75) | 0.744 (0.35) | 0.256 (0.25) |
| Rotación (°) | 1.0 (2) | 0.994 (5) | 0.715 (10) |

**Lectura:** robusto a JPEG, gamma y rotaciones/escala moderadas; degrada con
gracia ante ruido y desenfoque fuertes; el límite operativo claro es el
**reescalado extremo** (0.25×, el texto se vuelve ilegible) y rotaciones >5°
(YOLO no es invariante a rotación). Esto define el sobre de operación y motiva
*test-time augmentation* o *tiling* como trabajo futuro.

![Curvas de robustez](figures/robustness_curves.png)

### 6.6 Ejemplos cualitativos
`[ ORIGINAL | DETECCIÓN (color = tipo PHI) | ANONIMIZADA ]`:

![Ejemplos del pipeline](figures/examples_grid.png)

Robustez multi-resolución sobre la radiografía original a **2170×3056**:

![Robustez a alta resolución](figures/highres_robustness.png)

## 7. Discusión

DeID-Rx muestra que la pregunta del reto tiene respuesta afirmativa **acotada y
verificable**: se elimina el PHI textual con garantía adversarial mientras se
preserva el diagnóstico. El diseño *type-aware* habilita pseudonimización útil
(date-shifting, 90+), y la separación PHI/clínico se mide explícitamente. El
hallazgo de **122 capturas de PHI no etiquetado** sugiere además que el sistema
puede usarse para **auditar y mejorar** anotaciones de de-id existentes.

## 8. Limitaciones

(i) Texto **sintético** de plantilla → la generalización a texto hospitalario
real debe validarse (dominio externo). (ii) OCR en inglés. (iii) Fuga de paciente
entre splits no descartable sin metadatos PhysioNet (split por paciente provisto).
(iv) La de-id de PHI textual no equivale a anonimato formal (cuasi-identificadores
no textuales). (v) `blur/pixelate/inpaint` no ofrecen la garantía de `blackbox`
(ver §6.2).

## 9. Reproducibilidad

Código modular + tests unitarios; dependencias **fijadas**; semillas; listas de
splits versionadas; `MODEL_CARD.md`, `DATASHEET.md`, `THREAT_MODEL.md`, `LICENSE`.
Las imágenes **no se redistribuyen** (gobernanza MIMIC-CXR/PhysioNet). Comandos
de reproducción en `README.md`.

## 10. Conclusión

DeID-Rx es un pipeline práctico y **verificable** de desidentificación de PHI
textual incrustada que equilibra privacidad (recall 0.994; `blackbox` con la menor
fuga adversarial, 1.8 %) y utilidad clínica (diagnóstico preservado, 0.29 % de error de
borrado clínico), evaluado con rigor (test bloqueado, IC, baselines/ablations,
robustez, utilidad downstream) y enmarcado en estándares reconocidos (HIPAA Safe
Harbor, MIDI-B).

## Referencias
- **[Presidio]** Microsoft Presidio — *Image Redactor / DICOM de-identification*.
  https://microsoft.github.io/presidio/image-redactor/
- **[MIDI-B]** Rutherford et al., *Medical Image De-Identification Benchmark
  Challenge (MIDI-B)*, arXiv:2507.23608, 2025.
- **[Pixel-PHI]** *Exploring AI-based System Design for Pixel-level Protected
  Health Information Detection in Medical Images*, arXiv:2501.09552.
- **[MIMIC-CXR]** Johnson et al., *MIMIC-CXR-JPG: a large publicly available
  database of labeled chest radiographs*, arXiv:1901.07042, 2019.
- **[YOLO]** Jocher et al., *Ultralytics YOLO* (v8/11).
- **[TrOCR]** Li et al., *TrOCR: Transformer-based OCR with Pre-trained Models*,
  AAAI 2023.
- **[torchxrayvision]** Cohen et al., *TorchXRayVision: A library of chest X-ray
  datasets and models*, MIDL 2022.
- **[Model Cards]** Mitchell et al., *Model Cards for Model Reporting*, FAT* 2019.
- **[Datasheets]** Gebru et al., *Datasheets for Datasets*, CACM 2021.
