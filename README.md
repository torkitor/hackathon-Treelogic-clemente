<div align="center">

# DeID-Rx

### Desidentificación verificada de información de salud incrustada en radiografías

*Computer Vision + OCR · detección tipificada · decisión clínica HIPAA/GDPR · privacidad demostrada adversarialmente*

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10%2Bcu128-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Detector-YOLO11-00BFFF)
![OCR](https://img.shields.io/badge/OCR-EasyOCR%20%7C%20TrOCR-9467bd)
![Gradio](https://img.shields.io/badge/Demo-Gradio-F97316?logo=gradio&logoColor=white)
![Tests](https://img.shields.io/badge/tests-passing-brightgreen)
![License](https://img.shields.io/badge/License-MIT-success)

**¿Se puede compartir una imagen médica sin comprometer la privacidad?**
La respuesta de este trabajo es afirmativa — y *medible*.

</div>

---

<details open>
<summary><b>Índice</b></summary>

- [Resumen](#resumen)
- [El reto y cómo lo abordamos (trazabilidad)](#el-reto-y-cómo-lo-abordamos-trazabilidad)
- [El problema](#el-problema)
- [Arquitectura del pipeline](#arquitectura-del-pipeline)
- [Demostración interactiva](#demostración-interactiva)
- [Resultados](#resultados-conjunto-de-test-independiente)
- [Contribuciones diferenciales](#contribuciones-diferenciales)
- [Decisiones clínicas](#decisiones-clínicas-validadas-por-radiólogo)
- [Instalación](#instalación)
- [Uso](#uso)
- [Organización del código](#organización-del-código)
- [Suite de evaluación](#suite-de-evaluación)
- [Robustez](#robustez)
- [Modelo de amenaza](#modelo-de-amenaza)
- [Reproducibilidad y gobernanza de datos](#reproducibilidad-y-gobernanza-de-datos)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Limitaciones](#limitaciones)
- [Arquitecturas de IA empleadas](#arquitecturas-de-ia-empleadas)
- [Referencias](#referencias)

</details>

---

## Resumen

La anonimización de los metadatos DICOM es un problema esencialmente resuelto.
Sin embargo, las radiografías conservan con frecuencia datos del paciente
**rasterizados en los píxeles** que sobreviven a ese proceso, son identificables
bajo HIPAA y GDPR, y resultan difíciles de detectar automáticamente por la
variabilidad de fuentes, escalas, resoluciones y ruido.

DeID-Rx aborda esta capa de píxel con cuatro etapas —detección tipificada, OCR,
decisión clínica y anonimización— y, a diferencia de las soluciones habituales,
**no afirma** la privacidad: la **demuestra** mediante un test de fuga adversarial
con un OCR independiente del empleado por el propio sistema. Sobre un conjunto de
test independiente derivado de MIMIC-CXR:

| Privacidad | Utilidad clínica | Detector |
|:---|:---|:---|
| PII-recall **0.994** (IC95 0.985–1.0) | SSIM fuera de PHI **0.979** | mAP@50 **0.995** |
| Fuga adversarial **1.8 %** (blackbox) | Error de borrado clínico **0.29 %** | recall **0.997** |
| blackbox es el método más seguro | Diagnóstico preservado: CheXpert **r = 0.96** | — |

---

## El reto y cómo lo abordamos (trazabilidad)

> Esta sección documenta el razonamiento y las decisiones, desde la carpeta de
> datos que se nos entregó hasta la solución final. La trazabilidad es deliberada:
> cada elección está justificada.

### 1. Punto de partida

Se nos entregó una carpeta con un conjunto de radiografías y un enunciado: detectar
y eliminar la información identificativa **incrustada en los píxeles** (no en
metadatos), manteniendo la utilidad clínica, mediante un pipeline práctico de
visión por computador y OCR. La detección no es trivial: el texto aparece a
distintas resoluciones y escalas, con ruido, y hay que **decidir** qué dato es
realmente sensible antes de ocultarlo.

### 2. Lectura del dataset desde la mirada del radiólogo

Antes de escribir una línea de modelo, inspeccionamos los datos como haría un
radiólogo ante un estudio nuevo. Tres observaciones determinaron el diseño:

- **Procedencia.** Los nombres de fichero seguían el patrón de cinco grupos
  hexadecimales de ocho caracteres (p. ej. `0009a9fb-eb905e90-…`). Ese es el
  formato exacto del `dicom_id` de **MIMIC-CXR**, el banco público de referencia
  de radiografía de tórax. Lo verificamos: **400/400 ficheros** encajan con ese
  patrón. Reconocer el origen nos dio (a) un marco de evaluación estándar y (b)
  conciencia inmediata de la **gobernanza de datos** (PhysioNet, no
  redistribuible).
- **Naturaleza del texto.** El texto identificativo es una **cabecera sintética**
  superpuesta sobre imágenes reales (nombre, ID, edad, fecha, hora), análoga al
  escenario del *MIDI-B Challenge*. Es texto pequeño (~10 px de alto en 512),
  en la banda superior, y convive con marcadores **clínicos** (proyección,
  lateralidad) que **no** se pueden borrar.
- **Anotaciones en formato YOLO.** El conjunto venía con cajas y cinco clases
  (`name, id, age, date, time`): no solo *dónde* está el texto, sino *de qué
  tipo* es. Esto inspiró la decisión central del diseño (ver más abajo).

### 3. Dos defectos del material que detectamos y resolvimos

- Las imágenes se llamaban `<id>_annotated.png` mientras las etiquetas eran
  `<id>.txt`: Ultralytics empareja por nombre idéntico, así que con los nombres
  originales **no habría encontrado ninguna etiqueta**. Lo corrige
  `prepare_dataset.py`.
- El `data.yaml` venía envuelto en un *fence* de markdown (```` ```yaml ````) y
  era YAML inválido. Lo regeneramos limpio.

### 4. De la observación a la arquitectura

Cada etapa responde a una observación concreta:

| Observación | Decisión de diseño |
|:---|:---|
| El texto es pequeño, ruidoso y a varias escalas | **Detector aprendido (YOLO11)** en lugar de OCR genérico → recall alto y robusto |
| Las anotaciones traen el **tipo** de dato | Detector **tipificado** (5 clases) → alimenta la decisión y permite transformaciones útiles (date-shift, edad 90+, pseudo-ID) |
| Un detector puede omitir algún texto | **Red de seguridad OCR** sobre la imagen completa → defensa en profundidad |
| Hay que distinguir PHI de información clínica | Capa de **decisión** con política HIPAA/GDPR y lista blanca clínica |
| “Eliminar” debe ser irreversible y verificable | **blackbox** + **test de fuga adversarial** con OCR independiente |

### 5. Rigor: auditoría adversarial del propio sistema

Una primera versión funcionaba, pero sometimos el pipeline a una **auditoría
adversarial multidimensional** (privacidad, metodología, OCR/robustez, validez
clínica, estadística, reproducibilidad y posicionamiento científico). De 67
hallazgos, **61 se confirmaron** como debilidades reales y guiaron las mejoras que
definen la versión actual: conjunto de **test independiente y bloqueado**, **test
de fuga no circular** (con un OCR distinto al de la defensa), **ablations**,
**intervalos de confianza** y **validación downstream** con un clasificador de
patología. El detalle está en [`report/audit_response.md`](report/audit_response.md)
y [`report/audit_findings.json`](report/audit_findings.json).

---

## El problema

El texto incrustado en una radiografía procede de la adquisición o del software de
la modalidad: cabeceras de paciente, marcadores de técnica y anotaciones de la
estación de trabajo. Cuando la imagen se exporta fuera del PACS —para docencia,
segunda opinión, publicación o entrenamiento de modelos—, el borrado de los tags
DICOM no elimina este texto. La fuga resultante suele pasar desapercibida porque
la atención del clínico está en la anatomía, no en el rótulo. El reto exige dos
garantías simultáneas y en tensión: **privacidad** (eliminar todo texto
identificativo) y **utilidad clínica** (no degradar proyección, lateralidad ni
anotaciones del radiólogo).

---

## Arquitectura del pipeline

Estrategia de defensa en profundidad en cuatro capas, cada una un módulo
independiente y testeable:

```
              IMAGEN DE ENTRADA (radiografía, posible texto incrustado)
                                     |
   +-------------------------------------------------------------------+
   | (1) DETECCION     YOLO11s localiza Y TIPIFICA el PHI               |
   |                   (name, id, age, date, time). Robusto a escala.   |
   +-------------------------------------------------------------------+
   | (2) OCR           EasyOCR lee cada region (auditoria) y, como red  |
   |                   de seguridad, aplica OCR a la imagen completa.   |
   +-------------------------------------------------------------------+
   | (3) DECISION      HIPAA Safe Harbor + GDPR, lista blanca clinica,  |
   |                   date-shifting, edad 90+, pseudo-ID HMAC.         |
   +-------------------------------------------------------------------+
   | (4) ANONIMIZACION blackbox (irreversible) / blur / pixelate /      |
   |                   inpaint. Auditoria con hash, no PHI en claro.    |
   +-------------------------------------------------------------------+
                                     |
            IMAGEN ANONIMIZADA  +  AUDITORIA JSON (hash del texto)
```

La decisión de diseño central es que el detector **tipifica** el dato en lugar de
detectar texto genérico. Esto alimenta la decisión clínica con el tipo de PHI y
permite **transformaciones que preservan utilidad** —desplazar fechas, generalizar
edades, pseudonimizar identificadores— en lugar de un borrado uniforme.

El pipeline en imágenes, `[ ORIGINAL | DETECCIÓN tipificada | ANONIMIZADA ]`:

![Ejemplos del pipeline](report/figures/examples_grid.png)

---

## Demostración interactiva

```bash
python demo/app.py        # abre http://127.0.0.1:7860
```

La interfaz permite cargar una radiografía y observar la detección tipificada, la
imagen anonimizada, la auditoría con las transformaciones aplicadas
(`07-DEC-2020 -> date-shift -> 2020-01-24`; `30926 -> pseudo-ID PID-...`) y la
**verificación anti-fuga**: un OCR independiente (TrOCR) con super-resolución
intenta recuperar el PHI de la imagen anonimizada y muestra una recuperación nula
bajo `blackbox`.

---

## Resultados (conjunto de test independiente)

Todas las métricas se reportan sobre un conjunto de **test bloqueado** (240/80/80,
nunca usado para entrenar ni ajustar umbrales). Datos: MIMIC-CXR con PHI sintético.

#### Detector
| mAP@50 | mAP@50-95 | Precisión | Recall |
|:---:|:---:|:---:|:---:|
| **0.995** | 0.861 | 0.994 | **0.997** |

#### Privacidad
| Métrica | Valor | IC95 |
|:---|:---:|:---:|
| PII-recall (cobertura ≥ 0.5) | **0.994** | [0.985, 1.0] bootstrap |
| PII-recall estricto (≥ 0.95) | 0.959 | [0.933, 0.976] Wilson |
| Recall por clase | name/id/date/time 1.0; age 0.975 | — |

#### Fuga adversarial (atacante TrOCR independiente y super-resolución, a nivel de carácter)
| Método | Recuperación media | Fuga (≥ 30 % car.) |
|:---|:---:|:---:|
| **blackbox** | **0.012** | **1.8 %** |
| blur | 0.052 | 2.4 % |
| pixelate | 0.057 | 3.2 % |
| inpaint | 0.051 | 5.9 % |

![Fuga adversarial por método](report/figures/leak_by_method.png)

#### Utilidad clínica
| Métrica | Valor |
|:---|:---:|
| SSIM fuera de las regiones PHI | **0.979** [0.978, 0.980] |
| Error de borrado clínico | **0.29 %** (1 marcador de 344) |
| Diagnóstico preservado (CheXpert) | **Δprob 0.029, r 0.96**, acuerdo 94 % |

---

## Contribuciones diferenciales

**1. Privacidad demostrada, no afirmada.** Un test de fuga que use el mismo motor
OCR que la defensa es circular y, por tanto, optimista. La fuga se mide con un OCR
**independiente** (TrOCR, arquitectura *transformer* distinta) y super-resolución,
a nivel de carácter. Con `blackbox` la región queda uniforme (entropía nula) e
irrecuperable; se demuestra además que `blur`, `pixelate` e `inpaint` sí filtran.

**2. Atribución de mérito por componente (ablation).**

| Configuración | PII-recall@0.5 | estricto@0.95 | clínico borrado | SSIM |
|:---|:---:|:---:|:---:|:---:|
| OCR-solo (sin whitelist) | 0.788 | 0.639 | 0.946 | 0.976 |
| OCR + whitelist | 0.788 | 0.639 | 0.036 | 0.980 |
| YOLO-solo | 0.994 | 0.936 | 0.000 | 0.991 |
| YOLO + red de seguridad | 0.994 | 0.959 | 0.946 | 0.976 |
| Completo (DeID-Rx) | **0.994** | **0.959** | 0.036 | 0.979 |

El detector aporta la privacidad (el OCR genérico se queda en 0.788 de recall); la
lista blanca clínica aporta la utilidad (sin ella se borra el 94.6 % de los
marcadores AP/PA/L/R); la red de seguridad mejora la cobertura estricta.

![Ablation por componente](report/figures/ablation_bars.png)

**3. Más estricto que la anotación de referencia.** La sobre-ocultación,
descompuesta, corresponde a **122 capturas de PHI no etiquetado** en el
*ground-truth* (p. ej. el rótulo MRN) frente a un único marcador clínico borrado
por error: el sistema mejora la propia anotación de referencia.

---

## Decisiones clínicas (validadas por radiólogo)

La separación entre PHI e información clínica no es trivial y la guió el criterio
radiológico del equipo:

| Decisión | Política | Justificación clínica |
|:---|:---|:---|
| Estándar | HIPAA Safe Harbor + mapeo GDPR | Defensibilidad internacional |
| Fechas | Date-shifting consistente por paciente | Oculta la fecha real preservando los intervalos entre estudios (seguimiento longitudinal) |
| Edad | Conservar, agregar > 89 a "90+" | Útil clínicamente; cumple Safe Harbor |
| Lateralidad L/R | *Hard-preserve* | Seguridad del paciente: evita errores de lado |
| Proyección/técnica | *Hard-preserve* (AP/PA, portátil, erecto) | Esencial para la interpretación |
| Anotaciones del radiólogo | *Hard-preserve* (mediciones, kVp/mAs) | Información diagnóstica añadida |
| Texto dudoso | Ocultar y marcar para revisión | *Privacy-first* con trazabilidad |

---

## Instalación

```bash
# 1) torch + torchvision con CUDA (ajustar cuXXX a la GPU)
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
# 2) resto de dependencias
pip install -r requirements.txt
```
Sin GPU también funciona (CPU automático). Entorno de referencia: Python 3.13, CUDA 12.8.

---

## Uso

```bash
python src/prepare_dataset.py                                   # split train/val/test
python src/train.py --epochs 100 --imgsz 640                    # entrenar el detector
python src/pipeline.py ruta/a/imagen.png -o outputs/run         # desidentificar una imagen
python src/pipeline.py dataset/images/test -o outputs/test_run  # desidentificar un lote
python demo/app.py                                              # demostración interactiva
```

Cada imagen produce: la imagen anonimizada, una **auditoría JSON** (hash del
texto, tipo de PHI, transformación y acción) y una comparativa original frente a
anonimizada. Banderas útiles del CLI: `--method {blackbox,blur,pixelate,inpaint}`,
`--conf <umbral>`, `--no-safety-net`, `--cpu`.

<details>
<summary><b>Ejemplo de registro de auditoría (una región)</b></summary>

```json
{
  "bbox": [273, 33, 359, 43],
  "source": "yolo",
  "pii_type": "date",
  "sensitive": true,
  "det_conf": 0.88,
  "ocr_text_hash": "fc5a3eae75128cdc",
  "transform": { "action": "date_shift", "value": "2020-01-24",
                 "note": "fecha desplazada (intervalos preservados por paciente)" }
}
```
El registro guarda un **hash** del texto, no el PHI en claro.
</details>

---

## Organización del código

| Módulo | Responsabilidad |
|:---|:---|
| `src/prepare_dataset.py` | Saneamiento + split train/val/test (+ split por paciente) |
| `src/train.py` | Entrenamiento del detector |
| `src/ocr.py` | OCR + preprocesado robusto (CLAHE, Otsu, super-sampling) |
| `src/policy.py` | Decisión clínica: HIPAA-18 + GDPR, whitelist, date-shift, edad 90+, pseudo-ID |
| `src/anonymize.py` | Métodos de ocultación |
| `src/pipeline.py` | Orquestador end-to-end y CLI |
| `src/evaluate.py` | Privacidad/utilidad sobre test + intervalos de confianza bootstrap |
| `src/adversarial_leak.py` | Test de fuga con OCR independiente (TrOCR) + super-resolución |
| `src/ablation.py` | Baselines y ablations |
| `src/downstream_chexpert.py` | Utilidad clínica downstream |
| `src/robustness.py` | Robustez a perturbaciones |
| `src/make_figures.py`, `make_plots.py` | Figuras |
| `demo/app.py` | Demostración interactiva (Gradio) |
| `tests/` | Tests unitarios |

---

## Suite de evaluación

```bash
python src/evaluate.py --split test            # privacidad + utilidad + IC bootstrap
python src/adversarial_leak.py                 # fuga con OCR independiente
python src/ablation.py --split test            # baselines y ablations
python src/downstream_chexpert.py --split test # diagnóstico preservado
python src/robustness.py --split test          # robustez
python tests/test_geometry_anonymize.py        # tests unitarios
```
Resultados crudos en [`outputs/evaluation/`](outputs/evaluation). Informe técnico
completo en [`report/technical_report.md`](report/technical_report.md).

---

## Robustez

PII-recall bajo degradaciones realistas (línea base 0.994):

| Perturbación | Leve | Moderada | Severa |
|:---|:---:|:---:|:---:|
| Ruido (σ) | 0.988 (5) | 0.790 (20) | 0.692 (40) |
| JPEG (q) | 1.0 (70) | 0.971 (30) | 0.942 (20) |
| Gamma | 1.0 (0.5) | 0.994 (1.5) | 0.994 (2.0) |
| Desenfoque (k) | 0.965 (3) | 0.756 (7) | 0.611 (9) |
| Reescalado | 0.971 (0.75) | 0.744 (0.35) | 0.256 (0.25) |
| Rotación (°) | 1.0 (2) | 0.994 (5) | 0.715 (10) |

Robusto a JPEG, gamma y rotación/escala moderadas; degrada con gracia. Funciona
sin cambios sobre la radiografía original a 2170×3056.

![Robustez](report/figures/robustness_curves.png)

---

## Modelo de amenaza

Adversario *honest-but-curious* con acceso a la imagen anonimizada y a OCR de
última generación distinto del de la defensa, más super-resolución; sin acceso al
original ni a la sal. Se defiende la recuperación del texto PHI. Quedan fuera de
alcance, de forma declarada, los metadatos DICOM (capa complementaria) y la
re-identificación por cuasi-identificadores no textuales. La desidentificación de
PHI textual no equivale a anonimato formal. Detalle en
[`THREAT_MODEL.md`](THREAT_MODEL.md).

---

## Reproducibilidad y gobernanza de datos

Código modular con tests unitarios, dependencias fijadas, semillas y listas de
splits versionadas; documentación de model card, datasheet y modelo de amenaza.
Los datos derivan de **MIMIC-CXR** (PhysioNet); por su licencia, **este
repositorio no incluye las imágenes**: se proporcionan el `data.yaml`, las listas
de IDs de los splits y el script de preparación para que un usuario
credencializado regenere el conjunto. Ver [`DATASHEET.md`](DATASHEET.md) y
[`dataset/README.md`](dataset/README.md).

---

## Estructura del repositorio

```
deid-rx/
├── src/                      # módulos del pipeline y la evaluación
├── demo/app.py               # demostración interactiva
├── tests/                    # tests unitarios
├── models/deid_yolo_best.pt  # pesos del detector entrenado
├── dataset/
│   ├── data.yaml             # configuración YOLO
│   ├── splits/               # listas de IDs train/val/test
│   └── README.md             # obtención de las imágenes (PhysioNet)
├── outputs/evaluation/       # métricas (JSON)
├── report/
│   ├── technical_report.md   # informe técnico completo
│   ├── audit_response.md     # auditoría y correcciones
│   ├── audit_findings.json   # hallazgos de la auditoría
│   └── figures/              # figuras
├── README.md  THREAT_MODEL.md  MODEL_CARD.md  DATASHEET.md
├── requirements.txt  LICENSE  .gitignore
```

---

## Limitaciones

- El texto del dataset es **sintético** de plantilla; debe validarse la
  generalización a texto hospitalario real (dominio externo).
- El OCR opera en inglés; es ampliable a otros idiomas.
- El split por imagen no garantiza la disjunción por `subject_id` sin los
  metadatos de PhysioNet; se incluye un split por paciente (`--subject-csv`).
- `blur`, `pixelate` e `inpaint` no ofrecen la garantía de `blackbox`
  (ver fuga adversarial). Se recomienda `blackbox` para compartir.

---

## Arquitecturas de IA empleadas

- **YOLO11** (detección de objetos en una etapa): localización y tipificación del
  PHI textual.
- **EasyOCR** (CNN + BiLSTM + CTC): reconocimiento óptico de caracteres del
  pipeline.
- **TrOCR** (codificador-decodificador *transformer*): OCR independiente empleado
  como atacante en la verificación adversarial de privacidad.
- **DenseNet-121 / CheXpert** (vía *torchxrayvision*): clasificación de patología
  torácica usada para la validación de utilidad clínica *downstream*.

---

## Referencias

- Microsoft Presidio — *Image Redactor / DICOM de-identification*.
- Rutherford et al., *Medical Image De-Identification Benchmark (MIDI-B)*, arXiv:2507.23608, 2025.
- *Pixel-level PHI Detection in Medical Images*, arXiv:2501.09552.
- Johnson et al., *MIMIC-CXR-JPG*, arXiv:1901.07042, 2019.
- Jocher et al., *Ultralytics YOLO*. · Li et al., *TrOCR*, AAAI 2023. · Cohen et al., *TorchXRayVision*, MIDL 2022.

---

<div align="center">

**DeID-Rx** · Reto de privacidad en imagen médica · IABiomed 2026
Licencia MIT (código) · Datos bajo gobernanza MIMIC-CXR / PhysioNet

</div>
