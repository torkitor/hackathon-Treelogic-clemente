# Datasheet del dataset — DeID-Rx

Inspirado en *Datasheets for Datasets* (Gebru et al., 2021).

## Motivación
Dataset para entrenar y evaluar la **detección de PII textual quemada en
píxeles** de radiografías y su posterior desidentificación. Creado para el reto
TREE AIBiomed.

## Composición
- **400 radiografías de tórax** PNG (512×512 en su mayoría; alguna a 2170×3056).
- Imágenes reales derivadas de **MIMIC-CXR-JPG** (los nombres de fichero son
  `dicom_id` de MIMIC-CXR: 400/400 coinciden con el formato de 5 grupos hex).
- **PII SINTÉTICO superpuesto** (nombre, ID, edad, fecha, hora) — no son datos
  reales de pacientes, lo que preserva la privacidad durante el desarrollo.
- Anotaciones **YOLO** (cajas + clase) para 5 tipos de PII. 1733 cajas en total
  (name/id/age/date 400 c/u; time 133).

## Splits (reproducibles)
- `prepare_dataset.py` reparte el pool de 400 en **train/val/test = 240/80/80**
  (seed 42). Las listas de IDs se vuelcan en `dataset/splits/{train,val,test}.txt`.
- **TEST bloqueado:** nunca se usa para entrenar ni para ajustar umbrales
  (conf, padding, listas blancas); todas las métricas finales se reportan en él.

## Limitación conocida — fuga de paciente
MIMIC-CXR tiene **varios estudios por paciente**. El `dicom_id` de los nombres
de fichero **no permite recuperar el `subject_id`**, por lo que el split por
imagen **no garantiza** que un mismo paciente no aparezca en dos splits.
- **Mitigación provista:** `prepare_dataset.py --subject-csv <mimic-cxr-2.0.0-metadata.csv>`
  hace un split AGRUPADO por `subject_id` (GroupShuffleSplit) cuando se dispone
  del CSV de metadatos de PhysioNet. Recomendado antes de cualquier reporte final.

## Recolección y procesado
- Imágenes base: MIMIC-CXR-JPG (BIDMC, 2011–2016), descargadas vía PhysioNet.
- El texto PII fue generado sintéticamente y renderizado sobre las imágenes por
  los organizadores del reto. El generador exacto (fuentes/posiciones/distribución)
  no se documenta en el material entregado → se recomienda publicarlo como
  artefacto para reproducibilidad y para evaluar generalización de dominio.

## Distribución y gobernanza de datos
- **NO redistribuir** las imágenes con el código. MIMIC-CXR está sujeto a la
  *PhysioNet Credentialed Health Data License 1.5.0* y requiere:
  (1) ser usuario credencializado de PhysioNet, (2) completar el curso CITI
  *Data or Specimens Only Research*, (3) firmar el *Data Use Agreement*.
- El repositorio publica **código, pesos del detector y listas de IDs**, no
  imágenes. Para reproducir, el usuario credencializado regenera el dataset.

## Usos previstos / no recomendados
- **Sí:** investigación en desidentificación de imagen médica, detección de PHI
  pixel-level, anonimización.
- **No:** uso clínico directo; entrenamiento que asuma que el texto sintético
  representa la diversidad del texto hospitalario real sin validación externa.
