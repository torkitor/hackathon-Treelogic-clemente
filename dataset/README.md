# Dataset — cómo obtener las imágenes

Este repositorio **no incluye las imágenes** del dataset por gobernanza de datos:
proceden de **MIMIC-CXR** (PhysioNet), sujeto a la *Credentialed Health Data
License 1.5.0* (requiere ser usuario credencializado de PhysioNet, curso CITI y
acuerdo de uso de datos). Ver [`../DATASHEET.md`](../DATASHEET.md).

## Qué SÍ se incluye (reproducibilidad)
- `data.yaml` — configuración YOLO (clases y rutas).
- `splits/{train,val,test}.txt` — listas de IDs (`dicom_id`) de cada split,
  para reproducir exactamente la partición usada.

## Cómo regenerar el dataset
1. Obtén las radiografías + anotaciones del reto (o las imágenes base de
   MIMIC-CXR-JPG vía PhysioNet) y colócalas como:
   ```
   <origen>/images/{train,val}/<id>_annotated.png
   <origen>/labels/{train,val}/<id>.txt        # formato YOLO
   ```
2. Genera el split reproducible:
   ```bash
   python ../src/prepare_dataset.py --src <origen>
   ```
   Esto crea `images/{train,val,test}/`, `labels/{train,val,test}/`,
   `data.yaml` y `splits/`.

## Split por paciente (recomendado para evitar fuga de sujeto)
Si dispones de `mimic-cxr-2.0.0-metadata.csv` (PhysioNet), usa:
```bash
python ../src/prepare_dataset.py --subject-csv mimic-cxr-2.0.0-metadata.csv
```
para agrupar por `subject_id` (GroupShuffleSplit).
