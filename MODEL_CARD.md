# Model Card — DeID-Rx detector (YOLO11s para PII incrustado)

Siguiendo el formato de *Model Cards* (Mitchell et al., 2019).

## Detalles del modelo
- **Arquitectura:** YOLO11s (Ultralytics 8.4.67), *transfer learning* desde
  pesos COCO. ~9.4 M parámetros.
- **Tarea:** detección + tipificación de texto identificativo (PII) incrustado
  en radiografías. 5 clases: `name, id, age, date, time`.
- **Entrada:** imagen (cualquier resolución; *letterbox* a 640×640).
- **Salida:** cajas (x1,y1,x2,y2) + clase PII + confianza.
- **Entrenamiento:** 100 épocas, imgsz 640, batch 16, seed 0, RTX 5080 (~5 min).
  Aumentos adaptados al dominio (sin volteo vertical; mosaic; jitter de brillo).

## Uso previsto
- **Uso:** componente de detección dentro del pipeline de desidentificación
  DeID-Rx, para localizar PHI textual quemada en píxeles antes de ocultarla.
- **Usuarios:** investigadores/ingenieros de imagen médica que preparan datos
  para compartir bajo HIPAA Safe Harbor / GDPR.
- **Fuera de alcance:** NO desidentifica metadatos DICOM (usar una herramienta
  de metadatos); NO es un dispositivo clínico; no debe ser el único control de
  privacidad sin verificación (ver test de fuga adversarial).

## Datos de entrenamiento
- Derivados de **MIMIC-CXR-JPG** (Johnson et al., 2019) con PII **sintético**
  superpuesto (ver DATASHEET.md). Split train/val/test por imagen, seed 42.

## Métricas (split TEST independiente)
- Detector: mAP@50 = 0.995, recall = 0.997, precisión = 0.994.
- Privacidad (pipeline completo): PII-recall@0.5 = 0.994 (IC95 boot 0.985–1.0);
  estricto@0.95 = 0.959; fuga adversarial (blackbox) ≈ 0 (ver report).
- Utilidad: SSIM fuera de PII = 0.979; error de borrado clínico = 0.29 %.

## Limitaciones y sesgos
- **Dominio:** entrenado con texto **sintético** de plantilla; la generalización
  a texto real de hospital (fuentes/idiomas/posiciones diversas) no está
  garantizada y debe validarse antes de uso en producción.
- **Idioma OCR:** la lectura usa inglés; otros idiomas requieren ampliar OCR.
- **Fuga de paciente:** el split por imagen no garantiza disjunción por
  `subject_id` (ver DATASHEET.md → gobernanza).
- **Marcadores monocaracter:** la preservación de lateralidad (L/R) es
  crítica para seguridad; se gestiona explícitamente pero debe auditarse.

## Consideraciones éticas
La desidentificación de PII textual **no** equivale a anonimato pleno: pueden
persistir cuasi-identificadores (anatomía singular, dispositivos). La conclusión
se acota a la eliminación de PII textual incrustado, no a la imposibilidad de
re-identificación. Verificar siempre con el test de fuga adversarial.
