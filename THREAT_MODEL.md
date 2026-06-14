# Modelo de amenaza — DeID-Rx

Un sistema de desidentificación solo puede afirmar una garantía de privacidad
respecto a un **adversario explícito**. Aquí lo definimos.

## Activo a proteger
PII/PHI **textual quemada en los píxeles** de la imagen (nombre, identificador,
edad, fecha, hora, y otros identificadores HIPAA que puedan aparecer en la
cabecera radiológica).

## Adversario
- **Tipo:** *honest-but-curious*. Recibe la imagen **ya anonimizada** (p. ej.
  compartida para investigación) y trata de recuperar PII.
- **Capacidades:**
  - OCR **arbitrario y de última generación**, distinto del usado por la
    defensa (no solo EasyOCR): incluimos **TrOCR** (transformer) como atacante
    independiente.
  - **Realce/super-resolución** de la imagen antes de leer (×4) para atacar
    ocultaciones débiles.
  - Conocimiento del esquema (sabe dónde suele ir la cabecera).
- **NO asumimos:** acceso a la imagen original, a la sal criptográfica, ni a los
  metadatos DICOM.

## Qué se defiende y qué no
- **Se defiende:** recuperación del **texto PII de los píxeles** tras la
  ocultación. La garantía se **mide** (no se afirma) con el test de fuga
  adversarial: para cada región PII se mide qué fracción de caracteres recupera
  el peor atacante del panel sobre la imagen anonimizada (`adversarial_leak.py`).
- **NO se defiende (fuera de alcance, declarado):**
  - **Metadatos DICOM** → los cubre una herramienta de metadatos (la del reto,
    GDPR: hashing/masking/encrypting). Capas complementarias.
  - **Re-identificación por cuasi-identificadores** no textuales: anatomía
    singular, implantes/dispositivos, combinación de atributos demográficos
    conservados. La desidentificación de PII textual **no** implica anonimato
    formal (k-anonimato) sobre la imagen completa.

## Garantía y su alcance
- Con ocultación **`blackbox`** (rectángulo a 0, irreversible), la información
  del texto se **destruye** (entropía nula en la región): ni siquiera un OCR
  SOTA + super-resolución puede recuperarla. Esto se verifica empíricamente.
- Los métodos **`blur`/`pixelate`/`inpaint`** son **reversibles en distinto
  grado** y NO ofrecen la misma garantía; se reportan sus tasas de fuga para
  que el usuario elija con datos. **Recomendación: `blackbox` para compartir.**
- El residual de privacidad depende de la **cobertura** del detector+red de
  seguridad: se reporta cobertura estricta (≥0.95) e intervalos de confianza.

## Supuestos de despliegue
- La sal de pseudonimización/date-shifting se gestiona como secreto fuera del
  código. La auditoría almacena **hashes**, no PII en claro.
