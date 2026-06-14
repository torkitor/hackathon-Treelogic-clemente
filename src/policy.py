"""
policy.py
=========
Politica de desidentificacion clinica (decisiones validadas por un RADIOLOGO).

Cubre tres cosas que la version basica no tenia:

  1. TAXONOMIA HIPAA Safe Harbor (18 identificadores) + mapeo GDPR. El detector
     entrena 5 clases (name/id/age/date/time); aqui se enumera el espacio
     completo y se clasifica texto suelto contra el.

  2. TRANSFORMACIONES en vez de simple borrado, para conservar utilidad:
       - FECHAS: date-shifting CONSISTENTE por paciente (mismo offset para todos
         los estudios de un paciente) -> se ocultan las fechas reales pero se
         PRESERVAN los intervalos temporales (seguimiento longitudinal).
       - EDAD: se conserva pero se agrega >89 -> "90+" (regla Safe Harbor).
       - ID/MRN: pseudonimo HMAC-SHA256 consistente (enlazable sin revelar).

  3. SEGURIDAD CLINICA (hard-preserve). Nunca se ocultan:
       - marcadores de LATERALIDAD (L/R) -> critico (lado erroneo en cirugia),
       - PROYECCION/TECNICA (AP/PA/portatil/erecto...),
       - ANOTACIONES del radiologo (mediciones cm/mm/HU, factores kVp/mAs),
     y se CIERRA el agujero "cualquier caracter suelto = clinico": solo {l,r}
     (y opcionalmente con confirmacion posicional) cuentan como monocaracter
     clinico. El texto no reconocido se marca para REVISION, no se asume clinico.

Diseno "privacy-first pero clinico-aware": ante texto ambiguo, se oculta por
defecto (privacidad) salvo que sea un marcador clinico reconocido.
"""
from __future__ import annotations
import hashlib
import hmac
import re
from dataclasses import dataclass
from typing import Optional

# ---------------------------------------------------------------------------
# 1) TAXONOMIA
# ---------------------------------------------------------------------------
# Los 5 tipos que entrena el detector.
PII_TYPES = {"name", "id", "age", "date", "time"}

# Identificadores HIPAA Safe Harbor que pueden aparecer QUEMADOS en una Rx,
# con el tipo de nuestro esquema al que mapean. (Referencia para el informe y
# para clasificar texto de la red de seguridad.)
HIPAA_18_BURNED_IN = {
    "names": "name",                    # 1. nombres
    "geographic": "institution",        # 2. subdivisiones geograficas / centro
    "dates": "date",                    # 3. fechas (excepto ano)
    "phone": "contact",                 # 4. telefonos
    "fax": "contact",                   # 5. fax
    "email": "contact",                 # 6. email
    "ssn": "id",                        # 7. nº seguridad social
    "mrn": "id",                        # 8. nº historia clinica (MRN)
    "health_plan": "id",                # 9. nº plan de salud
    "account": "id",                    # 10. nº de cuenta
    "certificate": "id",                # 11. nº licencia/certificado
    "vehicle": "id",                    # 12. identificadores de vehiculo
    "device_serial": "device",          # 13. nº serie de dispositivo
    "url": "contact",                   # 14. URLs
    "ip": "contact",                    # 15. IP
    "biometric": "biometric",           # 16. biometricos
    "photo": "face",                    # 17. imagenes faciales
    "other_id": "id",                   # 18. cualquier otro nº/codigo unico
    # tipicos de cabecera radiologica:
    "age": "age",
    "time": "time",
    "accession": "id",
}

# Mapeo GDPR (categorias de datos personales): a efectos del informe.
GDPR_CATEGORY = {
    "name": "dato identificativo directo",
    "id": "identificador unico",
    "age": "dato personal (edad)",
    "date": "dato personal (temporal)",
    "time": "dato personal (temporal)",
    "institution": "dato de localizacion/organizacion",
    "contact": "dato de contacto",
    "device": "identificador de equipo",
}

# ---------------------------------------------------------------------------
# 2) LISTAS CLINICAS (hard-preserve)
# ---------------------------------------------------------------------------
LATERALITY_MONO = {"l", "r"}            # unicos monocaracter clinicos validos
SEX_TOKENS = {"m", "f", "male", "female"}  # demografico; configurable (no borrar por defecto)

CLINICAL_WHITELIST = {
    # proyeccion / posicion
    "ap", "pa", "lat", "lateral", "ll", "rl", "obl", "oblique", "decub",
    "decubitus", "erect", "upright", "supine", "prone", "standing", "sitting",
    "portable", "port", "semi", "expiration", "inspiration", "wb",
    "expiratory", "inspiratory", "lordotic", "apical", "swimmers", "stat",
    # lateralidad / region / examen
    "left", "right", "rt", "lt", "bilateral",
    "chest", "thorax", "abdomen", "pelvis", "spine", "skull", "knee",
    "hand", "foot", "ankle", "wrist", "shoulder", "hip", "femur", "tibia",
    "cxr", "kub", "view", "views", "exam", "study", "series", "image",
    # marcadores tecnicos (palabras)
    "grid", "mag", "marker", "table", "wall", "stand",
}

# factores tecnicos y mediciones (numero + unidad) -> anotacion clinica
RE_TECHNICAL = re.compile(r"\b\d+(\.\d+)?\s*(kvp|kv|mas|ma|mgy|dap|sid|mm|cm|hu|deg|cm2)\b",
                          re.IGNORECASE)
RE_MEASURE = re.compile(r"\b\d+(\.\d+)?\s*(mm|cm|hu|deg|°)\b", re.IGNORECASE)

# ---------------------------------------------------------------------------
# Patrones PII
# ---------------------------------------------------------------------------
_MONTHS = "JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC"
RE_DATE = re.compile(
    r"\b("
    r"\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}"
    r"|\d{4}[-/.]\d{1,2}[-/.]\d{1,2}"
    rf"|\d{{1,2}}[-\s]({_MONTHS})[A-Z]*[-\s]\d{{2,4}}"
    r")\b", re.IGNORECASE)
RE_TIME = re.compile(r"\b([01]?\d|2[0-3])[:h\.][0-5]\d(?::[0-5]\d)?\s*(AM|PM)?\b", re.IGNORECASE)
RE_AGE = re.compile(r"\b(\d{1,3})\s*(Y|YO|YR|YRS|YEARS|A|ANOS)\b|\bAGE[:\s]*(\d{1,3})\b", re.IGNORECASE)
RE_ID = re.compile(r"\b(ID[:\s#]*\w+|MRN[:\s#]*\w+|ACC[:\s#]*\w+|#?\d{4,})\b", re.IGNORECASE)
RE_NAME = re.compile(r"\b([A-Z][a-zA-Z]+(?:[\s,]+[A-Z][a-zA-Z]+){1,3})\b")
PII_CONTEXT_HINTS = {"pt", "patient", "name", "id", "mrn", "dob", "acc", "accession",
                     "yo", "yrs", "y/o", "sex"}


@dataclass
class Decision:
    sensitive: bool
    pii_type: str       # name/id/age/date/time/institution/.../clinical/review
    reason: str
    review: bool = False  # texto ambiguo: ocultar pero marcar para revision humana


def _is_clinical_tokens(t: str) -> bool:
    """True si TODO el texto son marcadores clinicos reconocidos (sin digitos)."""
    tokens = re.findall(r"[A-Za-z0-9/:\-\.]+", t)
    low = [tok.lower() for tok in tokens]
    sub = [s for tok in low for s in re.split(r"[-/\.]", tok) if s]
    alpha = [s for s in sub if any(c.isalpha() for c in s)]
    if not alpha or any(ch.isdigit() for ch in t):
        return False
    for s in alpha:
        if s in CLINICAL_WHITELIST:
            continue
        if len(s) == 1 and s in LATERALITY_MONO:   # SOLO l/r como monocaracter
            continue
        return False
    return True


def classify_text(text: str, position: Optional[str] = None) -> Decision:
    """Clasifica texto suelto de la red de seguridad OCR.

    position: pista opcional ('corner'/'edge'/'center') para confirmar
    lateralidad; los lead markers L/R suelen ir en esquina/borde.
    """
    t = (text or "").strip()
    if not t:
        return Decision(False, "empty", "sin texto")

    # 1) Anotaciones clinicas: mediciones y factores tecnicos -> conservar
    if RE_TECHNICAL.search(t) or RE_MEASURE.search(t):
        return Decision(False, "clinical", "anotacion clinica (medicion/factor tecnico)")

    # 2) Marcadores clinicos puros -> conservar
    if _is_clinical_tokens(t):
        return Decision(False, "clinical", "marcador clinico (lista blanca)")

    # 2b) Monocaracter de lateralidad aislado (con confirmacion posicional opcional)
    low = t.lower()
    if low in LATERALITY_MONO:
        if position in (None, "corner", "edge"):
            return Decision(False, "clinical", f"lateralidad '{t.upper()}' (preservada)")
    # sexo aislado: demografico no-identificador directo -> conservar por defecto
    if low in SEX_TOKENS:
        return Decision(False, "clinical", "sexo (demografico, no identificador directo)")

    # 3) PII explicito por patron
    if RE_DATE.search(t):
        return Decision(True, "date", "patron de fecha")
    if RE_TIME.search(t):
        return Decision(True, "time", "patron de hora")
    if RE_AGE.search(t):
        return Decision(True, "age", "patron de edad")
    if RE_ID.search(t):
        return Decision(True, "id", "patron de identificador")
    if any(tok in PII_CONTEXT_HINTS for tok in re.findall(r"[a-z]+", low)):
        return Decision(True, "name", "contexto de cabecera de paciente")
    if RE_NAME.search(t):
        return Decision(True, "name", "nombre propio probable")

    # 4) Texto legible no reconocido -> OCULTAR pero marcar para REVISION
    #    (no se asume clinico; privacy-first pero auditable)
    if len(re.sub(r"[^A-Za-z0-9]", "", t)) >= 3:
        return Decision(True, "review", "texto no identificado (oculto, marcado para revision)", review=True)

    return Decision(False, "noise", "ruido/insuficiente")


def decide_yolo(class_name: str) -> Decision:
    if class_name in PII_TYPES:
        return Decision(True, class_name, f"detector YOLO (clase '{class_name}')")
    return Decision(True, "unknown", f"detector YOLO (clase '{class_name}')")


# ---------------------------------------------------------------------------
# 3) TRANSFORMACIONES (pseudonimizacion preservando utilidad)
# ---------------------------------------------------------------------------
def _parse_date(s: str):
    """Intenta parsear una fecha a (y, m, d). Devuelve None si no puede."""
    s = s.strip()
    m = re.search(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", s)
    if m:
        return int(m.group(1)), int(m.group(2)), int(m.group(3))
    m = re.search(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})", s)
    if m:
        y = int(m.group(3)); y = y + 2000 if y < 100 else y
        return y, int(m.group(2)), int(m.group(1))
    mon = {k: i + 1 for i, k in enumerate(
        ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"])}
    m = re.search(rf"(\d{{1,2}})[-\s]({'|'.join(mon)})[A-Z]*[-\s](\d{{2,4}})", s, re.IGNORECASE)
    if m:
        y = int(m.group(3)); y = y + 2000 if y < 100 else y
        return y, mon[m.group(2).upper()[:3]], int(m.group(1))
    return None


def _to_ordinal(y, m, d):
    import datetime
    try:
        return datetime.date(y, max(1, min(12, m)), max(1, min(28, d))).toordinal()
    except Exception:
        return None


def patient_offset_days(patient_key: str, salt: bytes, max_days: int = 365) -> int:
    """Offset determinista por paciente en [-max_days, -1] (siempre hacia atras
    para no generar fechas futuras). Mismo paciente -> mismo offset."""
    h = hmac.new(salt, patient_key.encode("utf-8"), hashlib.sha256).digest()
    val = int.from_bytes(h[:4], "big")
    return -(1 + val % max_days)


def shift_date(date_str: str, patient_key: str, salt: bytes) -> Optional[str]:
    """Devuelve la fecha desplazada (ISO YYYY-MM-DD) preservando intervalos por
    paciente, o None si no se pudo parsear."""
    import datetime
    p = _parse_date(date_str)
    if not p:
        return None
    ordi = _to_ordinal(*p)
    if ordi is None:
        return None
    shifted = datetime.date.fromordinal(ordi + patient_offset_days(patient_key, salt))
    return shifted.isoformat()


def normalize_age(text: str) -> Optional[str]:
    """Extrae la edad y aplica la regla Safe Harbor: >89 -> '90+'."""
    m = RE_AGE.search(text or "")
    if not m:
        return None
    age = m.group(1) or m.group(3)
    if age is None:
        return None
    a = int(age)
    return "90+" if a > 89 else str(a)


def pseudo_id(text: str, salt: bytes, length: int = 10) -> str:
    """Pseudonimo consistente HMAC-SHA256 (enlazable, no reversible)."""
    return "PID-" + hmac.new(salt, (text or "").encode("utf-8"),
                             hashlib.sha256).hexdigest()[:length].upper()


def transform_value(pii_type: str, text: str, patient_key: str, salt: bytes) -> dict:
    """Transforma el valor PII a su forma desidentificada-pero-util para el
    registro estructurado de salida (la imagen ya se oculta en pixeles)."""
    out = {"pii_type": pii_type, "action": "redact"}
    if pii_type == "date":
        sd = shift_date(text, patient_key, salt)
        if sd:
            out.update(action="date_shift", value=sd,
                       note="fecha desplazada (intervalos preservados por paciente)")
    elif pii_type == "age":
        na = normalize_age(text)
        if na:
            out.update(action="generalize", value=na, note="edad (Safe Harbor: 90+)")
    elif pii_type == "id":
        out.update(action="pseudonymize", value=pseudo_id(text, salt),
                   note="pseudonimo HMAC consistente")
    elif pii_type == "name":
        out.update(action="redact", value="[NAME]")
    elif pii_type == "time":
        out.update(action="redact", value="[TIME]")
    return out
