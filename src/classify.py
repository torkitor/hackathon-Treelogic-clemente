"""
classify.py  (shim de compatibilidad)
=====================================
La logica de decision clinica vive ahora en policy.py (taxonomia HIPAA-18+GDPR,
transformaciones, hard-preserve, cierre del agujero len<=1). Este modulo
re-exporta la API para no romper imports existentes.
"""
from policy import (  # noqa: F401
    Decision,
    PII_TYPES,
    CLINICAL_WHITELIST,
    classify_text,
    decide_yolo,
)
