"""
Tests unitarios de la logica estable: geometria (IoU/cobertura) y anonimizacion.
Ejecutar:  python -m pytest tests/ -q     (o)    python tests/test_geometry_anonymize.py
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from pipeline import _iou, _covers          # noqa: E402
from evaluate import coverage               # noqa: E402
from anonymize import apply_redactions      # noqa: E402


def _check(name, cond):
    assert cond, f"FALLO: {name}"
    print(f"  ok  {name}")


def test_iou():
    _check("iou identicas=1", abs(_iou((0, 0, 10, 10), (0, 0, 10, 10)) - 1.0) < 1e-6)
    _check("iou disjuntas=0", _iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0)
    # solape 50% en area: a=[0,0,10,10]=100, b=[5,0,15,10]=100, inter=50 -> iou=50/150
    _check("iou solape parcial", abs(_iou((0, 0, 10, 10), (5, 0, 15, 10)) - (50 / 150)) < 1e-6)


def test_covers():
    # b totalmente dentro de a -> cubierto
    _check("covers contenida", _covers((0, 0, 100, 100), (10, 10, 20, 20)) is True)
    # b muy fuera -> no cubierto
    _check("covers fuera", _covers((0, 0, 10, 10), (50, 50, 60, 60)) is False)


def test_coverage_metric():
    gt = (0, 0, 10, 10)
    _check("coverage total", abs(coverage(gt, [(0, 0, 10, 10)]) - 1.0) < 1e-6)
    _check("coverage nula", coverage(gt, [(50, 50, 60, 60)]) == 0.0)
    _check("coverage 50%", abs(coverage(gt, [(0, 0, 5, 10)]) - 0.5) < 1e-6)


def test_anonymize_methods():
    img = np.full((100, 200, 3), 127, np.uint8)
    box = (10, 10, 80, 40)
    # blackbox -> region exactamente a 0
    out = apply_redactions(img, [box], method="blackbox", pad=0)
    _check("blackbox pone a 0", int(out[10:40, 10:80].sum()) == 0)
    _check("blackbox no toca fuera", np.array_equal(out[60:, 100:], img[60:, 100:]))
    # blur/pixelate -> cambia la region pero conserva forma
    for m in ("blur", "pixelate", "inpaint"):
        o = apply_redactions(img, [box], method=m)
        _check(f"{m} conserva shape", o.shape == img.shape)
    # padding expande la zona ocultada
    out_pad = apply_redactions(img, [box], method="blackbox", pad=5)
    _check("padding expande", int(out_pad[5:45, 5:85].sum()) == 0)


def test_anonymize_irreversible_blackbox():
    """blackbox debe destruir la informacion (no recuperable): la region queda
    constante (0) -> entropia nula, sin patron residual."""
    rng = np.random.RandomState(0)
    img = rng.randint(0, 255, (60, 120, 3), dtype=np.uint8)
    out = apply_redactions(img, [(0, 0, 120, 30)], method="blackbox", pad=0)
    _check("blackbox region uniforme", out[0:30, :].std() == 0.0)


if __name__ == "__main__":
    for fn in [test_iou, test_covers, test_coverage_metric,
               test_anonymize_methods, test_anonymize_irreversible_blackbox]:
        print(f"\n[{fn.__name__}]")
        fn()
    print("\nTODOS LOS TESTS OK")
