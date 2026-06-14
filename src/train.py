"""
train.py
========
Entrena un detector YOLO (Ultralytics) para localizar texto identificativo
incrustado en radiografias. Las 5 clases (name, id, age, date, time) no solo
localizan el texto: ya lo clasifican por TIPO de PII, lo que alimenta
directamente la fase de decision del pipeline.

Decisiones de diseno (orientadas a PRIVACIDAD = maximizar recall):
  - Modelo base preentrenado (transfer learning) -> converge con pocas imagenes.
  - imgsz alto (640) porque el texto es muy pequeno (~10 px de alto en 512).
  - Mosaic activado: ayuda a la deteccion de objetos pequenos.
  - Sin flips verticales (el texto medico nunca aparece boca abajo).
  - Seed fija para reproducibilidad.

Uso:
  python src/train.py                  # config por defecto (yolo11s, 100 ep)
  python src/train.py --model yolo11m.pt --epochs 150
"""
from __future__ import annotations
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "dataset" / "data.yaml")
    ap.add_argument("--model", type=str, default="yolo11s.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--device", default=0)
    ap.add_argument("--name", type=str, default="deid_yolo")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    results = model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        device=args.device,
        seed=args.seed,
        project=str(ROOT / "runs"),
        name=args.name,
        exist_ok=True,
        # --- augmentaciones adaptadas al dominio ---
        fliplr=0.5,        # los rotulos pueden estar a izq o der
        flipud=0.0,        # nunca boca abajo
        degrees=2.0,       # rotaciones leves (scanner)
        translate=0.1,
        scale=0.5,         # robustez a escala/resolucion
        mosaic=1.0,        # ayuda a objetos pequenos
        close_mosaic=10,   # desactiva mosaic en las ultimas epocas
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.3,  # imagenes en escala de grises
        verbose=True,
    )

    # Copia los mejores pesos a models/ para que el pipeline los use.
    best = ROOT / "runs" / args.name / "weights" / "best.pt"
    if best.exists():
        dst = ROOT / "models" / "deid_yolo_best.pt"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(best, dst)
        print(f"\n[OK] Mejores pesos -> {dst}")
    else:
        print(f"\n[WARN] No se encontro {best}")


if __name__ == "__main__":
    main()
