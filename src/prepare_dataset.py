"""
prepare_dataset.py  (v2 - split honesto train/val/test)
=======================================================
Construye un dataset YOLO limpio y un split metodologicamente correcto a partir
del dataset original del reto (que solo trae train/val).

Por que v2: la evaluacion de privacidad debe reportarse sobre un TEST set
INDEPENDIENTE que nunca intervenga en entrenamiento ni en ajuste de umbrales
(conf, padding, listas blancas). El dataset original mezcla esos roles. Aqui:

  1. Se agrupan las 400 imagenes (train+val originales) en un solo pool.
  2. Se reparten en train/val/test (por defecto 60/20/20 -> 240/80/80) con
     SEMILLA fija y se vuelcan las listas de IDs (reproducibilidad).
  3. Se resuelven los 2 defectos del dataset original:
       - imagenes "<stem>_annotated.png" vs etiquetas "<stem>.txt"
         (Ultralytics empareja por stem identico),
       - data.yaml envuelto en un fence markdown invalido.

Fuga de paciente: MIMIC-CXR tiene varios estudios por paciente. El dicom_id de
los nombres de fichero NO permite recuperar el subject_id, asi que el split por
imagen NO garantiza ausencia de fuga de sujeto entre splits. Si se dispone del
CSV de metadatos de PhysioNet (columnas dicom_id, subject_id), usar --subject-csv
para hacer un split AGRUPADO por paciente (GroupShuffleSplit manual). En su
defecto se documenta esta limitacion (ver report).

Uso:
  python src/prepare_dataset.py                       # split 60/20/20 por imagen
  python src/prepare_dataset.py --subject-csv meta.csv  # split por paciente
"""
from __future__ import annotations
import argparse
import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path

CLASS_NAMES = {0: "name", 1: "id", 2: "age", 3: "date", 4: "time"}


def stem_of_image(p: Path) -> str:
    name = p.name
    if name.endswith("_annotated.png"):
        return name[: -len("_annotated.png")]
    return p.stem


def collect_pairs(src_root: Path):
    """Devuelve dict stem -> (img_path, lbl_path) sobre train+val originales."""
    pairs = {}
    for split in ("train", "val"):
        img_dir = src_root / "images" / split
        lbl_dir = src_root / "labels" / split
        labels = {p.stem: p for p in lbl_dir.glob("*.txt")}
        for img in img_dir.glob("*.png"):
            st = stem_of_image(img)
            if st in labels:
                pairs[st] = (img, labels[st])
    return pairs


def split_by_image(stems, fracs, seed):
    rng = random.Random(seed)
    stems = sorted(stems)
    rng.shuffle(stems)
    n = len(stems)
    n_tr = int(round(fracs[0] * n))
    n_va = int(round(fracs[1] * n))
    return {
        "train": stems[:n_tr],
        "val": stems[n_tr:n_tr + n_va],
        "test": stems[n_tr + n_va:],
    }


def split_by_subject(stems, dicom2subj, fracs, seed):
    """GroupShuffleSplit manual: agrupa por subject_id para evitar fuga."""
    rng = random.Random(seed)
    by_subj = defaultdict(list)
    missing = 0
    for st in stems:
        subj = dicom2subj.get(st)
        if subj is None:
            missing += 1
            subj = f"__nosubj__{st}"  # tratar como grupo unico
        by_subj[subj].append(st)
    subjects = sorted(by_subj)
    rng.shuffle(subjects)
    n = len(stems)
    target_tr, target_va = fracs[0] * n, fracs[1] * n
    out = {"train": [], "val": [], "test": []}
    acc_tr = acc_va = 0
    for subj in subjects:
        grp = by_subj[subj]
        if acc_tr < target_tr:
            out["train"] += grp; acc_tr += len(grp)
        elif acc_va < target_va:
            out["val"] += grp; acc_va += len(grp)
        else:
            out["test"] += grp
    if missing:
        print(f"[WARN] {missing} stems sin subject_id en el CSV (tratados como grupo unico)")
    return out


def load_dicom2subj(csv_path: Path):
    m = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            did = row.get("dicom_id") or row.get("DicomId")
            sid = row.get("subject_id") or row.get("SubjectId")
            if did and sid:
                m[did.strip()] = sid.strip()
    return m


def prepare(src_root: Path, dst_root: Path, fracs, seed, subject_csv: Path | None):
    pairs = collect_pairs(src_root)
    print(f"Pool total: {len(pairs)} imagenes con etiqueta")

    if subject_csv and subject_csv.exists():
        d2s = load_dicom2subj(subject_csv)
        splits = split_by_subject(list(pairs), d2s, fracs, seed)
        mode = f"por PACIENTE (subject_id, {subject_csv.name})"
    else:
        splits = split_by_image(list(pairs), fracs, seed)
        mode = "por IMAGEN (dicom_id no mapea subject_id; ver limitacion)"

    dst_root.mkdir(parents=True, exist_ok=True)
    (dst_root / "splits").mkdir(exist_ok=True)
    for split, stems in splits.items():
        idir = dst_root / "images" / split
        ldir = dst_root / "labels" / split
        idir.mkdir(parents=True, exist_ok=True)
        ldir.mkdir(parents=True, exist_ok=True)
        for st in stems:
            img, lbl = pairs[st]
            shutil.copyfile(img, idir / f"{st}.png")
            shutil.copyfile(lbl, ldir / f"{st}.txt")
        (dst_root / "splits" / f"{split}.txt").write_text(
            "\n".join(sorted(stems)) + "\n", encoding="utf-8")
        print(f"  [{split}] {len(stems)} imagenes")

    names_block = "\n".join(f"  {k}: {v}" for k, v in CLASS_NAMES.items())
    (dst_root / "data.yaml").write_text(
        f"# Generado por prepare_dataset.py v2 | split={mode} | seed={seed}\n"
        f"path: {dst_root.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names:\n{names_block}\n",
        encoding="utf-8",
    )
    print(f"\nModo de split: {mode}")
    print(f"data.yaml -> {dst_root / 'data.yaml'}")
    print(f"Listas de IDs -> {dst_root / 'splits'}/")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent.parent
    default_src = here.parent / "hackathon_TREE_AIBiomed" / "hackathon_TREE_AIBiomed"
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=default_src)
    ap.add_argument("--dst", type=Path, default=here / "dataset")
    ap.add_argument("--train-frac", type=float, default=0.6)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--subject-csv", type=Path, default=None,
                    help="CSV PhysioNet con columnas dicom_id,subject_id para split por paciente")
    args = ap.parse_args()
    test_frac = 1.0 - args.train_frac - args.val_frac
    assert test_frac > 0, "train+val deben sumar < 1"
    print(f"src={args.src}\ndst={args.dst}\nfracs=({args.train_frac},{args.val_frac},{test_frac:.2f}) seed={args.seed}")
    prepare(args.src, args.dst, (args.train_frac, args.val_frac, test_frac),
            args.seed, args.subject_csv)
