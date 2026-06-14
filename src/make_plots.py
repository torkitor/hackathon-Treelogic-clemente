"""
make_plots.py
=============
Genera figuras de RESULTADOS estilo paper a partir de los JSON de evaluacion.
Cada figura se omite si falta su JSON.
"""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "outputs" / "evaluation"
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def _load(name):
    p = EVAL / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def plot_coverage_curve(m):
    cc = m["privacy"]["coverage_curve"]
    xs = sorted(float(k) for k in cc)
    ys = [cc[f"{x:.1f}"] if f"{x:.1f}" in cc else cc[str(x)] for x in xs]
    plt.figure(figsize=(5, 3.2))
    plt.plot(xs, ys, "o-", color="#1f77b4", lw=2)
    plt.axhline(0.95, ls="--", color="gray", lw=1)
    plt.axvline(0.95, ls=":", color="crimson", lw=1, label="cobertura estricta (0.95)")
    plt.xlabel("Umbral de cobertura IoU-area"); plt.ylabel("PII recall")
    plt.title("Curva de cobertura de PII (TEST)"); plt.ylim(0.7, 1.01)
    plt.grid(alpha=0.3); plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(FIG / "coverage_curve.png", dpi=150); plt.close()


def plot_ablation(a):
    cfgs = list(a["configs"])
    labels = {"ocr_redact_all": "OCR\n(todo)", "ocr_whitelist": "OCR+\nwhitelist",
              "yolo_only": "YOLO\nsolo", "yolo_safetynet": "YOLO+\nsafety", "full": "Completo"}
    recall = [a["configs"][c]["pii_recall_cov50"] for c in cfgs]
    strict = [a["configs"][c]["pii_recall_strict_cov95"] for c in cfgs]
    clin = [a["configs"][c]["clinical_erased_rate"] for c in cfgs]
    x = range(len(cfgs)); w = 0.27
    plt.figure(figsize=(7, 3.6))
    plt.bar([i - w for i in x], recall, w, label="PII recall@0.5", color="#2ca02c")
    plt.bar([i for i in x], strict, w, label="estricto@0.95", color="#1f77b4")
    plt.bar([i + w for i in x], clin, w, label="clínico borrado (↓)", color="#d62728")
    plt.xticks(list(x), [labels[c] for c in cfgs], fontsize=8)
    plt.ylabel("tasa"); plt.title("Ablation: contribución por componente (TEST)")
    plt.ylim(0, 1.05); plt.legend(fontsize=8); plt.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(FIG / "ablation_bars.png", dpi=150); plt.close()


def plot_robustness(r):
    plt.figure(figsize=(7, 4))
    base = r.get("baseline_recall")
    for name, curve in r["curves"].items():
        xs = [float(k) for k in curve]; ys = [curve[k] for k in curve]
        order = sorted(range(len(xs)), key=lambda i: xs[i])
        plt.plot([xs[i] for i in order], [ys[i] for i in order], "o-", label=name, lw=1.5)
    if base is not None:
        plt.axhline(base, ls="--", color="gray", lw=1, label=f"baseline={base}")
    plt.xlabel("severidad de la perturbación"); plt.ylabel("PII recall@0.5")
    plt.title("Robustez del PII-recall a degradaciones (TEST)")
    plt.legend(fontsize=7, ncol=2); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(FIG / "robustness_curves.png", dpi=150); plt.close()


def plot_leak(L):
    methods = list(L["by_method"])
    meanr = [L["by_method"][m]["mean_char_recovery"] for m in methods]
    rate = [L["by_method"][m]["leak_rate"] for m in methods]
    x = range(len(methods)); w = 0.38
    fig, ax1 = plt.subplots(figsize=(6.2, 3.6))
    b1 = ax1.bar([i - w / 2 for i in x], meanr, w, label="recuperación media de car.", color="#9467bd")
    ax1.set_ylabel("recuperación media de caracteres PII", color="#9467bd")
    ax1.set_ylim(0, max(0.08, max(meanr) * 1.3))
    ax2 = ax1.twinx()
    b2 = ax2.bar([i + w / 2 for i in x], rate, w, label="leak-rate (≥30% car.)", color="#e377c2")
    ax2.set_ylabel("leak-rate (fracción de cajas)", color="#c2186a")
    ax2.set_ylim(0, max(0.08, max(rate) * 1.3))
    ax1.set_xticks(list(x)); ax1.set_xticklabels(methods, fontsize=9)
    ax1.set_title(f"Fuga adversarial por método (OCR independiente: {', '.join(L['attackers'])})", fontsize=9)
    ax1.legend(handles=[b1, b2], fontsize=8, loc="upper left")
    ax1.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(FIG / "leak_by_method.png", dpi=150); plt.close()


def plot_chexpert(c):
    pp = c["per_pathology_mean_abs_delta"]
    items = sorted(pp.items(), key=lambda kv: -kv[1])[:12]
    names = [k for k, _ in items]; vals = [v for _, v in items]
    plt.figure(figsize=(6, 4))
    plt.barh(names[::-1], vals[::-1], color="#17becf")
    plt.xlabel("|Δ probabilidad| (original vs anonimizada)")
    plt.title(f"Utilidad downstream: Δ≈0 preserva diagnóstico\nmedia={c['mean_abs_delta_prob']}, top-cambia={c['pct_images_top_pathology_changed']}%")
    plt.grid(axis="x", alpha=0.3); plt.tight_layout()
    plt.savefig(FIG / "chexpert_delta.png", dpi=150); plt.close()


def main():
    m = _load("metrics.json")
    if m: plot_coverage_curve(m); print("coverage_curve.png")
    a = _load("ablation.json")
    if a: plot_ablation(a); print("ablation_bars.png")
    r = _load("robustness.json")
    if r: plot_robustness(r); print("robustness_curves.png")
    L = _load("adversarial_leak.json")
    if L: plot_leak(L); print("leak_by_method.png")
    c = _load("downstream_chexpert.json")
    if c: plot_chexpert(c); print("chexpert_delta.png")
    print("figuras ->", FIG)


if __name__ == "__main__":
    main()
