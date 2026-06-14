"""
app.py — Demo interactiva de DeID-Rx (Gradio)
=============================================
Arrastra una radiografia y observa el pipeline completo en vivo:
  1) Deteccion TIPIFICADA del PHI (color = tipo)
  2) Imagen ANONIMIZADA
  3) AUDITORIA con transformaciones (date-shift, pseudo-ID, edad 90+)
  4) PRUEBA ANTI-FUGA ADVERSARIAL: un OCR independiente (TrOCR) + super-resolucion
     intenta recuperar el PHI de la imagen anonimizada -> demuestra la privacidad.

Lanzar:  python demo/app.py     (abre en http://127.0.0.1:7860)
"""
from __future__ import annotations
import sys
import time
from pathlib import Path
import numpy as np
import cv2
import gradio as gr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from pipeline import DeidPipeline           # noqa: E402
from anonymize import apply_redactions      # noqa: E402

MODEL = str(ROOT / "models" / "deid_yolo_best.pt")
COLORS = {  # BGR
    "name": (0, 0, 255), "id": (0, 165, 255), "age": (0, 255, 255),
    "date": (255, 0, 0), "time": (255, 0, 255), "review": (0, 0, 160),
    "unknown": (0, 0, 160), "clinical": (0, 220, 0),
}

print("Cargando modelo y OCR (una vez)...")
PIPE = DeidPipeline(model_path=MODEL, use_ocr=True, device=0)
_ATTACKER = {"trocr": None}  # carga perezosa


def _bgr2rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def draw_detection(orig, regions):
    det = orig.copy()
    for r in regions:
        x1, y1, x2, y2 = r.bbox
        col = COLORS.get(r.pii_type, (200, 200, 200))
        cv2.rectangle(det, (x1, y1), (x2, y2), col, 2)
        tag = r.pii_type + ("*" if getattr(r, "review", False) else "")
        cv2.putText(det, tag, (x1, max(12, y1 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    return det


def deidentify(image_path, method, conf, safety_net):
    if image_path is None:
        return None, None, "Sube una radiografia.", []
    PIPE.det_conf = float(conf)
    t0 = time.time()
    out, res = PIPE.process_image(image_path, method=method,
                                  ocr_safety_net=safety_net, reveal=True)
    dt = (time.time() - t0) * 1000
    orig = PIPE._imread(image_path)
    det = draw_detection(orig, res.regions)

    rows = []
    for r in res.regions:
        if not r.sensitive:
            continue
        tf = r.transform or {}
        rows.append([
            r.pii_type, r.source, (r.ocr_text_plain or "")[:22],
            tf.get("action", "redact"), str(tf.get("value", "")),
            f"{r.det_conf:.2f}" if r.det_conf else "-",
        ])
    n_sens = res.n_sensitive
    n_keep = res.n_preserved
    md = (f"### Resultado\n"
          f"- **{n_sens} regiones PHI ocultadas**\n"
          f"- **{n_keep} marcadores clinicos preservados**\n"
          f"- metodo: `{method}` · {dt:.0f} ms\n\n"
          f"_Leyenda de deteccion (color del recuadro):_ rojo = name · naranja = id · "
          f"amarillo = age · azul = date · magenta = time · gris = revision")
    return _bgr2rgb(det), _bgr2rgb(out), md, rows


def _alnum(s):
    return "".join(c for c in (s or "").upper() if c.isalnum())


def verify_privacy(image_path, method):
    """Prueba anti-fuga: un OCR INDEPENDIENTE (TrOCR) + super-resolucion intenta
    recuperar el PHI de la imagen anonimizada."""
    if image_path is None:
        return "Sube una radiografia primero.", []
    from ocr import _preprocess_variants
    from adversarial_leak import super_resolve, char_recovery, TrOCRAttacker
    if _ATTACKER["trocr"] is None:
        _ATTACKER["trocr"] = TrOCRAttacker(device=0)
    trocr = _ATTACKER["trocr"]

    orig = PIPE._imread(image_path)
    out, res = PIPE.process_image(image_path, method=method, ocr_safety_net=True)
    rows, recov = [], []
    for r in res.regions:
        if not r.sensitive:
            continue
        x1, y1, x2, y2 = r.bbox
        ocrop = orig[max(0, y1):y2, max(0, x1):x2]
        acrop = out[max(0, y1):y2, max(0, x1):x2]
        # referencia: lectura fuerte del original
        ref = ""
        for v in _preprocess_variants(ocrop, upscale=3):
            tt = " ".join(t[1] for t in PIPE.ocr.reader.readtext(v, detail=1))
            if len(_alnum(tt)) > len(_alnum(ref)):
                ref = tt
        if len(_alnum(ref)) < 2:
            continue
        # cortocircuito honesto: si la region anonimizada es uniforme (p.ej.
        # blackbox a 0), no hay informacion -> 0% (TrOCR solo alucinaria).
        if acrop.size == 0 or float(acrop.std()) < 1.0:
            recov.append(0.0)
            rows.append([r.pii_type, ref[:22], "— (región uniforme)", "0%"])
            continue
        # ataque: TrOCR sobre la region anonimizada (+ super-resolucion)
        rec_text = trocr.read(acrop)
        rec_sr = trocr.read(super_resolve(acrop))
        rec = max(char_recovery(ref, rec_text), char_recovery(ref, rec_sr))
        recov.append(rec)
        rows.append([r.pii_type, ref[:22], (rec_text or rec_sr or "—")[:22],
                     f"{rec*100:.0f}%"])
    if not rows:
        return "No se detecto texto legible para verificar.", []
    mean_rec = float(np.mean(recov)) * 100
    leaked = sum(1 for x in recov if x >= 0.3)
    verdict = ("**PRIVACIDAD VERIFICADA**" if leaked == 0 else
               f"**{leaked} region(es) parcialmente recuperable(s)**")
    summary = (f"## {verdict}\n"
               f"Atacante: **TrOCR** (transformer, independiente del pipeline) + super-resolucion ×4\n\n"
               f"- Recuperacion media de caracteres PHI: **{mean_rec:.1f}%**\n"
               f"- Regiones con fuga (≥30% car.): **{leaked} / {len(rows)}**\n\n"
               f"_Con `blackbox` la region es uniforme (entropia nula): irrecuperable._")
    return summary, rows


# ----------------------------- UI -----------------------------
EXAMPLES = sorted(str(p) for p in (ROOT / "dataset" / "images" / "test").glob("*.png"))[:6]

with gr.Blocks(title="DeID-Rx") as demo:
    gr.Markdown(
        "# DeID-Rx — Desidentificación de PHI incrustada en radiografías\n"
        "Detección **tipificada** + OCR + decisión clínica (HIPAA/GDPR) + "
        "anonimización **verificada adversarialmente**.")
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(type="filepath", label="Radiografía de entrada", height=320)
            method = gr.Radio(["blackbox", "blur", "pixelate", "inpaint"],
                              value="blackbox", label="Método de ocultación")
            conf = gr.Slider(0.05, 0.6, value=0.25, step=0.05, label="Umbral de confianza")
            safety = gr.Checkbox(value=True, label="Red de seguridad OCR (defensa en profundidad)")
            btn = gr.Button("Desidentificar", variant="primary")
            gr.Examples(EXAMPLES, inputs=inp, label="Ejemplos (test)")
        with gr.Column(scale=2):
            with gr.Row():
                det_out = gr.Image(label="① Detección (color = tipo de PHI)", height=300)
                anon_out = gr.Image(label="② Anonimizada", height=300)
            info = gr.Markdown()
            audit = gr.Dataframe(
                headers=["tipo PHI", "fuente", "texto leído", "acción", "valor transformado", "conf"],
                label="③ Auditoría (date-shift / pseudo-ID / 90+ / revisión)",
                wrap=True)
    gr.Markdown("---\n### Verificación adversarial de privacidad (OCR independiente)")
    with gr.Row():
        vbtn = gr.Button("Verificar privacidad con OCR independiente (TrOCR)", variant="stop")
    vsum = gr.Markdown()
    vtab = gr.Dataframe(headers=["tipo PHI", "texto original (OCR fuerte)",
                                 "recuperado tras anonimizar", "% car. recuperados"],
                        label="Intento de recuperación del adversario", wrap=True)

    btn.click(deidentify, [inp, method, conf, safety], [det_out, anon_out, info, audit])
    vbtn.click(verify_privacy, [inp, method], [vsum, vtab])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=False,
                theme=gr.themes.Soft())
