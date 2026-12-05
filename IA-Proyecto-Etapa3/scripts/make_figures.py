#!/usr/bin/env python3
"""Figuras y tablas de la seccion "Agent Integration" del articulo. Responsable: Dani.

Todo sale de archivos guardados, no de cifras escritas a mano:
  - fig_agent_architecture.pdf/png   diagrama del flujo (no depende de datos)
  - table_verify.tex                 desde results/verify_tool.json
  - table_demo.tex                   desde logs/*.jsonl (una sesion del agente)
  - log_excerpt.tex                  un registro real del log (por defecto, el que activo el guardrail 3)

Uso (desde la raiz del repo):
    python IA-Proyecto-Etapa3/scripts/make_figures.py
    python IA-Proyecto-Etapa3/scripts/make_figures.py --session d10ffac76937 --excerpt "broken charger"
Salidas en IA-Proyecto-Etapa3/results/figures/.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ETAPA3 = Path(__file__).resolve().parents[1]
OUT = ETAPA3 / "results" / "figures"

CODE = "#dbe8f5"    # capa de agente (codigo)
MODEL = "#fde9c8"   # modelos (DistilBERT, LLM)
EXIT = "#eeeeee"    # entradas y salidas


# --------------------------------------------------------------------------- diagrama
def _box(ax, x, y, w, h, text, color, bold=False, size=7.2):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=color, ec="#333333", lw=0.8))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, weight="bold" if bold else "normal",
            linespacing=1.25)


def _arrow(ax, a, b, label=None, lx=0.0, ly=0.0, dashed=False, size=6.2):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, lw=0.8, color="#333333",
                                 linestyle="--" if dashed else "-", shrinkA=0, shrinkB=0))
    if label:
        ax.text((a[0] + b[0]) / 2 + lx, (a[1] + b[1]) / 2 + ly, label, fontsize=size, ha="center",
                va="center", style="italic", color="#222222", bbox=dict(fc="white", ec="none", pad=0.4))


def _path(ax, points, label=None, at=0, lx=0.0, ly=0.0, dashed=False, size=6.2):
    """Linea quebrada con flecha al final; label en el tramo numero `at`."""
    ls = "--" if dashed else "-"
    for a, b in zip(points[:-2], points[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#333333", lw=0.8, ls=ls)
    _arrow(ax, points[-2], points[-1], dashed=dashed)
    if label:
        a, b = points[at], points[at + 1]
        ax.text((a[0] + b[0]) / 2 + lx, (a[1] + b[1]) / 2 + ly, label, fontsize=size, ha="center",
                va="center", style="italic", color="#222222", bbox=dict(fc="white", ec="none", pad=0.4))


def architecture(path: Path) -> None:
    """Ancho completo (figure* en IEEE, ~7.1 in). 1 unidad = 0.1 in."""
    fig, ax = plt.subplots(figsize=(7.1, 2.5))
    ax.set_xlim(0, 71)
    ax.set_ylim(0, 25)
    ax.axis("off")
    top, bottom, h_top, h_bot = 15.5, 4.5, 7.0, 6.0

    _box(ax, 5, top, 9, h_top, "Customer\nreview\n(raw text)", EXIT, bold=True)
    ax.add_patch(FancyBboxPatch((10.9, 11.0), 44.2, 9.6, boxstyle="round,pad=0.02,rounding_size=0.4",
                                fc="none", ec="#555555", lw=0.8, ls="--"))
    ax.text(11.4, 20.0, "classify_emotion (tool)", fontsize=6.6, weight="bold", va="center")
    steps = [
        (16.5, "Out-of-domain\nchecks (raw text):\nempty, symbols,\nnon-English", CODE, False),
        (27.5, "Normalize to\ncorpus format;\n>128 tokens: OOD,\n>64: truncated", CODE, False),
        (38.5, "DistilBERT\n(seed 1337)\n6-class\nprobabilities", MODEL, True),
        (49.5, "Confidence\nthreshold\n(val_select);\nbelow: unsure", CODE, False),
    ]
    for x, text, color, bold in steps:
        _box(ax, x, top - 0.4, 10, h_top - 0.8, text, color, bold=bold, size=6.5)
    for (x1, *_), (x2, *_) in zip(steps, steps[1:]):
        _arrow(ax, (x1 + 5, top - 0.4), (x2 - 5, top - 0.4))
    _box(ax, 63, top, 13, h_top, "route()\naction fixed in code;\nunsure: human_review", CODE, bold=True, size=6.5)

    _box(ax, 27, bottom, 16, h_bot, "LLM: qwen2.5:7b (Ollama)\ncalls the tool and writes\nthe explanation only", MODEL,
         size=6.5)
    _box(ax, 47, bottom, 14, h_bot, "Guardrail 3:\nexplanation contradicts\nthe tool? code template", CODE, size=6.5)
    _box(ax, 63, bottom, 13, h_bot, "Triage result\n+ JSONL log entry\n(evidence)", EXIT, bold=True, size=6.5)

    _arrow(ax, (9.5, top - 0.4), (11.5, top - 0.4))
    _arrow(ax, (54.5, top - 0.4), (56.5, top - 0.4))
    _path(ax, [(16.5, top + 2.6), (16.5, 23.0), (63, 23.0), (63, top + 3.5)],
          "out of domain: the model is skipped", at=1, dashed=True)
    _path(ax, [(5, top - 3.5), (5, bottom), (19, bottom)], "prompt", at=1, lx=-3.5, ly=0.9)
    _arrow(ax, (27, bottom + 3.0), (27, 11.0), "tool call", lx=2.6)
    _arrow(ax, (60, top - 3.5), (35, bottom + 2.2), "result + required_action", lx=3.5, ly=0.4)
    _arrow(ax, (35, bottom - 1.0), (40, bottom - 1.0), "explanation", ly=-1.4)
    _arrow(ax, (54, bottom), (56.5, bottom))
    _arrow(ax, (63, top - 3.5), (63, bottom + 3.0))

    for i, (color, name) in enumerate([(CODE, "agent code"), (MODEL, "model")]):
        ax.add_patch(FancyBboxPatch((0.5 + i * 8.5, 23.2), 1.4, 1.1, boxstyle="round,pad=0.05",
                                    fc=color, ec="#333333", lw=0.6))
        ax.text(2.4 + i * 8.5, 23.75, name, fontsize=6.0, va="center")

    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- tablas
def _tex(s) -> str:
    s = re.sub(r"[^\x00-\xff]+", "[emoji]", str(s))  # pdflatex no imprime emojis
    return (s.replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%")
            .replace("_", r"\_").replace("#", r"\#").replace("$", r"\$").replace("{", r"\{").replace("}", r"\}"))


def table_verify(src: Path, path: Path) -> None:
    v = json.loads(src.read_text(encoding="utf-8"))
    rows = [
        ("Test texts re-scored", f"{v['n']:,}"),
        ("Device / precision", f"{v['device'].upper()} fp32 (Stage 2: CUDA fp16)"),
        ("Label agreement", f"{v['label_agreement'] * 100:.2f}\\% ({v['label_mismatches']} differ)"),
        ("Max.\\ abs.\\ probability diff.", f"{v['max_abs_prob_diff']:.1e}"),
        ("Mean abs.\\ probability diff.", f"{v['mean_abs_prob_diff']:.1e}"),
    ]
    body = "\n".join(f"{a} & {b} \\\\" for a, b in rows)
    path.write_text("\\begin{tabular}{ll}\n\\toprule\nCheck & Result \\\\\n\\midrule\n" + body +
                    "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


def load_session(session: str | None) -> list[dict]:
    # logs/evidencia/ copia sesiones que tambien estan en el log diario: se descartan lineas repetidas
    seen: set[str] = set()
    recs = []
    for f in sorted(glob.glob(str(ETAPA3 / "logs" / "**" / "*.jsonl"), recursive=True)):
        for line in open(f, encoding="utf-8"):
            if line.strip() and line not in seen:
                seen.add(line)
                recs.append(json.loads(line))
    if not recs:
        sys.exit("No hay logs en IA-Proyecto-Etapa3/logs/.")
    session = session or recs[-1]["session_id"]
    recs = [r for r in recs if r["session_id"] == session]
    if not recs:
        sys.exit(f"No hay registros de la sesion {session}.")
    return recs


def table_demo(recs: list[dict], path: Path) -> None:
    lines = []
    for r in recs:
        tool = r["tool_calls"][-1]["result"]
        text = r.get("input", "[hashed]")
        text = text if len(text) <= 48 else text[:47] + "..."
        flags = [n for n, on in (("G1", r["forced_tool_call"]), ("G2", r["arg_mismatch"]),
                                 ("G3", r["explanation_overridden"])) if on]
        prob = f"{tool['max_prob']:.2f}" if tool["probabilities"] else "--"
        # entre llaves: una celda que empieza con "[" tras \\ se leeria como \\[longitud] y no compila
        lines.append(f"{{{_tex(text)}}} & {_tex(tool['label'] or '--')} & {prob} & {_tex(tool['status'])} & "
                     f"{_tex(r['final']['action'])} & {', '.join(flags) or '--'} \\\\")
    path.write_text("\\begin{tabular}{p{0.34\\textwidth}lrllc}\n\\toprule\n"
                    "Review & Label & $p_{\\max}$ & Status & Action & Guardrail \\\\\n\\midrule\n" +
                    "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


def log_excerpt(recs: list[dict], path: Path, contains: str | None = None) -> dict:
    """Un registro real, recortado a los campos que se discuten.

    Con `contains`, el primero cuya entrada contiene ese texto; si no, el primero donde actuo G3.
    """
    if contains:
        pick = next((r for r in recs if contains.lower() in r.get("input", "").lower()), None)
        if pick is None:
            sys.exit(f"Ningun registro de la sesion contiene {contains!r}.")
    else:
        pick = next((r for r in recs if r["explanation_overridden"]), recs[0])
    tool = pick["tool_calls"][-1]["result"]
    shown = {
        "timestamp": pick["timestamp"], "llm": pick["llm"], "input": pick.get("input", "[hashed]"),
        "tool": {"label": tool["label"], "max_prob": round(tool["max_prob"], 3), "status": tool["status"],
                 "reasons": tool["reasons"]},
        "forced_tool_call": pick["forced_tool_call"], "arg_mismatch": pick["arg_mismatch"],
        "llm_explanation": pick["llm_explanation"],
        "explanation_overridden": pick["explanation_overridden"],
        "explanation_problems": pick["explanation_problems"],
        "final": {"action": pick["final"]["action"], "explanation": pick["final"]["explanation"]},
        "latency_ms": pick["latency_ms"],
    }
    body = json.dumps(shown, indent=1, ensure_ascii=False)
    # verbatim no corta lineas: se envuelven a 58 caracteres para que quepan en una columna (\scriptsize)
    body = "\n".join(w for line in body.splitlines() for w in (textwrap.wrap(
        line, 58, subsequent_indent=" " * (len(line) - len(line.lstrip()) + 3), break_long_words=False,
        drop_whitespace=True) or [line]))
    path.write_text("\\begin{verbatim}\n" + body + "\n\\end{verbatim}\n", encoding="utf-8")
    return shown


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", help="sesion del log a usar (por defecto, la ultima)")
    ap.add_argument("--excerpt", help="texto que identifica la resena del extracto de log (por defecto, el primer G3)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    architecture(OUT / "fig_agent_architecture")
    table_verify(ETAPA3 / "results" / "verify_tool.json", OUT / "table_verify.tex")
    recs = load_session(args.session)
    table_demo(recs, OUT / "table_demo.tex")
    shown = log_excerpt(recs, OUT / "log_excerpt.tex", args.excerpt)
    lat = sorted(r["latency_ms"] for r in recs)
    summary = {"session": recs[0]["session_id"], "reviews": len(recs),
               "median_latency_s": round(lat[len(lat) // 2] / 1000, 2),
               "guardrail_counts": {"G1": sum(r["forced_tool_call"] for r in recs),
                                    "G2": sum(r["arg_mismatch"] for r in recs),
                                    "G3": sum(r["explanation_overridden"] for r in recs)},
               "log_excerpt_input": shown["input"]}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Salidas en {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
