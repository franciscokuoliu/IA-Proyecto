#!/usr/bin/env python3
"""CLI del agente de triage. Responsable: Dani (Fase 2).

Uso (desde la raiz del repo, con Ollama corriendo y el modelo descargado):
    python IA-Proyecto-Etapa3/scripts/run_agent.py                         # modo interactivo
    python IA-Proyecto-Etapa3/scripts/run_agent.py --batch resenas.csv     # CSV con columna "text" (e "id" opcional)
    python IA-Proyecto-Etapa3/scripts/run_agent.py --batch resenas.csv --out reporte.md

Variables de entorno: OLLAMA_HOST, OLLAMA_MODEL (por defecto qwen2.5:7b), AGENT_PRIVACY=1 (logs con hash),
EMOTION_TOOL_STUB=1 (herramienta falsa). Cada resena queda registrada en IA-Proyecto-Etapa3/logs/*.jsonl.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ETAPA3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ETAPA3))

from etapa3 import agent  # noqa: E402
from etapa3.agent import triage  # noqa: E402

PRIORITY = {"urgent": 0, "human_review": 1, "follow_up": 2, "thank": 3}
ACTION_ES = {"urgent": "URGENTE", "human_review": "Revisión humana", "follow_up": "Seguimiento", "thank": "Agradecer"}


def _cell(text: str, limit: int = 120) -> str:
    text = " ".join(str(text).split()).replace("|", "\\|")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def run_batch(path: Path, out: Path, model: str) -> None:
    df = pd.read_csv(path)
    if "text" not in df.columns:
        sys.exit(f"{path} necesita una columna 'text'.")
    if "id" not in df.columns:
        df["id"] = [f"r{i + 1:03d}" for i in range(len(df))]
    rows = []
    t0 = time.perf_counter()
    for i, (rid, text) in enumerate(zip(df["id"], df["text"].fillna("")), 1):
        r = triage(str(text), model=model)
        rows.append({"id": rid, "text": text, **{k: r[k] for k in ("action", "label", "status", "explanation")},
                     "max_prob": r["tool_result"]["max_prob"], "reasons": ", ".join(r["tool_result"]["reasons"])})
        print(f"[{i}/{len(df)}] {ACTION_ES[r['action']]:16} {r['label'] or '-':9} {_cell(text, 60)}")
    elapsed = time.perf_counter() - t0
    rows.sort(key=lambda x: PRIORITY[x["action"]])

    counts = pd.Series([x["action"] for x in rows]).value_counts()
    lines = [
        "# Reporte de triage", "",
        f"- Archivo: `{path.name}` ({len(rows)} reseñas)",
        f"- LLM: `{model}` en `{agent.OLLAMA_HOST}`; clasificador: DistilBERT semilla 1337",
        f"- Sesión de log: `{agent.SESSION_ID}` (`IA-Proyecto-Etapa3/logs/`)",
        f"- Tiempo total: {elapsed:.1f} s ({elapsed / max(len(rows), 1):.2f} s por reseña)", "",
        "| Acción | Reseñas |", "|---|---|",
        *[f"| {ACTION_ES[a]} | {int(counts.get(a, 0))} |" for a in PRIORITY], "",
        "| Prioridad | id | Reseña | Emoción | Confianza | Estado | Explicación del agente |",
        "|---|---|---|---|---|---|---|",
    ]
    for x in rows:
        status = x["status"] + (f" ({x['reasons']})" if x["reasons"] else "")
        lines.append(f"| {ACTION_ES[x['action']]} | {x['id']} | {_cell(x['text'])} | {x['label'] or '-'} | "
                     f"{x['max_prob']:.2f} | {status} | {_cell(x['explanation'], 200)} |")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nReporte: {out}  ({elapsed:.1f} s)")


def interactive(model: str) -> None:
    print(f"Agente de triage ({model}). Escribe una reseña (línea vacía o Ctrl-D para salir).")
    while True:
        try:
            text = input("> ").strip()
        except EOFError:  # Ctrl-D o fin de la entrada por tuberia
            break
        if not text:
            break
        r = triage(text, model=model)
        tr = r["tool_result"]
        conf = f"{tr['max_prob']:.2f}" if tr["probabilities"] else "-"
        print(f"  {ACTION_ES[r['action']]} | emoción: {r['label'] or '-'} | confianza: {conf} | "
              f"estado: {r['status']}{' (' + ', '.join(tr['reasons']) + ')' if tr['reasons'] else ''}")
        print(f"  {r['explanation']}\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", type=Path, help="CSV de reseñas (columna text, id opcional)")
    ap.add_argument("--out", type=Path, default=ETAPA3 / "results" / "triage_report.md")
    ap.add_argument("--model", default=agent.OLLAMA_MODEL)
    args = ap.parse_args()
    if args.batch:
        run_batch(args.batch, args.out, args.model)
    else:
        interactive(args.model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
