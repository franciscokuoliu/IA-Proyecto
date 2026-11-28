#!/usr/bin/env python3
"""CLI del agente de triage. Responsable: Dani (Fase 2).

Uso (desde la raiz del repo):
    python IA-Proyecto-Etapa3/scripts/run_agent.py                       # modo interactivo
    python IA-Proyecto-Etapa3/scripts/run_agent.py --batch resenas.csv   # CSV con columna "text"
Con EMOTION_TOOL_STUB=1 usa la herramienta falsa.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ETAPA3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ETAPA3))

from etapa3.agent import triage  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", type=Path, help="CSV de resenas (columna text)")
    ap.add_argument("--out", type=Path, help="reporte de triage del modo batch")
    args = ap.parse_args()

    if args.batch:
        # TODO (Dani): leer el CSV, llamar triage() por fila y escribir el reporte en --out.
        raise NotImplementedError("Modo batch pendiente (Fase 2).")

    print("Agente de triage. Escribe una resena (linea vacia para salir).")
    while True:
        try:
            text = input("> ").strip()
        except EOFError:  # Ctrl-D o fin de la entrada por tuberia
            break
        if not text:
            break
        print(json.dumps(triage(text), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
