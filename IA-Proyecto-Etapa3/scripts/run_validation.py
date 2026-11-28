#!/usr/bin/env python3
"""Validacion del agente sobre los escenarios dificiles. Responsable: Fran (Fase 3).

Lee validation/scenarios.csv, llama a triage() en cada fila (Contrato B) y escribe:
  - validation/results.csv: id, group, text, expected, label, max_prob, status, action, correct
  - validation/report.md: tasa de abstencion por grupo, errores atrapados vs propagados,
    ejemplos concretos de fallas con su analisis.

"correct" (TODO, definir con el equipo):
  - expected es una etiqueta -> correcto si label == expected y status == "ok"
  - expected == "abstain"     -> correcto si status != "ok" (el agente mando a un humano)

Uso (desde la raiz del repo):
    EMOTION_TOOL_STUB=1 python IA-Proyecto-Etapa3/scripts/run_validation.py   # con el stub
    python IA-Proyecto-Etapa3/scripts/run_validation.py                       # con el modelo real
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ETAPA3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ETAPA3))

from etapa3.agent import triage  # noqa: E402,F401


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", type=Path, default=ETAPA3 / "validation" / "scenarios.csv")
    ap.add_argument("--out", type=Path, default=ETAPA3 / "validation")
    args = ap.parse_args()
    # TODO (Fran): leer escenarios, llamar triage(text) por fila, escribir results.csv y report.md.
    raise NotImplementedError("Validacion pendiente (Fran).")


if __name__ == "__main__":
    sys.exit(main())
