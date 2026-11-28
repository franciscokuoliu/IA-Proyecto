#!/usr/bin/env python3
"""Calibracion del umbral de confianza de DistilBERT (semilla 1337). Responsable: Jimmy.

REGLA: solo val_select (IA-Proyecto-Etapa2/splits/val_select_ids.csv). Nunca test (fuga, -15).

Pasos (TODO):
  1. Cargar el modelo (misma logica que IA-Proyecto-Etapa2/scripts/xai.py:load_encoder) y predecir
     probabilidades en val_select. Guardar las probabilidades para no recalcular.
  2. Para cada umbral t en una rejilla (p. ej. 0.50 a 0.99): cobertura (fraccion con max_prob >= t)
     y accuracy / Macro-F1 selectivos sobre lo que se acepta. Curva riesgo-cobertura.
  3. Opcional: ECE y diagrama de confiabilidad; temperature scaling ajustado en val_select.
  4. Elegir un punto de operacion y JUSTIFICARLO (por que ese valor y no otro).
  5. Escribir el valor en config/tool.yaml (confidence.threshold, calibrated: true, source).

Salidas en IA-Proyecto-Etapa3/results/calibration/: report.md, curve.json, fig_risk_coverage.png/pdf.

Uso (desde la raiz del repo):
    python IA-Proyecto-Etapa3/scripts/calibrate_threshold.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ETAPA3 = Path(__file__).resolve().parents[1]
ETAPA2 = ETAPA3.parent / "IA-Proyecto-Etapa2"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", type=Path, default=ETAPA2 / "splits" / "val_select_ids.csv")
    ap.add_argument("--checkpoint", type=Path,
                    default=ETAPA2 / "results" / "distilbert" / "seed_1337" / "model" / "trainable.pt")
    ap.add_argument("--out", type=Path, default=ETAPA3 / "results" / "calibration")
    args = ap.parse_args()
    if "test" in args.ids.name:
        sys.exit("El umbral no se calibra en test (fuga de informacion).")
    raise NotImplementedError("Calibracion pendiente (Jimmy).")


if __name__ == "__main__":
    sys.exit(main())
