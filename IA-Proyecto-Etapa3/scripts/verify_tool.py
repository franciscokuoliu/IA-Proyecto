#!/usr/bin/env python3
"""Verifica que el modelo desplegado (predict_proba) sea el mismo que se evaluo en la Etapa 2.

Toma una muestra aleatoria del test, la vuelve a predecir y compara contra
IA-Proyecto-Etapa2/results/distilbert/seed_1337/predictions.csv:
  - etiquetas: deben coincidir (se reportan las que no);
  - probabilidades: diferencia absoluta maxima y media.

Por que no se exige igualdad exacta: la Etapa 2 evaluo en una RTX 2060 con fp16 (autocast CUDA);
en la Mac (MPS) o en CPU el arnes corre en fp32. La diferencia de precision mueve las probabilidades
en los ultimos decimales y puede cambiar la etiqueta de algun texto casi empatado.

Esto NO ajusta nada con test: solo comprueba que el modelo cargado es el correcto.

Uso (desde la raiz del repo):
    python IA-Proyecto-Etapa3/scripts/verify_tool.py            # 2000 textos
    python IA-Proyecto-Etapa3/scripts/verify_tool.py --n 0      # todo el test (37 153)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ETAPA3 = Path(__file__).resolve().parents[1]
ETAPA2 = ETAPA3.parent / "IA-Proyecto-Etapa2"
sys.path.insert(0, str(ETAPA3))

from etapa3.contracts import LABELS  # noqa: E402
from etapa3.emotion_tool import load_model, predict_proba  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=2000, help="tamano de la muestra (0 = todo el test)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--predictions", type=Path,
                    default=ETAPA2 / "results" / "distilbert" / "seed_1337" / "predictions.csv")
    ap.add_argument("--clean", type=Path, default=ETAPA2 / "salida" / "cleaned_full_data.csv")
    ap.add_argument("--prob-tol", type=float, default=0.01, help="diferencia maxima aceptada por probabilidad")
    ap.add_argument("--out", type=Path, default=ETAPA3 / "results" / "verify_tool.json")
    args = ap.parse_args()

    preds = pd.read_csv(args.predictions)
    if args.n:
        preds = preds.sample(n=min(args.n, len(preds)), random_state=args.seed)
    texts = pd.read_csv(args.clean, usecols=["id", "text"]).set_index("id")["text"]
    missing = set(preds["id"]) - set(texts.index)
    if missing:
        sys.exit(f"{len(missing)} ids de predictions.csv no estan en {args.clean}. Correr prepare_data.py.")

    _, _, device, _ = load_model()
    t0 = time.perf_counter()
    probs = predict_proba(texts.loc[preds["id"]].tolist())
    elapsed = time.perf_counter() - t0

    stored = preds[[f"p_{c}" for c in LABELS]].to_numpy()
    new_labels = np.array(LABELS)[probs.argmax(axis=1)]
    mismatch = new_labels != preds["y_pred"].to_numpy()
    diff = np.abs(probs - stored)

    summary = {
        "n": int(len(preds)), "device": str(device), "seconds": round(elapsed, 2),
        "label_agreement": float(1 - mismatch.mean()), "label_mismatches": int(mismatch.sum()),
        "max_abs_prob_diff": float(diff.max()), "mean_abs_prob_diff": float(diff.mean()),
        "prob_tol": args.prob_tol, "sample_seed": args.seed,
        "mismatch_examples": [
            {"id": i, "stored": s, "new": n, "stored_max_prob": float(sp.max()), "new_max_prob": float(np_.max())}
            for i, s, n, sp, np_ in zip(preds["id"][mismatch], preds["y_pred"][mismatch], new_labels[mismatch],
                                        stored[mismatch], probs[mismatch])
        ][:20],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"n={summary['n']} en {device} ({elapsed:.1f} s)")
    print(f"etiquetas iguales: {summary['label_agreement']:.4%} ({summary['label_mismatches']} distintas)")
    print(f"dif. probabilidad: max {summary['max_abs_prob_diff']:.2e}, media {summary['mean_abs_prob_diff']:.2e}")
    print(f"guardado en {args.out}")
    ok = summary["max_abs_prob_diff"] <= args.prob_tol
    print("OK: es el mismo modelo" if ok else "REVISAR: la diferencia supera la tolerancia")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
