#!/usr/bin/env python3
"""Calibra el umbral de triage de DistilBERT usando exclusivamente val_select.

El punto operativo maximiza la cobertura sujeta al límite de error de ruteo
observado. Las probabilidades se calculan con la herramienta real compartida
por el agente y se guardan para que la curva sea auditable.

Uso desde la raíz del repo:
    python IA-Proyecto-Etapa3/scripts/calibrate_threshold.py
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ETAPA3 = Path(__file__).resolve().parents[1]
ETAPA2 = ETAPA3.parent / "IA-Proyecto-Etapa2"
sys.path.insert(0, str(ETAPA3))

from etapa3.contracts import LABELS, ROUTING  # noqa: E402
from etapa3.emotion_tool import predict_proba  # noqa: E402

DEFAULT_MAX_ROUTING_ERROR = 0.01
CONFIG_PATH = ETAPA3 / "config" / "tool.yaml"
DATA_PATH = ETAPA2 / "salida" / "cleaned_full_data.csv"


class CalibrationError(ValueError):
    """Error de datos o configuración que impide una calibración válida."""


def read_ids(path: Path) -> list[str]:
    if not path.is_file():
        raise CalibrationError(f"No existe el archivo de ids: {path}")
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != ["id"]:
            raise CalibrationError(f"{path} debe tener solo la columna 'id'.")
        ids = [(row.get("id") or "").strip() for row in reader]
    if not ids or any(not item for item in ids):
        raise CalibrationError(f"{path} está vacío o contiene ids vacíos.")
    if len(set(ids)) != len(ids):
        raise CalibrationError(f"{path} contiene ids repetidos.")
    return ids


def load_val_select(ids_path: Path) -> tuple[list[str], list[str], list[str]]:
    canonical_path = ETAPA2 / "splits" / "val_select_ids.csv"
    ids = read_ids(ids_path)
    canonical_ids = read_ids(canonical_path)
    if set(ids) != set(canonical_ids):
        raise CalibrationError(
            f"{ids_path} no contiene exactamente los ids canónicos de val_select; "
            "la calibración solo puede usar ese split."
        )

    test_ids = set(read_ids(ETAPA2 / "splits" / "test_ids.csv"))
    overlap = set(ids) & test_ids
    if overlap:
        raise CalibrationError(f"val_select se solapa con test ({len(overlap)} ids); no se calibra.")

    wanted = set(ids)
    samples: dict[str, tuple[str, str]] = {}
    with DATA_PATH.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"id", "text", "label"}
        if not required.issubset(reader.fieldnames or []):
            raise CalibrationError(f"{DATA_PATH} necesita las columnas id, text y label.")
        for row in reader:
            sample_id = row["id"]
            if sample_id not in wanted:
                continue
            if sample_id in samples:
                raise CalibrationError(f"Id repetido en {DATA_PATH}: {sample_id}")
            try:
                label_index = int(row["label"])
                label = LABELS[label_index]
            except (ValueError, IndexError):
                raise CalibrationError(
                    f"Etiqueta inválida para el id {sample_id}: {row['label']!r}"
                ) from None
            samples[sample_id] = (row["text"], label)

    missing = wanted - samples.keys()
    if missing:
        raise CalibrationError(
            f"Faltan {len(missing)} ids de val_select en {DATA_PATH}."
        )
    return ids, [samples[item][0] for item in ids], [samples[item][1] for item in ids]


def risk_coverage_curve(
    confidences: np.ndarray,
    true_labels: list[str],
    predicted_labels: list[str],
) -> list[dict]:
    """Calcula métricas selectivas en cada umbral distinto de confianza."""
    confidence = np.asarray(confidences, dtype=np.float64)
    n = len(confidence)
    if n == 0 or len(true_labels) != n or len(predicted_labels) != n:
        raise CalibrationError("Confianzas y etiquetas deben tener el mismo tamaño no vacío.")
    if not np.isfinite(confidence).all() or np.any((confidence < 0) | (confidence > 1)):
        raise CalibrationError("Las confianzas deben ser números finitos entre 0 y 1.")
    if any(label not in ROUTING for label in (*true_labels, *predicted_labels)):
        raise CalibrationError("Se encontró una etiqueta fuera del contrato de ruteo.")

    label_index = {label: index for index, label in enumerate(LABELS)}
    y_true = np.fromiter((label_index[label] for label in true_labels), dtype=np.int64, count=n)
    y_pred = np.fromiter((label_index[label] for label in predicted_labels), dtype=np.int64, count=n)
    order = np.argsort(-confidence, kind="stable")
    sorted_confidence = confidence[order]
    group_ends = np.flatnonzero(
        np.r_[sorted_confidence[:-1] != sorted_confidence[1:], True]
    )
    accepted = group_ends + 1
    thresholds = sorted_confidence[group_ends]

    routing_error = np.fromiter(
        (ROUTING[true] != ROUTING[pred] for true, pred in zip(true_labels, predicted_labels)),
        dtype=np.int64,
        count=n,
    )[order]
    label_error = (y_true != y_pred).astype(np.int64)[order]
    routing_errors = np.cumsum(routing_error)[group_ends]
    label_errors = np.cumsum(label_error)[group_ends]

    n_classes = len(LABELS)
    pairs = y_true[order] * n_classes + y_pred[order]
    pair_counts = np.zeros((n, n_classes * n_classes), dtype=np.int32)
    pair_counts[np.arange(n), pairs] = 1
    confusion = pair_counts.cumsum(axis=0, dtype=np.int32)[group_ends]
    confusion = confusion.reshape(-1, n_classes, n_classes)
    true_support = confusion.sum(axis=2)
    predicted_support = confusion.sum(axis=1)
    denominator = true_support + predicted_support
    f1 = np.divide(
        2.0 * confusion.diagonal(axis1=1, axis2=2),
        denominator,
        out=np.zeros_like(denominator, dtype=np.float64),
        where=denominator != 0,
    )
    macro_f1 = f1.mean(axis=1)

    rows = []
    for i, threshold in enumerate(thresholds):
        count = int(accepted[i])
        rows.append({
            "threshold": float(threshold),
            "n_accepted": count,
            "coverage": count / n,
            "routing_errors": int(routing_errors[i]),
            "routing_error_rate": float(routing_errors[i] / count),
            "label_errors": int(label_errors[i]),
            "label_error_rate": float(label_errors[i] / count),
            "accuracy": float(1.0 - label_errors[i] / count),
            "macro_f1": float(macro_f1[i]),
        })
    return sorted(rows, key=lambda row: row["threshold"])


def choose_threshold(curve: list[dict], max_routing_error: float) -> dict | None:
    eligible = [
        row for row in curve
        if row["routing_error_rate"] <= max_routing_error
    ]
    return max(eligible, key=lambda row: row["n_accepted"]) if eligible else None


def write_predictions(
    path: Path,
    ids: list[str],
    true_labels: list[str],
    predicted_labels: list[str],
    probabilities: np.ndarray,
) -> None:
    fields = ["id", "y_true", "y_pred", "max_prob", *[f"p_{label}" for label in LABELS]]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for sample_id, truth, prediction, probs in zip(
            ids, true_labels, predicted_labels, probabilities
        ):
            writer.writerow({
                "id": sample_id,
                "y_true": truth,
                "y_pred": prediction,
                "max_prob": f"{float(probs.max()):.9f}",
                **{f"p_{label}": f"{float(prob):.9f}" for label, prob in zip(LABELS, probs)},
            })


def write_curve_figure(path: Path, curve: list[dict], selected: dict, max_error: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = sorted(curve, key=lambda row: row["coverage"])
    coverage = [row["coverage"] * 100 for row in points]
    routing_risk = [row["routing_error_rate"] * 100 for row in points]
    label_risk = [row["label_error_rate"] * 100 for row in points]

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.plot(coverage, routing_risk, label="Error de ruteo", color="#1f77b4")
    ax.plot(coverage, label_risk, label="Error de etiqueta", color="#ff7f0e", linestyle="--")
    ax.axhline(max_error * 100, color="#555555", linestyle=":", label=f"Límite ({max_error:.0%})")
    ax.scatter(
        [selected["coverage"] * 100],
        [selected["routing_error_rate"] * 100],
        color="#d62728",
        zorder=3,
        label=f"Umbral {selected['threshold']:.4f}",
    )
    ax.set(
        xlabel="Cobertura de predicciones aceptadas (%)",
        ylabel="Error entre predicciones aceptadas (%)",
        title="Riesgo–cobertura en val_select",
        xlim=(0, 100),
        ylim=(0, None),
    )
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=250)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def update_tool_config(path: Path, threshold: float) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    section = None
    changed: set[str] = set()
    values = {
        "threshold": format(threshold, ".17g"),
        "calibrated": "true",
        "source": "results/calibration/report.md",
    }
    for index, line in enumerate(lines):
        if line and not line[0].isspace() and line.rstrip().endswith(":"):
            section = line.strip()[:-1]
        if section != "confidence":
            continue
        for key, value in values.items():
            match = re.match(rf"^(\s*{key}:\s*)(\S+)(.*)$", line)
            if match:
                lines[index] = f"{match.group(1)}{value}{match.group(3)}"
                changed.add(key)
                break
    if changed != set(values):
        raise CalibrationError(f"No se pudieron actualizar las claves de confianza: {set(values) - changed}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(path)


def render_report(
    n: int,
    max_routing_error: float,
    selected: dict,
    ids_path: Path,
) -> str:
    return "\n".join([
        "# Calibración del umbral de confianza",
        "",
        f"- Fecha: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"- Datos: `{ids_path}` ({n} ejemplos de `val_select`)",
        "- Checkpoint: DistilBERT, semilla 1337",
        "- Regla: máxima cobertura con error de ruteo observado dentro del límite.",
        f"- Límite de error de ruteo: {max_routing_error:.2%}",
        f"- Umbral seleccionado: `{selected['threshold']:.10f}`",
        f"- Cobertura: {selected['n_accepted']}/{n} ({selected['coverage']:.2%})",
        f"- Error de ruteo: {selected['routing_errors']}/{selected['n_accepted']} "
        f"({selected['routing_error_rate']:.2%})",
        f"- Error de etiqueta: {selected['label_errors']}/{selected['n_accepted']} "
        f"({selected['label_error_rate']:.2%})",
        f"- Accuracy selectiva: {selected['accuracy']:.2%}",
        f"- Macro-F1 selectivo: {selected['macro_f1']:.4f}",
        "",
        "El límite es empírico sobre `val_select`; no es una garantía del riesgo en producción. "
        "Este split comparte el dominio del corpus y no incluye reseñas neutrales. "
        "Por tanto, el umbral no soluciona por sí solo las predicciones neutrales o mixtas "
        "de alta confianza observadas en los escenarios de despliegue.",
        "",
        "La selección ajusta un umbral de abstención; no realiza temperature scaling ni convierte "
        "las probabilidades del modelo en probabilidades calibradas.",
        "",
        "La curva completa está en `curve.json`; las predicciones por id están en "
        "`val_select_predictions.csv`. La configuración `config/tool.yaml` se actualizó con "
        "este umbral y la ruta de este reporte.",
        "",
    ])


def calibrate(ids_path: Path, out_dir: Path, max_routing_error: float) -> dict:
    if not 0 <= max_routing_error < 1:
        raise CalibrationError("--max-routing-error debe estar en el rango [0, 1).")
    ids, texts, true_labels = load_val_select(ids_path)
    probabilities = predict_proba(texts)
    if probabilities.shape != (len(ids), len(LABELS)):
        raise CalibrationError(
            f"Forma de probabilidades inesperada: {probabilities.shape}; "
            f"se esperaba {(len(ids), len(LABELS))}."
        )
    if not np.isfinite(probabilities).all():
        raise CalibrationError("El modelo produjo probabilidades no finitas.")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-4):
        raise CalibrationError("Las probabilidades del modelo no suman 1.")

    predicted_indices = probabilities.argmax(axis=1)
    predicted_labels = [LABELS[int(index)] for index in predicted_indices]
    confidences = probabilities.max(axis=1)
    curve = risk_coverage_curve(confidences, true_labels, predicted_labels)
    selected = choose_threshold(curve, max_routing_error)
    if selected is None:
        raise CalibrationError(
            f"Ningún umbral cumple el límite de error de ruteo {max_routing_error:.2%}; "
            "no se modificó config/tool.yaml."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "curve.json").write_text(
        json.dumps({
            "n": len(ids),
            "criterion": "maximum coverage subject to empirical routing error limit",
            "max_routing_error": max_routing_error,
            "selected": selected,
            "curve": curve,
        }, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_predictions(
        out_dir / "val_select_predictions.csv", ids, true_labels, predicted_labels, probabilities
    )
    (out_dir / "report.md").write_text(
        render_report(len(ids), max_routing_error, selected, ids_path), encoding="utf-8"
    )
    write_curve_figure(out_dir / "fig_risk_coverage", curve, selected, max_routing_error)
    update_tool_config(CONFIG_PATH, selected["threshold"])
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ids", type=Path, default=ETAPA2 / "splits" / "val_select_ids.csv")
    parser.add_argument("--out", type=Path, default=ETAPA3 / "results" / "calibration")
    parser.add_argument("--max-routing-error", type=float, default=DEFAULT_MAX_ROUTING_ERROR)
    args = parser.parse_args()
    try:
        selected = calibrate(args.ids, args.out, args.max_routing_error)
    except CalibrationError as exc:
        parser.exit(2, f"Error de calibración: {exc}\n")
    print(
        f"threshold={selected['threshold']:.10f} "
        f"coverage={selected['coverage']:.2%} "
        f"routing_error={selected['routing_error_rate']:.2%}"
    )
    print(f"wrote {args.out / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
