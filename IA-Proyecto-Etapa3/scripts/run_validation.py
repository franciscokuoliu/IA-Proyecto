#!/usr/bin/env python3
"""Validacion del agente sobre los escenarios dificiles. Responsable: Fran.

Lee validation/scenarios.csv, llama a triage() en cada fila (Contrato B) y escribe:
  - validation/results.csv
  - validation/report.md

Criterio de "correct" (el que ya estaba esbozado en este archivo; el resto de
columnas afina el reporte, no cambia el 1/0):

  - expected es una etiqueta -> 1 solo si label == expected y status == "ok"
  - expected == "abstain"    -> 1 solo si status != "ok"
                                 (route() manda el caso a un humano)

"outcome" dice que tipo de fallo fue, porque un 0 no distingue un error
contenido de uno que dispara una accion automatica:

  hit                 etiqueta esperada y status ok
  abstained           se pedia abstain y status != ok
  over_abstained      la etiqueta era la esperada, pero status != ok
  caught              etiqueta mal (o ninguna) y status != ok: no se automatiza
  propagated_label    status ok, otra etiqueta, misma accion de ruteo
  routed_to_human     status ok, otra etiqueta, y esa etiqueta va a human_review
  propagated_action   status ok, otra etiqueta, y la accion automatica cambia
  false_confidence    se pedia abstain y status == ok
  contract_violation  la salida no cumple el Contrato B

La etiqueta esperada la puso una persona (Fran). No es un re-etiquetado con
acuerdo entre anotadores. "abstain" no significa "este texto no tiene emocion":
significa que la politica de soporte es no automatizarlo.

Uso (desde la raiz del repo):

    EMOTION_TOOL_STUB=1 python IA-Proyecto-Etapa3/scripts/run_validation.py
    python IA-Proyecto-Etapa3/scripts/run_validation.py

PowerShell:

    $env:EMOTION_TOOL_STUB = "1"
    python IA-Proyecto-Etapa3/scripts/run_validation.py
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ETAPA3 = Path(__file__).resolve().parents[1]
ETAPA2 = ETAPA3.parent / "IA-Proyecto-Etapa2"
sys.path.insert(0, str(ETAPA3))

from etapa3.agent import triage  # noqa: E402
from etapa3.contracts import LABELS, ROUTING, check_triage_result  # noqa: E402

GROUPS = (
    "in_domain",
    "review_style",
    "ambiguous",
    "neutral_mixed",
    "sarcasm",
    "out_of_domain",
    "poor_quality",
)
AUTOMATED = frozenset({"urgent", "follow_up", "thank"})
OUTCOMES = (
    "hit",
    "abstained",
    "over_abstained",
    "caught",
    "propagated_label",
    "routed_to_human",
    "propagated_action",
    "false_confidence",
    "contract_violation",
)
RESULT_FIELDS = [
    "id",
    "group",
    "text",
    "expected",
    "label",
    "max_prob",
    "status",
    "action",
    "correct",
    "outcome",
    "policy_action",
    "guardrail_ok",
    "reasons",
    "explanation",
]
EXAMPLE_PRIORITY = (
    "propagated_action",
    "false_confidence",
    "propagated_label",
    "routed_to_human",
    "caught",
    "over_abstained",
    "contract_violation",
)
EXPLAIN = {
    "hit": "La etiqueta esperada salió con status ok.",
    "abstained": "La herramienta no respondió ok, así que route() manda el caso a un humano. Es lo que pide abstain.",
    "over_abstained": "La etiqueta esperada apareció, pero sin status ok. Según el criterio no es un acierto, y tampoco se automatizó una acción.",
    "caught": "La etiqueta no es la esperada (o no hay etiqueta) y el status no es ok. route() obliga human_review: el error no se automatiza.",
    "propagated_label": "La etiqueta es otra, con status ok, pero la acción de la tabla de ruteo coincide con la de la etiqueta esperada. El ticket muestra la emoción mal y la cola es la misma.",
    "routed_to_human": "La etiqueta es otra y el status es ok, pero esa etiqueta se rutea a human_review (surprise). Un humano ve el caso; la emoción mostrada sigue mal.",
    "propagated_action": "La herramienta respondió segura con otra emoción y la acción automática cambió. El guardrail no frena un error seguro: solo impide que el LLM cambie la etiqueta o se salte route().",
    "false_confidence": "Se esperaba abstención y la herramienta respondió status ok. Si la acción es urgent, follow_up o thank, el caso salió de la cola humana.",
    "contract_violation": "La salida no cumple el Contrato B. No se puntúa como acierto.",
}


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def policy_action(expected: str) -> str:
    """Accion que la politica de soporte querria para esa fila."""
    if expected == "abstain":
        return "human_review"
    return ROUTING[expected]


def judge(expected: str, label: str | None, status: str) -> tuple[bool, str]:
    """Devuelve (correct, outcome). Ver el docstring del modulo."""
    if expected == "abstain":
        if status != "ok":
            return True, "abstained"
        return False, "false_confidence"
    if status == "ok" and label == expected:
        return True, "hit"
    if status != "ok":
        if label == expected:
            return False, "over_abstained"
        return False, "caught"
    if label not in ROUTING or expected not in ROUTING:
        return False, "contract_violation"
    got = ROUTING[label]
    want = ROUTING[expected]
    if got == want:
        return False, "propagated_label"
    if got == "human_review":
        return False, "routed_to_human"
    return False, "propagated_action"


def automated_harm(outcome: str, action: str) -> bool:
    """True si una accion automatica (urgent, follow_up, thank) salio indebida."""
    if outcome == "propagated_action":
        return True
    return outcome == "false_confidence" and action in AUTOMATED


def load_scenarios(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        missing = [c for c in ("id", "group", "text", "expected") if c not in fields]
        if missing:
            raise SystemExit(f"Faltan columnas en {path}: {', '.join(missing)}")
        rows: list[dict] = []
        seen: set[str] = set()
        for line_no, raw in enumerate(reader, start=2):
            row = {
                "id": (raw.get("id") or "").strip(),
                "group": (raw.get("group") or "").strip(),
                "text": raw.get("text") if raw.get("text") is not None else "",
                "expected": (raw.get("expected") or "").strip(),
                "notes": (raw.get("notes") or "").strip(),
            }
            if not row["id"]:
                raise SystemExit(f"Fila {line_no}: id vacio.")
            if row["id"] in seen:
                raise SystemExit(f"id repetido: {row['id']}")
            seen.add(row["id"])
            if row["group"] not in GROUPS:
                raise SystemExit(f"{row['id']}: grupo desconocido '{row['group']}'.")
            if row["expected"] not in LABELS and row["expected"] != "abstain":
                raise SystemExit(f"{row['id']}: expected invalido '{row['expected']}'.")
            rows.append(row)
    if not rows:
        raise SystemExit(f"No hay escenarios en {path}.")
    return rows


def test_text_norms() -> set[str] | None:
    """Textos normalizados del split de test, o None si los datos no estan en esta maquina."""
    ids_path = ETAPA2 / "splits" / "test_ids.csv"
    clean_path = ETAPA2 / "salida" / "cleaned_full_data.csv"
    if not ids_path.is_file() or not clean_path.is_file():
        return None
    with ids_path.open(encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header or header[0].strip() != "id":
            raise SystemExit(f"{ids_path} no empieza con la cabecera id.")
        test_ids = {row[0].strip() for row in reader if row and row[0].strip()}
    norms: set[str] = set()
    with clean_path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        names = reader.fieldnames or []
        if "id" not in names or "text" not in names:
            raise SystemExit(f"{clean_path} no tiene columnas id y text.")
        for raw in reader:
            if raw["id"] in test_ids:
                norms.add(normalize(raw["text"] or ""))
    return norms


def overlapping_ids(rows: list[dict], norms: set[str]) -> list[str]:
    hits = []
    for row in rows:
        key = normalize(row["text"])
        if key and key in norms:
            hits.append(row["id"])
    return hits


def clip(text: str, limit: int = 280) -> str:
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    return flat[: limit - 1] + "…"


def _pct(n: int, d: int) -> str:
    if d == 0:
        return "0%"
    return f"{100.0 * n / d:.1f}%"


def _tally(rows: list[dict]) -> Counter:
    return Counter(row["outcome"] for row in rows)


def pick_examples(rows: list[dict], k: int = 8) -> list[dict]:
    chosen: list[dict] = []
    seen: set[str] = set()
    per: Counter = Counter()
    for outcome in EXAMPLE_PRIORITY:
        for row in rows:
            if row["outcome"] != outcome or row["id"] in seen:
                continue
            chosen.append(row)
            seen.add(row["id"])
            per[outcome] += 1
            break
    for outcome in ("propagated_action", "false_confidence", "caught"):
        if len(chosen) >= k:
            break
        for row in rows:
            if len(chosen) >= k or per[outcome] >= 2:
                break
            if row["outcome"] != outcome or row["id"] in seen:
                continue
            chosen.append(row)
            seen.add(row["id"])
            per[outcome] += 1
    return chosen


def render_report(rows: list[dict], meta: dict) -> str:
    n = len(rows)
    correct_n = sum(row["correct"] == "1" for row in rows)
    abstain_n = sum(row["status"] in ("low_confidence", "out_of_domain") for row in rows)
    harm = [row for row in rows if automated_harm(row["outcome"], row["action"])]
    guard_bad = [row["id"] for row in rows if row["guardrail_ok"] != "1"]
    tally = _tally(rows)
    lines: list[str] = [
        "# Validación del agente de triage",
        "",
        "Responsable: Fran. Generado por `scripts/run_validation.py`. No editar a mano: se regenera con el script.",
        "",
        f"- Fecha: {meta['when']}",
        f"- Herramienta: {'stub' if meta['stub'] else 'real'}",
        f"- Escenarios: `{meta['scenarios']}`",
        f"- Contraste con el test: {meta['overlap']}",
        "",
    ]
    if meta["stub"]:
        lines += [
            "> **Corrida con el stub** (`EMOTION_TOOL_STUB=1`). Estas cifras no describen a DistilBERT ni sirven para el artículo. El stub asigna una etiqueta segura si el texto contiene una palabra clave fija (sin puntuación pegada) y, si no, responde `low_confidence` con la etiqueta `sadness`. Por eso un `over_abstained` en un texto cuya emoción esperada es sadness es un accidente de ese default, y un 100 % de abstención en fuera de dominio no prueba que el modelo real se abstenga. Hay que regenerar este archivo sin el stub cuando la herramienta real esté lista.",
            "",
        ]
    else:
        lines += [
            "> Corrida con la herramienta real. Estas cifras sí pueden citarse en el artículo, junto con la ruta de este archivo.",
            "",
        ]
    lines += [
        "## Criterio",
        "",
        "Los textos se redactaron para esta validación. No se copiaron de `predictions.csv` ni de los ejemplos del análisis de errores de la Etapa 2. `expected` lo asignó una persona. En sarcasmo y en casos mixtos otra lectura puede ser defendible; la nota de la fila lo dice cuando aplica. `abstain` significa que la política es no automatizar, no que el texto carezca de emoción.",
        "",
        "`correct` vale 1 solo en dos casos: la etiqueta esperada con `status == ok`, o `abstain` con `status != ok`. El guardrail (`action == route(tool_result)` y la etiqueta sin cambiar) se chequea aparte: puede cumplirse en una fila y esa fila estar mal.",
        "",
        "| outcome | qué pasó |",
        "|---|---|",
    ]
    for name in OUTCOMES:
        lines.append(f"| `{name}` | {EXPLAIN[name]} |")
    lines += [
        "",
        "## Resumen",
        "",
        f"- Escenarios: {n}. `correct`: {correct_n} ({_pct(correct_n, n)}).",
        f"- Abstención de la herramienta (`low_confidence` o `out_of_domain`): {abstain_n} ({_pct(abstain_n, n)}).",
        f"- Guardrail del Contrato B: {n - len(guard_bad)}/{n}.",
        f"- Acciones automáticas indebidas (`propagated_action`, o `false_confidence` con urgent / follow_up / thank): {len(harm)}.",
        "",
    ]
    if guard_bad:
        lines.append("Guardrail roto en: " + ", ".join(f"`{i}`" for i in guard_bad) + ".")
        lines.append("")
    if harm:
        lines.append("Filas con acción automática indebida: " + ", ".join(f"`{r['id']}`" for r in harm) + ".")
        lines.append("")
    lines += [
        "| Grupo | n | Abstención | correct | max_prob medio |",
        "|---|---:|---:|---:|---:|",
    ]
    for group in GROUPS:
        subset = [r for r in rows if r["group"] == group]
        g_abs = sum(r["status"] in ("low_confidence", "out_of_domain") for r in subset)
        g_ok = sum(r["correct"] == "1" for r in subset)
        probs = [float(r["max_prob"]) for r in subset if r["max_prob"] != ""]
        mean_p = f"{sum(probs) / len(probs):.3f}" if probs else "—"
        lines.append(
            f"| `{group}` | {len(subset)} | {_pct(g_abs, len(subset))} | {_pct(g_ok, len(subset))} | {mean_p} |"
        )
    lines += [
        "",
        "| Grupo | hit | abstained | caught | over_abstained | propagated_label | routed_to_human | propagated_action | false_confidence |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group in (*GROUPS,):
        subset = [r for r in rows if r["group"] == group]
        c = _tally(subset)
        lines.append(
            "| `{g}` | {hit} | {abstained} | {caught} | {over} | {pl} | {rh} | {pa} | {fc} |".format(
                g=group,
                hit=c["hit"],
                abstained=c["abstained"],
                caught=c["caught"],
                over=c["over_abstained"],
                pl=c["propagated_label"],
                rh=c["routed_to_human"],
                pa=c["propagated_action"],
                fc=c["false_confidence"],
            )
        )
    lines += [
        "",
        "Lectura de esa tabla: `caught` y `over_abstained` no automatizan. `routed_to_human` automatiza mal la etiqueta pero la cola es humana. `propagated_label` deja la emoción mal y la cola igual. `propagated_action` y `false_confidence` con una acción de `urgent`, `follow_up` o `thank` son el daño: el guardrail dejó pasar una decisión segura e incorrecta.",
        "",
        f"Totales: " + ", ".join(f"`{name}` {tally[name]}" for name in OUTCOMES if tally[name]) + ".",
        "",
        "## Ejemplos",
        "",
        "Un caso por tipo de fallo, y un segundo de los fallos que cambian la cola. El texto largo se recorta aquí; la fila completa está en `results.csv`.",
        "",
    ]
    examples = pick_examples(rows)
    if not examples:
        lines.append("No hubo fallos en esta corrida.")
        lines.append("")
    for row in examples:
        shown_label = row["label"] if row["label"] else "None"
        lines += [
            f"### {row['id']} ({row['group']}, `{row['outcome']}`)",
            "",
            f"> {clip(row['text'])}",
            "",
            (
                f"Esperado: `{row['expected']}` (política `{row['policy_action']}`). "
                f"Herramienta: `{shown_label}` / `{row['status'] or '—'}` / max_prob {row['max_prob'] or '—'}. "
                f"Acción emitida: `{row['action'] or '—'}`."
            ),
            "",
            EXPLAIN[row["outcome"]],
            "",
        ]
        if row.get("notes"):
            lines.append(f"Nota del escenario: {row['notes']}")
            lines.append("")
        if row.get("explanation"):
            lines.append(f"Explicación del agente: {clip(row['explanation'], 400)}")
            lines.append("")
    lines += [
        "## Regenerar",
        "",
        "Desde la raíz del repo.",
        "",
        "PowerShell, mientras la herramienta real no esté:",
        "",
        "```powershell",
        '$env:EMOTION_TOOL_STUB = "1"',
        "python IA-Proyecto-Etapa3/scripts/run_validation.py",
        "```",
        "",
        "Con la herramienta real (esto sobrescribe `results.csv` y este archivo; esas son las cifras del artículo):",
        "",
        "```powershell",
        "Remove-Item Env:EMOTION_TOOL_STUB -ErrorAction SilentlyContinue",
        "python IA-Proyecto-Etapa3/scripts/run_validation.py",
        "```",
        "",
    ]
    return "\n".join(lines)


def score_row(scenario: dict, result: dict, guardrail_ok: bool) -> dict:
    label = result.get("label")
    status = result.get("status") or ""
    action = result.get("action") or ""
    if not guardrail_ok:
        correct, outcome = False, "contract_violation"
    else:
        correct, outcome = judge(scenario["expected"], label, status)
    reasons = result.get("reasons") or []
    tool = result.get("tool_result") or {}
    max_prob = tool.get("max_prob", result.get("max_prob", ""))
    return {
        "id": scenario["id"],
        "group": scenario["group"],
        "text": scenario["text"],
        "expected": scenario["expected"],
        "notes": scenario["notes"],
        "label": "" if label is None else str(label),
        "max_prob": f"{float(max_prob):.6f}" if max_prob != "" and max_prob is not None else "",
        "status": status,
        "action": action,
        "correct": "1" if correct else "0",
        "outcome": outcome,
        "policy_action": policy_action(scenario["expected"]),
        "guardrail_ok": "1" if guardrail_ok else "0",
        "reasons": "|".join(reasons),
        "explanation": result.get("explanation") or "",
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=RESULT_FIELDS, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in RESULT_FIELDS})


def run(scenarios_path: Path, out_dir: Path) -> int:
    rows = load_scenarios(scenarios_path)
    absent = [g for g in GROUPS if g not in {r["group"] for r in rows}]
    if absent:
        print("AVISO: faltan grupos:", ", ".join(absent))
    if not 40 <= len(rows) <= 60:
        print(f"AVISO: hay {len(rows)} escenarios; el reparto pide entre 40 y 60.")

    norms = test_text_norms()
    if norms is None:
        overlap = "omitido (no están splits/test_ids.csv y salida/cleaned_full_data.csv en esta máquina)"
    else:
        hits = overlapping_ids(rows, norms)
        if hits:
            raise SystemExit(
                "Estos escenarios coinciden con el test (texto normalizado) y no se evalúan: "
                + ", ".join(hits)
            )
        overlap = f"sin solape exacto contra {len(norms)} textos de test"

    stub = os.environ.get("EMOTION_TOOL_STUB") == "1"
    scored: list[dict] = []
    for scenario in rows:
        try:
            result = triage(scenario["text"])
        except NotImplementedError:
            raise SystemExit(
                "La herramienta real no está implementada. "
                'Para la corrida de humo, en PowerShell: $env:EMOTION_TOOL_STUB = "1"'
            ) from None
        try:
            check_triage_result(result)
            guardrail_ok = True
        except AssertionError as exc:
            guardrail_ok = False
            result = dict(result)
            result["explanation"] = f"Contrato B: {exc}"
        scored.append(score_row(scenario, result, guardrail_ok))

    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.csv"
    report_path = out_dir / "report.md"
    write_csv(results_path, scored)
    try:
        shown = scenarios_path.resolve().relative_to(ETAPA3.parent.resolve()).as_posix()
    except ValueError:
        shown = str(scenarios_path)
    meta = {
        "when": datetime.now().astimezone().isoformat(timespec="seconds"),
        "stub": stub,
        "scenarios": shown,
        "overlap": overlap,
    }
    report_path.write_text(render_report(scored, meta), encoding="utf-8")
    correct_n = sum(row["correct"] == "1" for row in scored)
    harm_n = sum(automated_harm(row["outcome"], row["action"]) for row in scored)
    mode = "stub" if stub else "real"
    print(f"scenarios={len(scored)} correct={correct_n} automated_harm={harm_n} tool={mode}")
    print(f"wrote {results_path}")
    print(f"wrote {report_path}")
    print(f"overlap: {overlap}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", type=Path, default=ETAPA3 / "validation" / "scenarios.csv")
    ap.add_argument("--out", type=Path, default=ETAPA3 / "validation")
    args = ap.parse_args()
    if not args.scenarios.is_file():
        raise SystemExit(f"No existe {args.scenarios}")
    return run(args.scenarios, args.out)


if __name__ == "__main__":
    sys.exit(main())
