"""Contratos compartidos de la Etapa 3 (ver CONTRATOS.md).

Este archivo es la "fuente de verdad" de las interfaces entre las partes del equipo:
  - Contrato A: lo que devuelve classify_emotion() (herramienta, Dani + Jimmy).
  - Contrato B: lo que devuelve triage() (agente, Dani; lo consume la validacion, Fran).

Regla: nadie cambia este archivo sin avisar al equipo. Si cambia, se actualizan
CONTRATOS.md y tests/test_contracts.py en el mismo commit.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Optional, TypedDict

ETAPA2 = Path(__file__).resolve().parents[2] / "IA-Proyecto-Etapa2"

# Mismo orden y codigos que IA-Proyecto-Etapa2/labels.json (no reordenar).
LABELS: tuple[str, ...] = tuple(json.loads((ETAPA2 / "labels.json").read_text(encoding="utf-8"))["labels"])

Status = Literal["ok", "low_confidence", "out_of_domain"]
Action = Literal["urgent", "follow_up", "thank", "human_review"]

STATUSES: tuple[str, ...] = ("ok", "low_confidence", "out_of_domain")
ACTIONS: tuple[str, ...] = ("urgent", "follow_up", "thank", "human_review")

# Razones validas en ToolResult["reasons"]. Agregar nuevas aqui (y avisar).
REASONS: tuple[str, ...] = (
    "empty",          # texto vacio o solo espacios
    "too_long",       # muy por encima de la distribucion de entrenamiento
    "truncated",      # se recorto a max_len tokens (informativo, no implica out_of_domain)
    "non_english",    # el detector de idioma dice que no es ingles
    "non_alphabetic", # casi todo emojis, URLs, numeros o codigo
    "below_threshold",  # max_prob por debajo del umbral calibrado en val_select
)


class ToolResult(TypedDict):
    """Contrato A: salida de classify_emotion(text)."""
    label: Optional[str]              # una de LABELS; None solo si status == "out_of_domain"
    probabilities: dict[str, float]   # las 6 clases, suman 1 ({} si out_of_domain sin pasar por el modelo)
    max_prob: float                   # max(probabilities.values()), 0.0 si no hubo prediccion
    entropy: float                    # entropia en nats de probabilities, 0.0 si no hubo prediccion
    status: Status
    reasons: list[str]                # subconjunto de REASONS, [] si no hay nada que reportar


class TriageResult(TypedDict):
    """Contrato B: salida de triage(text)."""
    action: Action
    label: Optional[str]              # la etiqueta de la herramienta, nunca una inventada por el LLM
    status: Status                    # copiado de ToolResult
    explanation: str                  # explicacion breve del agente para el humano
    tool_result: ToolResult           # salida completa de la herramienta (evidencia)


# Reglas de triage (decision del equipo, HANDOFF seccion 2.4).
ROUTING: dict[str, str] = {
    "anger": "urgent",
    "fear": "urgent",
    "sadness": "follow_up",
    "joy": "thank",
    "love": "thank",
    "surprise": "human_review",
}


def route(tool_result: ToolResult) -> Action:
    """Accion obligatoria segun la herramienta. Es el guardrail en codigo: el LLM no puede saltarselo.

    Si la herramienta no esta segura (status != "ok"), siempre va a un humano.
    """
    if tool_result["status"] != "ok" or tool_result["label"] is None:
        return "human_review"
    return ROUTING[tool_result["label"]]  # type: ignore[return-value]


def check_tool_result(r: dict) -> None:
    """Lanza AssertionError si r no cumple el Contrato A. Lo usan los tests de todos."""
    assert set(r) == set(ToolResult.__annotations__), f"claves distintas: {sorted(r)}"
    assert r["status"] in STATUSES, r["status"]
    assert all(x in REASONS for x in r["reasons"]), r["reasons"]
    if r["status"] == "out_of_domain" and not r["probabilities"]:
        assert r["label"] is None and r["max_prob"] == 0.0
        return
    assert r["label"] in LABELS, r["label"]
    assert set(r["probabilities"]) == set(LABELS)
    assert abs(sum(r["probabilities"].values()) - 1.0) < 1e-4
    assert abs(r["max_prob"] - max(r["probabilities"].values())) < 1e-6
    assert r["entropy"] >= 0.0


def check_triage_result(r: dict) -> None:
    """Lanza AssertionError si r no cumple el Contrato B."""
    assert set(r) == set(TriageResult.__annotations__), f"claves distintas: {sorted(r)}"
    assert r["action"] in ACTIONS, r["action"]
    check_tool_result(r["tool_result"])
    assert r["status"] == r["tool_result"]["status"]
    assert r["label"] == r["tool_result"]["label"], "el agente no puede cambiar la etiqueta"
    assert r["action"] == route(r["tool_result"]), "el agente no respeto el guardrail"
    assert isinstance(r["explanation"], str) and r["explanation"]
