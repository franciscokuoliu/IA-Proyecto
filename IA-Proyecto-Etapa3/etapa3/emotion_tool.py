"""Herramienta classify_emotion: DistilBERT (Etapa 2, semilla 1337) envuelto para el agente.

Responsable: Dani (codigo) + Jimmy (umbral en config/tool.yaml).

Mientras la version real no este lista, cualquiera puede trabajar con el stub:
    EMOTION_TOOL_STUB=1 python ...
El stub devuelve salidas falsas pero con la forma exacta del Contrato A (etapa3/contracts.py).
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import yaml

from etapa3.contracts import LABELS, ToolResult

ETAPA3 = Path(__file__).resolve().parents[1]
CONFIG_PATH = ETAPA3 / "config" / "tool.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _entropy(probs: dict[str, float]) -> float:
    return -sum(p * math.log(p) for p in probs.values() if p > 0)


# --------------------------------------------------------------------------- stub
_STUB_KEYWORDS = {
    "angry": "anger", "furious": "anger", "worst": "anger",
    "scared": "fear", "afraid": "fear", "unsafe": "fear",
    "sad": "sadness", "disappointed": "sadness",
    "happy": "joy", "great": "joy",
    "love": "love",
    "wow": "surprise", "unexpected": "surprise",
}


def stub_classify_emotion(text: str) -> ToolResult:
    """Version falsa para desarrollo. NO usar para resultados ni para el articulo."""
    if not text or not text.strip():
        return {"label": None, "probabilities": {}, "max_prob": 0.0, "entropy": 0.0,
                "status": "out_of_domain", "reasons": ["empty"]}
    words = text.lower().split()
    label = next((_STUB_KEYWORDS[w] for w in words if w in _STUB_KEYWORDS), None)
    if label is None:  # sin palabra clave: distribucion plana -> baja confianza
        probs = {c: 1 / len(LABELS) for c in LABELS}
        label, status, reasons = LABELS[0], "low_confidence", ["below_threshold"]
    else:
        probs = {c: (0.95 if c == label else 0.01) for c in LABELS}
        status, reasons = "ok", []
    return {"label": label, "probabilities": probs, "max_prob": max(probs.values()),
            "entropy": _entropy(probs), "status": status, "reasons": reasons}


# --------------------------------------------------------------------------- real
def real_classify_emotion(text: str) -> ToolResult:
    """Version real. TODO (Dani, Fase 1):

    1. Cargar el modelo UNA vez (cache a nivel de modulo), reutilizando la logica de
       IA-Proyecto-Etapa2/scripts/xai.py:load_encoder (misma reconstruccion que el arnes).
       Checkpoint: IA-Proyecto-Etapa2/results/distilbert/seed_1337/model/trainable.pt (no versionado).
    2. Dispositivo: cuda > mps > cpu.
    3. Tokenizar igual que la Etapa 2: max_len=64, truncado a la derecha. Si se trunca, agregar "truncated".
    4. Chequeos fuera de dominio ANTES del modelo (config/tool.yaml, seccion ood).
    5. softmax -> probabilities, max_prob, entropy. Si max_prob < threshold -> "low_confidence".
    6. Verificar contra results/distilbert/seed_1337/predictions.csv (tests/test_emotion_tool.py).
    """
    raise NotImplementedError("Fase 1 pendiente. Usa EMOTION_TOOL_STUB=1 mientras tanto.")


def classify_emotion(text: str) -> ToolResult:
    """Punto de entrada unico (Contrato A). El agente y la validacion llaman solo a esta funcion."""
    if os.environ.get("EMOTION_TOOL_STUB") == "1":
        return stub_classify_emotion(text)
    return real_classify_emotion(text)
