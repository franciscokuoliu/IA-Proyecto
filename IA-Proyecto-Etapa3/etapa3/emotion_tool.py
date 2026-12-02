"""Herramienta classify_emotion: DistilBERT (Etapa 2, semilla 1337) envuelto para el agente.

Responsable: Dani (codigo) + Jimmy (umbral en config/tool.yaml).

Mientras la version real no este lista, cualquiera puede trabajar con el stub:
    EMOTION_TOOL_STUB=1 python ...
El stub devuelve salidas falsas pero con la forma exacta del Contrato A (etapa3/contracts.py).
"""
from __future__ import annotations

import functools
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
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


# --------------------------------------------------------------------------- modelo
REPO = ETAPA3.parent
ETAPA2 = REPO / "IA-Proyecto-Etapa2"


class ModelError(RuntimeError):
    pass


@functools.lru_cache(maxsize=1)
def load_model():
    """Carga DistilBERT una sola vez por proceso y devuelve (model, tokenizer, device, max_len).

    Reutiliza el constructor del arnes de la Etapa 2 (src/harness/torch_train.py:_load_model), asi que
    el modelo desplegado se arma con el mismo codigo que el evaluado. Despues carga trainable.pt con
    las mismas comprobaciones que IA-Proyecto-Etapa2/scripts/xai.py:load_encoder.
    """
    import torch
    from transformers import AutoTokenizer

    if str(ETAPA2) not in sys.path:  # el arnes se importa como "src.harness" desde IA-Proyecto-Etapa2
        sys.path.insert(0, str(ETAPA2))
    from src.harness.torch_train import _load_model, pick_device

    cfg = load_config()["model"]
    ckpt = REPO / cfg["checkpoint"]
    if not ckpt.exists():
        raise ModelError(f"No existe el checkpoint {ckpt}. Pedirlo al equipo (no esta en git).")
    info = json.loads((ckpt.parent / "model_info.json").read_text(encoding="utf-8"))
    if list(info["labels"]) != list(LABELS):
        raise ModelError("Las etiquetas del checkpoint no coinciden con labels.json.")

    tokenizer = AutoTokenizer.from_pretrained(info["model_id"])
    model, _, _ = _load_model("encoder", info["model_id"], len(LABELS), dict(enumerate(LABELS)),
                              {n: i for i, n in enumerate(LABELS)}, None, None, tokenizer)
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    result = model.load_state_dict(state, strict=False)
    params = {n for n, _ in model.named_parameters()}
    if result.unexpected_keys:
        raise ModelError(f"El checkpoint no es de {info['model_id']}: claves inesperadas {result.unexpected_keys[:3]}")
    missing = [k for k in result.missing_keys if k in params]
    if missing:
        raise ModelError(f"El checkpoint no cubre todos los parametros: faltan {missing[:3]}")
    model.eval()
    return model, tokenizer, pick_device(torch), int(cfg["max_len"])


def predict_proba(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Probabilidades (n, 6) en el orden de LABELS. Tokeniza igual que el arnes (max_len, truncado
    a la derecha, padding dinamico). La comparten la herramienta, la calibracion y la verificacion."""
    import torch

    model, tokenizer, device, max_len = load_model()
    blocks = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            enc = tokenizer(list(texts[start:start + batch_size]), truncation=True, max_length=max_len,
                            padding=True, return_tensors="pt").to(device)
            logits = model(**enc).logits.float().cpu()
            blocks.append(torch.softmax(logits, dim=-1).numpy())
    return np.concatenate(blocks, axis=0) if blocks else np.zeros((0, len(LABELS)))


# --------------------------------------------------------------------------- real
def real_classify_emotion(text: str) -> ToolResult:
    """Version real. TODO (Dani, Fase 1):

    1. HECHO: load_model() y predict_proba() (verificado con scripts/verify_tool.py).
    2. HECHO: dispositivo cuda > mps > cpu (pick_device del arnes).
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
