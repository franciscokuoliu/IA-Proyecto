"""Agente de triage de resenas: LLM en Ollama que llama a classify_emotion por tool calling.

Responsable: Dani (Fase 2).

Reparto de responsabilidades (lo que se defiende en el articulo):
  - La herramienta decide la emocion (DistilBERT). El LLM nunca la decide.
  - El codigo decide la accion (route(), etapa3/contracts.py). El LLM nunca la decide.
  - El LLM conversa: llama a la herramienta y redacta la explicacion para el humano.

Guardrails en codigo (no solo en el prompt), cada uno queda en el log:
  1. forced_tool_call: si el LLM no llama a la herramienta, el codigo la llama igual.
  2. arg_mismatch: si el LLM pasa a la herramienta un texto distinto a la resena (lo resume,
     lo traduce, lo "corrige"), se ignora y se clasifica la resena original.
  3. explanation_overridden: si la explicacion del LLM nombra otra emocion o no menciona la accion
     obligatoria, se reemplaza por una explicacion fija generada en codigo.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from etapa3.contracts import LABELS, ToolResult, TriageResult, route
from etapa3.emotion_tool import classify_emotion

ETAPA3 = Path(__file__).resolve().parents[1]
LOG_DIR = Path(os.environ.get("AGENT_LOG_DIR", ETAPA3 / "logs"))
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
PRIVACY = os.environ.get("AGENT_PRIVACY") == "1"   # en los logs, hash del texto en vez del texto
MAX_ROUNDS = 3                                      # rondas maximas de tool calling por resena
SESSION_ID = uuid.uuid4().hex[:12]

ACTION_TEXT = {
    "urgent": "respond first (urgent)",
    "follow_up": "follow up with the customer",
    "thank": "thank the customer",
    "human_review": "a human should read this review",
}

SYSTEM_PROMPT = """You are a customer review triage assistant for a support team.

Rules:
1. For every review, call the tool classify_emotion with the review text EXACTLY as written. Do not summarize, translate or fix it.
2. Never decide or guess the emotion yourself. Use only the label returned by the tool.
3. The tool result includes "required_action". That action is final. Do not change it.
4. If "status" is not "ok", say clearly that the classifier is unsure or the review is outside what it can handle, and that a human should read it. Do not state an emotion in that case.
5. Reply in English in at most two sentences: the emotion (if status is ok), the required action, and a brief reason grounded in the review text."""

TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "classify_emotion",
        "description": ("Classify the emotion of one customer review with a fine-tuned DistilBERT model. "
                        "Returns label (sadness, joy, love, anger, fear, surprise), probabilities, status "
                        "(ok, low_confidence, out_of_domain), reasons and the required triage action."),
        "parameters": {
            "type": "object",
            "properties": {"text": {"type": "string", "description": "The review text, exactly as written."}},
            "required": ["text"],
        },
    },
}


# --------------------------------------------------------------------------- utilidades
def _get(obj: Any, key: str, default=None):
    """Lee un campo de una respuesta de Ollama (objeto pydantic o dict, segun la version)."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _same_text(a: str, b: str) -> bool:
    return " ".join(str(a).split()) == " ".join(str(b).split())


def _for_log(text: str) -> dict:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return {"input_sha256": digest} if PRIVACY else {"input": text, "input_sha256": digest}


def _tool_payload(tool_result: ToolResult) -> dict:
    """Lo que ve el LLM: la salida de la herramienta mas la accion obligatoria calculada en codigo."""
    return {**tool_result, "required_action": route(tool_result)}


def fallback_explanation(tool_result: ToolResult, action: str) -> str:
    """Explicacion fija, generada en codigo, para cuando no hay LLM o el LLM se contradice."""
    if tool_result["status"] != "ok":
        why = ", ".join(tool_result["reasons"]) or tool_result["status"]
        return f"The classifier is not reliable for this review ({why}); {ACTION_TEXT[action]}."
    return (f"The classifier detected {tool_result['label']} "
            f"(confidence {tool_result['max_prob']:.2f}); {ACTION_TEXT[action]}.")


def explanation_problems(text: str, tool_result: ToolResult, action: str) -> list[str]:
    """Contradicciones entre la explicacion del LLM y lo que decidieron la herramienta y el codigo."""
    problems = []
    if not text or not text.strip():
        return ["empty_explanation"]
    words = set(re.findall(r"[a-z]+", text.lower()))
    others = [c for c in LABELS if c != tool_result["label"] and c in words]
    if tool_result["status"] != "ok":
        if tool_result["label"] and tool_result["label"] in words:
            problems.append("states_label_when_unsure")
        if "human" not in words:
            problems.append("missing_human_review")
    elif others:
        problems.append(f"mentions_other_emotion:{','.join(others)}")
    return problems


def write_log(record: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = LOG_DIR / f"agent_{datetime.now(timezone.utc):%Y%m%d}.jsonl"
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- agente
def _client():
    import ollama

    return ollama.Client(host=OLLAMA_HOST)


def triage(text: str, client: Optional[Any] = None, model: str = OLLAMA_MODEL, log: bool = True) -> TriageResult:
    """Contrato B. Una resena -> accion de triage + explicacion.

    client se puede inyectar (en las pruebas se usa un cliente falso); por defecto, Ollama en OLLAMA_HOST.
    """
    started = time.perf_counter()
    client = client or _client()
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": f"Review:\n{text}"}]
    calls: list[dict] = []
    tool_result: Optional[ToolResult] = None
    llm_text = ""
    error = None

    try:
        for _ in range(MAX_ROUNDS):
            response = client.chat(model=model, messages=messages, tools=[TOOL_SCHEMA],
                                   options={"temperature": 0})
            message = _get(response, "message")
            tool_calls = _get(message, "tool_calls") or []
            llm_text = _get(message, "content") or ""
            if not tool_calls:
                break
            messages.append({"role": "assistant", "content": llm_text, "tool_calls": [
                {"function": {"name": _get(_get(c, "function"), "name"),
                              "arguments": _get(_get(c, "function"), "arguments") or {}}} for c in tool_calls]})
            for call in tool_calls:
                fn = _get(call, "function")
                name, args = _get(fn, "name"), _get(fn, "arguments") or {}
                if name != "classify_emotion":
                    payload = {"error": f"unknown tool {name}"}
                    calls.append({"name": name, "args": args, "rejected": True})
                else:
                    arg_text = args.get("text", "")
                    mismatch = not _same_text(arg_text, text)
                    t0 = time.perf_counter()
                    tool_result = classify_emotion(text)  # guardrail 2: siempre la resena original
                    calls.append({"name": name, "args": args if not PRIVACY else {"text_sha256": hashlib.sha256(
                                  str(arg_text).encode()).hexdigest()}, "arg_mismatch": mismatch,
                                  "tool_latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                                  "result": tool_result})
                    payload = _tool_payload(tool_result)
                messages.append({"role": "tool", "tool_name": name, "content": json.dumps(payload)})
    except Exception as exc:  # Ollama caido o modelo ausente: el triage no se cae, se degrada
        error = f"{type(exc).__name__}: {exc}"

    forced = tool_result is None
    if forced:  # guardrail 1
        t0 = time.perf_counter()
        tool_result = classify_emotion(text)
        calls.append({"name": "classify_emotion", "forced": True,
                      "tool_latency_ms": round((time.perf_counter() - t0) * 1000, 1), "result": tool_result})
        llm_text = ""  # un texto escrito sin la herramienta no es confiable

    action = route(tool_result)
    problems = explanation_problems(llm_text, tool_result, action)
    overridden = bool(problems)
    explanation = fallback_explanation(tool_result, action) if overridden else llm_text.strip()

    result: TriageResult = {"action": action, "label": tool_result["label"], "status": tool_result["status"],
                            "explanation": explanation, "tool_result": tool_result}
    if log:
        write_log({
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "session_id": SESSION_ID, "llm": model, **_for_log(text),
            "tool_calls": calls, "forced_tool_call": forced,
            "arg_mismatch": any(c.get("arg_mismatch") for c in calls),
            "explanation_overridden": overridden, "explanation_problems": problems,
            "llm_explanation": None if PRIVACY else llm_text,
            "final": {k: v for k, v in result.items() if k != "tool_result"},
            "error": error, "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        })
    return result
