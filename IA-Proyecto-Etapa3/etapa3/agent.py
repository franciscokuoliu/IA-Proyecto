"""Agente de triage de resenas: LLM en Ollama que llama a classify_emotion por tool calling.

Responsable: Dani (Fase 2).

triage(text) ya cumple el Contrato B usando la herramienta y la regla de ruteo, pero con una
explicacion fija en lugar del LLM. Asi Fran puede escribir la validacion desde hoy.
"""
from __future__ import annotations

import os

from etapa3.contracts import TriageResult, route
from etapa3.emotion_tool import classify_emotion

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")

# TODO (Dani): prompt de sistema. Reglas minimas (HANDOFF seccion 5, Fase 2):
#   - siempre llamar a la herramienta para cualquier juicio de emocion;
#   - nunca inventar ni cambiar la etiqueta;
#   - si status != "ok", decirlo y mandar a un humano;
#   - explicar brevemente la decision de triage.
SYSTEM_PROMPT = ""


def triage(text: str) -> TriageResult:
    """Contrato B. TODO (Dani): reemplazar la explicacion fija por el bucle de Ollama con tool calling.

    Lo que NO debe cambiar: la etiqueta sale de la herramienta y la accion sale de route()
    (guardrail en codigo). El LLM solo redacta la explicacion.
    TODO (Dani): registrar cada llamada en logs/ (JSONL) con timestamp, sesion, entrada o su hash,
    argumentos y salida de la herramienta, respuesta final y latencia.
    """
    tool_result = classify_emotion(text)
    action = route(tool_result)
    explanation = f"[stub] Herramienta: {tool_result['label']} ({tool_result['status']}). Accion: {action}."
    return {"action": action, "label": tool_result["label"], "status": tool_result["status"],
            "explanation": explanation, "tool_result": tool_result}
