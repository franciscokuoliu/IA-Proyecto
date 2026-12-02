"""Pruebas de los guardrails del agente con un LLM falso (no hace falta Ollama).

Cada prueba simula un LLM que se porta mal y verifica que el codigo lo corrige.
Usan el stub de la herramienta para no depender del checkpoint.
"""
from __future__ import annotations

import os
import tempfile
import unittest

from etapa3 import agent
from etapa3.agent import triage
from etapa3.contracts import check_triage_result


class FakeLLM:
    """Responde con un guion fijo: una lista de mensajes, uno por llamada a chat()."""

    def __init__(self, script):
        self.script = list(script)
        self.seen = []

    def chat(self, model, messages, tools, options):
        self.seen.append(list(messages))
        return {"message": self.script.pop(0)}


def call(text):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"function": {"name": "classify_emotion", "arguments": {"text": text}}}]}


def reply(text):
    return {"role": "assistant", "content": text}


class TestGuardrails(unittest.TestCase):
    def setUp(self):  # stub y logs temporales solo durante cada prueba
        self._env = os.environ.get("EMOTION_TOOL_STUB")
        os.environ["EMOTION_TOOL_STUB"] = "1"
        self._log_dir, agent.LOG_DIR = agent.LOG_DIR, __import__("pathlib").Path(tempfile.mkdtemp())

    def tearDown(self):
        agent.LOG_DIR = self._log_dir
        if self._env is None:
            os.environ.pop("EMOTION_TOOL_STUB", None)
        else:
            os.environ["EMOTION_TOOL_STUB"] = self._env

    def test_happy_path_keeps_llm_explanation(self):
        review = "I am furious, worst service ever"
        llm = FakeLLM([call(review), reply("The customer shows anger about the service; respond first.")])
        r = triage(review, client=llm)
        check_triage_result(r)
        self.assertEqual((r["label"], r["action"]), ("anger", "urgent"))
        self.assertIn("respond first", r["explanation"])
        self.assertIn("required_action", llm.seen[1][-1]["content"])  # el LLM recibio la accion

    def test_llm_skips_tool(self):
        review = "I am furious, worst service ever"
        r = triage(review, client=FakeLLM([reply("This customer is clearly happy!")]))
        check_triage_result(r)
        self.assertEqual(r["action"], "urgent")
        self.assertNotIn("happy", r["explanation"])

    def test_llm_rewrites_review(self):
        review = "I am furious, worst service ever"
        llm = FakeLLM([call("I love this store"), reply("Anger detected; respond first.")])
        r = triage(review, client=llm)
        check_triage_result(r)
        self.assertEqual(r["label"], "anger")  # se clasifico la resena original, no la del LLM

    def test_llm_contradicts_label(self):
        review = "I am furious, worst service ever"
        r = triage(review, client=FakeLLM([call(review), reply("The customer feels joy.")]))
        check_triage_result(r)
        self.assertNotIn("joy", r["explanation"])
        self.assertIn("anger", r["explanation"])

    def test_unsure_must_go_to_human(self):
        review = "asdf qwer"  # el stub devuelve low_confidence
        r = triage(review, client=FakeLLM([call(review), reply("The customer feels sadness.")]))
        check_triage_result(r)
        self.assertEqual(r["action"], "human_review")
        self.assertIn("human", r["explanation"])

    def test_ollama_down(self):
        class Down:
            def chat(self, **kwargs):
                raise ConnectionError("ollama no responde")
        r = triage("I am furious, worst service ever", client=Down())
        check_triage_result(r)
        self.assertEqual(r["action"], "urgent")


if __name__ == "__main__":
    unittest.main()
