"""Pruebas de los contratos. Correr desde la raiz del repo:

    EMOTION_TOOL_STUB=1 python -m unittest discover -s IA-Proyecto-Etapa3/tests -t IA-Proyecto-Etapa3

Con el stub verifican la forma; cuando la herramienta real exista, correr sin EMOTION_TOOL_STUB.
"""
from __future__ import annotations

import unittest

from etapa3.agent import triage
from etapa3.contracts import LABELS, check_tool_result, check_triage_result, route
from etapa3.emotion_tool import classify_emotion

SAMPLES = [
    "I am so angry, my order arrived broken",
    "I love this store",
    "",
    "   ",
    "asdf qwer",
    "😀😀😀",
    "Esta tienda es terrible",
    "word " * 500,
]


class NoToolLLM:
    """LLM falso que nunca llama a la herramienta: fuerza el guardrail 1 y no necesita Ollama."""

    def chat(self, **kwargs):
        return {"message": {"role": "assistant", "content": "ok"}}


class TestContracts(unittest.TestCase):
    def test_labels_match_etapa2(self):
        self.assertEqual(LABELS, ("sadness", "joy", "love", "anger", "fear", "surprise"))

    def test_tool_contract(self):
        for text in SAMPLES:
            with self.subTest(text=text[:30]):
                check_tool_result(classify_emotion(text))

    def test_triage_contract(self):
        for text in SAMPLES:
            with self.subTest(text=text[:30]):
                check_triage_result(triage(text, client=NoToolLLM(), log=False))

    def test_guardrail_routes_unsure_to_human(self):
        for status in ("low_confidence", "out_of_domain"):
            r = {"label": "anger", "probabilities": {}, "max_prob": 0.0, "entropy": 0.0,
                 "status": status, "reasons": []}
            self.assertEqual(route(r), "human_review")


if __name__ == "__main__":
    unittest.main()
