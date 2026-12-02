"""Pruebas de la herramienta real. Se saltan si el checkpoint no esta en esta maquina.

    python -m unittest discover -s IA-Proyecto-Etapa3/tests -t IA-Proyecto-Etapa3 -v

Estos casos son de comportamiento (forma, rutas fuera de dominio), no para ajustar umbrales.
"""
from __future__ import annotations

import os
import unittest

from etapa3.contracts import check_tool_result
from etapa3.emotion_tool import REPO, alpha_ratio, load_config, normalize, real_classify_emotion

CKPT = REPO / load_config()["model"]["checkpoint"]


class TestNormalize(unittest.TestCase):
    def test_matches_training_format(self):
        self.assertEqual(normalize("I DON'T like it!!! 😡"), "i dont like it")
        self.assertEqual(normalize("Café was great, see https://x.com/a"), "cafe was great see")
        self.assertEqual(normalize("😀😀😀"), "")

    def test_alpha_ratio(self):
        self.assertEqual(alpha_ratio("😀😀😀"), 0.0)
        self.assertGreater(alpha_ratio("5 stars!!! Great"), 0.5)


@unittest.skipUnless(CKPT.exists(), "falta el checkpoint de DistilBERT")
class TestRealTool(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.pop("EMOTION_TOOL_STUB", None)

    def check(self, text, status, reason=None):
        r = real_classify_emotion(text)
        check_tool_result(r)
        self.assertEqual(r["status"], status, r)
        if reason:
            self.assertIn(reason, r["reasons"])
        return r

    def test_empty(self):
        self.check("   ", "out_of_domain", "empty")

    def test_emojis_only(self):
        self.check("😀😀😀 !!!", "out_of_domain", "non_alphabetic")

    def test_spanish(self):
        self.check("El producto llegó roto y nadie me responde", "out_of_domain", "non_english")

    def test_too_long(self):
        self.check("i waited so long for this order " * 30, "out_of_domain", "too_long")

    def test_truncated_still_classified(self):
        r = real_classify_emotion("i feel so angry that my order never arrived and nobody answers " * 8)  # unos 98 tokens: > 64 y < 128
        check_tool_result(r)
        self.assertIn("truncated", r["reasons"])
        self.assertIsNotNone(r["label"])

    def test_clear_english(self):
        r = self.check("I feel so angry, my order never arrived and nobody answers!", "ok")
        self.assertEqual(r["label"], "anger")


if __name__ == "__main__":
    unittest.main()
