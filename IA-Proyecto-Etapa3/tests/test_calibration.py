"""Pruebas del cálculo selectivo de umbral; no cargan el modelo."""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np

ETAPA3 = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "calibrate_threshold", ETAPA3 / "scripts" / "calibrate_threshold.py"
)
calibration = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(calibration)


class TestRiskCoverage(unittest.TestCase):
    def test_selects_maximum_coverage_within_routing_risk_limit(self):
        curve = calibration.risk_coverage_curve(
            np.array([0.95, 0.90, 0.80, 0.70]),
            ["anger", "anger", "joy", "joy"],
            ["anger", "joy", "joy", "anger"],
        )
        selected = calibration.choose_threshold(curve, 0.01)
        self.assertEqual(selected["threshold"], 0.95)
        self.assertEqual(selected["n_accepted"], 1)
        self.assertEqual(selected["routing_error_rate"], 0.0)

    def test_same_route_label_error_is_not_routing_error(self):
        curve = calibration.risk_coverage_curve(
            np.array([0.99]),
            ["anger"],
            ["fear"],
        )
        self.assertEqual(curve[0]["routing_error_rate"], 0.0)
        self.assertEqual(curve[0]["label_error_rate"], 1.0)

    def test_rejects_invalid_risk_limit(self):
        with self.assertRaises(calibration.CalibrationError):
            calibration.calibrate(Path("unused"), Path("unused"), 1.0)


if __name__ == "__main__":
    unittest.main()
