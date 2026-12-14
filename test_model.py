import subprocess
import sys
import tempfile
from pathlib import Path
import unittest

from trainer import train_model


class RegressionTests(unittest.TestCase):
    def test_empty_input(self):
        with self.assertRaises(ValueError):
            train_model([])

    def test_slope_in_original_units(self):
        rows = [dict(mileage=x, price=8000 - 0.02*x) for x in (0, 100000, 200000)]
        intercept, slope, cost = train_model(rows, 0.1, 1000)
        self.assertAlmostEqual(intercept, 8000)
        self.assertAlmostEqual(slope, -0.02)
        self.assertLess(cost[-1], cost[0])

    def test_zero_mileage(self):
        rows = [dict(mileage=0, price=x) for x in (100, 300)]
        intercept, slope, _ = train_model(rows, 0.1, 500)
        self.assertAlmostEqual(intercept, 200)
        self.assertEqual(slope, 0)

    def run_predictor(self, folder, inputs):
        return subprocess.run([sys.executable, Path(__file__).resolve().with_name("guesser.py")],
                              cwd=folder, input=inputs, capture_output=True, text=True)

    def test_missing_and_invalid_models(self):
        with tempfile.TemporaryDirectory() as folder:
            result = self.run_predictor(folder, "50000\nq\n")
            self.assertIn("avant entraînement : 0.00", result.stdout)
            self.assertNotIn("Prix estimé", result.stdout)
            for data in ("{", "{}", '{"theta0": 1, "theta1": "NaN"}'):
                Path(folder, "theta.json").write_text(data)
                result = self.run_predictor(folder, "")
                self.assertEqual(result.returncode, 1)
                self.assertIn("invalide", result.stderr)

    def test_train_save_predict(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "data.csv").write_text("km,price\n0,100\n100,80\n200,60\n")
            subprocess.run([sys.executable, Path(__file__).resolve().with_name("trainer.py")],
                           cwd=folder, check=True, capture_output=True)
            result = self.run_predictor(folder, "nan\ninf\n-1\n100\nq\n")
            self.assertEqual(result.returncode, 0)
            self.assertEqual(result.stdout.count("Prix estimé"), 1)
            self.assertIn("Prix estimé : 80.00", result.stdout)
