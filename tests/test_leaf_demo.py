import json
import unittest

from streamlit.testing.v1 import AppTest

from src.leaf_disease import ROOT, predict


class DiseaseDemoTests(unittest.TestCase):
    def test_published_predictions(self):
        directory = ROOT / "assets/leaf-demo"
        records = json.loads((directory / "examples.json").read_text())
        self.assertEqual(len({record["label"] for record in records}), 4)
        for record in records:
            with self.subTest(image=record["image"]):
                label, score = predict(directory / record["image"])
                self.assertEqual(label, record["prediction"])
                self.assertAlmostEqual(score, record["score"], delta=0.001)

    def test_example_without_upload(self):
        app = AppTest.from_file(str(ROOT / "leaf_app.py")).run(timeout=90)
        self.assertFalse(app.exception)
        app.radio[0].set_value("نمونه‌های آزمون").run(timeout=90)
        self.assertFalse(app.exception)
        self.assertTrue(app.metric)
