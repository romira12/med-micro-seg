import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class StreamlitAppSmokeTests(unittest.TestCase):
    def test_app_renders_tabs_and_runs_single_model_inference(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        at = AppTest.from_file(str(app_path), default_timeout=30)
        at.run()
        self.assertEqual(len(at.exception), 0, f"Initial render exceptions: {at.exception}")
        run_buttons = [b for b in at.button if "运行分割推理" in b.label]
        self.assertEqual(len(run_buttons), 1)
        run_buttons[0].click().run()
        self.assertEqual(len(at.exception), 0, f"Inference exceptions: {at.exception}")
        # Strictly the 5 course-required standard metrics: Dice, IoU, Precision, Recall, HD95
        self.assertEqual(len(at.metric), 5)


if __name__ == "__main__":
    unittest.main()
