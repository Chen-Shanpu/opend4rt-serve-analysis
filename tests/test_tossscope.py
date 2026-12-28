import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.replay import ROOT, replay


class TossScopeTest(unittest.TestCase):
    def test_demo(self):
        data = replay()
        errors = [row[-1] for row in data]
        self.assertEqual(len({row[1] for row in data}), 5)
        self.assertEqual(sum((a > 30) == (b > 30) for _, _, a, b, _ in data), 5)
        self.assertAlmostEqual(np.mean(errors), 0.577344520601463, places=6)
        self.assertAlmostEqual(max(errors), 0.9806721344181959, places=6)

    def test_refit_from_queries(self):
        analysis = ROOT / "Serve3D/analysis"
        expected = json.loads((analysis / "predictions.json").read_text(encoding="utf-8"))["cases"]
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "refit.json"
            subprocess.run([sys.executable, "-B", str(analysis / "infer.py"), "--all", "--out", str(output)],
                           check=True, stdout=subprocess.DEVNULL)
            computed = json.loads(output.read_text(encoding="utf-8"))["cases"]
        self.assertEqual(len(computed), 9)
        self.assertEqual(computed.keys(), expected.keys())
        for case, row in computed.items():
            ref = expected[case]
            self.assertAlmostEqual(row["nominal"]["theta_deg"], ref["nominal"]["theta_deg"],
                                   delta=0.001, msg=case)
            for key in "TVJ":
                self.assertEqual(row[key]["cross"], ref[key]["cross"], case)
                for field in ("lo_deg", "hi_deg"):
                    self.assertAlmostEqual(row[key][field], ref[key][field], delta=0.001, msg=case)

