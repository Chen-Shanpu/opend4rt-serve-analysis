"""Validate the documented stage order and every script path without importing OpenGL."""

import unittest
from pathlib import Path
from workflow import ROOT, pipeline, stages_between


class WorkflowTests(unittest.TestCase):
    def test_every_stage_has_a_script(self):
        for case in ("single", "dual"):
            base = ROOT / "pipelines" / case
            for stage, commands in pipeline(
                case, Path("vendor/Open-d4rt"), "cuda:0"
            ).items():
                self.assertTrue(commands, stage)
                for cmd in commands:
                    script = (base / cmd[0]).resolve()
                    self.assertTrue(script.is_relative_to(ROOT))
                    self.assertTrue(
                        script.is_file(), f"{case}/{stage} missing {script.name}"
                    )

    def test_cpu_only_slice(self):
        plan = pipeline("single", Path("."), "cuda:0")
        self.assertEqual(stages_between(plan, last="measure"), ["prepare", "measure"])
        self.assertEqual(stages_between(plan, "render", "render"), ["render"])
        with self.assertRaises(ValueError):
            stages_between(plan, "render", "measure")

    def test_two_camera_registration_precedes_dynamic_inference(self):
        plan = pipeline("dual", Path("a path with spaces"), "cuda:1")
        self.assertEqual(
            stages_between(plan, "static", "dynamic"), ["static", "register", "dynamic"]
        )
        for stage in ["static", "dynamic"]:
            verify, infer = plan[stage]
            self.assertTrue(verify[0].endswith("verify_model.py"))
            self.assertEqual(infer[infer.index("--repo") + 1], verify[1])
            self.assertEqual(infer[infer.index("--device") + 1], "cuda:1")
        for camera in "ab":
            spec = (
                ROOT / "pipelines" / "dual" / "measurements" / f"queries_{camera}.json"
            )
            self.assertTrue(spec.is_file())


if __name__ == "__main__":
    unittest.main()
