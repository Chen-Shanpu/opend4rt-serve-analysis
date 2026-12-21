"""数值回归、留出隔离和假设检验，均可在 CPU 上离线运行。"""

import unittest

import numpy as np

from examples.replay import chord, dual, load_case, single


class ReplayTests(unittest.TestCase):
    def test_chord_uses_both_horizontal_axes(self):
        self.assertAlmostEqual(chord([0, 0, 1], [3, 4, 6])["angle_deg"], 45)
        self.assertAlmostEqual(chord([2, 1, 0], [2, 1, 1])["angle_deg"], 0)
        with self.assertRaises(ValueError):
            chord([0, 0, 0], [1, 1, 0])

    def test_single_measurements(self):
        result = single(load_case("single"))
        self.assertEqual(f"{result['angle_deg']:.2f}", "28.16")
        np.testing.assert_allclose(
            [
                result[k]
                for k in (
                    "release_step",
                    "peak_step",
                    "horizontal_m",
                    "rise_m",
                    "train_px",
                    "holdout_px",
                )
            ],
            [-0.007501, 6.778491, 0.190063, 0.355053, 0.588841, 0.307800],
            atol=0.0001,
        )

    def test_single_held_vertical_position_is_excluded(self):
        data = load_case("single")
        reference = single(data)
        data["ball_uv"]["105"][1] += 10
        shifted = single(data)
        self.assertAlmostEqual(reference["angle_deg"], shifted["angle_deg"])
        self.assertGreater(shifted["holdout_px"], 6)

    def test_palm_measurement_affects_release(self):
        data = load_case("single")
        reference = single(data)
        data["palm_v"]["98"] = [y + 1 for y in data["palm_v"]["98"]]
        shifted = single(data)
        self.assertGreater(
            abs(shifted["release_step"] - reference["release_step"]), 0.01
        )
        self.assertGreater(abs(shifted["angle_deg"] - reference["angle_deg"]), 0.01)

    def test_dual_measurements(self):
        result = dual(load_case("dual"))
        self.assertEqual(f"{result['angle_deg']:.2f}", "23.50")
        self.assertEqual(result["crop"], "ball192")
        np.testing.assert_allclose(
            [
                result[k]
                for k in (
                    "horizontal_m",
                    "rise_m",
                    "gap_steps",
                    "interval_s",
                    "train_px",
                    "holdout_px",
                    "loo_px",
                    "near_error_px",
                )
            ],
            [
                0.267128,
                0.614385,
                4.327000,
                0.039616,
                0.523145,
                0.932782,
                0.596753,
                21.075067,
            ],
            atol=0.001,
        )

    def test_dual_held_observations_are_excluded(self):
        data = load_case("dual")
        reference = dual(data)
        data["ball_uv"][-1][0] -= 12
        data["raw_xyz"]["ball192"][-1][2] += 1.0
        shifted = dual(data)
        self.assertAlmostEqual(reference["angle_deg"], shifted["angle_deg"])
        self.assertGreater(shifted["holdout_px"], 6)

    def test_ambiguous_depth_crops_do_not_silently_pick_one(self):
        data = load_case("dual")
        data["raw_xyz"]["duplicate"] = data["raw_xyz"]["ball192"]
        with self.assertRaisesRegex(ValueError, "深度曲率"):
            dual(data)


if __name__ == "__main__":
    unittest.main()
