"""Controlled motions complement the photographic checks. These are NOT webcam accuracy scores."""

import math
import unittest

import numpy as np

from test_canonical_human import HumanPose, fixture, pos, roles


def gestures(kind, phase):
    a = math.sin(math.pi * phase) ** 2
    if kind in ("both_arms", "upper_only"):
        sides = (("left", -1), ("right", 1)) if kind == "both_arms" else (("left", -1),)
        return {k + "_upper_arm": (0, 0, sign * 2.35 * a) for k, sign in sides}
    if kind == "cross":
        return {
            k + role: v
            for k, s in (("left_", 1), ("right_", -1))
            for role, v in (
                ("upper_arm", (-0.47 * a, s * 1.24 * a, -s * 0.07 * a)),
                ("lower_arm", (0, s * (0.17 + 1.93 * a), 0)),
            )
        }
    if kind == "turn":
        return {"hips": (0, 1.39 * a, 0), "chest": (0, 0.13 * a, 0)}
    if kind == "lean":
        b = math.sin(2 * math.pi * phase)
        return {
            "spine": (0, 0, 0.33 * b),
            "chest": (0, 0, 0.22 * b),
            "neck": (0, 0, -0.08 * b),
        }
    if kind == "march":
        q = math.sin(2 * math.pi * phase)
        return {
            side + role: (angle * max(0, sign * q), 0, 0)
            for side, sign in (("left_", 1), ("right_", -1))
            for role, angle in (("upper_leg", -0.86), ("lower_leg", 1.65))
        }
    raise ValueError(kind)


class MotionSequenceTests(unittest.TestCase):
    def test_moving_or_cut_off_limbs_do_not_freeze_or_change_side(self):
        for kind in ("both_arms", "upper_only", "cross", "turn", "lean", "march"):
            with self.subTest(kind=kind):
                est = HumanPose()
                frames = []
                for i in range(47):
                    phase = max(0, min(1, (i - 6) / 36))
                    o, _, _ = fixture(i, angles=gestures(kind, phase), noise=0.2)
                    if kind == "upper_only":
                        for k in list(o["points"]):
                            if any(
                                part in k
                                for part in ("hip", "knee", "ankle", "toe", "heel")
                            ):
                                del o["points"][k]
                    f = est.solve(o)
                    self.assertEqual(f["solve_state"], "tracked")
                    frames.append(f)

                def body(role, index):
                    return pos(frames[index], role) - pos(frames[index], "hips")

                if kind in ("both_arms", "upper_only"):
                    self.assertGreater(
                        (body("left_hand", 24) - body("left_hand", 6))[1], 0.85
                    )
                    right_dy = (body("right_hand", 24) - body("right_hand", 6))[1]
                    if kind == "both_arms":
                        self.assertGreater(right_dy, 0.85)
                    else:
                        self.assertLess(abs(right_dy), 0.05)
                        self.assertTrue(
                            all(
                                roles(f)["left_foot"]["tracking_state"] == "inferred"
                                for f in frames
                            )
                        )
                        self.assertFalse(
                            any(
                                f["left_foot_contact"] or f["right_foot_contact"]
                                for f in frames
                            )
                        )
                elif kind == "cross":
                    # The left wrist begins left of the right wrist and passes in front/across it.
                    self.assertLess(
                        body("left_hand", 6)[0], body("right_hand", 6)[0] - 0.4
                    )
                    self.assertGreater(
                        body("left_hand", 24)[0], body("right_hand", 24)[0] + 0.035
                    )
                elif kind == "turn":
                    span = body("left_upper_arm", 24) - body("right_upper_arm", 24)
                    self.assertGreater(span[2], 0.30)
                    self.assertLess(abs(span[0]), 0.085)
                elif kind == "lean":
                    sides = [body("head", i)[0] for i in (15, 33)]
                    self.assertGreater(max(sides), 0.17)
                    self.assertLess(min(sides), -0.17)
                elif kind == "march":
                    for i, lifted, planted in (
                        (15, "left", "right"),
                        (33, "right", "left"),
                    ):
                        self.assertGreater(
                            body(lifted + "_foot", i)[1]
                            - body(planted + "_foot", i)[1],
                            0.19,
                        )
                        self.assertFalse(frames[i][lifted + "_foot_contact"])
                        self.assertTrue(frames[i][planted + "_foot_contact"])

    def test_same_image_roundtrip_at_machine_precision_is_not_new_motion(self):
        # Affine / inverse-affine rounds otherwise identical pixel coordinates
        # differently with variable capture cadence. This is not sensor noise.
        from copy import deepcopy
        from pathlib import Path
        import json

        est = HumanPose()
        sample = (
            Path(__file__).resolve().parents[2]
            / "PoseReplay"
            / "samples"
            / "real-observations.jsonl"
        )
        with sample.open(encoding="utf-8") as records:
            raw = json.loads(next(records))
        first = est.solve(dict(raw, timestamp_ns="0"))
        for i in range(1, 12):
            o = deepcopy(raw)
            o["timestamp_ns"] = str(round(1e9 * i / 30))
            epsilon = (1 if i % 2 else -1) * 2.0e-12
            for point in o["points"].values():
                point["pixel"][0] += epsilon
                point["pixel"][1] -= epsilon
            frame = est.solve(o)
            for j, base in zip(frame["joints"], first["joints"]):
                np.testing.assert_allclose(
                    j["position"], base["position"], rtol=0, atol=1e-9
                )

    def test_reach_along_camera_ray_keeps_trustworthy_relative_depth(self):
        # Independently prepared bone angles move the wrist 31 cm toward a pinhole
        # camera while its image location barely moves. A 2-D-only freeze fails.
        anchors = np.array(
            [
                (-0.059, 0.222, 0.059, 2.346),
                (-0.171, 0.227, 0.060, 2.206),
                (-0.275, 0.235, 0.061, 2.058),
                (-0.376, 0.245, 0.063, 1.900),
                (-0.476, 0.257, 0.066, 1.729),
                (-0.580, 0.271, 0.069, 1.545),
                (-0.689, 0.288, 0.073, 1.339),
                (-0.812, 0.308, 0.077, 1.100),
                (-0.960, 0.335, 0.083, 0.800),
            ]
        )
        est = HumanPose()
        pixels, z = [], []
        for i in range(37):
            a = [np.interp(i / 36 * 8, np.arange(9), col) for col in anchors.T]
            o, _, _ = fixture(
                i,
                angles={"left_upper_arm": a[:3], "left_lower_arm": (0, a[3], 0)},
                noise=0.17,
            )
            f = est.solve(o)
            pixels.append(o["points"]["left_wrist"]["pixel"])
            z.append((pos(f, "left_hand") - pos(f, "hips"))[2])
        self.assertLess(max(np.ptp(pixels, axis=0)), 1.1)
        self.assertAlmostEqual(z[-1] - z[0], 0.31, delta=0.04)


if __name__ == "__main__":
    unittest.main()
