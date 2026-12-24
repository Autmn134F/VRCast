"""Public live/offline estimator contracts; no model download or camera required.

Together with the real detector/pose replay, these isolate geometry and timing
from model errors. Round trips use a separate camera with a noncentral principal
point and known root translations, joint angles, visibility and scale changes.
"""

import math
import sys
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from human_pose import HumanPose, OfflinePose, calibrate_proportions
from human_skeleton import Skeleton


def rotations(x, rig, name, v):
    for j in rig.columns[rig.idx[name]]:
        x[j + 3] = v[rig.axis[j]]


def fixture(
    i,
    t=None,
    angles=None,
    root=(0.0, 0.0, 0.0),
    missing=(),
    no_depth=False,
    h=1.7,
    track=1,
    noise=0.0,
    rig=None,
):
    t = i / 30 if t is None else t
    rig = rig or (RIG if h == 1.7 else Skeleton(h))
    x = rig.rest.copy()
    x[:3] = [0.07 + root[0], rig.neutral_hips + root[1], -0.12 + root[2]]
    for k, v in (angles or {}).items():
        rotations(x, rig, k, v)
    p, r = rig.fk(x)
    xyz = rig.positions(p, r, np.arange(len(rig.markers)))
    cam = np.array([0.13, 1.24, 3.28])
    # Independent pinhole construction (not solver Camera.project()).
    uv = np.array([474 - (a[0] - cam[0]) * 819 / (cam[2] - a[2]) for a in xyz])
    vv = np.array([304 - (a[1] - cam[1]) * 827 / (cam[2] - a[2]) for a in xyz])
    px = np.stack([uv, vv], axis=1) + np.random.default_rng(61 + i).normal(
        0, noise, (len(uv), 2)
    )
    points = {
        n: {
            "pixel": q.tolist(),
            "confidence_xy": 0.93,
            "depth": float(v[2] - x[2]),
            "confidence_z": 0.0 if no_depth else 0.9,
        }
        for n, v, q in zip(rig.markers, xyz, px)
        if n not in missing
    }
    return (
        {
            "track_id": track,
            "frame_id": i,
            "timestamp_ns": str(int(t * 1e9)),
            "input_width": 960,
            "input_height": 640,
            "camera": {"fx": 819.0, "fy": 827.0, "cx": 474.0, "cy": 304.0},
            "points": points,
        },
        p,
        r,
    )


RIG = Skeleton(1.7)


def roles(f):
    return {j["role"]: j for j in f["joints"]}


def pos(f, n):
    return np.array(roles(f)[n]["position"])


def rot_matrix(j):
    x, y, z, w = j["rotation"]
    return np.array(
        (
            (1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w),
            (2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w),
            (2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y),
        )
    )


class CanonicalHumanTests(unittest.TestCase):
    def test_analytic_fk_jacobian_and_t_pose_wire(self):
        ri = RIG
        x = ri.rest.copy()
        rotations(x, ri, "hips", (0.31, -0.28, 0.15))
        rotations(x, ri, "left_upper_arm", (0.24, 0.18, -0.42))
        rotations(x, ri, "chest", (-0.22, 0.34, 0.11))
        ids = np.arange(len(ri.markers))
        p, r, a = ri.fk(x, True)
        pts = ri.positions(p, r, ids)
        J = ri.jac(pts, ri.bind[ids], p, a)
        for j in range(0, len(x), 3):
            y = x.copy()
            y[j] += 1e-6
            pp, rr = ri.fk(y)
            actual = (ri.positions(pp, rr, ids) - pts) * 1e6
            np.testing.assert_allclose(actual, J[:, :, j], atol=2e-6)
        f = HumanPose().solve(
            fixture(
                0, angles={"hips": (0.2, 0.5, 0.1), "left_upper_arm": (0.4, 0.0, -0.75)}
            )[0]
        )
        js = roles(f)
        for b, par in enumerate(ri.parent):
            if par < 0:
                continue
            ancestor = js[ri.names[par]]
            expected = (
                np.array(ancestor["position"]) + rot_matrix(ancestor) @ ri.offset[b]
            )
            np.testing.assert_allclose(js[ri.names[b]]["position"], expected, atol=1e-7)
        self.assertEqual(f["version"], 5)
        self.assertEqual(len(js), 21)

    def test_nothing_and_unilateral_occlusion_do_not_invent_measurements(self):
        s = HumanPose()
        empty = fixture(0, track=-1)[0]
        empty["points"] = {}
        self.assertFalse(s.solve(empty)["skeleton_ok"])
        one = fixture(1)[0]
        one["points"] = {"right_wrist": one["points"]["right_wrist"]}
        self.assertFalse(s.solve(one)["skeleton_ok"])
        removed = {
            k
            for k in RIG.markers
            if any(a in k for a in ("hip", "knee", "ankle", "toe", "heel"))
        }
        removed.add("left_elbow")
        obs = fixture(2, missing=removed, no_depth=True)[0]
        original = deepcopy(obs)
        f = s.solve(obs)
        self.assertEqual(obs, original)
        self.assertTrue(f["skeleton_ok"])
        self.assertEqual(roles(f)["left_lower_arm"]["tracking_state"], "inferred")
        self.assertEqual(roles(f)["right_lower_arm"]["tracking_state"], "observed")
        self.assertEqual(roles(f)["right_lower_leg"]["tracking_state"], "inferred")
        self.assertFalse(f["left_foot_contact"] or f["right_foot_contact"])
        lost = fixture(3, track=-1)[0]
        lost["points"] = {}
        held = s.solve(lost)
        self.assertTrue(held["skeleton_ok"])
        self.assertEqual(held["track_id"], 1)
        self.assertTrue(all(j["tracking_state"] == "inferred" for j in held["joints"]))
        self.assertFalse(s.solve(dict(lost, timestamp_ns="1000000000"))["skeleton_ok"])
        reacq = s.solve(dict(obs, timestamp_ns="1100000000", track_id=2))
        self.assertEqual(reacq["track_id"], 2)
        np.testing.assert_allclose(pos(reacq, "hips")[[0, 2]], 0.0, atol=1e-9)

    def test_static_repeated_observation_acquisition_and_after_a_reach(self):
        s = HumanPose()
        first = None
        for i in range(12):
            fr = fixture(i)[0]
            f = s.solve(fr)
            if first is None:
                first = f
            np.testing.assert_allclose(
                [j["position"] for j in f["joints"]],
                [j["position"] for j in first["joints"]],
                atol=1e-8,
            )
        for i in range(12, 28):
            a = {"left_upper_arm": (-1.05 * (i - 11) / 16, 0, 0)}
            obs, p, _ = fixture(i, angles=a)
            end = s.solve(obs)
        truth = p[RIG.idx["left_hand"]] - p[0]
        np.testing.assert_allclose(
            pos(end, "left_hand") - pos(end, "hips"), truth, atol=0.029
        )
        self.assertGreater((pos(end, "left_hand") - pos(first, "left_hand"))[2], 0.32)
        for i in range(28, 55):
            f = s.solve(dict(obs, frame_id=i, timestamp_ns=str(round(i * 1e9 / 30))))
            for j, k in zip(f["joints"], end["joints"]):
                np.testing.assert_allclose(j["position"], k["position"], atol=1e-8)
                self.assertGreater(
                    abs(np.inner(j["rotation"], k["rotation"])), 1 - 1e-10
                )

    def test_bad_depth_never_erases_good_image_and_crossing_is_bounded(self):
        s = HumanPose()
        errors = []
        trace = []
        for i in range(24):
            v = i / 23
            a = {"left_upper_arm": (0, 0, -0.8 * v), "left_lower_arm": (0, 1.2 * v, 0)}
            obs, _p, _r = fixture(i, angles=a, no_depth=True)
            obs["points"]["left_wrist"].update(
                depth=50.0 if i % 2 else float("nan"), confidence_z=1.0
            )
            f = s.solve(obs)
            w = roles(f)["left_hand"]
            self.assertEqual(w["tracking_state"], "observed")
            errors.append(
                np.linalg.norm(
                    np.array(w["pixel"]) - obs["points"]["left_wrist"]["pixel"]
                )
            )
            trace.append(w["pixel"])
        self.assertLess(np.percentile(errors, 95), 5.0)
        self.assertGreater(np.linalg.norm(np.array(trace[-1]) - trace[0]), 35.0)

    def test_crouch_root_plant_and_fixed_proportions(self):
        s = HumanPose()
        frames = []
        soles = []
        lengths = []
        for i in range(35):
            a = 1.12 * max(0, (i - 8) / 26)
            angles = {}
            for side in ("left_", "right_"):
                angles.update(
                    {
                        side + "upper_leg": (-a, 0, 0),
                        side + "lower_leg": (2 * a, 0, 0),
                        side + "foot": (-a, 0, 0),
                    }
                )
            drop = (1 - math.cos(a)) * 0.482 * 1.7
            obs, _, _ = fixture(i, angles=angles, root=(0.0, -drop, 0.0))
            f = s.solve(obs)
            frames.append(f)
            js = roles(f)
            soles.append(pos(f, "left_foot"))
            lengths.append(
                [
                    np.linalg.norm(
                        np.array(js[RIG.names[b]]["position"])
                        - js[RIG.names[p]]["position"]
                    )
                    for b, p in enumerate(RIG.parent)
                    if p >= 0
                ]
            )
        self.assertLess(
            abs((pos(frames[-1], "hips") - pos(frames[0], "hips"))[1] + drop), 0.04
        )
        self.assertTrue(
            frames[-1]["left_foot_contact"] and frames[-1]["right_foot_contact"]
        )
        self.assertLess(np.linalg.norm(np.ptp(soles[7:], axis=0)), 0.022)
        self.assertLess(np.max(np.ptp(lengths, axis=0)), 1e-8)
        self.assertGreater(
            pos(frames[-1], "left_lower_leg")[2] - pos(frames[-1], "left_upper_leg")[2],
            0.27,
        )

    def test_one_foot_releases_while_opposite_foot_supports_and_camera_translation(
        self,
    ):
        s = HumanPose()
        right = []
        for i in range(33):
            a = max(0, min(1.0, (i - 8) / 12))
            obs, _, _ = fixture(
                i,
                angles={
                    "left_upper_leg": (-0.87 * a, 0, 0),
                    "left_lower_leg": (1.76 * a, 0, 0),
                },
            )
            f = s.solve(obs)
            right.append(pos(f, "right_foot"))
        self.assertFalse(f["left_foot_contact"])
        self.assertTrue(f["right_foot_contact"])
        self.assertGreater(pos(f, "left_foot")[1] - pos(f, "right_foot")[1], 0.19)
        self.assertLess(np.max(np.ptp(right[7:], axis=0)), 0.018)
        s = HumanPose()
        fr = []
        for i in range(36):
            fr.append(s.solve(fixture(i, root=(0.2 * i / 35, 0, 0.44 * i / 35))[0]))
        measured = pos(fr[-1], "hips") - pos(fr[0], "hips")
        np.testing.assert_allclose(measured, (0.20, 0, 0.44), atol=0.055)

    def test_orientation_and_camera_resizing_do_not_swap_sides(self):
        s = HumanPose()
        js = None
        for i in range(37):
            a = i / 36
            obs, p, _r = fixture(
                i,
                angles={
                    "hips": (0, 0.79 * a, 0),
                    "spine": (0, 0.17 * a, 0),
                    "chest": (0, 0.36 * a, 0),
                },
            )
            js = roles(s.solve(obs))
        pelvis = rot_matrix(js["hips"])
        chest = rot_matrix(js["chest"])
        self.assertGreater((pelvis @ np.array([0, 0, 1]))[0], 0.57)
        self.assertGreater(abs((pelvis.T @ chest)[0, 2]), 0.29)
        obs1 = fixture(0)[0]
        obs2 = deepcopy(obs1)
        obs2["input_width"] //= 2
        obs2["input_height"] //= 2
        for k in obs2["camera"]:
            obs2["camera"][k] *= 0.5
        for p in obs2["points"].values():
            p["pixel"] = [q * 0.5 for q in p["pixel"]]
        f1 = HumanPose().solve(obs1)
        f2 = HumanPose().solve(obs2)
        np.testing.assert_allclose(
            [j["position"] for j in f1["joints"]],
            [j["position"] for j in f2["joints"]],
            atol=2e-6,
        )

    def test_inverted_roi_and_unilateral_outlier_do_not_teleport_pelvis(self):
        s = HumanPose()
        f0 = s.solve(fixture(0)[0])
        bad = fixture(1, t=0.13)[0]
        for p in bad["points"].values():
            p["pixel"] = [960 - p["pixel"][0], 640 - p["pixel"][1]]
        f = s.solve(bad)
        self.assertEqual(f["solve_state"], "held_outlier")
        np.testing.assert_array_equal(pos(f, "hips"), pos(f0, "hips"))
        recovered = fixture(2, t=0.26)[0]
        recovered["points"]["left_wrist"].update(pixel=[12.0, 12.0], depth=100.0)
        f = s.solve(recovered)
        self.assertEqual(f["solve_state"], "tracked")
        self.assertLess(np.linalg.norm(pos(f, "hips") - pos(f0, "hips")), 0.055)
        self.assertLess(
            np.linalg.norm(pos(f, "right_hand") - pos(f0, "right_hand")), 0.045
        )

    def test_offline_repair_is_two_sided_and_cuts_do_not_join_people(self):
        offline = OfflinePose()
        causal = HumanPose()
        samples = []
        live = []
        raws = []
        targets = []
        for i in range(17):
            sample = fixture(i, angles={"left_upper_arm": (0, 0, -1.18 * i / 16)})
            d = sample[0]
            targets.append(d["points"]["left_wrist"]["pixel"])
            if 6 <= i <= 9:
                del d["points"]["left_wrist"]
            raws.append(deepcopy(d))
            samples.extend(offline.push(d))
            live.append(causal.solve(d))
        samples.extend(offline.finish())
        self.assertEqual([o for o, f in samples], raws)
        self.assertEqual(len(samples), 17)
        i = 8
        est = roles(samples[i][1])["left_hand"]
        self.assertEqual(est["tracking_state"], "inferred")

        def err(j):
            return np.linalg.norm(np.array(j["pixel"]) - targets[i])

        self.assertLess(err(est), err(roles(live[i])["left_hand"]) + 0.2)
        self.assertLess(err(est), 3.5)
        offline = OfflinePose()
        samples = []
        for i in range(16):
            d = fixture(i, track=1 if i < 8 else 2)[0]
            if 5 <= i < 8:
                d["points"].pop("left_wrist")
            if i >= 8:
                d["points"]["left_wrist"]["pixel"] = [120.0, 50.0]
            samples.extend(offline.push(d))
        samples.extend(offline.finish())
        self.assertTrue(all(f["track_id"] == o["track_id"] for o, f in samples))
        self.assertEqual(
            roles(samples[7][1])["left_hand"]["tracking_state"], "inferred"
        )

    def test_bilateral_shape_calibration_precedes_first_offline_fk_and_then_freezes(
        self,
    ):
        custom = Skeleton(
            1.7, {"upper_arm": 1.11, "forearm": 0.90, "thigh": 0.93, "shin": 1.07}
        )
        entries = [
            fixture(i, root=(0, i * 0.00025, 0), rig=custom)[0] for i in range(14)
        ]
        profile = calibrate_proportions(entries)
        self.assertGreater(profile["upper_arm"], 1.04)
        self.assertLess(profile["forearm"], 0.96)
        self.assertLess(profile["thigh"], 0.98)
        self.assertGreater(profile["shin"], 1.025)
        self.assertEqual(calibrate_proportions([entries[0]] * 5), {})
        planner = OfflinePose()
        outputs = []
        for o in entries:
            outputs.extend(planner.push(o))
        outputs.extend(planner.finish())
        length = []
        for _, f in outputs:
            length.append(
                np.linalg.norm(pos(f, "left_upper_arm") - pos(f, "left_lower_arm"))
            )
        self.assertGreater(length[0], RIG.height * 0.178 * 1.04)
        self.assertLess(np.ptp(length), 1e-8)
        # Height stays fixed when redistributing upper/lower leg length.
        ri = planner.solver.rig
        self.assertAlmostEqual(
            -ri.offset[ri.idx["left_lower_leg"], 1] - ri.offset[ri.idx["left_foot"], 1],
            0.482 * 1.7,
        )

    def test_hand_evidence_only_moves_finger_rotations_not_the_body_wrist(self):
        d, p, r = fixture(0)
        other = deepcopy(d)
        w = p[RIG.idx["left_hand"]]
        rot = r[RIG.idx["left_hand"]]
        for name, bias, lengths in (
            ("index", (0.052, 0.014), (0.024, 0.015, 0.011)),
            ("little", (0.045, -0.020), (0.018, 0.012, 0.009)),
        ):
            point = w + rot @ np.array([-bias[0] * 1.7, 0, bias[1] * 1.7])
            for i, n in enumerate(("proximal", "intermediate", "distal", "tip")):
                u = 474 - (point[0] - 0.13) * 819 / (3.28 - point[2])
                v = 304 - (point[1] - 1.24) * 827 / (3.28 - point[2])
                other["points"]["left_" + name + "_" + n] = {
                    "pixel": [u, v],
                    "confidence_xy": 0.92,
                    "depth": point[2] - p[0, 2],
                    "confidence_z": 0.91,
                }
                if i < 3:
                    point = point + rot @ np.array([-lengths[i] * 1.7, 0, 0])
        a = HumanPose().solve(d)
        b = HumanPose().solve(other)
        np.testing.assert_allclose(pos(a, "left_hand"), pos(b, "left_hand"), atol=1e-9)
        js = roles(b)
        self.assertTrue(
            all(
                "left_" + k + "_" + part in js
                for k in ("index", "little")
                for part in ("proximal", "intermediate", "distal")
            )
        )
        self.assertNotIn("left_index_tip", js)
        self.assertNotIn("right_index_proximal", js)
        other["points"]["left_little_proximal"]["inferred_xy"] = True
        self.assertNotIn("left_index_proximal", roles(HumanPose().solve(other)))

    def test_correlated_short_limb_observations_do_not_set_camera_distance_alone(self):
        # Inject an adversarial high-score pose output: the limbs/torso shrink
        # together while both rigid facial and transverse torso observations
        # indicate that the person hasn't walked away. Exact 3D truth is absent
        # from the corrupted joints; the test constrains unsupported camera
        # motion rather than asking for impossible perfect reprojection.
        s = HumanPose()
        for i in range(30):
            obs, _, _ = fixture(i)
            a = max(0.0, min(1.0, (i - 5) / 15))
            for role, point in obs["points"].items():
                if any(
                    k in role
                    for k in ("hip", "knee", "ankle", "heel", "toe", "elbow", "wrist")
                ):
                    v = point["pixel"]
                    v[1] = 270 + (v[1] - 270) * (1 - 0.45 * a)
                    point["depth"] *= 1 - a * 0.85
            f = s.solve(obs)
        self.assertTrue(f["skeleton_ok"])
        self.assertLess(abs(pos(f, "hips")[2]), 0.71)
        self.assertLess(s._range_hint - s.cam.at[2], 0.80)

    def test_independent_width_evidence_does_not_invent_or_block_range_change(self):
        # Deliberate retreat, and true approach/retreat combined with yaw and
        # under-reported relative depth: rigid widths can only veto excess
        # *distance*, never manufacture backward movement from foreshortening.
        for yaw, travel in ((0.0, -0.58), (1.20, -0.58), (1.20, 0.0)):
            s = HumanPose()
            for i in range(38):
                a = i / 37
                obs, _, _ = fixture(
                    i,
                    angles={"hips": (0, yaw * a, 0), "chest": (0, 0.18 * yaw * a, 0)},
                    root=(0, 0, travel * a),
                )
                for point in obs["points"].values():
                    point["depth"] *= 0.5
                    point["confidence_z"] = 0.5
                f = s.solve(obs)
            self.assertLess(abs(pos(f, "hips")[2] - travel), 0.11)

    def test_deliberate_swing_preserves_timing_at_unequal_intervals(self):
        s = HumanPose()
        worst = []
        actual = []
        target = []
        t = 0.0
        for i in range(65):
            t += (0.026, 0.05, 0.031)[i % 3]
            a = 1.25 + 1.15 * math.sin(7.6 * t)
            obs, _, _ = fixture(
                i,
                t=t,
                angles={"left_upper_arm": (0, 0, 1.13), "left_lower_arm": (0, a, 0)},
                noise=0.38,
            )
            f = s.solve(obs)
            hand = roles(f)["left_hand"]
            q = np.array(obs["points"]["left_wrist"]["pixel"])
            worst.append(np.linalg.norm(np.array(hand["pixel"]) - q))
            actual.append(hand["pixel"][0])
            target.append(q[0])
        self.assertLess(np.percentile(worst[2:], 95), 5.0)
        pop = np.array(actual[3:-3])
        lagerrors = [
            np.mean((pop - np.array(target[3 + l : len(target) - 3 + l])) ** 2)
            for l in range(-2, 3)
        ]
        self.assertEqual(np.argmin(lagerrors), 2)
        self.assertGreater(np.ptp(pop), 0.92 * np.ptp(target))


if __name__ == "__main__":
    unittest.main()
