import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from observations import (
    Subject,
    SubjectTracker,
    person_anchors,
    square_transform,
    unwarp,
    CameraObserver,
)
from vrcast_fbt import Latest, sampled_frames
from fbt_install import PIN, verify
from debug_view import DebugView


def candidate(x, score=0.8, appearance=0):
    desc = np.zeros(56)
    desc[appearance] = 1
    return Subject(
        np.array([x, 220.0]), 120.0, 0.0, np.array([x - 30, 140, x + 30, 200.0]), score, desc
    )


class CameraBoundaryTests(unittest.TestCase):
    def test_recorded_network_outputs_do_not_drift_without_installed_models(self):
        from human_pose import HumanPose

        path = HERE.parent / "PoseReplay" / "samples" / "real-observations.jsonl"
        trials = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["case"] for r in trials], ["full", "upper", "tight"])
        for trial in trials:
            solver = HumanPose()
            first = None
            for i in range(17):
                pose = solver.solve(dict(trial, timestamp_ns=str(round(i * 1e9 / 30)), frame_id=i + 1))
                self.assertTrue(pose["skeleton_ok"])
                state = {j["role"]: (j["position"], j["rotation"]) for j in pose["joints"]}
                if first is None:
                    first = state
                self.assertEqual(set(state), set(first))
                for key, (v, r) in state.items():
                    np.testing.assert_allclose(v, first[key][0], atol=1e-6)
                    np.testing.assert_allclose(r, first[key][1], atol=1e-6)

    def test_all_ssd_grid_groups_no_table(self):
        a = person_anchors()
        self.assertEqual(a.shape, (2254, 2))
        np.testing.assert_allclose(a[1568], [0.5 / 14, 0.5 / 14])
        np.testing.assert_allclose(a[-1], [6.5 / 7, 6.5 / 7])

    def test_roi_roundtrip_tilt_and_offscreen(self):
        for angle in (-2.3, 0.9, 3.0):
            m = square_transform(np.array([310.0, -35.0]), 160.0, angle, 256)
            src = np.array([[310.0, -35.0], [83.0, 93.0], [322.0, 214.0]])
            pred = src @ m[:, :2].T + m[:, 2]
            np.testing.assert_allclose(pred[0], [128.0, 128.0], atol=1e-9)
            np.testing.assert_allclose(unwarp(pred, m), src, atol=1e-9)

    def test_unchanged_detector_roi_survives_unequal_timestamps_bit_for_bit(self):
        tracker = SubjectTracker()
        from dataclasses import replace

        q = replace(candidate(412.217038706747), radius=161.7667197210832)
        q.center[1] = 189.3870142950862
        t = 0.0
        tracker.update([q], t, (400, 640))
        for gap in [0.113844067761183, *np.random.default_rng(5).uniform(0.096, 0.2, 75)]:
            t += gap
            selected = tracker.update([q], t, (400, 640))
            np.testing.assert_array_equal(selected.center, q.center)
            self.assertEqual(selected.radius, q.radius)

    def test_subject_does_not_jump_to_higher_score_bystander(self):
        t = SubjectTracker()
        k = t.update([candidate(230)], 0, (400, 640))
        self.assertEqual(t.track_id, 1)
        self.assertIsNotNone(k)
        t.update([candidate(460, 0.99, 2), candidate(235, 0.60)], 0.11, (400, 640))
        self.assertLess(t.item.center[0], 250)
        self.assertEqual(t.track_id, 1)
        t.update([candidate(490, 0.99, 2)], 0.22, (400, 640))
        self.assertTrue(t.detector_missed)
        self.assertEqual(t.reason, "association_rejected")
        self.assertFalse(t.update([], 1.0, (400, 640)))
        t.update([candidate(490, 0.99, 2)], 1.1, (400, 640))
        self.assertEqual(t.track_id, 2)

    def test_raised_arms_do_not_turn_the_person_upside_down(self):
        t = SubjectTracker()
        t.update([candidate(200)], 0.0, (400, 640))
        upside = candidate(205, 0.98)
        upside.angle = math.pi - 0.05
        p = t.update([upside], 0.13, (400, 640))
        self.assertEqual(t.reason, "association_rejected")
        self.assertAlmostEqual(p.angle, 0.0)

    def test_detector_retries_on_loss_not_pose_outputs(self):
        t = SubjectTracker()
        t.update([candidate(200)], 0.0, (400, 640))
        self.assertFalse(t.due(0.03))
        t.update([], 0.11, (400, 640))
        self.assertTrue(t.due(0.12))
        self.assertIsNotNone(t.predict(0.2))
        t.update([candidate(205)], 0.14, (400, 640))
        self.assertEqual(t.reason, "reacquired")

    def test_capture_keeps_latest_not_queue(self):
        b = Latest()
        for n in range(100):
            b.put(n)
        self.assertEqual(b.take(0)[0::2], (100, 99))

    def test_streaming_sampling_prefers_vfr_timestamps(self):
        class Fake:
            def __init__(self):
                self.i = -1
                self.stamps = [0, 25, 68, 91, 150, 230]

            def read(self):
                self.i += 1
                return (True, "frame") if self.i < len(self.stamps) else (False, None)

            def get(self, prop):
                return self.stamps[self.i]

        self.assertEqual(
            [round(s / 1e6) for _, s, _ in sampled_frames(Fake(), 30, 15)], [0, 68, 150, 230]
        )

    def test_manifest_does_not_trust_unpinned_paths_or_legacy(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "manifest.json"
            for data in (
                {},
                {"version": 5, "opencv_zoo_revision": PIN, "files": {"../../outside": {}}},
                [],
            ):
                p.write_text(json.dumps(data))
                self.assertFalse(verify(d)[0])

    def test_debug_views_can_be_rendered_headlessly(self):
        source = np.zeros((144, 256, 3), np.uint8)
        v = DebugView()
        raw = {
            "points": {},
            "track_id": -1,
            "track_state": "searching",
            "track_reason": "no_person_detection",
        }
        both = v.render(source, raw, {"joints": []})
        v.mode = 2
        world = v.render(source, raw, {"joints": []})
        self.assertEqual(both.shape[0], world.shape[0])
        self.assertGreater(both.shape[1], world.shape[1])
        self.assertGreater(world.std(), 5.0)


@unittest.skipUnless(
    os.environ.get("VRCAST_TEST_MODELS") and os.environ.get("VRCAST_TEST_PHOTO"),
    "set VRCAST_TEST_MODELS and VRCAST_TEST_PHOTO to run the real-net boundary",
)
class LearnedModelTests(unittest.TestCase):
    @unittest.skipUnless(
        os.environ.get("VRCAST_TEST_BYSTANDER"),
        "set VRCAST_TEST_BYSTANDER to the documented jumpingjack.gif",
    )
    def test_real_two_person_proposals_preserve_selected_identity(self):
        sys.path.insert(0, str(HERE.parent / "PoseReplay"))
        from check_photo import evaluate_bystander

        r = evaluate_bystander(
            os.environ["VRCAST_TEST_PHOTO"],
            os.environ["VRCAST_TEST_BYSTANDER"],
            os.environ["VRCAST_TEST_MODELS"],
        )
        self.assertEqual(len(r["ids"]), 1)
        self.assertEqual(r["with_current_evidence"], r["frames"])
        self.assertEqual(r["nose_samples"], r["frames"])
        self.assertLess(r["max_selected_nose_x"], r["second_person_starts_at_x"])

    def test_detector_miss_can_send_real_pose_from_same_appearance(self):
        src = cv.imread(os.environ["VRCAST_TEST_PHOTO"])
        engine = CameraObserver(os.environ["VRCAST_TEST_MODELS"])
        first = engine.observe(src, 1, 0)
        detector = engine.detector
        engine.detector = lambda _image: []
        second = engine.observe(src, 2, 130_000_000)
        self.assertEqual(second["track_id"], first["track_id"])
        self.assertEqual(second["track_state"], "holding")
        self.assertIs(second["pose_ran"], True)
        self.assertGreater(second["points"]["left_wrist"]["confidence_xy"], 0.7)
        json.dumps(second, allow_nan=False)
        engine.detector = detector
        self.assertEqual(engine.observe(src, 3, 200_000_000)["track_reason"], "reacquired")

    def test_photographic_occluder_vetoes_overconfident_new_location(self):
        src = cv.imread(os.environ["VRCAST_TEST_PHOTO"])
        engine = CameraObserver(os.environ["VRCAST_TEST_MODELS"])
        before = engine.observe(src, 1, 0)
        masked = src.copy()
        masked[235:396, 574:825] = 64
        during = engine.observe(masked, 2, 100_000_000)
        after = engine.observe(src, 3, 200_000_000)
        self.assertGreater(before["points"]["left_wrist"]["confidence_xy"], 0.75)
        wrist = during["points"]["left_wrist"]
        self.assertGreater(wrist["model_xy"], 0.8)  # raw net hallucinates a folded arm
        self.assertEqual(wrist["evidence_state"], "occluded")
        self.assertEqual(wrist["confidence_xy"], 0.0)
        self.assertGreater(during["points"]["right_wrist"]["confidence_xy"], 0.65)
        self.assertGreater(after["points"]["left_wrist"]["confidence_xy"], 0.75)

    def test_real_detection_full_upper_empty_reenter_and_independent_z(self):
        d = os.environ["VRCAST_TEST_MODELS"]
        src = cv.imread(os.environ["VRCAST_TEST_PHOTO"])
        self.assertTrue(verify(d)[0])
        e = CameraObserver(d)
        from human_pose import HumanPose

        solver = HumanPose()
        for i, img in enumerate([src, src[120:450, 200:800], src * 0, src]):
            obs = e.observe(img, i + 1, round(i * 1e9))
            p = solver.solve(obs)
            self.assertEqual(p["skeleton_ok"], i != 2)
            if i == 1:
                self.assertEqual(obs["points"]["left_ankle"]["confidence_xy"], 0.0)
            if i == 0:
                self.assertGreater(
                    obs["points"]["left_wrist"]["confidence_xy"],
                    obs["points"]["left_wrist"]["confidence_z"],
                )
            if i == 2:
                self.assertFalse(obs["points"])


if __name__ == "__main__":
    unittest.main()
