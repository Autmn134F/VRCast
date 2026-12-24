"""Controlled occlusion, disappearance and cropped-camera tests using the real model.

Not a recording of a person leaving the room: these are edits to the documented
photograph. No files or images are sent. The crop coordinates assume pose.jpg.
"""

import argparse
import json
from pathlib import Path
import sys
import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "FullBodySidecar"))
from observations import CameraObserver
from human_pose import HumanPose
from debug_view import DebugView


def evaluate(photo, model_dir, snapshot=None):
    im = cv.imread(str(photo))
    if im is None or im.shape[:2] != (667, 1000):
        raise ValueError("expected the documented 1000x667 pose.jpg")
    o = CameraObserver(model_dir)
    s = HumanPose()
    empty = np.full_like(im, 64)
    mask = im.copy()
    mask[235:396, 574:825] = 64  # covers photographed left elbow/hand
    plan = [
        ("standing_lunge", im, 4),
        ("arm_mask", mask, 6),
        ("unmasked", im, 4),
        ("empty", empty, 12),
        ("returned", im, 6),
        ("waist_up", im[120:450, 200:800], 5),
    ]
    out = {}
    n = 0
    for label, img, count in plan:
        rows = []
        for i in range(count):
            stamp = round(n * 1e8)
            n += 1
            obs = o.observe(img, n, stamp)
            pose = s.solve(obs)
            j = {q["role"]: q for q in pose["joints"]}
            rows.append((pose, obs, j))
            if snapshot is not None and n == 1:
                if not cv.imwrite(str(snapshot), DebugView().render(img, obs, pose)):
                    raise OSError("could not write diagnostic snapshot")
        last, _, j = rows[-1]
        first = next(
            (
                i * 0.1
                for i, (p, _, _) in enumerate(rows)
                if p["skeleton_ok"] and p["valid_observations"] > 0
            ),
            None,
        )
        conf = [b["points"].get("left_wrist", {}).get("confidence_xy", 0) for _, b, _ in rows]
        out[label] = {
            "n": count,
            "first_evidence_s": first,
            "with_current_evidence": sum(p["valid_observations"] > 0 for p, _, _ in rows),
            "held_or_inferred_skeleton": sum(
                p["skeleton_ok"] and not p["valid_observations"] for p, _, _ in rows
            ),
            "last_has_pose": last["skeleton_ok"],
            "last_id": last["track_id"],
            "last_valid_body_observations": last["valid_observations"],
            "median_raw_left_wrist_score": round(float(np.median(conf)), 3),
            "last_left_foot_state": j.get("left_foot", {}).get("tracking_state"),
        }
    return out


def evaluate_bystander(photo, clip, model_dir):
    """A staged image composite: the first person remains, a second real person enters."""
    left = cv.resize(cv.imread(str(photo)), (450, 360))
    cap = cv.VideoCapture(str(clip))
    ok, second = cap.read()
    cap.release()
    if not ok:
        raise ValueError("cannot read second-person reference clip")
    right = cv.resize(second, (355, 355))
    engine = CameraObserver(model_dir)
    solver = HumanPose()
    ids = []
    locations = []
    valid = 0
    for n in range(10):
        canvas = np.full((400, 855, 3), 112, np.uint8)
        canvas[20:380, :450] = left
        alpha = min(1.0, max(0.0, (n - 2) / 3))
        canvas[23:378, 470:825] = (alpha * right + (1.0 - alpha) * 112).astype(np.uint8)
        raw = engine.observe(canvas, n + 1, n * 100_000_000)
        p = solver.solve(raw)
        ids.append(raw["track_id"])
        valid += int(p["valid_observations"] > 0)
        eye = raw["points"].get("nose")
        if eye and eye["confidence_xy"] > 0.2:
            locations.append(eye["pixel"][0])
    return {
        "frames": len(ids),
        "ids": sorted(set(ids)),
        "with_current_evidence": valid,
        "nose_samples": len(locations),
        "max_selected_nose_x": round(max(locations), 2) if locations else None,
        "second_person_starts_at_x": 470,
    }


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--photo", type=Path, required=True)
    arg.add_argument("--model-dir", type=Path, required=True)
    arg.add_argument(
        "--snapshot", type=Path, help="save the first camera + human comparison without a display"
    )
    arg.add_argument(
        "--bystander-clip", type=Path, help="optional jumpingjack.gif for a two-person composite"
    )
    a = arg.parse_args()
    result = evaluate(a.photo, a.model_dir, a.snapshot)
    if a.bystander_clip:
        result["bystander"] = evaluate_bystander(a.photo, a.bystander_clip, a.model_dir)
    print(json.dumps(result, indent=2))
