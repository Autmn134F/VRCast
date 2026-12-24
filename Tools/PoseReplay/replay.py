"""Re-evaluate the same pixel evidence without a camera, model download, avatar or network."""

import argparse
import json
import math
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

SIDECAR = Path(__file__).resolve().parents[1] / "FullBodySidecar"
sys.path.insert(0, str(SIDECAR))
from human_pose import HumanPose, OfflinePose

EDGES = [("hips", "spine"), ("spine", "chest"), ("chest", "neck"), ("neck", "head")]
for side in ("left_", "right_"):
    for names in (
        ("shoulder", "upper_arm", "lower_arm", "hand"),
        ("upper_leg", "lower_leg", "foot", "toes"),
    ):
        EDGES.extend((side + a, side + b) for a, b in zip(names, names[1:]))


def quant(xs):
    return [round(float(x), 3) for x in np.percentile(xs, [50, 95, 100])] if xs else []


def rotdeg(a, b):
    return math.degrees(2.0 * math.acos(np.clip(abs(float(np.dot(a, b))), 0.0, 1.0)))


def describe(packets):
    valid = []
    measured = 0
    spans = {}
    contact_mm = []
    step_deg = []
    previous = None
    step_m = []
    reacq = []
    missing = None
    raw_scores = []
    nk = []
    actual_frame_count = 0
    times = {k: [] for k in ("detect_ms", "pose_ms", "hands_ms", "solve_ms")}
    for p in packets:
        actual_frame_count += 1
        now = int(p["timestamp_ns"]) / 1e9
        obs = p.get("observation", {})
        for k in times:
            if k in p and k == "solve_ms":
                times[k].append(p[k])
            elif k in obs and (k != "detect_ms" or obs.get("detector_ran")):
                times[k].append(obs[k])
        body = [
            v["confidence_xy"]
            for k, v in obs.get("points", {}).items()
            if not k.endswith(("proximal", "intermediate", "distal", "tip"))
        ]
        raw_scores.extend(body)
        if not p["skeleton_ok"]:
            previous = None
            if missing is None:
                missing = now
            continue
        valid.append(p)
        measured += int(p["valid_observations"] > 0)
        if missing is not None:
            reacq.append(now - missing)
            missing = None
        nk.append(p["valid_observations"])
        joints = {j["role"]: j for j in p["joints"]}
        positions = {k: np.array(j["position"]) for k, j in joints.items()}
        for a, b in EDGES:
            if a in positions and b in positions:
                spans.setdefault((p["track_id"], a, b), []).append(
                    np.linalg.norm(positions[a] - positions[b])
                )
        if previous is not None and p["track_id"] == previous[0]["track_id"]:
            last, oldj, oldp = previous
            for role in set(oldj) & set(joints):
                step_deg.append(rotdeg(oldj[role]["rotation"], joints[role]["rotation"]))
                step_m.append(float(np.linalg.norm(positions[role] - oldp[role])))
            for side in ("left", "right"):
                key = side + "_foot"
                if (
                    p[side + "_foot_contact"]
                    and last[side + "_foot_contact"]
                    and key in positions
                    and key in oldp
                ):
                    contact_mm.append(1000.0 * np.linalg.norm((positions[key] - oldp[key])[[0, 2]]))
        previous = (p, joints, positions)
    result = {
        "frames": actual_frame_count,
        "valid": len(valid),
        "with_real_body_evidence": measured,
        "held_or_bridged": len(valid) - measured,
        "tracked_rate": len(valid) / max(1, actual_frame_count),
        "body_xy_scores_p50_p95_max": quant(raw_scores),
        "valid_body_observations_p50_p95_max": quant(nk),
        "reprojection_px_p50_p95_max": quant([p["reprojection_rms_px"] for p in valid]),
        "bone_length_max_span_mm": round(
            max((1000 * np.ptp(xs) for xs in spans.values()), default=0), 6
        ),
        "joint_step_angle_deg_p50_p95_max": quant(step_deg),
        "joint_step_m_p50_p95_max": quant(step_m),
        "contact_xz_step_mm_p50_p95_max": quant(contact_mm),
        "contact_steps": len(contact_mm),
        "lost_to_next_solved_s": reacq,
        "ms_p50_p95_max": {k: quant(v) for k, v in times.items()},
    }
    return result


def evaluate(raw, height, offline):
    solver = OfflinePose(height) if offline else HumanPose(height)

    def run(batch, ms):
        for obs, pose in batch:
            yield {**pose, "observation": obs, "solve_ms": ms / max(1, len(batch))}

    for obs in raw:
        t = perf_counter()
        rows = solver.push(obs) if offline else [(obs, solver.solve(obs))]
        yield from run(rows, (perf_counter() - t) * 1000)
    if offline:
        t = perf_counter()
        rows = solver.finish()
        yield from run(rows, (perf_counter() - t) * 1000)


def freeze(obs, height, count):
    raw = [{**obs, "timestamp_ns": str(round(i * 1e9 / 30)), "frame_id": i + 1} for i in range(count)]
    poses = list(evaluate(raw, height, False))
    if not all(p["skeleton_ok"] for p in poses):
        return {"acquired": False}
    base = {j["role"]: j for j in poses[0]["joints"]}
    pos = []
    rot = []
    key = {}
    for p in poses:
        for j in p["joints"]:
            k = j["role"]
            if k not in base:
                continue
            err = 1000 * np.linalg.norm(np.subtract(base[k]["position"], j["position"]))
            pos.append(err)
            rot.append(rotdeg(base[k]["rotation"], j["rotation"]))
            key[k] = max(key.get(k, 0), err)
    return {
        "acquired": True,
        "frames": count,
        "max_joint_drift_mm": round(float(max(pos)), 6),
        "max_bone_rotation_drift_deg": round(max(rot), 6),
        "head_drift_mm": key["head"],
        "left_ankle_drift_mm": key["left_foot"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="VRCast v5 diagnostic JSONL or raw evidence JSONL")
    parser.add_argument("--height-m", type=float, default=1.70)
    parser.add_argument(
        "--freeze", type=int, default=0, help="repeat each selected observation N times at 30 fps"
    )
    parser.add_argument("--index", type=int, help="single zero-based source record for freeze")
    parser.add_argument(
        "--write", type=Path, help="write causal/offline JSONL in this directory for Unity import"
    )
    parser.add_argument(
        "--recorded", action="store_true", help="measure recorded solve/stage output only"
    )
    a = parser.parse_args()
    with a.input.open(encoding="utf-8-sig") as f:
        rows = [json.loads(s) for s in f if s.strip()]
    if a.recorded:
        print(json.dumps(describe(rows), indent=2))
        return
    raw = [r.get("observation", r) for r in rows]
    if not all("points" in o and "camera" in o for o in raw):
        raise ValueError("v5 raw evidence required")
    if a.freeze:
        if not 2 <= a.freeze <= 900:
            raise ValueError("--freeze must be 2..900")
        selected = enumerate(raw) if a.index is None else [(a.index, raw[a.index])]
        print(
            json.dumps(
                {o.get("case", str(i)): freeze(o, a.height_m, a.freeze) for i, o in selected}, indent=2
            )
        )
        return
    results = {}
    for mode in ("live", "offline"):
        frames = list(evaluate(raw, a.height_m, mode == "offline"))
        results[mode] = describe(frames)
        if a.write:
            a.write.mkdir(parents=True, exist_ok=True)
            with (a.write / (mode + ".jsonl")).open("w", encoding="utf-8") as out:
                for p in frames:
                    out.write(json.dumps(p, separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
