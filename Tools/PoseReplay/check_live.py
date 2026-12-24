"""Run the actual sidecar on a local movie, receive localhost datagrams, then stop the child."""

import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import numpy as np


def check(script, video, model_dir, frames, freeze=False, height=1.7):
    with (
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock,
        tempfile.TemporaryFile(mode="w+", encoding="utf-8") as log,
    ):
        sock.bind(("127.0.0.1", 0))
        sock.settimeout(15)
        args = [
            sys.executable,
            str(script),
            "--delegate",
            "cpu",
            "--model-dir",
            str(model_dir),
            "--video",
            str(video),
            "--pose-port",
            str(sock.getsockname()[1]),
            "--height-m",
            str(height),
        ]
        if freeze:
            args.append("--video-freeze")
        start = time.monotonic()
        child = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
        poses = []
        sizes = []
        latency = []
        first = None
        try:
            for i in range(frames):
                data, peer = sock.recvfrom(65535)
                if peer[0] != "127.0.0.1":
                    continue
                p = json.loads(data)
                arrived = time.monotonic_ns()
                if p.get("version") != 5 or not isinstance(p.get("joints"), list):
                    raise ValueError("wrong pose protocol")
                if poses and (
                    p["frame_id"] <= poses[-1]["frame_id"]
                    or int(p["timestamp_ns"]) <= int(poses[-1]["timestamp_ns"])
                ):
                    raise ValueError("stale pose reached consumer")
                latency.append((arrived - int(p["timestamp_ns"])) / 1e6)
                if p["skeleton_ok"] and first is None:
                    first = time.monotonic() - start
                sizes.append(len(data))
                poses.append(p)
        finally:
            child.terminate()
            try:
                child.wait(timeout=4)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        valid = [p for p in poses if p["skeleton_ok"]]
        if not valid:
            log.seek(0)
            raise ValueError("no tracked live pose: " + log.read()[-1400:])
        result = {
            "packets": len(poses),
            "with_pose": len(valid),
            "with_current_measurement": sum(p["valid_observations"] > 0 for p in valid),
            "max_datagram_bytes": max(sizes),
            "startup_first_pose_s": round(first, 3),
            "capture_to_local_udp_ms_p50_p95": np.round(np.percentile(latency, [50, 95]), 2).tolist(),
            "delivered_fps": round(
                (len(poses) - 1)
                * 1.0e9
                / (int(poses[-1]["timestamp_ns"]) - int(poses[0]["timestamp_ns"])),
                2,
            ),
        }
        if freeze:
            first_map = {j["role"]: np.array(j["position"]) for j in valid[0]["joints"]}
            result["max_static_3d_joint_step_from_first_mm"] = round(
                float(
                    max(
                        np.linalg.norm(np.array(j["position"]) - first_map[j["role"]]) * 1000
                        for p in valid
                        for j in p["joints"]
                        if j["role"] in first_map
                    )
                ),
                5,
            )
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--frames", type=int, default=30)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--height-m", type=float, default=1.70)
    a = p.parse_args()
    if a.frames < 2:
        p.error("use at least two frames")
    script = Path(__file__).resolve().parents[1] / "FullBodySidecar" / "vrcast_fbt.py"
    print(json.dumps(check(script, a.video, a.model_dir, a.frames, a.freeze, a.height_m), indent=2))
