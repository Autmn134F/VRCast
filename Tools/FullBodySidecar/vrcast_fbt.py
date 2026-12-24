"""Local full-body sidecar: pixel measurements -> constrained canonical FK -> one v5 stream."""

import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import socket
import sys
import threading
import time

from fbt_install import install, log, model_dir, relaunch_if_needed, verify


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-l", "--list-cameras", type=int, default=0)
    p.add_argument("-c", "--camera", type=int, default=0)
    p.add_argument("-w", "--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument(
        "--height-m", type=float, default=1.70, help="person's height in metres (not avatar height)"
    )
    p.add_argument("--fov", type=float, default=60.0, help="horizontal camera FOV in degrees")
    p.add_argument("--delegate", choices=("cpu", "gpu"), default="gpu")
    p.add_argument("--threads", type=int, default=2, help="maximum OpenCV inference workers")
    p.add_argument("--video", default="")
    p.add_argument("--video-start-seconds", type=float, default=0.0)
    p.add_argument(
        "--video-freeze", action="store_true", help="repeat the chosen source frame at camera cadence"
    )
    p.add_argument("--export-jsonl", default="", help="offline video pass to diagnostic pose JSONL")
    p.add_argument("--sample-fps", type=float, default=15.0)
    p.add_argument(
        "--record-observations", default="", help="local live evidence + solved packets, no images"
    )
    p.add_argument(
        "--debug-view", action="store_true", help="local camera/3D skeleton comparison window"
    )
    p.add_argument("--pose-port", type=int, default=39741)
    p.add_argument("--parent-pid", type=int, default=0)
    p.add_argument("--model-dir", default="")
    p.add_argument("--install", action="store_true")
    a = p.parse_args(argv)
    if not (
        0.5 <= a.height_m <= 2.5
        and 25 <= a.fov <= 110
        and 0 < a.fps <= 240
        and 0 < a.sample_fps <= 240
        and 0 < a.pose_port < 65536
        and a.width > 0
        and a.height > 0
    ):
        p.error("invalid height, camera, framerate or port")
    return a


def parent_alive(pid):
    if not pid:
        return True
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.restype = ctypes.c_void_p
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        return (
            bool(kernel.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code)))
            and code.value == 259
        )
    finally:
        kernel.CloseHandle(ctypes.c_void_p(handle))


def list_cameras():
    from pygrabber.dshow_graph import FilterGraph

    print("Available cameras:", flush=True)
    for i, name in enumerate(FilterGraph().get_input_devices()):
        print(f"{i}: {name}", flush=True)


def encode(packet):
    return json.dumps(packet, separators=(",", ":"), allow_nan=False)


def status(state, **fields):
    print("STATUS: " + encode({"version": 5, "state": state, **fields}), flush=True)


def assemble(raw, result, solve_ms):
    obs = [{"role": k, **v} for k, v in raw["points"].items()]
    observed = sum(j["confidence_xy"] >= 0.3 for j in obs)
    total = sum(raw[k] for k in ("detect_ms", "pose_ms", "hands_ms")) + solve_ms
    return {
        **result,
        "version": 5,
        "frame_id": raw["frame_id"],
        "timestamp_ns": raw["timestamp_ns"],
        "input_width": raw["input_width"],
        "input_height": raw["input_height"],
        "track_id": result.get("track_id", raw["track_id"]),
        "detection_track_id": raw["track_id"],
        "track_state": raw["track_state"],
        "track_reason": raw["track_reason"],
        "solve_state": result.get("solve_state", "lost"),
        "observations": obs,
        "detection": raw["detection"],
        "roi": raw["roi"],
        "roi_angle": raw["roi_angle"],
        "inference_time_ms": total,
        "solve_ms": solve_ms,
        "observed_count": result.get("valid_observations", observed),
        "reliability": result.get("reliability", 0.0),
    }


def diagnostic(raw, packet):
    # Refit from exactly these original intrinsics, depth scores, pixels, timestamps and identity.
    return {**packet, "observation": raw}


class Latest:
    """Bounded latest-only mailbox. Capture timestamp belongs to the image, not inference."""

    def __init__(self):
        self.changed = threading.Condition()
        self.slot = None
        self.sequence = 0
        # A monotonic counter shared by local processes; never affected by wall-clock corrections.

    def put(self, frame):
        with self.changed:
            self.sequence += 1
            self.slot = (self.sequence, time.monotonic_ns(), frame)
            self.changed.notify()

    def take(self, after):
        with self.changed:
            self.changed.wait_for(lambda: self.sequence > after, 0.10)
            return self.slot if self.sequence > after else None


def capture_loop(cap, box, stop, args, source_fps, errors):
    import cv2 as cv

    step = 1.0 / source_fps if args.video else 0.0
    frozen = None
    deadline = time.monotonic()
    failures = 0
    try:
        while not stop.is_set() and parent_alive(args.parent_pid):
            if step and stop.wait(max(0.0, deadline - time.monotonic())):
                break
            if frozen is None:
                ok, frame = cap.read()
            else:
                ok, frame = True, frozen
            if not ok or frame is None:
                if args.video and failures == 0:
                    cap.set(cv.CAP_PROP_POS_FRAMES, 0)
                    failures += 1
                    continue
                if failures >= 15:
                    errors.append("camera_lost")
                    break
                failures += 1
                stop.wait(0.02)
                continue
            failures = 0
            if args.video_freeze:
                frozen = frame
            box.put(frame)
            deadline = max(deadline + step, time.monotonic())
    finally:
        stop.set()


def open_source(args):
    import cv2 as cv

    cap = (
        cv.VideoCapture(args.video)
        if args.video
        else cv.VideoCapture(args.camera, cv.CAP_DSHOW if os.name == "nt" else cv.CAP_ANY)
    )
    if not cap.isOpened():
        raise RuntimeError("video_open_failed" if args.video else "camera_busy")
    if args.video:
        if args.video_start_seconds > 0:
            cap.set(cv.CAP_PROP_POS_MSEC, args.video_start_seconds * 1000.0)
    else:
        for tag, val in (
            (cv.CAP_PROP_FRAME_WIDTH, args.width),
            (cv.CAP_PROP_FRAME_HEIGHT, args.height),
            (cv.CAP_PROP_FPS, args.fps),
        ):
            cap.set(tag, val)
    fps = cap.get(cv.CAP_PROP_FPS)
    return cap, fps if math.isfinite(fps) and 0.1 < fps <= 240 else args.fps


def observer(args):
    ok, reason = verify(args.model_dir)
    if not ok:
        raise RuntimeError(reason + "; choose Download Models")
    from observations import CameraObserver

    return CameraObserver(model_dir(args.model_dir), args.delegate, args.fov, args.threads)


def run_camera(args):
    from human_pose import HumanPose
    from debug_view import DebugView

    status("initializing", message="Loading person, body and hand networks", model="OpenCV Zoo")
    engine = observer(args)
    solver = HumanPose(args.height_m)
    viewer = DebugView() if args.debug_view else None
    cap, fps = open_source(args)
    box = Latest()
    stop = threading.Event()
    errors = []
    capture = threading.Thread(
        target=capture_loop, args=(cap, box, stop, args, fps, errors), daemon=True
    )
    recording = None
    start = time.monotonic()
    lastreport = 0.0
    seen = base = processed = 0
    in_fps = out_fps = 0.0
    try:
        if args.record_observations:
            recording = Path(args.record_observations).open("w", encoding="utf-8")
        capture.start()
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
            while not stop.is_set() and parent_alive(args.parent_pid):
                sample = box.take(seen)
                if sample is None:
                    continue
                seen, stamp, image = sample
                raw = engine.observe(image, seen, stamp)
                began = time.perf_counter()
                pose = solver.solve(raw)
                pkt = assemble(raw, pose, (time.perf_counter() - began) * 1000)
                payload = encode(pkt).encode()
                if len(payload) > 65507:
                    raise ValueError("v5 datagram exceeds UDP payload limit")
                udp.sendto(payload, ("127.0.0.1", args.pose_port))
                if recording:
                    recording.write(encode(diagnostic(raw, pkt)) + "\n")
                if viewer:
                    viewer.show(image, raw, pkt)
                now = time.monotonic()
                processed += int(raw["pose_ran"])
                if now - start >= 1.0:
                    in_fps = (seen - base) / (now - start)
                    out_fps = processed / (now - start)
                    processed = 0
                    base = seen
                    start = now
                if now - lastreport >= 0.40:
                    lastreport = now
                    info = {
                        k: raw[k]
                        for k in (
                            "input_width",
                            "input_height",
                            "detect_fps",
                            "detect_ms",
                            "pose_ms",
                            "hands_ms",
                            "track_state",
                            "track_reason",
                        )
                    }
                    info.update({k: pkt[k] for k in ("solve_ms", "observed_count", "reliability")})
                    if pkt["solve_state"] != "tracked":
                        info["track_reason"] += "/" + pkt["solve_state"]
                    info.update(
                        input_fps=round(in_fps, 2),
                        infer_fps=round(out_fps, 2),
                        infer_ms=pkt["inference_time_ms"],
                        body=pkt["solve_state"],
                        model="OpenCV Zoo",
                        device=engine.device,
                        camera="video" if args.video else str(args.camera),
                        motion="canonical FK",
                        error="",
                        left_hand="tracked" if "left_index_proximal" in raw["points"] else "lost",
                        right_hand="tracked" if "right_index_proximal" in raw["points"] else "lost",
                    )
                    status("running", **info)
    finally:
        stop.set()
        if capture.is_alive():
            capture.join(0.4)
        cap.release()
        if recording:
            recording.close()
        if viewer:
            viewer.close()
    if errors:
        raise RuntimeError(errors[-1])
    return 0


def sampled_frames(cap, fps, rate):
    """PTS values, not frame counts or inference duration, decide which frames are emitted."""
    import cv2 as cv

    previous = -1
    next_due = None
    frame_index = 0
    while True:
        ok, image = cap.read()
        if not ok or image is None:
            break
        ms = cap.get(cv.CAP_PROP_POS_MSEC)
        stamp = round(ms * 1.0e6) if math.isfinite(ms) and ms >= 0 else -1
        if stamp <= previous:
            stamp = previous + round(1.0e9 / fps) if previous >= 0 else 0
        previous = stamp
        frame_index += 1
        if next_due is None:
            next_due = stamp
        if stamp + 1_000_000 < next_due:
            continue
        # Keep the sampling clock phase, not the last decoded frame: 24->15, for instance.
        while next_due <= stamp + 1_000_000:
            next_due += 1.0e9 / rate
        yield frame_index, stamp, image


def export_video(args):
    from human_pose import OfflinePose
    from debug_view import DebugView
    import cv2 as cv

    if not args.video:
        raise ValueError("video_missing")
    engine = observer(args)
    solver = OfflinePose(args.height_m)
    viewer = DebugView() if args.debug_view else None
    cap, fps = open_source(args)
    total = cap.get(cv.CAP_PROP_FRAME_COUNT)
    path = Path(args.export_jsonl)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Never replace a previously good export with a half written file.
    import tempfile

    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".jsonl.tmp")
    good = 0
    count = 0
    last = 0.0
    images = {}
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as out:

            def write(rows, spent):
                nonlocal good
                for raw, result in rows:
                    pkt = assemble(raw, result, spent / max(1, len(rows)))
                    good += int(pkt["skeleton_ok"])
                    out.write(encode(diagnostic(raw, pkt)) + "\n")
                    if viewer:
                        viewer.show(images.pop(raw["frame_id"]), raw, pkt)

            for index, stamp, image in sampled_frames(cap, fps, args.sample_fps):
                if not parent_alive(args.parent_pid):
                    raise RuntimeError("parent_process_exited")
                count += 1
                raw = engine.observe(image, count, stamp)
                if viewer:
                    images[count] = image
                t = time.perf_counter()
                rows = solver.push(raw)
                write(rows, 1000 * (time.perf_counter() - t))
                if time.monotonic() - last > 0.5:
                    last = time.monotonic()
                    print(
                        f"PROGRESS: {index}/{int(total)} ({int(100 * index / total) if total > 0 else 0}%)",
                        flush=True,
                    )
            t = time.perf_counter()
            rows = solver.finish()
            write(rows, 1000 * (time.perf_counter() - t))
        if not good:
            raise ValueError("no_valid_pose_frames")
        os.replace(tmp, path)
    finally:
        cap.release()
        Path(tmp).unlink(missing_ok=True)
        if viewer:
            viewer.close()
    print("PROGRESS: 100%", flush=True)
    log("INFO", f"{good}/{count} tracked frames")
    return 0


def main(argv=None):
    args = arguments(argv)
    try:
        if args.list_cameras:
            list_cameras()
            return 0
        if args.install:
            code = relaunch_if_needed()
            return install(args.model_dir) if code is None else code
        # The small FK systems do not need a second independent pool per core.
        # Leave the rendering/VRChat process headroom; explicit BLAS tuning wins.
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        return export_video(args) if args.export_jsonl else run_camera(args)
    except (Exception, KeyboardInterrupt) as exc:
        if isinstance(exc, KeyboardInterrupt):
            return 130
        log("ERROR", str(exc))
        status("error", error=str(exc), message=str(exc))
        return 2


if __name__ == "__main__":
    sys.exit(main())
