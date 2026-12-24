"""Image evidence only. Full-frame detection runs independently of the pose head.

OpenCV Zoo MediaPipe ONNX tensor contracts (Apache-2.0); see MODEL-LICENSE.txt.
No solver state, avatar dimensions, frames or appearance descriptors are persisted.
"""

from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
import math

import cv2 as cv
import numpy as np

PERSON = "person_detection_mediapipe_2023mar.onnx"
POSE = "pose_estimation_mediapipe_2023mar.onnx"
HAND = "handpose_estimation_mediapipe_2023feb.onnx"
BODY = {
    0: "nose",
    2: "left_eye",
    5: "right_eye",
    7: "left_ear",
    8: "right_ear",
    11: "left_shoulder",
    12: "right_shoulder",
    13: "left_elbow",
    14: "right_elbow",
    15: "left_wrist",
    16: "right_wrist",
    23: "left_hip",
    24: "right_hip",
    25: "left_knee",
    26: "right_knee",
    27: "left_ankle",
    28: "right_ankle",
    29: "left_heel",
    30: "right_heel",
    31: "left_toe",
    32: "right_toe",
}
FINGERS = ("thumb", "index", "middle", "ring", "little")
PARTS = ("proximal", "intermediate", "distal", "tip")


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def person_anchors():
    groups = []
    for n, copies in ((28, 2), (14, 2), (7, 6)):
        y, x = np.mgrid[:n, :n]
        groups.append(np.repeat((np.stack((x, y), axis=-1).reshape(-1, 2) + 0.5) / n, copies, axis=0))
    return np.concatenate(groups).astype(np.float32)


@dataclass
class Subject:
    center: np.ndarray  # detector's virtual mid-hip (may lie outside the frame)
    radius: float
    angle: float  # radians from screen-up to detector's virtual full-body point
    box: np.ndarray  # actual detector face/upper-body proposal, not the padded crop
    score: float
    appearance: np.ndarray

    def region(self):
        return [float(x) for x in (*self.center - self.radius, *self.center + self.radius)]


def descriptor(bgr, center, radius, box):
    h, w = bgr.shape[:2]
    face_c = (box[:2] + box[2:]) * 0.5
    middle = center * 0.60 + face_c * 0.40
    x, y = middle.astype(int)
    dx, dy = max(4, int(radius * 0.19)), max(4, int(radius * 0.22))
    x = int(np.clip(x, 1, w - 1))
    y = int(np.clip(y, 1, h - 1))
    crop = bgr[max(0, y - dy) : min(h, y + dy), max(0, x - dx) : min(w, x + dx)]
    if not crop.size:
        return np.zeros(56, dtype=np.float32)
    hsv = cv.cvtColor(cv.resize(crop, (18, 24)), cv.COLOR_BGR2HSV)
    hs = cv.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256]).ravel()
    val = cv.calcHist([hsv], [2], None, [8], [0, 256]).ravel()
    return np.r_[hs * 0.75, val * 0.25] / (18 * 24)


class Network:
    def __init__(self, path, gpu):
        self.net = cv.dnn.readNetFromONNX(str(path))
        self.outputs = self.net.getUnconnectedOutLayersNames()
        self.gpu = gpu
        self.net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv.dnn.DNN_TARGET_OPENCL if gpu else cv.dnn.DNN_TARGET_CPU)

    def __call__(self, image):
        self.net.setInput(image)
        try:
            return self.net.forward(self.outputs)
        except cv.error:
            if not self.gpu:
                raise
            self.gpu = False
            self.net.setPreferableTarget(cv.dnn.DNN_TARGET_CPU)
            self.net.setInput(image)
            return self.net.forward(self.outputs)


class PersonDetector:
    def __init__(self, network):
        self.network = network
        self.anchors = person_anchors()

    def __call__(self, bgr):
        h, w = bgr.shape[:2]
        # Letterbox in normalized RGB space; padding must be 0 after normalization.
        ratio = 224.0 / max(h, w)
        sw, sh = max(1, int(w * ratio)), max(1, int(h * ratio))
        left, top = (224 - sw) // 2, (224 - sh) // 2
        blob = np.zeros((224, 224, 3), np.float32)
        blob[top : top + sh, left : left + sw] = (
            cv.resize(bgr, (sw, sh))[:, :, ::-1] * (2.0 / 255.0) - 1.0
        )
        outputs = self.network(blob.transpose(2, 0, 1)[None])
        rows = next(a for a in outputs if a.shape[-1] == 12).reshape(-1, 12)
        scores = sigmoid(next(a for a in outputs if a.shape[-1] == 1).reshape(-1))
        idx = np.flatnonzero((scores >= 0.46) & np.isfinite(rows).all(axis=1))
        if not len(idx):
            return []
        delta = rows[idx]
        base = (224 * self.anchors[idx] - [left, top]) / ratio
        centers, sizes = base + delta[:, :2] / ratio, delta[:, 2:4] / ratio
        xywh = np.c_[centers - sizes * 0.5, sizes]
        selected = cv.dnn.NMSBoxes(xywh.tolist(), scores[idx].tolist(), 0.45, 0.3)
        out = []
        for i in np.asarray(selected, dtype=int).reshape(-1)[:12]:
            x, y, bw, bh = xywh[i]
            if min(bw, bh) < 3:
                continue
            box = np.asarray([x, y, x + bw, y + bh])
            hip, top_point = base[i] + delta[i, 4:8].reshape(2, 2) / ratio
            axis = top_point - hip
            radius = float(np.linalg.norm(axis))
            if not 12 < radius < 3 * max(h, w):
                continue
            out.append(
                Subject(
                    hip,
                    radius,
                    math.atan2(axis[0], -axis[1]),
                    box,
                    float(scores[idx[i]]),
                    descriptor(bgr, hip, radius, box),
                )
            )
        return out


def angle_difference(a, b):
    return (a - b + math.pi) % (2 * math.pi) - math.pi


class SubjectTracker:
    """Appearance + motion gated association; never reassign a held ID to a distant bystander."""

    def __init__(self):
        self.item = None
        self.velocity = np.zeros(2)
        self.track_id = 0
        self.last_seen = self.last_run = -math.inf
        self.state, self.reason = "searching", "initial"
        self.detector_missed = False

    def reset(self, reason):
        self.item = None
        self.velocity[:] = 0
        self.last_seen = self.last_run = -math.inf
        self.state, self.reason = "searching", reason
        self.detector_missed = False

    def due(self, now):
        # Search/reacquire on each input frame. Healthy tracking runs at up to 10 Hz.
        return self.item is None or self.detector_missed or now - self.last_run >= 0.095

    def predict(self, now):
        if self.item is None:
            return None
        dx = self.velocity * np.clip(now - self.last_seen, 0.0, 0.10)
        return replace(self.item, center=self.item.center + dx, box=self.item.box + np.tile(dx, 2))

    def update(self, candidates, now, hw):
        self.last_run = now
        if self.item is not None and now - self.last_seen > 0.60:
            self.reset("subject_timeout")
            self.last_run = now
        if not candidates:
            self.detector_missed = True
            self.state = "holding" if self.item is not None else "searching"
            self.reason = "no_person_detection"
            return self.predict(now)
        if self.item is None:
            h, w = hw
            chosen = max(
                candidates,
                key=lambda q: (
                    q.score
                    - 0.08
                    * min(
                        2.0, np.linalg.norm((q.box[:2] + q.box[2:]) * 0.5 - [w / 2, h / 2]) / max(h, w)
                    )
                ),
            )
            self.item = chosen
            self.track_id += 1
            self.velocity[:] = 0
            self.reason = "new_subject"
        else:
            prev, pred = self.item, self.predict(now)
            gap = max(0.015, now - self.last_seen)
            ranked = []
            for q in candidates:
                distance = np.linalg.norm(q.center - pred.center) / max(q.radius, prev.radius)
                scale = abs(math.log(q.radius / prev.radius))
                appearance = 0.5 * np.abs(q.appearance - prev.appearance).sum()
                roll_change = abs(angle_difference(q.angle, prev.angle))
                # The detector can reinterpret raised arms as an upside-down person.
                # Such a 180-degree flip is not credible body roll in one camera frame.
                if (
                    distance < min(1.0, 0.48 + gap)
                    and scale < 0.65
                    and appearance < 0.78
                    and roll_change < min(math.pi, 0.8 + 2.4 * gap)
                ):
                    cost = distance + 0.55 * scale + 1.15 * appearance - 0.08 * q.score
                    ranked.append((cost, q))
            if not ranked:
                self.detector_missed = True
                self.state, self.reason = "holding", "association_rejected"
                return pred
            chosen = min(ranked, key=lambda v: v[0])[1]
            # Timestamps control interpolation; don't feed pose keypoints back into acquisition.
            alpha = 1.0 - math.exp(-gap / 0.032)
            velocity = (chosen.center - prev.center) / gap
            cap = prev.radius * 3.0
            self.velocity = 0.40 * self.velocity + 0.60 * np.clip(velocity, -cap, cap)
            self.item = replace(
                chosen,
                # Interpolate the difference so an unchanged crop stays bit-identical:
                # a 1-ULP radius change can perturb the inverse pixel transform.
                center=pred.center + alpha * (chosen.center - pred.center),
                radius=prev.radius + alpha * (chosen.radius - prev.radius),
                angle=prev.angle + alpha * angle_difference(chosen.angle, prev.angle),
                appearance=0.8 * prev.appearance + 0.2 * chosen.appearance,
            )
            self.reason = "reacquired" if self.detector_missed else "matched"
        self.detector_missed = False
        self.state, self.last_seen = "tracking", now
        return self.item


def square_transform(center, radius, angle, size):
    """Original image -> upright square model pixels, including off-screen padding."""
    matrix = cv.getRotationMatrix2D(
        tuple(map(float, center)), math.degrees(angle), size / (2.0 * radius)
    )
    matrix[:, 2] += np.array([size / 2, size / 2]) - center
    return matrix


def crop_tensor(image, matrix, size):
    pixels = cv.warpAffine(
        image, matrix, (size, size), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT
    )
    return (cv.cvtColor(pixels, cv.COLOR_BGR2RGB).astype(np.float32) / 255.0)[None]


def unwarp(points, matrix):
    inverse = cv.invertAffineTransform(matrix)
    return points @ inverse[:, :2].T + inverse[:, 2]


def on_screen(p, shape):
    return np.isfinite(p).all() and 0 <= p[0] < shape[1] and 0 <= p[1] < shape[0]


def heat_support(heat, coordinate, joint):
    """Local support of the regressed landmark on that joint's independent heat map."""
    if not np.isfinite(coordinate).all():
        return 0.0
    x, y = np.rint(coordinate / 4.0).astype(int)
    if x < -2 or y < -2 or x > 65 or y > 65:
        return 0.0
    patch = heat[max(0, y - 2) : min(64, y + 3), max(0, x - 2) : min(64, x + 3), joint]
    return float(sigmoid(patch.max())) if patch.size else 0.0


class ImageSupport:
    """A disappearing textured limb is not suddenly a measured point on the torso.

    A high learned visibility flag can survive actual occlusion. A veto needs *both*
    the old region to lose image detail and the new, distant heat response to be
    weak. This is not a speed filter: a supported fast reach is immediately eligible.
    Reference patches live only for the selected track and briefly after disappearance.
    """

    def __init__(self):
        self.track = -1
        self.last = {}

    @staticmethod
    def contrast(image, p, r):
        x, y = np.rint(p).astype(int)
        patch = image[
            max(0, y - r) : min(image.shape[0], y + r + 1),
            max(0, x - r) : min(image.shape[1], x + r + 1),
        ]
        return float(np.max(np.std(patch, axis=(0, 1)))) if patch.size else 0.0

    def check(self, image, points, track, radius, now):
        if track != self.track:
            self.last.clear()
            self.track = track
        for side in ("left_", "right_"):
            for part in ("elbow", "wrist", "ankle"):
                role = side + part
                item = points.get(role)
                if not item or item["confidence_xy"] < 0.10:
                    continue
                current = np.asarray(item["pixel"])
                previous = self.last.get(role)
                r = int(np.clip(round(radius * 0.035), 3, 12))
                if previous is not None:
                    loc, texture, heat, when = previous
                    unsupported = (
                        now - when < 1.5
                        and np.linalg.norm(current - loc) > radius * 0.17
                        and texture > 12.0
                        and self.contrast(image, loc, r) < 3.0
                        and item["heat_support"] < 0.70
                        and heat - item["heat_support"] > 0.08
                    )
                    if unsupported:
                        item.update(confidence_xy=0.0, confidence_z=0.0, evidence_state="occluded")
                        continue
                self.last[role] = (current, self.contrast(image, current, r), item["heat_support"], now)


class LandmarkHeads:
    def __init__(self, body, hand):
        self.body, self.hand = body, hand

    def infer_body(self, image, selected):
        matrix = square_transform(selected.center, selected.radius, selected.angle, 256)
        out = self.body(crop_tensor(image, matrix, 256))
        screen = next(a for a in out if a.size == 195).reshape(39, 5)
        world = next(a for a in out if a.size == 117).reshape(39, 3)
        presence = float(next(a for a in out if a.size == 1).item())
        pixels = unwarp(screen[:33, :2], matrix)
        visibility, inframe = sigmoid(screen[:33, 3:5]).T
        heat = next(a for a in out if a.size == 64 * 64 * 39).reshape(64, 64, 39)
        # Per-point visibility + presence for XY. Global body score alone often drops sharply
        # on tight real crops. In that case require two coherent, visible shoulders as well.
        shoulder_ok = all(
            on_screen(pixels[i], image.shape) and visibility[i] * inframe[i] > 0.37 for i in (11, 12)
        )
        shoulder_span = np.linalg.norm(pixels[11] - pixels[12]) / selected.radius
        if not math.isfinite(presence) or (
            presence < 0.50
            and not (
                presence >= 0.06
                and selected.score >= 0.60
                and shoulder_ok
                and 0.08 < shoulder_span < 1.2
            )
        ):
            return {}, None
        root_depth = 0.5 * (world[23, 2] + world[24, 2])
        # Explicitly do not equate an NN's metrically scaled single-camera depth with measured depth.
        # Weight magnitude and per-joint visibility independently; bad depth never discards image XY.
        obs = {}
        for index, role in BODY.items():
            uv = pixels[index]
            if not np.isfinite(uv).all():
                continue
            xy = float(visibility[index] * inframe[index]) if on_screen(uv, image.shape) else 0.0
            model_score = xy
            support = heat_support(heat, screen[index, :2], index)
            xy *= float(np.clip((support - 0.10) / 0.48, 0.02, 1.0))
            dz = float(root_depth - world[index, 2])
            depth_ok = math.isfinite(dz) and abs(dz) < 1.5
            reliable = 0.52 * xy**1.4 * min(1.0, max(0.1, presence)) if depth_ok else 0.0
            obs[role] = {
                "pixel": uv.tolist(),
                "confidence_xy": xy,
                "confidence_z": reliable,
                "model_xy": model_score,
                "heat_support": support,
            }
            if depth_ok:
                obs[role]["depth"] = dz
        return obs, (pixels, visibility * inframe)

    def hands(self, image, points, detail):
        if detail is None:
            return
        pixels, confidences = detail
        for side, offsets in (("left", (15, 17, 19, 21)), ("right", (16, 18, 20, 22))):
            w, pinky, index, thumb = offsets
            wrist = points.get(side + "_wrist", {})
            if (
                wrist.get("confidence_xy", 0) < 0.46
                or max(confidences[pinky], confidences[index]) < 0.45
            ):
                continue
            mean_tip = (pixels[pinky] + pixels[index]) * 0.5
            along = mean_tip - pixels[w]
            length = np.linalg.norm(along)
            if length < 7 or length > min(image.shape[:2]) * 0.43:
                continue  # subpixel curls are not measured fingers
            center = pixels[w] + along * 0.56
            radius = max(12.0, length * 0.94, np.linalg.norm(pixels[thumb] - pixels[pinky]) * 0.88)
            matrix = square_transform(center, radius, math.atan2(along[0], -along[1]), 224)
            # Output names/order are fixed by the pinned model card.
            screen, confidence, _handedness, world = self.hand(crop_tensor(image, matrix, 224))
            score = float(confidence.item())
            if not math.isfinite(score) or score < 0.74:
                continue
            uv = unwarp(screen.reshape(21, 3)[:, :2], matrix)
            if np.linalg.norm(uv[0] - pixels[w]) > 0.52 * radius:
                continue
            wz = world.reshape(21, 3)[:, 2]
            for f, finger in enumerate(FINGERS):
                for k, part in enumerate(PARTS):
                    i = 1 + 4 * f + k
                    if not on_screen(uv[i], image.shape):
                        continue
                    xy_score = min(score, wrist["confidence_xy"])
                    j = {"pixel": uv[i].tolist(), "confidence_xy": xy_score, "confidence_z": 0.0}
                    if "depth" in wrist and np.isfinite(wz[[0, i]]).all():
                        j.update(
                            depth=float(wrist["depth"] + wz[0] - wz[i]),
                            confidence_z=min(wrist["confidence_z"], xy_score * 0.38),
                        )
                    points[f"{side}_{finger}_{part}"] = j


class CameraObserver:
    def __init__(self, model_root, delegate="cpu", fov_degrees=60.0, threads=2):
        cv.setNumThreads(max(1, min(8, int(threads))))
        gpu = (
            delegate == "gpu"
            and cv.ocl.haveOpenCL()
            and cv.dnn.DNN_TARGET_OPENCL in (cv.dnn.getAvailableTargets(cv.dnn.DNN_BACKEND_OPENCV))
        )
        folder = Path(model_root) / "models"
        self.nets = [Network(folder / n, gpu) for n in (PERSON, POSE, HAND)]
        self.detector = PersonDetector(self.nets[0])
        self.heads = LandmarkHeads(*self.nets[1:])
        self.tracker = SubjectTracker()
        self.support = ImageSupport()
        self.fov = np.clip(float(fov_degrees), 25.0, 110.0)
        self.last_shape = None
        self.previous = None
        self.last_stamp = None
        self.detect_times = []

    @property
    def device(self):
        return "OpenCV/OpenCL requested" if all(n.gpu for n in self.nets) else "OpenCV/CPU"

    def candidates(self, image, now):
        # A second person can perturb the global detector's virtual hips/radius even when
        # its face box still matches. Resolve ambiguous full-frame proposals by running the
        # same *independent detector* on the established actor's neighborhood, never on a
        # pose-derived crop. The full-frame pass remains active for loss/re-entry.
        proposals = self.detector(image)
        pred = self.tracker.predict(now)
        if pred is None or len(proposals) < 2:
            return proposals
        h, w = image.shape[:2]
        a = np.maximum([0, 0], np.floor(pred.center - 1.65 * pred.radius).astype(int))
        b = np.minimum([w, h], np.ceil(pred.center + 1.65 * pred.radius).astype(int))
        if min(b - a) < 64 or np.prod(b - a) > 0.85 * h * w:
            return proposals
        local = []
        for q in self.detector(image[a[1] : b[1], a[0] : b[0]]):
            center = q.center + a
            box = q.box + np.tile(a, 2)
            if np.linalg.norm(center - pred.center) < 0.69 * max(q.radius, pred.radius):
                local.append(
                    replace(
                        q, center=center, box=box, appearance=descriptor(image, center, q.radius, box)
                    )
                )
        if not local:
            return proposals
        return local + [
            q
            for q in proposals
            if all(np.linalg.norm(q.center - l.center) > 0.62 * max(q.radius, l.radius) for l in local)
        ]

    def observe(self, image, frame_id, timestamp_ns):
        h, w = image.shape[:2]
        now = timestamp_ns * 1.0e-9
        thumb = cv.resize(image, (24, 16), interpolation=cv.INTER_AREA).astype(np.float32)
        cut = self.previous is not None and float(np.abs(thumb - self.previous).mean()) > 57.0
        if (
            cut
            or (self.last_shape is not None and self.last_shape != (h, w))
            or (self.last_stamp is not None and not 0 < now - self.last_stamp < 0.85)
        ):
            self.tracker.reset("cut_or_clock_discontinuity")
        self.previous, self.last_shape, self.last_stamp = thumb, (h, w), now
        started = perf_counter()
        due = self.tracker.due(now)
        if due:
            selected = self.tracker.update(self.candidates(image, now), now, (h, w))
            self.detect_times.append(now)
        else:
            selected = self.tracker.predict(now)
        self.detect_times = [x for x in self.detect_times if 0 <= now - x <= 1.0]
        t1 = perf_counter()
        # Do not borrow a rejected bystander's appearance/pose during the short identity hold.
        trusted = selected is not None
        if trusted and self.tracker.detector_missed:
            # A brief detector miss is not a pose miss. Query the independently predicted
            # region only while its *current* appearance still agrees with the selected actor.
            # Never adopt an unmatched candidate or move the detector from a pose result.
            age = now - self.tracker.last_seen
            here = descriptor(image, selected.center, selected.radius, selected.box)
            trusted = age <= 0.28 and 0.5 * np.abs(here - selected.appearance).sum() < 0.43
        pts, detail = self.heads.infer_body(image, selected) if trusted else ({}, None)
        if selected is not None:
            self.support.check(image, pts, self.tracker.track_id, selected.radius, now)
        t2 = perf_counter()
        self.heads.hands(image, pts, detail)
        t3 = perf_counter()
        f = 0.5 * w / math.tan(math.radians(self.fov) * 0.5)
        return {
            "frame_id": int(frame_id),
            "timestamp_ns": str(timestamp_ns),
            "input_width": w,
            "input_height": h,
            "camera": {"fx": f, "fy": f, "cx": (w - 1) * 0.5, "cy": (h - 1) * 0.5},
            "track_id": self.tracker.track_id if selected else -1,
            "track_state": self.tracker.state,
            "track_reason": self.tracker.reason
            if pts or selected is None or self.tracker.detector_missed
            else "no_pose_evidence",
            "detection": selected.box.tolist()
            if due and selected and not self.tracker.detector_missed
            else [],
            "roi": selected.region() if selected is not None else [],
            "roi_angle": selected.angle if selected else 0.0,
            "points": pts,
            "detect_fps": len(self.detect_times),
            "detector_ran": due,
            "pose_ran": bool(trusted),
            "detect_ms": (t1 - started) * 1000,
            "pose_ms": (t2 - t1) * 1000,
            "hands_ms": (t3 - t2) * 1000,
        }
