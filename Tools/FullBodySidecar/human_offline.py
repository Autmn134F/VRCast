"""Recorded-video shot calibration and bounded, two-sided evidence fitting."""

import math
from collections import deque

import numpy as np
from human_fit import HumanPose, finite, read_point


def calibrate_proportions(samples, height_m=1.7):
    """A conservative pre-fit from multiple high-quality two-sided observations.

    The torso/height provides a scale gauge; pinhole rays plus relative-depth
    evidence yield segment lengths. Reject inconsistent sides and unstable
    samples. No camera- or avatar-dependent lengths escape into the human rig.
    """
    h = float(np.clip(finite(height_m, 1.7), 0.5, 2.5))
    values = {}
    seen = set()
    nominal = {
        "upper_arm": 0.178,
        "forearm": 0.150,
        "thigh": 0.242,
        "shin": 0.240,
        "shoulder_width": 0.218,
        "hip_width": 0.112,
    }
    for o in samples:
        if int(o.get("track_id", -1)) < 0:
            continue
        width, height = o.get("input_width", 0), o.get("input_height", 0)
        if not width or not height:
            continue
        c = o.get("camera") or {}
        f = np.array([finite(c.get("fx")), finite(c.get("fy"))])
        if min(f) < 1:
            continue
        center = np.array(
            [finite(c.get("cx"), width / 2), finite(c.get("cy"), height / 2)]
        )
        points = {
            k: read_point(v, width, height) for k, v in (o.get("points") or {}).items()
        }

        def get(n, points=points):
            p = points.get(n)
            if (
                p is None
                or p[2] < 0.66
                or p[4] < 0.22
                or not p[5]
                or abs(p[3]) > 0.8 * h
            ):
                return None
            return np.array(p[:2]), p[3]

        core = [
            get(side + k) for k in ("shoulder", "hip") for side in ("left_", "right_")
        ]
        if any(v is None for v in core):
            continue
        signature = tuple(round(float(q), 3) for a, z in core for q in a)
        if signature in seen:
            continue
        seen.add(signature)
        sh = (core[0][0] + core[1][0]) * 0.5
        hp = (core[2][0] + core[3][0]) * 0.5
        zsh = (core[0][1] + core[1][1]) * 0.5
        zhp = (core[2][1] + core[3][1]) * 0.5
        dz = zsh - zhp
        span = np.linalg.norm((sh - hp) / f)
        if span < 0.02 or abs(dz) > 0.18 * h:
            continue
        distance = math.sqrt((0.281 * h) ** 2 - dz * dz) / span
        if not 0.5 * h < distance < 8 * h:
            continue

        def point(n, center=center, distance=distance, f=f):
            u = get(n)
            return (
                None
                if u is None
                else np.r_[(center - u[0]) * (distance - u[1]) / f, u[1]]
            )

        def observe(role, side, na, nb):
            a, b = point(na), point(nb)
            if a is None or b is None:
                return
            k = np.linalg.norm(a - b) / (nominal[role] * h)
            if 0.69 < k < 1.34:
                values.setdefault((role, side), []).append(k)

        for side in ("left_", "right_"):
            for role, a, b in (
                ("upper_arm", "shoulder", "elbow"),
                ("forearm", "elbow", "wrist"),
                ("thigh", "hip", "knee"),
                ("shin", "knee", "ankle"),
            ):
                observe(role, side, side + a, side + b)
        for n in ("shoulder", "hip"):
            observe(n + "_width", "both", "left_" + n, "right_" + n)
    profile = {}
    for role in nominal:
        sides = ("both",) if role.endswith("_width") else ("left_", "right_")
        means = []
        for side in sides:
            vals = values.get((role, side), [])
            if len(vals) < 3:
                break
            median = np.median(vals)
            if np.median(np.abs(np.array(vals) - median)) > 0.067:
                break
            means.append(median)
        if len(means) != len(sides) or max(means) - min(means) > 0.14:
            continue
        profile[role] = float(np.clip(1.0 + 0.62 * (np.mean(means) - 1), 0.90, 1.10))
    return profile


class OfflinePose:
    """Bounded two-sided observation fit, followed by the same canonical FK solve.

    Keeps <0.55 s of source samples even on long videos. An actual cut/ID
    change is a hard boundary. Gaps require two genuine endpoints. Real 2D
    observations are never discarded for bad depth or mislabeled as repaired.
    """

    WINDOW = 0.24

    def __init__(self, height_m=1.70):
        self.solver = HumanPose(height_m)
        self.past = deque()
        self.pending = deque()
        self.last_t = None
        self.key = None
        self.shape_ready = False

    @staticmethod
    def _time(o):
        return finite(o.get("timestamp_ns")) * 1e-9

    def push(self, obs):
        t = self._time(obs)
        key = (
            obs.get("track_id", -1),
            obs.get("input_width"),
            obs.get("input_height"),
            tuple(sorted((obs.get("camera") or {}).items())),
        )
        output = []
        if self.key != key or (
            self.last_t is not None and (t <= self.last_t or t - self.last_t > 0.55)
        ):
            output.extend(self.finish())
            self.solver = HumanPose(self.solver.h)
            self.shape_ready = False
        self.key = key
        self.last_t = t
        self.pending.append((t, obs))
        while (len(self.pending) > 1 and t - self.pending[0][0] >= self.WINDOW) or len(
            self.pending
        ) > 64:
            output.append(self._take())
        return output

    def finish(self):
        output = []
        while self.pending:
            output.append(self._take())
        self.past.clear()
        self.key = None
        self.last_t = None
        return output

    def _take(self):
        t, raw = self.pending.popleft()
        if not self.shape_ready:
            profile = calibrate_proportions(
                [raw] + [o for _, o in self.pending], self.solver.h
            )
            self.solver = HumanPose(self.solver.h, profile)
            self.shape_ready = True
        while self.past and (t - self.past[0][0] > self.WINDOW or len(self.past) > 64):
            self.past.popleft()
        w, h = raw.get("input_width", 0), raw.get("input_height", 0)
        points = {k: dict(v) for k, v in (raw.get("points") or {}).items()}
        future_speed = {}
        if raw.get("track_id", -1) >= 0 and self.past and self.pending:
            hgt = self.solver.h
            # Camera-distance estimate only sets a robust speed/rejection scale,
            # not a per-frame change in the person's skeleton dimensions.
            ref = self.solver.cam
            scale = (
                (ref.at[2] - self.solver.x[2]) / np.mean(ref.f)
                if ref is not None and self.solver.x is not None
                else hgt / max(80, h * 0.68)
            )
            body = self.solver.rig.markers
            for k in body:
                dst = points.get(k, {})
                now = read_point(dst, w, h)
                for dep in (False, True):
                    index = 4 if dep else 2

                    def candidate(pair, k=k, index=index, dep=dep):
                        time, o = pair
                        a = read_point((o.get("points") or {}).get(k), w, h)
                        return (
                            time,
                            a[index],
                            np.array([a[3]]) if dep else np.asarray(a[:2]),
                        )

                    l = next(
                        (v for v in map(candidate, reversed(self.past)) if v[1] > 0.08),
                        None,
                    )
                    u = next(
                        (v for v in map(candidate, self.pending) if v[1] > 0.08), None
                    )
                    if not l or not u or u[0] - l[0] > self.WINDOW or u[0] <= l[0]:
                        continue
                    dt = u[0] - l[0]
                    span = np.linalg.norm(u[2] - l[2]) * (1.0 if dep else scale)
                    if span > 0.035 * hgt + 3.3 * hgt * dt:
                        continue
                    if not dep and k in ("left_ankle", "right_ankle") and now[2] > 0.08:
                        future_speed[k.split("_")[0]] = (
                            np.linalg.norm(u[2] - np.array(now[:2]))
                            * scale
                            / max(0.015, u[0] - t)
                        )
                    linear = l[2] + (u[2] - l[2]) * ((t - l[0]) / dt)
                    if now[index] <= 0:
                        wt = 0.56 * min(l[1], u[1]) * (1 - 0.35 * dt / self.WINDOW)
                        value = linear
                        dst["inferred_z" if dep else "inferred_xy"] = True
                    else:
                        # Two-sided, time-linear kernel for weak measured components.
                        # At a quick change of direction keep the current evidence.
                        current = np.array([now[3]]) if dep else np.array(now[:2])
                        discrepancy = np.linalg.norm(current - linear) * (
                            1.0 if dep else scale
                        )
                        gain = (
                            0.35
                            * (1 - now[index])
                            * max(0.0, 1 - discrepancy / (0.045 * hgt))
                        )
                        value = current + (linear - current) * gain
                        wt = now[index]
                    if dep:
                        dst.update(depth=float(value[0]), confidence_z=wt)
                    else:
                        dst.update(pixel=value.tolist(), confidence_xy=wt)
                if dst:
                    points[k] = dst
        solved = self.solver.solve(
            dict(raw, points=points, _bracketed=True, _future_foot_speed=future_speed)
        )
        self.past.append((t, raw))
        return raw, solved
