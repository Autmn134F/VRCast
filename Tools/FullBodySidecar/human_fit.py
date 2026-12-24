"""Fit an articulated human to the original camera measurements.

Only root translation and bounded joint rotations are estimated. Perspective
and relative-depth residuals have independent robust weights. A planted foot
is a world-space objective in the SAME solve. No integrated landmark velocity,
per-frame limb resizing or downstream ground correction is required.
"""

import math
from collections import deque

import numpy as np
from human_skeleton import Skeleton, basis, exponent, logrot, orient, perp, quat, unit


def finite(x, default=0.0):
    try:
        n = float(x)
        return n if math.isfinite(n) else default
    except (TypeError, ValueError, OverflowError):
        return default


def quality(x):
    return max(0.0, min(1.0, finite(x)))


def read_point(item, width, height):
    """Absent XY never makes a valid relative-depth sample, or vice versa, disappear."""
    if not isinstance(item, dict):
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    pixel = item.get("pixel")
    if isinstance(pixel, (list, tuple, np.ndarray)) and len(pixel) == 2:
        u, v = finite(pixel[0], -1.0), finite(pixel[1], -1.0)
    else:
        u, v = -1.0, -1.0
    xy = (
        quality(item.get("confidence_xy"))
        if 0 <= u < width and 0 <= v < height
        else 0.0
    )
    z = finite(item.get("depth"), float("nan"))
    wz = quality(item.get("confidence_z")) if math.isfinite(z) else 0.0
    return (
        u if xy else 0.0,
        v if xy else 0.0,
        xy,
        z if wz else 0.0,
        wz,
        float(not bool(item.get("inferred_xy"))) if xy else 0.0,
    )


class Camera:
    def __init__(self, intr, at):
        self.f = np.array(intr[:2])
        self.c = np.array(intr[2:])
        self.at = np.asarray(at)

    def project(self, p):
        d = np.maximum(0.12, self.at[2] - p[..., 2])
        return self.c - (p[..., :2] - self.at[:2]) * self.f / d[..., None]

    def lift(self, uv, z):
        return np.r_[self.at[:2] + (self.c - uv) * (self.at[2] - z) / self.f, z]


class HumanPose:
    def __init__(self, height_m=1.70, proportions=None):
        self.h = float(np.clip(finite(height_m, 1.70), 0.5, 2.5))
        self.rig = Skeleton(self.h, proportions)
        self.reset()

    def reset(self):
        """A new person, clip cut, calibration or changed camera starts a fresh origin."""
        self.x = None
        self.cam = None
        self.key = None
        self.stamp = None
        self.last_seen = None
        self.prev_data = None
        self.prev_q = {}
        self.contacts = {}
        self.last_anchor = None
        self.range_ref = {}
        self.anchor_ranges = {}
        self.camera_range0 = None
        self.range_quality = 0.0
        self.reject_since = None
        self.support_t = {}
        self.ankle_prev = {}
        self.anchor_obs = {}
        self.age = {}
        self.last_output = None

    def _camera(self, obs, w, h):
        m = obs.get("camera") or {}
        # Horizontal FOV 60 degrees when intrinsics weren't measured.
        fl = w / (2 * math.tan(math.pi / 6))
        return np.array(
            [
                max(0.2 * w, finite(m.get("fx"), fl)),
                max(0.2 * h, finite(m.get("fy"), fl)),
                finite(m.get("cx"), w / 2),
                finite(m.get("cy"), h / 2),
            ]
        )

    def _scale_root(self, data, intr):
        rig, h = self.rig, self.h
        xy, w, z, wz = data[:, :2], data[:, 2], data[:, 3], data[:, 4]

        def pair(a, b):
            a, b = rig.mark_idx[a], rig.mark_idx[b]
            if min(w[a], w[b]) < 0.045:
                return None
            return (xy[a] + xy[b]) * 0.5

        sh = pair("left_shoulder", "right_shoulder")
        hip = pair("left_hip", "right_hip")
        estimates = []

        def scale(a, b, length, wt):
            ia, ib = rig.mark_idx[a], rig.mark_idx[b]
            if min(w[ia], w[ib]) < 0.045:
                return
            span = np.linalg.norm((xy[ia] - xy[ib]) / intr[:2])
            if span < 0.009:
                return
            dz = (z[ia] - z[ib]) if min(wz[ia], wz[ib]) > 0.22 else 0.0
            # A foreshortened shoulder line gives an upper bound, not an infinite camera distance.
            cross = math.sqrt(
                max((0.28 * length) ** 2, length * length - min(length, abs(dz)) ** 2)
            )
            estimates.append((cross / span, wt * math.sqrt(w[ia] * w[ib])))

        scale("left_shoulder", "right_shoulder", 0.218 * h, 1.0)
        scale("left_hip", "right_hip", 0.112 * h, 0.46)
        for s in ("left_", "right_"):
            scale(s + "shoulder", s + "hip", 0.286 * h, 1.8)
        if sh is not None and hip is not None:
            span = np.linalg.norm((sh - hip) / intr[:2])
            if span > 0.014:
                estimates.append((0.281 * h / span, 3.0))
        if not estimates:
            for s in ("left_", "right_"):
                scale(s + "ear", s + "shoulder", 0.112 * h, 0.5)
                scale(s + "shoulder", s + "elbow", 0.178 * h, 0.55)
        if estimates:
            vals, weights = np.array(sorted(estimates)).T
            d = vals[np.searchsorted(np.cumsum(weights), sum(weights) * 0.46)]
        else:
            d = 2.5 * h
        d = float(np.clip(d, 0.58 * h, 8 * h))
        if hip is None:
            available = [
                xy[rig.mark_idx[s + "_hip"]]
                for s in ("left", "right")
                if w[rig.mark_idx[s + "_hip"]] > 0.06
            ]
            if sh is not None:
                hip = sh + np.array((0, 0.281 * h * intr[1] / d))
                if available:
                    hip[1] = available[0][1]
            elif available:
                hip = available[0].copy()
            else:
                shoulders = [
                    xy[rig.mark_idx[s + "_shoulder"]]
                    for s in ("left", "right")
                    if w[rig.mark_idx[s + "_shoulder"]] > 0.04
                ]
                hip = (
                    np.mean(shoulders, axis=0) if shoulders else intr[2:].copy()
                ) + np.array((0, 0.281 * h * intr[1] / d))
        return d, hip

    def _segment_ranges(self, d, intr):
        """Independent pinhole distance estimates from rigid line segments.

        For normalized image rays a,b and hip-relative depths za,zb, impose
        ||(a-b)*D - a*za + b*zb||² + (za-zb)² = length². Discard end-on
        segments, for which distance is not observable. Initial values per
        segment absorb the real subject's proportions without stretching FK.
        """
        out = {}
        for side in ("left_", "right_"):
            for ka, kb, size in (
                ("shoulder", "hip", 0.285),
                ("shoulder", "elbow", 0.178),
                ("elbow", "wrist", 0.150),
                ("hip", "knee", 0.242),
                ("knee", "ankle", 0.240),
            ):
                ia, ib = self.rig.mark_idx[side + ka], self.rig.mark_idx[side + kb]
                a, b = d[ia], d[ib]
                if min(a[2], b[2]) < 0.14:
                    continue
                A = (intr[2:] - a[:2]) / intr[:2]
                B = (intr[2:] - b[:2]) / intr[:2]
                za, zb = a[3], b[3]
                if min(a[4], b[4]) < 0.13:
                    za = zb = 0.0
                length = size * self.h
                if abs(za - zb) > 0.88 * length:
                    continue
                delta = A - B
                k = delta @ delta
                if k < 0.00012:
                    continue
                c = B * zb - A * za
                q = delta @ c
                disc = q * q - k * (c @ c + (za - zb) ** 2 - length * length)
                if disc <= 0:
                    continue
                rng = (math.sqrt(disc) - q) / k
                if 0.5 * self.h < rng < 8 * self.h:
                    out[side + ka + "-" + kb] = rng
        return out

    def _anchor_ranges(self, d, intr):
        """Separate lateral/cranial evidence from the correlated long limb links."""
        out = {}
        rig = self.rig
        specs = (
            ("face", "left_eye", "right_eye", 0.038),
            ("face", "left_ear", "right_ear", 0.086),
            ("face", "left_eye", "nose", math.sqrt(0.019**2 + 0.023**2 + 0.012**2)),
            ("face", "right_eye", "nose", math.sqrt(0.019**2 + 0.023**2 + 0.012**2)),
            (
                "width",
                "left_shoulder",
                "right_shoulder",
                0.218 * rig.proportions["shoulder_width"],
            ),
            ("width", "left_hip", "right_hip", 0.112 * rig.proportions["hip_width"]),
        )
        for group, a, b, size in specs:
            x, y = d[rig.mark_idx[a]], d[rig.mark_idx[b]]
            conf = min(x[2], y[2])
            depth = min(x[4], y[4])
            span = np.linalg.norm(x[:2] - y[:2])
            if conf < 0.55 or depth < 0.20 or not (x[5] and y[5]) or span < 5.0:
                continue
            A = (intr[2:] - x[:2]) / intr[:2]
            B = (intr[2:] - y[:2]) / intr[:2]
            za, zb = x[3], y[3]
            if depth < 0.13:
                za = zb = 0.0
            size *= self.h
            if abs(za - zb) > 0.75 * size:
                continue
            delta = A - B
            k = delta @ delta
            c = B * zb - A * za
            q = delta @ c
            disc = q * q - k * (c @ c + (za - zb) ** 2 - size * size)
            if disc <= 0 or k < 0.000015:
                continue
            distance = (math.sqrt(disc) - q) / k
            if 0.5 * self.h < distance < 8 * self.h:
                quality = (
                    conf
                    * min(1.0, span / 9.0)
                    * (1 - 0.7 * abs(za - zb) / size)
                    * (0.65 + 0.35 * min(1.0, depth / 0.3))
                )
                out[(group, a, b)] = (distance, quality)
        return out

    def _range(self, d, intr):
        cur = self._segment_ranges(d, intr)
        values = [
            math.log(v / self.range_ref[k])
            for k, v in cur.items()
            if k in self.range_ref
        ]
        if len(values) < 3:
            return self.cam.at[2] - self.x[2], 0.0
        median = float(np.median(values))
        mad = float(np.median(np.abs(np.array(values) - median)))
        # One rotating arm, foreshortened trunk, or temporarily mis-scaled ROI
        # is not a change in camera distance. Only simultaneous independent lengths vote.
        support = sum(abs(v - median) < 0.14 for v in values)
        certainty = min(1.0, support / 5.0) * max(0.0, 1 - mad / 0.28)
        anchors = self._anchor_ranges(d, intr)
        groups = {}
        for group in ("face", "width"):
            candidates = [
                (
                    math.log(v / self.anchor_ranges[k][0]),
                    min(q, self.anchor_ranges[k][1]),
                )
                for k, (v, q) in anchors.items()
                if k[0] == group and k in self.anchor_ranges
            ]
            if len(candidates) < 2:
                continue
            v, q = np.array(candidates).T
            center = float(np.median(v))
            spread = (
                float(np.median(abs(v - center)))
                if len(v) > 2
                else abs(v[0] - v[1]) * 0.5
            )
            if spread > 0.22:
                continue
            weights = q * np.minimum(1.0, 0.12 / np.maximum(abs(v - center), 1e-8))
            center = float(np.average(v, weights=weights))
            groups[group] = (center, np.mean(q) * max(0, 1 - spread / 0.35), spread)
        if "face" in groups and "width" in groups:
            f, cf, sf = groups["face"]
            w, cw, sw = groups["width"]
            # Facial and transverse torso measurements only vote AGAINST
            # implausibly long distances, not in favor of a new distance:
            # width shrinkage from rotation or an uncertain model Z cannot
            # independently establish a walk away from the camera.
            alternative = float(np.average([f, w], weights=[cf, cw]))
            uncertainty = 0.025 + max(sf, sw) * 0.24 + abs(f - w) * 0.25
            excess = max(0.0, median - alternative - uncertainty)
            if excess > 0:
                evidence = (
                    3.2 * math.sqrt(cf * cw) * math.exp(-0.5 * ((f - w) / 0.18) ** 2)
                )
                blend = evidence / (max(0.2, certainty) + evidence)
                median -= blend * excess
        measured = self.camera_range0 * math.exp(float(np.clip(median, -0.82, 1.0)))
        current = self.cam.at[2] - self.x[2]
        return certainty * measured + (1 - certainty) * current, certainty

    def _impossible_torso_turn(self, d, dt):
        if self.prev_data is None:
            return False
        ix = self.rig.mark_idx
        ids = [
            ix[k] for k in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
        ]
        p = self.prev_data[ids]
        n = d[ids]
        if min(min(p[:, 2]), min(n[:, 2])) < 0.22:
            return False
        a = p[:2, :2].mean(axis=0) - p[2:, :2].mean(axis=0)
        b = n[:2, :2].mean(axis=0) - n[2:, :2].mean(axis=0)
        if min(np.linalg.norm(a), np.linalg.norm(b)) < 9.0:
            return False
        angle = math.acos(
            np.clip(np.dot(unit(a, (0, -1)), unit(b, (0, -1))), -1.0, 1.0)
        )
        # Gate the torso, not the arms: fast wrist/finger events remain observable.
        return angle > min(math.pi, math.radians(43 + 330 * dt))

    def _coherent(self, d, bracketed=False):
        ix = self.rig.mark_idx
        ok = lambda n: d[ix[n], 2] >= 0.045 and (bracketed or d[ix[n], 5] > 0)
        hits = sum(ok(s + n) for s in ("left_", "right_") for n in ("shoulder", "hip"))
        if hits < 2:
            return False
        anchors = [
            d[ix[s + n], :2]
            for s in ("left_", "right_")
            for n in ("shoulder", "hip", "ear", "elbow")
            if ok(s + n)
        ]
        return len(anchors) >= 3 and np.linalg.norm(np.ptp(anchors, axis=0)) > 8

    def _open(self, data, intr):
        d, uv = self._scale_root(data, intr)
        # Initial stance may be crouched or on one leg. Use the lower visible sole/ankle
        # if available; otherwise waist-up starts with an explicitly assumed standing height.
        where = []
        for side in ("left_", "right_"):
            for name, sole in (("ankle", 0.038), ("heel", 0.002), ("toe", 0.0)):
                a = data[self.rig.mark_idx[side + name]]
                if a[2] > 0.14 and a[5] > 0:
                    dz = a[3] if a[4] > 0.18 else 0.0
                    where.append(sole * self.h + (a[1] - intr[3]) * (d - dz) / intr[1])
        hy = self.rig.neutral_hips
        cy = hy + (uv[1] - intr[3]) * d / intr[1]
        if where:
            cy = float(np.quantile(where, 0.82))
            hy = float(
                np.clip(
                    cy + (intr[3] - uv[1]) * d / intr[1], 0.15 * self.h, 0.82 * self.h
                )
            )
            cy = hy + (uv[1] - intr[3]) * d / intr[1]
        self.cam = Camera(intr, [(uv[0] - intr[2]) * d / intr[0], cy, d])
        x = self.rig.rest.copy()
        x[:3] = [0, hy, 0]
        return x

    def _lift(self, data, zroot):
        out = {}
        for a, key in zip(data, self.rig.markers):
            if a[2] < 0.04:
                continue
            z = zroot + np.clip(a[3], -0.7 * self.h, 0.7 * self.h) * min(
                1.0, a[4] / 0.32
            )
            out[key] = self.cam.lift(a[:2], z)
        return out

    def _seed(self, data, x):
        # Deterministic geometric initialization resolves straight-limb Jacobian
        # singularities before the coupled perspective fit. Never changes bone lengths.
        rig = self.rig
        m = self._lift(data, x[2])

        def midpoint(a, b):
            return (m[a] + m[b]) * 0.5 if a in m and b in m else None

        sh = midpoint("left_shoulder", "right_shoulder")
        hp = midpoint("left_hip", "right_hip")
        up = (
            unit(sh - hp, (0, 1, 0))
            if sh is not None and hp is not None
            else np.array((0.0, 1.0, 0.0))
        )

        def torso(section, rest):
            a, b = "left_" + section, "right_" + section
            if a not in m or b not in m:
                return rest
            raw = m[b] - m[a]
            if np.linalg.norm(raw) < 0.035 * self.h:
                return rest
            lateral = unit(perp(raw, up), rest[:, 0])
            return np.column_stack((lateral, up, np.cross(lateral, up)))

        def set_local(name, world, par):
            b = rig.idx[name]
            v = logrot(par.T @ world @ rig.base[b].T)
            for j in rig.columns[b]:
                x[3 + j] = v[rig.axis[j]]

        pelvis = torso("hip", torso("shoulder", np.eye(3)))
        chest = torso("shoulder", pelvis)
        set_local("hips", pelvis, np.eye(3))
        intermediate = (
            pelvis @ exponent(np.array([logrot(pelvis.T @ chest) * 0.42]))[0][0]
        )
        set_local("spine", intermediate, pelvis)
        set_local("chest", chest, intermediate)
        ears = midpoint("left_ear", "right_ear")
        if ears is not None:
            ex = unit(m["right_ear"] - m["left_ear"], chest[:, 0])
            front = chest[:, 2]
            if "nose" in m:
                hint = m["nose"] - ears
                if np.linalg.norm(perp(hint, ex)) > 0.015 * self.h:
                    front = unit(perp(hint, ex), front)
                    # Linearized face-depth quantization must not invert the head.
                    if np.dot(front, chest[:, 2]) < -0.10:
                        front = chest[:, 2]
            hr = orient([1, 0, 0], [0, 0, 1], ex, front)
            neck = chest @ exponent(np.array([logrot(chest.T @ hr) * 0.40]))[0][0]
            set_local("neck", neck, chest)
            set_local("head", hr, neck)
        rig.bounded(x)
        p, r = rig.fk(x)
        for side, s in (("left_", -1), ("right_", 1)):
            for leg in (False, True):
                prox, mid, end = (
                    ("upper_leg", "lower_leg", "foot")
                    if leg
                    else ("upper_arm", "lower_arm", "hand")
                )
                mk, ek = ("knee", "ankle") if leg else ("elbow", "wrist")
                ib = rig.idx[side + prox]
                im = rig.idx[side + mid]
                ie = rig.idx[side + end]
                start = p[ib]
                middle = m.get(side + mk)
                tip = m.get(side + ek)
                if middle is None and tip is None:
                    continue
                L1, L2 = np.linalg.norm(rig.offset[im]), np.linalg.norm(rig.offset[ie])
                rest = rig.offset[im] / L1
                axis = np.array((1, 0, 0) if leg else (0, -s, 0))
                fold = np.cross(axis, rest)
                ref = r[ib]
                if tip is None:
                    tip = middle + (ref @ rest) * L2
                v = unit(tip - start, ref @ rest)
                length = np.clip(
                    np.linalg.norm(tip - start), abs(L1 - L2) + 0.004, L1 + L2 - 0.0002
                )
                along = (L1 * L1 - L2 * L2 + length * length) / (2 * length)
                rad = math.sqrt(max(0.0, L1 * L1 - along * along))
                natural = perp(-(ref @ fold), v)
                if not leg:
                    natural = natural + perp(chest[:, 0] * s * 0.18, v)
                natural = unit(natural, basis(v, chest[:, 1])[:, 1])
                hint = perp(middle - start, v) if middle is not None else natural * rad
                if (
                    leg
                    and np.dot(hint, natural) < 0
                    and data[rig.mark_idx[side + "knee"], 4] < 0.55
                ):
                    hint = hint - min(0.0, np.dot(hint, natural)) * natural
                # Twist is unobservable at extension: an increasingly straight
                # elbow/knee falls back continuously to an anatomy-relative plane.
                blend = min(0.91, np.linalg.norm(hint) / (0.045 * self.h)) * min(
                    1.0, rad / (0.040 * self.h)
                )
                pole = unit(
                    natural * (1 - blend) + unit(hint, natural) * blend, natural
                )
                u = unit(v * along + pole * rad, ref @ rest)
                distal = unit(v * length - u * L1, ref @ rest)
                theta = math.acos(float(np.clip(u @ distal, -1, 1)))
                y = unit(perp(distal, u), ref @ fold)
                M = orient(rest, fold, u, y)
                set_local(side + prox, M, r[rig.parent[ib]])
                j = rig.columns[im][0]
                x[3 + j] = theta if leg else -s * theta
        return rig.bounded(x)

    def _contact_flags(self, d, p, now, dt, obs):
        rig, cam, h = self.rig, self.cam, self.h
        future = obs.get("_future_foot_speed") or {}
        for side in ("left", "right"):
            b = rig.idx[side + "_foot"]
            a = d[rig.mark_idx[side + "_ankle"]]
            if a[2] < 0.08 or a[5] <= 0:
                self.support_t.pop(side, None)
                self.ankle_prev.pop(side, None)
                # No evidence of support: never lock an unseen foot to the floor.
                self.contacts.pop(side, None)
                self.anchor_obs.pop(side, None)
                continue
            # Use a short capture-time baseline instead of differentiating two
            # neighboring pixels (which can turn 1px jitter into a walking velocity).
            z = p[b, 2] if a[4] < 0.15 else p[0, 2] + a[3]
            lifted = cam.lift(a[:2], z)
            history = self.ankle_prev.setdefault(side, deque())
            while history and now - history[0][0] > 0.15:
                history.popleft()
            history.append((now, lifted, a[:2].copy()))
            age = now - history[0][0]
            m_per_px = (cam.at[2] - z) / cam.f
            delta_px = a[:2] - history[0][2]
            image_motion = max(
                0.0, np.linalg.norm(delta_px * m_per_px) - 1.35 * np.mean(m_per_px)
            )
            z_motion = min(0.18, a[4]) * max(
                0.0, abs(lifted[2] - history[0][1][2]) - 0.009 * h
            )
            speed = math.hypot(image_motion, z_motion) / max(0.025, age)
            low = lifted[1] <= 0.083 * h and p[b, 1] < 0.10 * h
            if side in self.contacts:
                old_pos, old_px = self.anchor_obs[side]
                offset = np.r_[
                    (a[:2] - old_px) * m_per_px,
                    (lifted[2] - old_pos[2]) * min(0.28, a[4]),
                ]
                if (
                    not low
                    or np.linalg.norm(offset) > 0.035 * h
                    or (age > 0.07 and speed > 0.26 * h)
                    or future.get(side, 0.0) > 0.8 * h
                ):
                    self.contacts.pop(side)
                    self.anchor_obs.pop(side, None)
                    self.support_t.pop(side, None)
            elif low and speed < 0.095 * h and future.get(side, 0.0) < 0.22 * h:
                start = self.support_t.setdefault(side, now)
                if now - start >= 0.085:
                    self.contacts[side] = p[b].copy()
                    self.anchor_obs[side] = (lifted.copy(), a[:2].copy())
            else:
                self.support_t.pop(side, None)

    def _ray_arms(self, x, d, objective):
        """Try the near/far ray–sphere branches for a weak-depth arm.

        With a nearly straight elbow the image Jacobian is first-order blind
        to flexion. A valid wrist pixel moving inward must NOT get stuck on the
        straight limit. Candidate angles, never independent output positions,
        compete under precisely the same whole-rig objective as the FK fit.
        """
        rig, cam = self.rig, self.cam

        def hits(center, uv, length):
            ray = np.r_[(cam.c - uv) / cam.f, -1.0]
            diff = center - cam.at
            t = (diff @ ray) / (ray @ ray)
            gap = cam.at + ray * t - center
            h2 = length * length - gap @ gap
            if h2 < 1e-10:
                return [center + length * unit(gap, (0, -1, 0))]
            step = math.sqrt(h2 / (ray @ ray))
            return [cam.at + ray * (t - step), cam.at + ray * (t + step)]

        best = x
        for side, sign in (("left_", -1), ("right_", 1)):
            mid = d[rig.mark_idx[side + "elbow"]]
            tip = d[rig.mark_idx[side + "wrist"]]
            if min(mid[2], tip[2]) < 0.25 or min(mid[4], tip[4]) > 0.25:
                continue
            p, r = rig.fk(best)
            b = rig.idx[side + "upper_arm"]
            m = rig.idx[side + "lower_arm"]
            e = rig.idx[side + "hand"]
            if np.linalg.norm(cam.project(p[e]) - tip[:2]) < 1.7:
                continue
            l1, l2 = np.linalg.norm(rig.offset[m]), np.linalg.norm(rig.offset[e])
            rest = np.array([float(sign), 0, 0])
            fold = np.array([0.0, 0.0, 1.0])
            score = objective(best)
            ans = best
            for elbow in hits(p[b], mid[:2], l1):
                u = unit(elbow - p[b], r[b] @ rest)
                for wrist in hits(elbow, tip[:2], l2):
                    v = unit(wrist - elbow, u)
                    angle = math.acos(np.clip(u @ v, -1, 1))
                    if angle > 2.75:
                        continue
                    bend = unit(perp(v, u), r[b] @ fold)
                    col = rig.columns[b]
                    c = np.array(col)
                    if angle < 0.23:
                        stable = unit(perp(r[b] @ fold, u), bend)
                        bend = unit(stable + angle / 0.23 * bend, stable)
                    mat = orient(rest, fold, u, bend)
                    loc = logrot(r[rig.parent[b]].T @ mat @ rig.base[b].T)
                    alt = best.copy()
                    alt[3 + c] = loc[rig.axis[c]]
                    alt[3 + rig.columns[m][0]] = -sign * angle
                    rig.bounded(alt)
                    cost = objective(alt)
                    if cost + 1e-8 < score:
                        ans = alt
                        score = cost
            best = ans
        return best

    def _fit(self, d, seed, previous, dt, initial):
        rig, h, cam = self.rig, self.h, self.cam
        ids = np.flatnonzero((d[:, 2] > 0) | (d[:, 4] > 0))
        bind = rig.bind[ids]
        target = d[ids]
        gain = rig.marker_gain[ids]
        count = len(seed)
        prev = seed if previous is None else previous
        # Shorter frame interval => more confidence in temporal proximity, but
        # no accumulated velocity extrapolation or deadband on slow deliberate motion.
        temporal = 0 if initial else min(2.3, 0.035 / max(dt, 0.012))
        tw = np.r_[np.full(3, 0.17), np.full(count - 3, 0.024 * h)] * temporal
        tw[3:6] *= 0.7
        twist = []
        if previous is not None:
            _, rprev = rig.fk(previous)
            for side in ("left_", "right_"):
                for name, lower, rest in (
                    ("upper_arm", "lower_arm", rig.offset[rig.idx[side + "lower_arm"]]),
                    ("upper_leg", "lower_leg", rig.offset[rig.idx[side + "lower_leg"]]),
                ):
                    b = rig.idx[side + name]
                    cols = np.array(rig.columns[b])
                    localv = previous[3 + cols]
                    # Penalize ONLY twist in the parent's moving frame when a
                    # nearly extended hinge provides little independent roll evidence.
                    axis = rprev[rig.parent[b]].T @ rprev[b] @ unit(rest, (0, 1, 0))
                    jl = exponent(localv[None])[1][0]
                    hinge = abs(previous[3 + rig.columns[rig.idx[side + lower]][0]])
                    weight = (
                        (0.024 + 0.12 * max(0.0, 1 - hinge / 0.72))
                        * h
                        * min(1.4, math.sqrt(0.05 / max(dt, 0.014)))
                    )
                    row = np.zeros(count)
                    row[3 + cols] = weight * (axis @ jl)
                    twist.append(row)
        twist = np.array(twist) if twist else None
        nw = rig.prior * h
        contacts = list(self.contacts)
        feet = np.array([rig.idx[s + "_foot"] for s in contacts], int)
        ground = np.array(
            [
                rig.mark_idx[s + "_" + j]
                for s in ("left", "right")
                for j in ("heel", "toe")
                if d[rig.mark_idx[s + "_" + j], 2] > 0.12
            ],
            int,
        )
        # Keep absolute depth observable only to the extent warranted by the image.
        # Reprojection plus fixed shoulder/torso lengths determines distance as the subject moves.
        rzref = (
            self.cam.at[2] - self._range_hint if self._range_hint is not None else 0.0
        )
        range_weight = 0.13 if initial else 0.75 + 0.55 * (1 - self.range_quality)

        def linear(x, derivatives):
            if derivatives:
                p, r, axes = rig.fk(x, True)
            else:
                p, r = rig.fk(x)
            pts = rig.positions(p, r, ids)
            dep = np.maximum(0.12, cam.at[2] - pts[:, 2])
            projected = cam.project(pts)
            # Scale pixels to metres at their estimated camera range. Each residual
            # retains its separate quality and Huber influence. The depth derivative
            # includes the root because the model reports HIP-RELATIVE depth.
            errxy = (target[:, :2] - projected) * (dep[:, None] / cam.f)
            errz = target[:, 3] - (pts[:, 2] - x[2])

            def robust(e, cap):
                return np.minimum(1.0, np.sqrt(cap / np.maximum(e, 1e-9)))

            xyw = (
                gain
                * target[:, 2] ** 0.68
                * robust(np.linalg.norm(errxy, axis=1), 0.070 * h)
            )
            zw = 0.40 * gain * target[:, 4] ** 0.8 * robust(abs(errz), 0.052 * h)
            e = [
                (xyw[:, None] * errxy).ravel(),
                zw * errz,
                tw * (prev - x),
                nw * (rig.rest[3:] - x[3:]),
                np.array([range_weight * (rzref - x[2])]),
            ]
            if twist is not None:
                e.append(twist @ (prev - x))
            if derivatives:
                J = rig.jac(pts, bind, p, axes)
                # d projection/dZ has the same sign as (projected-principal).
                S = (projected - cam.c) / cam.f
                Jxy = -J[:, :2, :] + S[:, :, None] * J[:, 2:3, :]
                Jz = J[:, 2, :].copy()
                Jz[:, 2] -= 1.0
                m = [
                    (xyw[:, None, None] * Jxy).reshape(-1, count),
                    zw[:, None] * Jz,
                    np.diag(tw),
                    np.pad(np.diag(nw), ((0, 0), (3, 0))),
                    np.eye(1, count, 2) * range_weight,
                ]
                if twist is not None:
                    m.append(twist)
            if contacts:
                target_pos = np.array([self.contacts[s] for s in contacts])
                wcontact = 2.4
                e.append((wcontact * (target_pos - p[feet])).ravel())
                if derivatives:
                    m.append(
                        wcontact * rig.jac(p[feet], feet, p, axes).reshape(-1, count)
                    )
            if len(ground):
                soles = rig.positions(p, r, ground)
                active = soles[:, 1] < 0.0
                if np.any(active):
                    e.append(-4.5 * soles[active, 1])
                    if derivatives:
                        m.append(
                            4.5
                            * rig.jac(soles[active], rig.bind[ground][active], p, axes)[
                                :, 1, :
                            ]
                        )
            return (
                (np.concatenate(e), np.vstack(m)) if derivatives else np.concatenate(e)
            )

        x = seed.copy()
        if np.any(d[:, 4] < 0.25):

            def criterion(angles):
                residual = linear(angles, False)
                return residual @ residual

            x = self._ray_arms(x, d, criterion)
        iters = 14 if initial else 5
        damping = 0.017 * h
        for i in range(iters):
            e, A = linear(x, True)
            H = A.T @ A
            grad = A.T @ e
            H.flat[:: count + 1] += damping**2
            try:
                step = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                break
            if np.max(abs(step)) < 0.0004:
                break
            # Prevent poorly observed twists from making a full revolution in one step.
            step[:3] = np.clip(step[:3], -0.15 * h, 0.15 * h)
            step[3:] = np.clip(step[3:], -0.42, 0.42)
            cost = e @ e
            for alpha in (1.0, 0.42, 0.15):
                y = rig.bounded(x + alpha * step)
                y[:3] = np.clip(
                    y[:3],
                    [-4 * h, -0.12 * h, -4 * h],
                    [4 * h, 1.55 * h, cam.at[2] - 0.32 * h],
                )
                if previous is not None:
                    # Trust region in capture-time metres for the pelvis, NOT
                    # for the wrists. Monocular scale cannot justify teleportation.
                    travel = h * (
                        np.array([2.65, 2.35, 0.75 + 0.70 * self.range_quality])
                        * min(dt, 0.2)
                        + 0.004
                    )
                    y[:3] = np.clip(y[:3], previous[:3] - travel, previous[:3] + travel)
                ey = linear(y, False)
                if ey @ ey < cost - 1e-12:
                    x = y
                    damping = max(damping * 0.74, 0.009 * h)
                    break
            else:
                damping *= 2.5
                if damping > 0.20 * h:
                    break
        return x

    def _empty(self, obs, track):
        return {
            "version": 5,
            "frame_id": int(obs.get("frame_id", 0)),
            "timestamp_ns": str(obs.get("timestamp_ns", "0")),
            "input_width": int(obs.get("input_width", 0)),
            "input_height": int(obs.get("input_height", 0)),
            "track_id": track,
            "skeleton_ok": False,
            "person_height": self.h,
            "floor_y": 0.0,
            "left_foot_contact": False,
            "right_foot_contact": False,
            "valid_observations": 0,
            "reliability": 0.0,
            "reprojection_rms_px": 0.0,
            "joints": [],
        }

    def solve(self, obs):
        rig = self.rig
        w = int(obs.get("input_width", 0))
        h = int(obs.get("input_height", 0))
        track = int(obs.get("track_id", -1))
        out = self._empty(obs, track)
        if w < 2 or h < 2:
            self.reset()
            return out
        t = finite(obs.get("timestamp_ns")) * 1e-9
        intr = self._camera(obs, w, h)
        key = (track, w, h, *intr)
        if (self.stamp is not None and (t <= self.stamp or t - self.stamp > 0.85)) or (
            self.key is not None
            and (key[1:] != self.key[1:] or (track >= 0 and track != self.key[0]))
        ):
            self.reset()
        dt = t - self.stamp if self.stamp is not None else 1 / 30.0
        self.stamp = t
        raw = obs.get("points") or {}
        d = np.array([read_point(raw.get(k), w, h) for k in rig.markers])
        d[abs(d[:, 3]) > self.h * 0.91, 4] = 0.0
        d[d[:, 4] <= 0, 3] = 0.0
        anchored = self._coherent(d, bool(obs.get("_bracketed")))
        outlier = track >= 0 and anchored and self._impossible_torso_turn(d, dt)
        if outlier:
            if self.reject_since is None:
                self.reject_since = t
            outlier = t - self.reject_since < 0.20
        else:
            self.reject_since = None
        if track >= 0 and anchored and not outlier:
            self.last_anchor = t
        # A visible limb still gets to move through a short torso occlusion, but
        # isolated extremities cannot acquire a synthetic person or move the root forever.
        partial = (
            self.x is not None
            and self.last_anchor is not None
            and t - self.last_anchor < 0.38
            and np.count_nonzero((d[:, 2] > 0.12) & (d[:, 5] > 0)) >= 2
        )
        if track < 0 or outlier or not (anchored or partial):
            if self.last_seen is None or t - self.last_seen > 0.26:
                self.reset()
                return out
            # Brief total occlusion: HOLD, fade and explicitly mark EVERY joint inferred.
            # Never re-label a stale measurement as current or keep stale contact anchors.
            self.contacts.clear()
            self.support_t.clear()
            self.ankle_prev.clear()
            self.anchor_obs.clear()
            if self.last_output:
                out["track_id"] = self.last_output["track_id"]
                out["camera_position"] = self.last_output["camera_position"]
                out["camera_intrinsics"] = self.last_output["camera_intrinsics"]
                out["solve_state"] = "held_outlier" if outlier else "held_occlusion"
                factor = max(0.0, 1 - (t - self.last_seen) / 0.26)
                out.update(
                    skeleton_ok=True,
                    joints=[
                        dict(
                            j,
                            tracking_state="inferred",
                            confidence=j["confidence"] * factor,
                        )
                        for j in self.last_output["joints"]
                    ],
                    reliability=self.last_output["reliability"] * factor,
                )
            return out
        self.key = key
        self.last_seen = t
        initial = self.x is None
        if initial:
            seed = self._open(d, intr)
            self._range_hint = self.cam.at[2]
            self.range_ref = self._segment_ranges(d, intr)
            self.anchor_ranges = self._anchor_ranges(d, intr)
            seed = self._seed(d, seed)
        else:
            seed = self.x
            self._range_hint, self.range_quality = self._range(d, intr)
        basep = rig.fk(seed)[0]
        self._contact_flags(d, basep, t, dt, obs)
        identical = (
            not initial
            and self.prev_data is not None
            # Treat only machine-scale roundoff from image/affine round trips
            # as identical. This is not a movement deadband; a real subpixel
            # displacement stays eligible and tiny changes accumulate vs the
            # last measurement that actually corrected the pose.
            and np.max(np.abs(self.prev_data - d)) <= 1e-10
        )
        if not identical:
            self.x = self._fit(d, seed, self.x, dt, initial)
            if initial:
                # The first fitted pelvis defines horizontal/depth origin, not
                # the initial geometric guess. Shift the camera by the same gauge.
                shift = self.x[[0, 2]].copy()
                self.x[[0, 2]] = 0.0
                self.cam.at[[0, 2]] -= shift
                self.camera_range0 = float(self.cam.at[2])
            self.prev_data = d.copy()
        p, r = rig.fk(self.x)
        # An optional finger solve refines the hand's child rotations only; it cannot
        # move the wrist, the human root, or the articulated body to follow a bad fingertip.
        fingers = self._hands(raw, w, h, p, r)
        mark = rig.positions(p, r, np.arange(len(d)))
        projected = self.cam.project(mark)
        used = (d[:, 2] > 0.03) & (d[:, 5] > 0)
        err = np.linalg.norm(projected - d[:, :2], axis=1)
        rms = (
            math.sqrt(float(np.average(err[used] ** 2, weights=d[used, 2])))
            if np.any(used)
            else 0.0
        )
        mean = float(np.average(d[used, 2])) if np.any(used) else 0.0
        normalized = rms / max(
            24.0, self.cam.f[1] * self.h / max(0.2, self.cam.at[2] - self.x[2])
        )
        out.update(
            skeleton_ok=True,
            solve_state="tracked",
            left_foot_contact="left" in self.contacts,
            right_foot_contact="right" in self.contacts,
            valid_observations=int(np.sum(used)),
            reliability=mean * math.exp(-3 * normalized),
            reprojection_rms_px=rms,
            camera_position=self.cam.at.tolist(),
            camera_intrinsics=[*self.cam.f, *self.cam.c],
        )
        torso = [
            d[rig.mark_idx[s + k], 2]
            for s in ("left_", "right_")
            for k in ("shoulder", "hip")
        ]
        pelvis_q = max(torso)
        direct = {
            "upper_arm": "shoulder",
            "lower_arm": "elbow",
            "hand": "wrist",
            "upper_leg": "hip",
            "lower_leg": "knee",
            "foot": "ankle",
            "toes": "toe",
        }
        for b, name in enumerate(rig.names):
            q = pelvis_q * 0.70
            measured = False
            if "_" in name:
                side, part = name.split("_", 1)
                if part in direct:
                    i = rig.mark_idx[side + "_" + direct[part]]
                    q = float(d[i, 2])
                    measured = bool(q > 0.025 and d[i, 5])
                    if not measured:
                        last = self.age.get(name)
                        q = (
                            max(q, 0.65 * math.exp(-(t - last) / 0.24))
                            if last is not None
                            else q
                        )
                    else:
                        self.age[name] = t
                if part == "shoulder":
                    q = float(d[rig.mark_idx[side + "_shoulder"], 2]) * 0.8
            elif name in ("head", "neck"):
                q = (
                    max(
                        d[rig.mark_idx[n], 2] for n in ("left_ear", "right_ear", "nose")
                    )
                    * 0.9
                )
            out["joints"].append(self._joint(name, p[b], r[b], q, measured))
        out["joints"].extend(fingers)
        self.last_output = out
        return out

    def _joint(self, role, p, r, q, measured):
        rot = quat(r)
        old = self.prev_q.get(role)
        if old is not None and old @ rot < 0:
            rot = -rot
        self.prev_q[role] = rot
        return {
            "role": role,
            "position": p.tolist(),
            "rotation": rot.tolist(),
            "confidence": float(q),
            "tracking_state": "observed" if measured else "inferred",
            "pixel": self.cam.project(p).tolist(),
        }

    def _hands(self, raw, w, h, p, r):
        out = []
        for side, sign in (("left", -1), ("right", 1)):
            k = side + "_"
            wi = self.rig.idx[k + "hand"]
            wrist = p[wi]
            hand = r[wi]

            # Confidence in the hand head does not offset the body wrist measurement.
            def read(key, k=k, wrist=wrist):
                a = read_point(raw.get(k + key), w, h)
                if a[2] < 0.065 or not a[5]:
                    return None
                dz = (
                    self.x[2] + a[3]
                    if a[4] > 0.12 and abs(a[3]) < 0.8 * self.h
                    else wrist[2]
                )
                point = self.cam.lift(np.array(a[:2]), dz)
                if np.linalg.norm(point - wrist) > 0.18 * self.h:
                    return None
                return point, a[2]

            a = read("index_proximal")
            b = read("little_proximal")
            if a is None or b is None:
                continue
            forward = (a[0] + b[0]) * 0.5 - wrist
            across = a[0] - b[0]
            if (
                np.linalg.norm(forward) < 0.014 * self.h
                or np.linalg.norm(across) < 0.006 * self.h
            ):
                continue
            axis = np.array([sign, 0, 0])
            thumbward = np.array([0.0, 0, 1.0])
            # The dorsal plane is often edge-on. Use forearm twist unless spread/depth
            # supplies a non-collinear palm basis; never let the MCP pair flip a wrist.
            along = unit(forward, hand @ axis)
            spread = perp(across, along)
            if np.linalg.norm(spread) < 0.011 * self.h:
                spread = hand @ thumbward
            palm = orient(axis, thumbward, along, spread)
            rel = logrot(hand.T @ palm)
            angle = np.linalg.norm(rel)
            rel *= min(1.0, 1.45 / max(angle, 1e-8))
            palm = hand @ exponent(rel[None])[0][0]
            r[wi] = palm
            for f, base, length in (
                ("thumb", (0.021, 0.020), (0.019, 0.016, 0.014)),
                ("index", (0.052, 0.014), (0.024, 0.015, 0.011)),
                ("middle", (0.056, 0.002), (0.027, 0.017, 0.011)),
                ("ring", (0.052, -0.010), (0.024, 0.016, 0.010)),
                ("little", (0.045, -0.020), (0.018, 0.012, 0.009)),
            ):
                names = [
                    f + "_" + s for s in ("proximal", "intermediate", "distal", "tip")
                ]
                obs = [read(n) for n in names]
                if obs[0] is None or obs[1] is None:
                    continue
                at = wrist + palm @ np.array(
                    [sign * base[0] * self.h, 0, base[1] * self.h]
                )
                rest = unit(np.array([sign, 0, 0.68 if f == "thumb" else 0.0]), axis)
                parent = palm
                for j in range(3):
                    if obs[j] is None or obs[j + 1] is None:
                        break
                    delta = obs[j + 1][0] - obs[j][0]
                    if np.linalg.norm(delta) < 0.0015 * self.h:
                        break
                    aim = unit(delta, parent @ rest)
                    # Parallel transport (minimum swing): no inferred axial twist from a line segment.
                    v = parent.T @ aim
                    cross = np.cross(rest, v)
                    sa = np.linalg.norm(cross)
                    ang = min(1.76, math.atan2(sa, np.dot(rest, v)))
                    rv = unit(cross, thumbward) * ang
                    mat = parent @ exponent(rv[None])[0][0]
                    out.append(
                        self._joint(
                            k + names[j], at, mat, min(obs[j][1], obs[j + 1][1]), True
                        )
                    )
                    at = at + mat @ rest * (length[j] * self.h)
                    parent = mat
        return out
