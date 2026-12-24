"""Fixed human rig in metres. +X image-left, +Y up, +Z toward the camera.

Local pose coordinates are constrained rotation vectors relative to an arms-down
anatomical neutral. The exported rotation, however, is always the WORLD delta
from a canonical identity-axis T pose. Positions come solely from FK.
"""

import math

import numpy as np


def unit(v, fallback):
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.asarray(fallback, dtype=float)


def perp(v, axis):
    return v - axis * np.dot(v, axis)


def skew(v):
    x, y, z = np.moveaxis(v, -1, 0)
    o = np.zeros_like(x)
    return np.stack((o, -z, y, z, o, -x, -y, x, o), axis=-1).reshape(
        v.shape[:-1] + (3, 3)
    )


def exponent(v):
    """Batched exponential and SO(3) left Jacobian for additive local rotvecs."""
    t = np.linalg.norm(v, axis=-1)[:, None, None]
    k = skew(v)
    k2 = k @ k
    a = np.sinc(t / math.pi)
    b = 0.5 * np.sinc(t / (2 * math.pi)) ** 2
    t2 = t * t
    c = np.where(t2 < 1e-6, 1 / 6 - t2 / 120, (1 - a) / np.maximum(t2, 1e-16))
    eye = np.eye(3)
    return eye + a * k + b * k2, eye + b * k + c * k2


def quat(m):
    """Stable XYZW rotation quaternion even at a half-turn."""
    q = np.array(
        (
            1 + m[0, 0] - m[1, 1] - m[2, 2],
            1 - m[0, 0] + m[1, 1] - m[2, 2],
            1 - m[0, 0] - m[1, 1] + m[2, 2],
            1 + np.trace(m),
        )
    )
    i = int(np.argmax(q))
    v = 0.5 * math.sqrt(max(1e-12, q[i]))
    j, k = (i + 1) % 3, (i + 2) % 3
    if i == 3:
        q[:] = (
            (m[2, 1] - m[1, 2]) / (4 * v),
            (m[0, 2] - m[2, 0]) / (4 * v),
            (m[1, 0] - m[0, 1]) / (4 * v),
            v,
        )
    else:
        q[i], q[j], q[k], q[3] = (
            v,
            (m[j, i] + m[i, j]) / (4 * v),
            (m[k, i] + m[i, k]) / (4 * v),
            (m[k, j] - m[j, k]) / (4 * v),
        )
    return q / np.linalg.norm(q)


def logrot(m):
    q = quat(m)
    if q[3] < 0:
        q = -q
    n = np.linalg.norm(q[:3])
    return q[:3] * (2 * math.atan2(n, q[3]) / n if n > 1e-9 else 2.0)


def basis(axis, hint):
    axis = unit(axis, (0, 1, 0))
    v = perp(hint, axis)
    if np.linalg.norm(v) < 1e-7:
        v = perp(np.eye(3)[np.argmin(abs(axis))], axis)
    v = unit(v, (1, 0, 0))
    return np.column_stack((axis, v, np.cross(axis, v)))


def orient(a, b, x, y):
    return basis(x, y) @ basis(a, b).T


class Skeleton:
    def __init__(self, height, proportions=None):
        self.height = height
        self.names, parents, offsets, bases = [], [], [], []
        self.idx, self.columns, owners, axes, lo, hi, rest, prior = (
            {},
            {},
            [],
            [],
            [],
            [],
            [],
            [],
        )

        def add(name, parent, offset, limits=(), default=(0, 0, 0), base=(0, 0, 0)):
            b = len(self.names)
            self.idx[name] = b
            self.names.append(name)
            parents.append(self.idx[parent] if parent is not None else -1)
            offsets.append(np.array(offset) * height)
            bases.append(exponent(np.array([base], dtype=float))[0][0])
            self.columns[b] = []
            for axis, lower, upper, penalty in limits:
                self.columns[b].append(len(owners))
                owners.append(b)
                axes.append(axis)
                lo.append(lower)
                hi.append(upper)
                rest.append(default[axis])
                prior.append(penalty)
            return b

        def ball(bounds, weight):
            return [(i, -limit, limit, weight[i]) for i, limit in enumerate(bounds)]

        def both(angle, weight):
            return ball((angle, angle, angle), (weight, weight, weight))

        add("hips", None, (0, 0, 0), both(math.pi, 0.007))
        add("spine", "hips", (0, 0.091, 0), both(0.43, 0.050))
        add("chest", "spine", (0, 0.096, 0), both(0.63, 0.040))
        add("neck", "chest", (0, 0.118, 0), both(0.58, 0.045))
        add("head", "neck", (0, 0.076, 0), both(0.78, 0.027))
        for side, s in (("left", -1), ("right", 1)):
            k = side + "_"
            add(
                k + "shoulder",
                "chest",
                (s * 0.023, 0.082, 0),
                [(1, -0.42, 0.42, 0.045), (2, -0.38, 0.38, 0.050)],
            )
            add(
                k + "upper_arm",
                k + "shoulder",
                (s * 0.086, 0, 0),
                ball((2.94, 2.30, 3.06), (0.012, 0.023, 0.012)),
                base=(0, 0, -s * 1.34),
            )
            add(
                k + "lower_arm",
                k + "upper_arm",
                (s * 0.178, 0, 0),
                [(1, -2.72 if s == 1 else 0.0, 0.0 if s == 1 else 2.72, 0.008)],
                default=(0, -s * 0.17, 0),
            )
            add(k + "hand", k + "lower_arm", (s * 0.150, 0, 0))
            add(
                k + "upper_leg",
                "hips",
                (s * 0.056, -0.012, 0),
                [
                    (0, -2.64, 0.94, 0.015),
                    (1, -1.06, 1.06, 0.033),
                    (2, -1.10, 1.10, 0.018),
                ],
            )
            add(
                k + "lower_leg",
                k + "upper_leg",
                (0, -0.242, 0),
                [(0, 0.0, 2.74, 0.009)],
                default=(0.10, 0, 0),
            )
            add(
                k + "foot",
                k + "lower_leg",
                (0, -0.240, 0),
                [
                    (0, -0.85, 1.27, 0.022),
                    (1, -0.77, 0.77, 0.035),
                    (2, -0.61, 0.61, 0.030),
                ],
            )
            add(k + "toes", k + "foot", (0, -0.038, 0.089))
        self.parent, self.offset, self.base = (
            np.array(parents),
            np.array(offsets),
            np.array(bases),
        )
        # Ratios are fitted before the first pose of a shot (never per frame).
        # Left/right lengths are symmetric. Preserve standing height exactly
        # when redistributing thigh/shin; arms do not determine stature.
        self.proportions = {
            name: 1.0
            for name in (
                "upper_arm",
                "forearm",
                "thigh",
                "shin",
                "shoulder_width",
                "hip_width",
            )
        }
        if proportions:
            for name in self.proportions:
                value = float(proportions.get(name, 1.0))
                if np.isfinite(value):
                    self.proportions[name] = float(np.clip(value, 0.88, 1.12))
        norm = (
            0.242 * self.proportions["thigh"] + 0.240 * self.proportions["shin"]
        ) / 0.482
        for name in ("thigh", "shin"):
            self.proportions[name] /= norm
        for side in ("left_", "right_"):
            for n, f in (
                ("lower_arm", "upper_arm"),
                ("hand", "forearm"),
                ("lower_leg", "thigh"),
                ("foot", "shin"),
            ):
                self.offset[self.idx[side + n]] *= self.proportions[f]
            for n, f in (
                ("shoulder", "shoulder_width"),
                ("upper_arm", "shoulder_width"),
                ("upper_leg", "hip_width"),
            ):
                self.offset[self.idx[side + n], 0] *= self.proportions[f]
        self.owner, self.axis = np.array(owners), np.array(axes)
        self.lo, self.hi = np.array(lo), np.array(hi)
        self.rest = np.r_[np.zeros(3), np.array(rest)]
        self.prior = np.array(prior)
        self.neutral_hips = (0.012 + 0.242 + 0.240 + 0.038) * height
        n = len(self.names)
        anc = np.eye(n, dtype=bool)
        for b, p in enumerate(parents):
            if p >= 0:
                anc[b] |= anc[p]
        self.ancestor = anc[:, self.owner]
        self.markers, bind, local, gain = [], [], [], []

        def marker(key, b, off=(0, 0, 0), w=1.0):
            self.markers.append(key)
            bind.append(self.idx[b])
            local.append(np.array(off) * height)
            gain.append(w)

        marker("nose", "head", (0, 0.025, 0.059), 0.8)
        for side, s in (("left", -1), ("right", 1)):
            k = side + "_"
            for name, b, w in (
                ("shoulder", "upper_arm", 1.17),
                ("elbow", "lower_arm", 1.0),
                ("wrist", "hand", 1.35),
                ("hip", "upper_leg", 1.22),
                ("knee", "lower_leg", 1.0),
                ("ankle", "foot", 1.35),
                ("toe", "toes", 0.92),
            ):
                marker(k + name, k + b, w=w)
            marker(k + "heel", k + "foot", (0, -0.036, -0.030), 0.72)
            marker(k + "ear", "head", (s * 0.043, 0.025, 0), 0.76)
            marker(k + "eye", "head", (s * 0.019, 0.048, 0.047), 0.59)
        self.mark_idx = {v: i for i, v in enumerate(self.markers)}
        self.bind, self.local, self.marker_gain = (
            np.array(bind),
            np.array(local),
            np.array(gain),
        )

    def bounded(self, x):
        x[3:] = np.clip(x[3:], self.lo, self.hi)
        return x

    def fk(self, x, jac=False):
        n = len(self.names)
        v = np.zeros((n, 3))
        v[self.owner, self.axis] = x[3:]
        delta, left = exponent(v)
        local = delta @ self.base
        p, r = np.empty((n, 3)), np.empty((n, 3, 3))
        p[0], r[0] = x[:3], local[0]
        for b in range(1, n):
            parent = self.parent[b]
            p[b] = p[parent] + r[parent] @ self.offset[b]
            r[b] = r[parent] @ local[b]
        if not jac:
            return p, r
        # Rotational tangent axes expressed in world space, one per real DoF.
        pr = r[np.maximum(self.parent, 0)].copy()
        pr[0] = np.eye(3)
        a = (pr @ left)[self.owner, :, self.axis]
        return p, r, a

    def positions(self, p, r, ids):
        bs = self.bind[ids]
        return p[bs] + np.einsum("ijk,ik->ij", r[bs], self.local[ids])

    def jac(self, xyz, bind, p, axes):
        arm = xyz[:, None, :] - p[self.owner][None, :, :]
        angular = np.cross(axes[None, :, :], arm) * self.ancestor[bind, :, None]
        return np.concatenate(
            (np.broadcast_to(np.eye(3), (len(bind), 3, 3)), angular.transpose(0, 2, 1)),
            axis=2,
        )
