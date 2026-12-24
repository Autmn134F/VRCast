"""Optional LOCAL display; source pixels are never embedded in UDP packets or recordings."""

import math
import os
import sys
import cv2 as cv
from observations import BODY, FINGERS, PARTS
import numpy as np

EDGES = [("hips", "spine"), ("spine", "chest"), ("chest", "neck"), ("neck", "head")]
RAW = [("left_shoulder", "right_shoulder"), ("left_hip", "right_hip")]
for side in ("left_", "right_"):
    EDGES.extend([("chest", side + "shoulder"), ("hips", side + "upper_leg")])
    for chain in (
        ("shoulder", "upper_arm", "lower_arm", "hand"),
        ("upper_leg", "lower_leg", "foot", "toes"),
    ):
        EDGES.extend((side + a, side + b) for a, b in zip(chain, chain[1:]))
    RAW.extend(
        (side + a, side + b)
        for a, b in (
            ("ear", "shoulder"),
            ("shoulder", "elbow"),
            ("elbow", "wrist"),
            ("shoulder", "hip"),
            ("hip", "knee"),
            ("knee", "ankle"),
            ("ankle", "heel"),
            ("heel", "toe"),
        )
    )
    for finger in ("thumb", "index", "middle", "ring", "little"):
        neck = [side + "hand"] + [f"{side}{finger}_{p}" for p in ("proximal", "intermediate", "distal")]
        EDGES.extend(zip(neck, neck[1:]))
        chain = [side + "wrist"] + [
            f"{side}{finger}_{p}" for p in ("proximal", "intermediate", "distal", "tip")
        ]
        RAW.extend(zip(chain, chain[1:]))

CYAN = (230, 204, 44)
ORANGE = (18, 152, 252)
GREEN = (103, 221, 137)
GRAY = (125, 127, 135)


def label(im, s, x, y, c=(239, 239, 239)):
    cv.putText(im, s, (x, y), cv.FONT_HERSHEY_SIMPLEX, 0.44, (18, 20, 24), 3, cv.LINE_AA)
    cv.putText(im, s, (x, y), cv.FONT_HERSHEY_SIMPLEX, 0.44, c, 1, cv.LINE_AA)


def pt(p):
    return tuple(np.rint(np.clip(p, -100000, 100000)).astype(int))


def graph(im, coords, edges, colors):
    for a, b in edges:
        if a in coords and b in coords:
            cv.line(im, coords[a], coords[b], colors[b], 1, cv.LINE_AA)
    for k, v in coords.items():
        cv.circle(im, v, 2, colors[k], -1, cv.LINE_AA)


class DebugView:
    def __init__(self):
        self.mode = 0
        self.angle = 0.18
        self.zoom = 1.0
        self.center = None
        self.auto = True
        self.unit = 165.0
        self.raw_on = self.project_on = True
        self.inspect = 0
        self.names = list(BODY.values()) + [
            f"{side}_{finger}_{part}"
            for side in ("left", "right")
            for finger in FINGERS
            for part in PARTS
        ]
        self.closed = False
        self.window = "VRCast | observations & canonical human"
        self.open = False

    def render(self, frame, raw, packet):
        h = 440
        w = max(320, min(920, round(frame.shape[1] * h / frame.shape[0])))
        image = cv.resize(frame, (w, h))
        scale = np.array([w / frame.shape[1], h / frame.shape[0]])

        def mapped(p):
            return pt(np.asarray(p) * scale)

        for key, color in (("detection", (215, 93, 202)), ("roi", (46, 199, 245))):
            box = raw.get(key)
            if box and len(box) == 4:
                if key == "roi":
                    rect = np.array(box).reshape(2, 2)
                    c = rect.mean(axis=0)
                    half = (rect[1] - rect[0]) / 2
                    a = raw.get("roi_angle", 0.0)
                    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
                    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half
                    cv.polylines(
                        image,
                        [np.array([mapped(p) for p in corners @ rot.T + c])],
                        True,
                        color,
                        1,
                        cv.LINE_AA,
                    )
                else:
                    cv.rectangle(image, mapped(box[:2]), mapped(box[2:]), color, 1)
        pixels = {
            k: mapped(q["pixel"])
            for k, q in raw["points"].items()
            if len(q.get("pixel", [])) == 2 and np.isfinite(q["pixel"]).all()
        }
        colors = {k: CYAN if raw["points"][k]["confidence_xy"] >= 0.3 else GRAY for k in pixels}
        if self.raw_on:
            graph(image, pixels, RAW, colors)
        joints = {j["role"]: j for j in packet.get("joints", [])}
        project = {
            k: mapped(q["pixel"])
            for k, q in joints.items()
            if len(q.get("pixel", [])) == 2 and np.isfinite(q["pixel"]).all()
        }
        overlay = {
            k: ORANGE if joints[k]["tracking_state"] == "observed" else (77, 80, 180) for k in project
        }
        if self.project_on:
            graph(image, project, EDGES, overlay)
        label(image, "O: raw (cyan)    P: projection (orange)", 7, 18)
        label(image, "Pink = detector; yellow = pose crop", 7, 38)
        name = self.names[self.inspect % len(self.names)]
        inspected = raw["points"].get(name)
        if inspected and inspected.get("confidence_xy", 0.0) > 0.0:
            label(
                image,
                f"Tab: {name}  XY {inspected['confidence_xy']:.2f}  Z {inspected.get('confidence_z', 0.0):.2f}",
                7,
                h - 12,
            )
            if self.raw_on and name in pixels:
                cv.circle(image, pixels[name], 5, (255, 255, 255), 1)
        else:
            label(image, f"Tab: {name}  missing / out of frame", 7, h - 12)
        world = np.full((h, 420, 3), (32, 31, 35), np.uint8)
        xyz = {k: np.array(q["position"], dtype=float) for k, q in joints.items()}
        if self.auto or self.center is None:
            if xyz:
                coords = np.array(list(xyz.values()))
                span = np.ptp(coords, axis=0)
                self.center = (coords.max(axis=0) + coords.min(axis=0)) * 0.5
                self.unit = min(
                    195.0, 315.0 / max(0.6, span[1]), 335.0 / max(0.6, span[0] + 0.4 * span[2])
                )
            else:
                self.center = np.array([0, 0.85, 0])
                self.unit = 165.0

        def view(x):
            a, b, c = np.asarray(x) - self.center
            return pt(
                [
                    210
                    + (-a * math.cos(self.angle) + c * math.sin(self.angle)) * self.unit * self.zoom,
                    220
                    + (-b - 0.18 * (c * math.cos(self.angle) + a * math.sin(self.angle)))
                    * self.unit
                    * self.zoom,
                ]
            )

        floor = float(packet.get("floor_y", 0.0))
        for s in np.arange(-2, 2.01, 0.25):
            cv.line(world, view((s, floor, -2)), view((s, floor, 2)), (61, 58, 57), 1)
            cv.line(world, view((-2, floor, s)), view((2, floor, s)), (61, 58, 57), 1)
        for v, color in (
            ((0.35, floor, 0), (100, 100, 245)),
            ((0, floor + 0.35, 0), GREEN),
            ((0, floor, 0.35), CYAN),
        ):
            cv.arrowedLine(world, view((0, floor, 0)), view(v), color, 2)
        coords = {k: view(v) for k, v in xyz.items()}
        colors = {k: GREEN if q["tracking_state"] == "observed" else GRAY for k, q in joints.items()}
        graph(world, coords, EDGES, colors)
        for side in ("left", "right"):
            foot = coords.get(side + "_foot")
            if foot and packet.get(side + "_foot_contact"):
                cv.circle(world, foot, 7, ORANGE, 2)
        label(world, "Canonical FK: green = observed, gray = inferred", 7, 18)
        label(
            world,
            f"ID {raw['track_id']} | {raw['track_reason']} / {packet.get('solve_state', 'lost')}",
            7,
            38,
        )
        label(
            world,
            f"XY {packet.get('observed_count', packet.get('valid_observations', 0))}  reliability {packet.get('reliability', 0.0):.2f}",
            7,
            58,
        )
        label(world, "Orange rings = foot constraint; RGB axes = origin", 7, h - 32)
        label(world, "1 / 2 / B views   R fit   0 origin   A/D orbit   +/- zoom", 7, h - 12)
        return image if self.mode == 1 else world if self.mode == 2 else np.hstack((image, world))

    def show(self, *args):
        if self.closed:
            return
        # Some Qt/GTK builds terminate the process rather than throw when there is no display.
        if (
            sys.platform.startswith("linux")
            and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        ) or (hasattr(cv, "currentUIFramework") and not cv.currentUIFramework()):
            self.closed = True
            print(
                "WARN: No local display; diagnostics window disabled, tracking continues.", flush=True
            )
            return
        try:
            self._show(*args)
        except cv.error as error:
            print("WARN: Diagnostics window closed: " + str(error), flush=True)
            self.closed = True
            self.open = False

    def _show(self, *args):
        if self.open and cv.getWindowProperty(self.window, cv.WND_PROP_VISIBLE) < 1:
            self.close()
            return
        cv.imshow(self.window, self.render(*args))
        self.open = True
        key = cv.waitKey(1) & 255
        if key == 27:
            self.close()
        elif key in (ord("o"), ord("O")):
            self.raw_on = not self.raw_on
        elif key in (ord("p"), ord("P")):
            self.project_on = not self.project_on
        elif key == 9:
            self.inspect = (self.inspect + 1) % len(self.names)
        elif key == ord("0"):
            self.center = np.array([0.0, 0.85, 0.0])
            self.auto = False
            self.unit = 165.0
            self.zoom = 1.0
            self.angle = 0.0
        elif key == ord("1"):
            self.mode = 1
        elif key == ord("2"):
            self.mode = 2
        elif key in (ord("b"), ord("B")):
            self.mode = 0
        elif key in (ord("r"), ord("R")):
            self.center = None
            self.auto = True
            self.zoom = 1.0
            self.angle = 0.18
        elif key in (ord("a"), ord("d")):
            self.angle += 0.22 if key == ord("d") else -0.22
        elif key in (ord("+"), ord("="), ord("-")):
            self.auto = False
            self.zoom = np.clip(self.zoom * (1.12 if key != ord("-") else 1 / 1.12), 0.35, 4.0)

    def close(self):
        if self.open:
            cv.destroyWindow(self.window)
        self.closed = True
        self.open = False
