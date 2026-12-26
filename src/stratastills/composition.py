"""The composition rules a proposed frame is measured by, one function each. Every rule takes a Scene (a picture already turned by one angle) and boxes
(n, 4: left, top, right, bottom as fractions) and gives one number per box per column, named in RULES. None of them is a verdict: the ranker learns how much
each matters from the person's own crops (scripts/crop_round.py), and reports it.

The list comes from the usual rules of composition and from reading what the person's own crops did (docs/progress.md, "Learning level and crop")."""

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

Box = tuple[float, float, float, float]
Array = NDArray[np.float64]
JOINTS = (7, 8, 9, 10, 13, 14, 15, 16)  # elbows, wrists, knees, ankles of a COCO pose


@dataclass
class Scene:
    """A picture turned by `angle` about its centre (degrees, positive anticlockwise), in fractions of its frame."""

    width: int
    height: int
    angle: float
    edges: NDArray[Any]  # integral images, small
    bright: NDArray[Any]
    soft: NDArray[Any]  # where the picture is out of focus
    faces: list[tuple[Box, int]] = field(default_factory=list)  # largest first, with where the nose points
    people: list[Box] = field(default_factory=list)
    joints: Array = field(default_factory=lambda: np.zeros((0, 2)))
    objects: list[Box] = field(default_factory=list)
    lines: Array = field(default_factory=lambda: np.zeros((0, 4)))  # segments x0, y0, x1, y1
    roll: float = math.nan  # what GeoCalib would turn the picture by, and how unsure it is
    roll_unsure: float = math.nan
    tilt: float = math.nan  # what the straight lines would turn it by, and how much they agree
    tilt_agree: float = math.nan

    def subject(self) -> Box | None:
        """The main face, else the largest person, else the largest thing."""
        if self.faces:
            return self.faces[0][0]
        for group in (self.people, self.objects):
            if group:
                return max(group, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        return None


def cover(boxes: Array, b: Box) -> Array:
    """The share of `b` that each of `boxes` holds."""
    w = np.clip(np.minimum(boxes[:, 2], b[2]) - np.maximum(boxes[:, 0], b[0]), 0, None)
    h = np.clip(np.minimum(boxes[:, 3], b[3]) - np.maximum(boxes[:, 1], b[1]), 0, None)
    return w * h / max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))


def _none(boxes: Array, n: int) -> list[Array]:
    return [np.full(len(boxes), np.nan)] * n


def _place(boxes: Array, b: Box) -> tuple[Array, Array]:
    """Where the middle of `b` falls in each box (0..1 across and down)."""
    x = ((b[0] + b[2]) / 2 - boxes[:, 0]) / (boxes[:, 2] - boxes[:, 0])
    y = ((b[1] + b[3]) / 2 - boxes[:, 1]) / (boxes[:, 3] - boxes[:, 1])
    return x, y


def thirds(s: Scene, boxes: Array) -> list[Array]:
    b = s.subject()
    if b is None:
        return _none(boxes, 3)
    x, y = _place(boxes, b)
    dx, dy = np.minimum(abs(x - 1 / 3), abs(x - 2 / 3)), np.minimum(abs(y - 1 / 3), abs(y - 2 / 3))
    return [dx, dy, np.hypot(dx, dy)]


def centring(s: Scene, boxes: Array) -> list[Array]:
    b = s.subject()
    if b is None:
        return _none(boxes, 2)
    x, y = _place(boxes, b)
    return [abs(x - 0.5), abs(y - 0.5)]


def headroom(s: Scene, boxes: Array) -> list[Array]:
    b = s.subject()
    if b is None:
        return _none(boxes, 2)
    h = boxes[:, 3] - boxes[:, 1]
    return [(b[1] - boxes[:, 1]) / h, (boxes[:, 3] - b[3]) / h]


def eye_line(s: Scene, boxes: Array) -> list[Array]:
    if not s.faces:
        return _none(boxes, 1)
    f = s.faces[0][0]
    return [(f[1] + 0.4 * (f[3] - f[1]) - boxes[:, 1]) / (boxes[:, 3] - boxes[:, 1])]


def gaze_space(s: Scene, boxes: Array) -> list[Array]:
    """The room ahead of the main face, over what it would have in the middle (above 0: room to look into)."""
    if not s.faces or not s.faces[0][1]:
        return _none(boxes, 1)
    f, look = s.faces[0]
    x, _ = _place(boxes, f)
    return [look * (0.5 - x)]


def face_size(s: Scene, boxes: Array) -> list[Array]:
    if not s.faces:
        return _none(boxes, 1)
    f = s.faces[0][0]
    return [(f[3] - f[1]) / (boxes[:, 3] - boxes[:, 1])]


def faces_kept(s: Scene, boxes: Array) -> list[Array]:
    """The share of faces (by size) held, cut through, held whole, left out."""
    if not s.faces:
        return [np.ones(len(boxes)), np.zeros(len(boxes)), np.zeros(len(boxes)), np.zeros(len(boxes))]
    c = np.stack([cover(boxes, f) for f, _ in s.faces])
    weight = np.array([max(1e-6, (f[2] - f[0]) * (f[3] - f[1])) for f, _ in s.faces])
    weight = weight / weight.sum()
    return [weight @ c, weight @ ((c > 0.05) & (c < 0.95)), (c > 0.95).mean(0), (c < 0.05).mean(0)]


def joint_cuts(s: Scene, boxes: Array) -> list[Array]:
    """1 where an edge of the box (inside the picture) runs through a knee, ankle, wrist or elbow."""
    out = np.zeros(len(boxes))
    if len(s.joints):
        jx, jy = s.joints[:, 0][:, None], s.joints[:, 1][:, None]
        x0, y0, x1, y1 = boxes.T
        inx, iny = (jx > x0) & (jx < x1), (jy > y0) & (jy < y1)
        cut = (abs(jy - y1) < 0.025) & inx & (y1 < 0.97)
        cut |= (abs(jx - x0) < 0.025) & iny & (x0 > 0.03)
        cut |= (abs(jx - x1) < 0.025) & iny & (x1 < 0.97)
        out = cut.any(0).astype(float)
    return [out]


def _clipped(boxes: Array, things: list[Box]) -> list[Array]:
    """How many of the things an edge cuts through, how much of the frame's side they take, and how many are dropped whole."""
    n, part, gone = np.zeros(len(boxes)), np.zeros(len(boxes)), np.zeros(len(boxes))
    for b in things:
        c = cover(boxes, b)
        cut = (c > 0.02) & (c < 0.9)
        n += cut
        part += np.where(cut, c, 0)  # a small remnant at the edge is the clutter; a nearly whole one less so
        gone += c <= 0.02
    return [n, part, gone]


def people_clipped(s: Scene, boxes: Array) -> list[Array]:
    return _clipped(boxes, s.people)


def objects_clipped(s: Scene, boxes: Array) -> list[Array]:
    return _clipped(boxes, s.objects)


def diagonals(s: Scene, boxes: Array) -> list[Array]:
    """The share (by length) of the slanting lines that run along a diagonal of the box, and that of those which also lead to one of its corners."""
    if not len(s.lines):
        return _none(boxes, 2)
    p = s.lines * [s.width, s.height, s.width, s.height]
    dx, dy = p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]
    length = np.hypot(dx, dy)
    th = np.degrees(np.arctan2(dy, dx)) % 180
    slant = np.minimum(th % 90, 90 - th % 90) > 12
    if not slant.any():
        return [np.zeros(len(boxes)), np.zeros(len(boxes))]
    p, dx, dy, length, th = p[slant], dx[slant], dy[slant], length[slant], th[slant]
    x0, y0, x1, y1 = (boxes * [s.width, s.height, s.width, s.height]).T
    diag = np.degrees(np.arctan2(y1 - y0, x1 - x0))  # (n,)
    along = (np.minimum(abs(th[:, None] - diag), abs(th[:, None] - (180 - diag))) < 6).astype(float)  # (lines, n)
    mx, my = (p[:, 0] + p[:, 2]) / 2, (p[:, 1] + p[:, 3]) / 2
    inside = (mx[:, None] > x0) & (mx[:, None] < x1) & (my[:, None] > y0) & (my[:, None] < y1)
    near = np.zeros_like(inside)
    short = np.minimum(x1 - x0, y1 - y0)
    for cx, cy in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):  # the line carried on passes by the corner
        off = abs((cx[None] - p[:, 0][:, None]) * dy[:, None] - (cy[None] - p[:, 1][:, None]) * dx[:, None])
        near |= off / length[:, None] < 0.05 * short
    weight = length[:, None] * inside
    total = np.maximum(1e-9, weight.sum(0))
    return [(weight * along).sum(0) / total, (weight * near).sum(0) / total]


def _axis_off(s: Scene, boxes: Array, vertical: bool) -> list[Array]:
    """How far (degrees, by length) the near level (or near upright) lines inside the box are from level, and how much line there is."""
    if not len(s.lines):
        return _none(boxes, 2)
    p = s.lines * [s.width, s.height, s.width, s.height]
    dx, dy = p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]
    th = np.degrees(np.arctan2(dy, dx))
    off = (th - (90 if vertical else 0) + 90) % 180 - 90
    keep = abs(off) < 12
    if not keep.any():
        return [np.full(len(boxes), np.nan), np.zeros(len(boxes))]
    length, off = np.hypot(dx, dy)[keep], abs(off[keep])
    mx = (s.lines[keep, 0] + s.lines[keep, 2]) / 2
    my = (s.lines[keep, 1] + s.lines[keep, 3]) / 2
    inside = (mx[:, None] > boxes[:, 0]) & (mx[:, None] < boxes[:, 2]) & (my[:, None] > boxes[:, 1])
    inside &= my[:, None] < boxes[:, 3]
    weight = length[:, None] * inside
    total = weight.sum(0)
    with np.errstate(invalid="ignore"):
        return [(weight * off[:, None]).sum(0) / total, total / max(s.width, s.height)]


def level_horizon(s: Scene, boxes: Array) -> list[Array]:
    return _axis_off(s, boxes, vertical=False)


def upright_verticals(s: Scene, boxes: Array) -> list[Array]:
    return _axis_off(s, boxes, vertical=True)


def _mean(t: NDArray[Any], x0: Any, x1: Any, y0: Any, y1: Any) -> Array:
    h, w = t.shape[0] - 1, t.shape[1] - 1
    a, b = np.round(x0 * w).astype(int).clip(0, w), np.round(x1 * w).astype(int).clip(0, w)
    c, d = np.round(y0 * h).astype(int).clip(0, h), np.round(y1 * h).astype(int).clip(0, h)
    return (t[d, b] - t[c, b] - t[d, a] + t[c, a]) / np.maximum(1, (b - a) * (d - c))


def _strips(boxes: Array) -> list[tuple[Any, Any, Any, Any]]:
    x0, y0, x1, y1 = boxes.T
    w, h = (x1 - x0) * 0.06, (y1 - y0) * 0.06
    return [(x0, x0 + w, y0, y1), (x1 - w, x1, y0, y1), (x0, x1, y0, y0 + h), (x0, x1, y1 - h, y1)]


def edge_clutter(s: Scene, boxes: Array) -> list[Array]:
    """Detail, bright patches and out-of-focus mass along the inside of each side of the frame, against the frame as a whole."""
    x0, y0, x1, y1 = boxes.T
    out: list[Array] = []
    for t in (s.edges, s.bright, s.soft):
        inside = _mean(t, x0, x1, y0, y1) + 1e-6
        sides = np.stack([_mean(t, *strip) for strip in _strips(boxes)]) / inside
        out += [sides.mean(0), sides.max(0), sides[2], sides[3]]  # all round, the worst side, the top, the foot
    return out


def removed(s: Scene, boxes: Array) -> list[Array]:
    """What lies in the strips thrown away, against what is kept: left, right, top (sky, ceiling), foot (foreground)."""
    x0, y0, x1, y1 = boxes.T
    zero, one = np.zeros(len(boxes)), np.ones(len(boxes))
    out: list[Array] = []
    for t in (s.edges, s.bright, s.soft):
        inside = _mean(t, x0, x1, y0, y1) + 1e-6
        for strip in ((zero, x0, y0, y1), (x1, one, y0, y1), (x0, x1, zero, y0), (x0, x1, y1, one)):
            out.append(_mean(t, *strip) / inside)
    return out


def balance(s: Scene, boxes: Array) -> list[Array]:
    """How lopsided the detail is, left against right and top against foot."""
    x0, y0, x1, y1 = boxes.T
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left, right = _mean(s.edges, x0, cx, y0, y1), _mean(s.edges, cx, x1, y0, y1)
    top, foot = _mean(s.edges, x0, x1, y0, cy), _mean(s.edges, x0, x1, cy, y1)
    return [abs(left - right) / (left + right + 1e-6), (top - foot) / (top + foot + 1e-6)]


def turn(s: Scene, boxes: Array) -> list[Array]:
    """The angle itself, and how it sits with what the straight lines and GeoCalib say of this picture."""
    n = len(boxes)
    v = [s.angle, abs(s.angle), s.angle - s.roll, abs(s.angle - s.roll), s.roll_unsure, abs(s.roll)]
    v += [s.angle - s.tilt, abs(s.angle - s.tilt), s.tilt_agree, abs(s.roll - s.tilt)]
    return [np.full(n, x) for x in v]


def position(s: Scene, boxes: Array) -> list[Array]:
    x0, y0, x1, y1 = boxes.T
    w, h = x1 - x0, y1 - y0
    shape = w * s.width / (h * s.height)
    return [w * h, x0, 1 - x1, y0, 1 - y1, (x0 + x1) / 2 - 0.5, (y0 + y1) / 2 - 0.5, shape, shape - s.width / s.height]


Rule = Callable[[Scene, Array], list[Array]]
RULES: dict[str, tuple[Rule, int]] = {
    "size and position": (position, 9),
    "angle": (turn, 10),
    "thirds": (thirds, 3),
    "centring": (centring, 2),
    "headroom": (headroom, 2),
    "eye line": (eye_line, 1),
    "gaze space": (gaze_space, 1),
    "face size": (face_size, 1),
    "faces kept": (faces_kept, 4),
    "joint cuts": (joint_cuts, 1),
    "people cut off": (people_clipped, 3),
    "objects cut off": (objects_clipped, 3),
    "diagonals and leading lines": (diagonals, 2),
    "level horizon": (level_horizon, 2),
    "upright verticals": (upright_verticals, 2),
    "edge clutter": (edge_clutter, 12),
    "what is thrown away": (removed, 12),
    "balance": (balance, 2),
}


def features(s: Scene, boxes: Array) -> NDArray[np.float32]:
    """One row per box, the columns of every rule in the order of RULES."""
    cols: list[Array] = []
    for rule, _ in RULES.values():
        cols += rule(s, boxes)
    return np.stack([np.broadcast_to(c, len(boxes)) for c in cols], 1).astype(np.float32)


def columns() -> list[str]:
    """The rule each column of features() belongs to."""
    return [name for name, (_, n) in RULES.items() for _ in range(n)]


def integrals(bgr: NDArray[np.uint8]) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    """Integral images (edges, bright patches, out of focus) of a picture, small."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    k = 320 / max(g.shape)
    g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA).astype(np.float32)
    e = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1))
    bright = (g > 225).astype(np.float32)
    soft = (cv2.blur(np.abs(cv2.Laplacian(g, cv2.CV_32F)), (15, 15)) < 6).astype(np.float32)
    return np.asarray(cv2.integral(e)), np.asarray(cv2.integral(bright)), np.asarray(cv2.integral(soft))
