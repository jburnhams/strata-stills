"""Crop proposals: an angle and a box together. For every angle worth trying the picture is turned about its centre, every box of the wanted shape that holds no
blank corner is measured by the composition rules (composition.py), and a ranker (trained by scripts/crop_round.py on the person's own edits) orders them all
at once: there is no levelling step and then a cropping step.

Angles are degrees, positive turns the picture anticlockwise (as cv2 does; Lightroom's CropAngle has the same sign). Boxes are fractions of the turned frame."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from stratastills import composition as C

Boxes = NDArray[np.float64]
SIZES = (1, 0.97, 0.93, 0.88, 0.83, 0.78, 0.72, 0.66, 0.58, 0.5, 0.42, 0.34)
POSITIONS = 9
MAX_ANGLE = 6.0
UNSURE = 1.5  # degrees of GeoCalib's own uncertainty above which its angle is not tried
FACE_SCORE, FACE_HEIGHT = 0.55, 0.02  # weaker or smaller faces are mostly not faces
DIFFERENT = (
    0.75,
    1.0,
)  # two proposals are the same when their boxes overlap this much and their angles are closer than this
BANDS = (
    ("wide", 0.9),
    ("medium", 0.72),
    ("tight", 0.0),
)  # the least side length of each size, of the largest box of the shape
NEAR_WHOLE = (
    0.9  # a crop keeping more of the picture than this is as good as none: not offered where "as taken" has the shape
)


@dataclass
class Found:
    """What was detected on the picture as taken (fractions): faces [{box, score, lm}], people [{box, kp [[x, y, confidence]]}], objects [[name, score, box]],
    GeoCalib's correction and uncertainty, and the straight lines' correction and agreement."""

    faces: list[dict[str, Any]] = field(default_factory=list)
    people: list[dict[str, Any]] = field(default_factory=list)
    objects: list[list[Any]] = field(default_factory=list)
    roll: float = math.nan
    roll_unsure: float = math.nan
    tilt: float = math.nan
    tilt_agree: float = math.nan


def angles(found: Found) -> list[float]:
    """The angles worth trying: none, what GeoCalib says and half of that (only when it is sure: unsure, it is mostly far out), what the lines say (each when
    small enough to be a correction)."""
    out = [0.0]
    roll = math.nan if found.roll_unsure > UNSURE else found.roll
    for a in (roll, roll / 2, found.tilt):
        if math.isfinite(a) and abs(a) <= MAX_ANGLE and all(abs(a - b) >= 0.3 for b in out):
            out.append(round(float(a), 2))
    return out


def shapes(width: int, height: int) -> dict[str, float]:
    """The shapes a proposal can have, turned as the picture is: its own, square, 4:5, 4:3, 16:9 (width over height)."""
    wide = width >= height
    out = dict(original=width / height)
    for name, ratio in (("1:1", 1.0), ("4:5", 5 / 4), ("4:3", 4 / 3), ("16:9", 16 / 9)):
        out[name] = ratio if wide else 1 / ratio
    return out


def turn_points(points: Any, angle: float, width: int, height: int) -> Boxes:
    """Points (fractions) moved as the picture is when turned by `angle` about its centre."""
    p = np.asarray(points, float).reshape(-1, 2)
    if not angle or not len(p):
        return p
    m = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    return (p * [width, height] @ m[:, :2].T + m[:, 2]) / [width, height]


def inside(boxes: Boxes, angle: float, width: int, height: int) -> NDArray[np.bool_]:
    """Which boxes of the turned frame show only the picture, no blank corner: all four corners come from within it."""
    b = np.asarray(boxes, float).reshape(-1, 4)
    ok = np.ones(len(b), bool)
    for ix, iy in ((0, 1), (2, 1), (0, 3), (2, 3)):
        p = turn_points(b[:, [ix, iy]], -angle, width, height)
        ok &= (p >= -1e-3).all(1) & (p <= 1 + 1e-3).all(1)
    return ok


def candidates(width: int, height: int, aspect: float, angle: float = 0.0) -> Boxes:
    """Every box of `aspect` (width over height in pixels) in the picture turned by `angle`: 12 sizes of the largest that fits, a 9 x 9 grid of places each."""
    a = aspect * height / width  # the shape in fractions
    t = math.radians(abs(angle))
    w_full, h_full = (1.0, 1.0 / a) if 1.0 / a <= 1.0 else (a, 1.0)
    pw, ph = w_full * width, h_full * height  # the largest box of the shape, then shrunk until it fits turned
    fit = min(1.0, width / (pw * math.cos(t) + ph * math.sin(t)), height / (pw * math.sin(t) + ph * math.cos(t)))
    out: list[tuple[float, float, float, float]] = []
    for s in SIZES:
        w, h = w_full * fit * s, h_full * fit * s
        xs = np.unique(np.round(np.linspace(0, 1 - w, POSITIONS), 4))
        ys = np.unique(np.round(np.linspace(0, 1 - h, POSITIONS), 4))
        out += [(float(x), float(y), float(x + w), float(y + h)) for x in xs for y in ys]
    boxes = np.clip(np.array(out), 0, 1)
    return boxes[inside(boxes, angle, width, height)]


def scene(picture: NDArray[np.uint8], found: Found, angle: float = 0.0) -> C.Scene:
    """The picture turned by `angle`, with what was found on it moved along."""
    height, width = picture.shape[:2]
    if angle:
        m = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
        picture = np.asarray(cv2.warpAffine(picture, m, (width, height), borderMode=cv2.BORDER_REFLECT), np.uint8)

    def moved(b: Sequence[float]) -> C.Box:  # the middle turns with the picture; the size stays
        x, y = turn_points([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2], angle, width, height)[0]
        w, h = b[2] - b[0], b[3] - b[1]
        return (float(x - w / 2), float(y - h / 2), float(x + w / 2), float(y + h / 2))

    faces: list[tuple[C.Box, int]] = []
    for f in found.faces:
        x0, y0, x1, y1 = f["box"]
        if f["score"] < FACE_SCORE or y1 - y0 < FACE_HEIGHT:
            continue
        look = 0
        if f.get("lm"):
            off = (f["lm"][30][0] - (x0 + x1) / 2) / (x1 - x0)
            look = 1 if off > 0.12 else -1 if off < -0.12 else 0
        faces.append((moved(f["box"]), look))
    faces.sort(key=lambda f: -(f[0][2] - f[0][0]) * (f[0][3] - f[0][1]))
    joints = [p["kp"][k][:2] for p in found.people if p.get("kp") for k in C.JOINTS if p["kp"][k][2] > 0.6]
    edges, bright, soft = C.integrals(picture)
    k = 640 / max(width, height)
    g = cv2.cvtColor(cv2.resize(picture, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    med = float(np.median(g))
    e = cv2.Canny(g, max(10, 0.66 * med), max(40, 1.33 * med))
    seg = cv2.HoughLinesP(e, 1, np.pi / 360, 40, minLineLength=40, maxLineGap=6)
    lines = np.zeros((0, 4))
    if seg is not None:
        s = np.asarray(seg, float).reshape(-1, 4)
        s = s[np.argsort(-np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1]))][:60]
        lines = s / [g.shape[1], g.shape[0], g.shape[1], g.shape[0]]
    return C.Scene(
        width,
        height,
        angle,
        edges,
        bright,
        soft,
        faces,
        [moved(p["box"]) for p in found.people],
        turn_points(joints, angle, width, height),
        [moved(o[2]) for o in found.objects if o[0] != "person"],
        lines,
        found.roll,
        found.roll_unsure,
        found.tilt,
        found.tilt_agree,
    )


def iou(boxes: Boxes, one: Sequence[float] | NDArray[np.float64]) -> Boxes:
    """The overlap (intersection over union) of each of `boxes` (n, 4) with `one`."""
    b = np.asarray(boxes, float).reshape(-1, 4)
    iw = np.clip(np.minimum(b[:, 2], one[2]) - np.maximum(b[:, 0], one[0]), 0, None)
    ih = np.clip(np.minimum(b[:, 3], one[3]) - np.maximum(b[:, 1], one[1]), 0, None)
    i = iw * ih
    return i / ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) + (one[2] - one[0]) * (one[3] - one[1]) - i)


def different(boxes: Boxes, turns: NDArray[Any], scores: NDArray[Any], n: int = 5) -> list[int]:
    """The indexes of up to `n` candidates, best first, no two the same (DIFFERENT)."""
    out: list[int] = []
    for j in np.argsort(-scores, kind="stable"):
        if all(iou(boxes[k], boxes[j])[0] < DIFFERENT[0] or abs(turns[k] - turns[j]) >= DIFFERENT[1] for k in out):
            out.append(int(j))
        if len(out) == n:
            break
    return out


def spread(boxes: Boxes, scores: NDArray[Any]) -> list[tuple[str, int]]:
    """One proposal of each clearly different size: the best scored wide, medium and tight box of one shape, as (size, index). Five best-scored boxes are
    mostly the same frame moved a little, which gives nothing to choose between. A size with no candidate is left out."""
    b = np.asarray(boxes, float).reshape(-1, 4)
    if not len(b):
        return []
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    side = np.sqrt(area / area.max())
    out: list[tuple[str, int]] = []
    above = math.inf
    for name, least in BANDS:
        where = np.nonzero((side >= least) & (side < above))[0]
        if len(where):
            out.append((name, int(where[np.argmax(scores[where])])))
        above = least
    return out
