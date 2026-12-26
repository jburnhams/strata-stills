"""Crop proposals for a picture: every box of a few shapes, what each would keep, and a handful of different ones by score.

From the study of the person's own Lightroom crops (docs/progress.md, "Learning level and crop"). No model lives here: the caller scores the features
(scripts/crop_round.py trains a ranker on the crops), so this needs nothing beyond NumPy and OpenCV.

Boxes are (left, top, right, bottom) as fractions of the upright picture. Faces are those of strata-models: box fractions, a score, 68 landmarks."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

Boxes = NDArray[np.float64]
SIZES = (1, 0.96, 0.92, 0.88, 0.84, 0.8, 0.75, 0.7, 0.63, 0.55, 0.46, 0.36)
POSITIONS = 9
FACE_SCORE, FACE_HEIGHT = 0.55, 0.02  # weaker or smaller faces are mostly not faces
DIFFERENT = 0.8  # two boxes overlapping this much (IoU) are the same proposal
UNCROPPED = 0.95  # a box this large is not a crop worth offering: "leave as is" is its own answer


@dataclass(frozen=True)
class Face:
    box: tuple[float, float, float, float]
    look: int  # -1 the nose points left, 1 right, 0 ahead


def faces_of(found: Sequence[dict[str, Any]]) -> list[Face]:
    """The faces worth heeding, largest first, from [{box (l, t, r, b), score, lm}]."""
    out: list[Face] = []
    for f in found:
        x0, y0, x1, y1 = f["box"]
        if f["score"] < FACE_SCORE or y1 - y0 < FACE_HEIGHT:
            continue
        look = 0
        if f.get("lm"):
            off = (f["lm"][30][0] - (x0 + x1) / 2) / (x1 - x0)
            look = 1 if off > 0.12 else -1 if off < -0.12 else 0
        out.append(Face((x0, y0, x1, y1), look))
    return sorted(out, key=lambda f: -(f.box[2] - f.box[0]) * (f.box[3] - f.box[1]))


def candidates(width: int, height: int, aspect: float) -> Boxes:
    """Every box of `aspect` (width over height in pixels) inside a picture of width x height: 12 sizes, a 9 x 9 grid of places each."""
    a = aspect * height / width  # the shape in fractions
    mw, mh = (1.0, 1.0 / a) if 1.0 / a <= 1.0 else (a, 1.0)
    out: list[tuple[float, float, float, float]] = []
    for s in SIZES:
        w, h = mw * s, mh * s
        xs = np.unique(np.round(np.linspace(0, 1 - w, POSITIONS), 4))
        ys = np.unique(np.round(np.linspace(0, 1 - h, POSITIONS), 4))
        out += [(float(x), float(y), float(x + w), float(y + h)) for x in xs for y in ys]
    return np.clip(np.array(out), 0, 1)


def iou(boxes: Boxes, one: Sequence[float] | NDArray[np.float64]) -> Boxes:
    """The overlap (intersection over union) of each of `boxes` (n, 4) with `one`."""
    b = np.asarray(boxes, float).reshape(-1, 4)
    iw = np.clip(np.minimum(b[:, 2], one[2]) - np.maximum(b[:, 0], one[0]), 0, None)
    ih = np.clip(np.minimum(b[:, 3], one[3]) - np.maximum(b[:, 1], one[1]), 0, None)
    i = iw * ih
    return i / ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) + (one[2] - one[0]) * (one[3] - one[1]) - i)


Integrals = tuple[NDArray[Any], NDArray[Any]]


def integrals(bgr: NDArray[np.uint8]) -> Integrals:
    """Integral images of the edge strength and the lightness of the picture, small."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    k = 256 / max(g.shape)
    g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA).astype(np.float32)
    e = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return np.asarray(cv2.integral(e)), np.asarray(cv2.integral(g))


def features(boxes: Boxes, faces: Sequence[Face], picture: Integrals) -> NDArray[np.float32]:
    """One row per box: where and how large it is, what it does to the faces, and the detail it keeps, cuts through and throws away."""
    x0, y0, x1, y1 = boxes.T
    w, h = x1 - x0, y1 - y0
    n = len(boxes)
    cols: list[Any] = [w, h, w * h, x0, 1 - x1, y0, 1 - y1, (x0 + x1) / 2 - 0.5, (y0 + y1) / 2 - 0.5]

    def cover(b: Sequence[float]) -> Boxes:
        i = np.clip(np.minimum(x1, b[2]) - np.maximum(x0, b[0]), 0, None) * np.clip(
            np.minimum(y1, b[3]) - np.maximum(y0, b[1]), 0, None
        )
        return i / max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))

    if faces:
        c = np.stack([cover(f.box) for f in faces])
        weight = np.array([max(1e-6, (f.box[2] - f.box[0]) * (f.box[3] - f.box[1])) for f in faces])
        cols += [(weight / weight.sum()) @ c, (weight / weight.sum()) @ ((c > 0.05) & (c < 0.95))]
        cols += [(c > 0.95).mean(0), (c < 0.05).mean(0)]
        m = faces[0].box
        fx, fy = ((m[0] + m[2]) / 2 - x0) / w, ((m[1] + m[3]) / 2 - y0) / h
        cols += [fx, fy, np.abs(fx - 0.5), np.minimum(np.abs(fx - 1 / 3), np.abs(fx - 2 / 3)), np.abs(fy - 1 / 3)]
        cols += [(m[1] - y0) / h, (y1 - m[3]) / h, (m[3] - m[1]) / h, faces[0].look * (0.5 - fx), cover(m)]
        u = (
            min(f.box[0] for f in faces),
            min(f.box[1] for f in faces),
            max(f.box[2] for f in faces),
            max(f.box[3] for f in faces),
        )
        cols += [(u[0] - x0) / w, (x1 - u[2]) / w, (u[1] - y0) / h, (y1 - u[3]) / h, cover(u)]
        cols += [((u[0] + u[2]) / 2 - x0) / w, ((u[1] + u[3]) / 2 - y0) / h]
    else:
        cols += [1.0, 0.0, 0.0, 0.0] + [np.nan] * 17
    edges, light = picture
    gh, gw = edges.shape[0] - 1, edges.shape[1] - 1

    def px(v: Any, m: int) -> NDArray[np.int64]:
        return np.clip(np.round(np.broadcast_to(v, n) * m).astype(np.int64), 0, m)

    def mean(t: NDArray[Any], a: Any, b: Any, c_: Any, d: Any) -> Boxes:
        area = np.maximum(1, (b - a) * (d - c_))
        return (t[d, b] - t[c_, b] - t[d, a] + t[c_, a]) / area

    left, right, top, bottom = px(x0, gw), px(x1, gw), px(y0, gh), px(y1, gh)
    zero, fw, fh = px(0, gw), px(1, gw), px(1, gh)
    total = mean(edges, zero, fw, zero, fh) + 1e-6
    total_light = mean(light, zero, fw, zero, fh) + 1e-6
    cols.append(mean(edges, left, right, top, bottom) / total)
    for a, b, c_, d in (
        (zero, left, top, bottom),
        (right, fw, top, bottom),
        (left, right, zero, top),
        (left, right, bottom, fh),
    ):
        cols += [mean(edges, a, b, c_, d) / total, mean(light, a, b, c_, d) / total_light]
    k = 4  # how much detail lies along each side of the box: a crop through something busy
    for a, b, c_, d in (
        (left, left + k, top, bottom),
        (right - k, right, top, bottom),
        (left, right, top, top + k),
        (left, right, bottom - k, bottom),
    ):
        cols.append(mean(edges, np.clip(a, 0, gw), np.clip(b, 0, gw), np.clip(c_, 0, gh), np.clip(d, 0, gh)) / total)
    return np.stack([np.broadcast_to(col, n) for col in cols], 1).astype(np.float32)


def shapes(width: int, height: int) -> list[float]:
    """The shapes offered for a picture: its own, then 4:3 and square (turned as the picture is)."""
    return [width / height, 4 / 3 if width >= height else 3 / 4, 1.0]


def different(boxes: Boxes, scores: NDArray[Any], n: int = 5) -> list[int]:
    """The indexes of up to `n` boxes, best first, no two overlapping DIFFERENT or more, none as large as the picture."""
    out: list[int] = []
    for j in np.argsort(-scores, kind="stable"):
        b = boxes[j]
        if (b[2] - b[0]) * (b[3] - b[1]) > UNCROPPED:
            continue
        if not out or iou(boxes[out], b).max() < DIFFERENT:
            out.append(int(j))
        if len(out) == n:
            break
    return out
