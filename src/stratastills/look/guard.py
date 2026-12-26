"""Limits on how far a look may push an already processed picture (a JPEG, TIFF or PNG: the camera or phone has toned it once). Raws never come here.

Three kinds of change, each limited smoothly by where the source already is, so a dull or dark picture still gets its lift:
  saturation  what the look adds is cut back the more colourful the source is
  brightness  a lift is cut back the brighter the source is (darkening is not touched)
  contrast    half of the change, either way
The numbers were set by hand against one page of the person's marks (docs/progress.md), not trained."""

import cv2
import numpy as np

COLOURFUL = (
    30.0,
    60.0,
)  # 95th percentile of CIELAB chroma: under the first the look's boost is whole, over the second KEEP_SATURATION of it
KEEP_SATURATION = 0.25
BRIGHT = (35.0, 55.0)  # mean L: under the first the look's lift is whole, over the second KEEP_LIFT of it
KEEP_LIFT = 0.35
KEEP_CONTRAST = 0.5
SMALL = 512  # the long side the pictures are measured at
GREY = 3.0  # a source whose chroma is under this nearly everywhere is black and white: no colour is added to it
FLAT = 1.0  # a spread of L under this has no contrast to measure: left alone


def _ramp(x, lo, hi, floor):
    """1 up to `lo`, `floor` from `hi` on, a smoothstep between."""
    t = float(np.clip((x - lo) / (hi - lo), 0, 1))
    return 1 - (1 - floor) * t * t * (3 - 2 * t)


def _lab(bgr):
    return cv2.cvtColor(bgr.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


def _stats(bgr):
    k = SMALL / max(bgr.shape[:2])
    if k < 1:
        bgr = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    lab = _lab(bgr)
    c = np.hypot(lab[..., 1], lab[..., 2])
    return float(lab[..., 0].mean()), float(lab[..., 0].std()), float(c.mean()), float(np.quantile(c, 0.95))


def limit(source, out):
    """`out` (the look's picture, uint8 BGR) held back toward what `source` (the picture the look started from, same shape or not) allows. (picture, what was done)."""
    m0, s0, c0, top0 = _stats(source)
    m1, s1, c1, _ = _stats(out)
    lift = m1 - m0
    keep_l = _ramp(m0, *BRIGHT, KEEP_LIFT) if lift > 0 else 1.0
    boost = c1 / max(c0, 1e-3) - 1
    keep_c = _ramp(top0, *COLOURFUL, KEEP_SATURATION) if boost > 0 else 1.0
    saturation = (1 + boost * keep_c) / (1 + boost) if boost > 0 else 1.0
    if top0 < GREY:
        saturation = min(1.0, c0 / max(c1, 1e-3))
    contrast = (s0 / s1) ** (1 - KEEP_CONTRAST) if min(s0, s1) >= FLAT else 1.0
    mean = m0 + lift * keep_l
    did = dict(saturation=round(saturation, 3), brightness=round(mean - m1, 2), contrast=round(contrast, 3))
    lab = _lab(out)
    lab[..., 0] = np.clip(mean + (lab[..., 0] - m1) * contrast, 0, 100)
    lab[..., 1:] *= saturation
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR) * 255 + 0.5, 0, 255).astype(np.uint8), did
