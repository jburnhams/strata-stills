"""The face step works on the face's surroundings only: the same pixels as over the whole frame, and the same on the device."""

import cv2
import numpy as np
import pytest

from stratastills import gpu
from stratastills.look import face_first as FF
from stratastills.look import gpu as LG


class Const:
    def __init__(self, v):
        self.v = v

    def predict(self, X):
        return np.full(len(X), self.v)


MODELS = [Const(1.0), Const(6.0), Const(-5.0)]


def pictures():
    rng = np.random.default_rng(1)
    noise = lambda: cv2.GaussianBlur(rng.integers(30, 220, (600, 800, 3), dtype=np.uint8), (0, 0), 2)
    return noise(), noise()


def face(cx, cy, w):
    t = np.linspace(0, 2 * np.pi, 68, endpoint=False)
    lm = np.stack([cx + w / 2 * np.cos(t), cy + w / 2 * np.sin(t)], 1)
    lm[17:68] = [cx, cy] + (lm[17:68] - [cx, cy]) * 0.15
    return dict(box=[cx - w / 2, cy - w / 2, w, w], lm=lm.tolist(), pose=[0.0, 0.0, 0.0])


def whole_frame(out, neu, x, f):
    """The step as it was written over the whole frame: what the cropped one must equal."""
    m = FF.skin_mask(out.shape, f["lm"])
    Lo = FF.lab(out)
    so, sn = FF.skin(Lo, m), FF.skin(FF.lab(neu), m)
    need = (so + np.array([mm.predict(FF.features(x, f, so, sn)[None])[0] for mm in MODELS]))[1:] - so[1:]
    L2 = Lo.copy()
    L2[..., 1:] += FF.GLOBAL * need * np.clip(Lo[..., 0] / 20, 0, 1)[..., None]
    r = FF.radius(out.shape, f["box"])
    fm = cv2.GaussianBlur(cv2.dilate(m.astype(np.uint8), np.ones((r, r), np.uint8)).astype(np.float32), (0, 0), r / 2)
    L2[..., 1:] += FF.LOCAL * (1 - FF.GLOBAL) * need * fm[..., None]
    return np.clip(cv2.cvtColor(L2, cv2.COLOR_LAB2BGR) * 255 + 0.5, 0, 255).astype(np.uint8)


# in the middle, against a corner, against an edge, small, and larger than the frame allows to crop
FACES = [(0.5, 0.5, 0.2), (0.07, 0.09, 0.12), (0.95, 0.6, 0.16), (0.3, 0.7, 0.08), (0.5, 0.5, 0.8)]


@pytest.mark.parametrize("at", FACES)
def test_the_cropped_step_is_the_whole_frame_step(at):
    out, neu = pictures()
    got, did = FF.apply(out, neu, np.zeros(2), face(*at), MODELS)
    assert did["face_shift_ab"] and np.array_equal(got, whole_frame(out, neu, np.zeros(2), face(*at)))


def test_the_window_is_smaller_than_the_frame_for_a_small_face():
    x0, y0, x1, y1 = FF.around((4000, 6000, 3), face(0.5, 0.5, 0.05)["lm"], FF.radius((4000, 6000), [0, 0, 0.05, 0.05]))
    assert (x1 - x0) * (y1 - y0) < 6000 * 4000 / 10


@pytest.mark.parametrize("at", FACES)
def test_the_device_step_matches(at):
    out, neu = pictures()
    gpu.use("cpu")
    try:
        got, did = LG.face_first(out, neu, np.zeros(2), face(*at), MODELS)
    finally:
        gpu.use(None)
    want, did_cpu = FF.apply(out, neu, np.zeros(2), face(*at), MODELS)
    assert did == did_cpu and np.abs(got.astype(int) - want.astype(int)).max() <= 1


def test_the_device_step_leaves_the_picture_without_models_or_skin():
    out, neu = pictures()
    assert LG.face_first(out, neu, np.zeros(2), face(0.5, 0.5, 0.2), None) == (out, {})
    black = np.zeros_like(out)
    gpu.use("cpu")
    try:
        assert LG.face_first(black, neu, np.zeros(2), face(0.5, 0.5, 0.2), MODELS)[1] == {}
    finally:
        gpu.use(None)
