"""The selective blend of an already processed picture (look/blend.py) and which pictures get it."""

import cv2
import numpy as np
import pytest

from stratastills import pipeline as PL
from stratastills.look import blend


def picture(h=240, w=320, low=20, high=200, seed=1):
    rng = np.random.default_rng(seed)
    base = cv2.resize(rng.integers(low, high, (12, 16, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(base, 0, 255).astype(np.uint8)


def pushed(p, gain=1.25, lift=15.0, saturation=1.4):
    """A stand-in for a strong look."""
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * saturation, 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * gain + lift, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def lab(p):
    return cv2.cvtColor(p.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


def test_it_lands_between_the_source_and_the_look():
    o = picture()
    a = pushed(o)
    m, did = blend.blend(o, a)
    assert m.shape == o.shape and m.dtype == np.uint8 and set(did) >= {"night", "full", "flat", "noisy", "cast"}
    assert np.abs(lab(m) - lab(o)).mean() < np.abs(lab(a) - lab(o)).mean()
    assert blend.words(did).startswith("blended with the original")


def test_black_and_white_gets_no_colour():
    o = cv2.cvtColor(cv2.cvtColor(picture(), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    a = np.clip(o.astype(int) + (-15, 0, 25), 0, 255).astype(np.uint8)  # the look tints it
    m, did = blend.blend(o, a)
    assert did["grey"] and np.hypot(*lab(m)[..., 1:].transpose(2, 0, 1)).max() < 2.0


def test_night_blacks_stay_black():
    o = picture(low=0, high=8)
    o[60:120, 80:200] = (200, 220, 240)  # lamps
    m, did = blend.blend(o, pushed(o, gain=1.3, lift=30))
    black = lab(o)[..., 0] < 3
    assert did["night"] > 0.5
    assert lab(m)[..., 0][black].mean() < 6


def test_skin_keeps_its_hue():
    o = np.full((240, 320, 3), (110, 140, 190), np.uint8)  # a skin colour
    o[:, 200:] = picture()[:, 200:]
    redder = np.clip(o.astype(int) + (0, -18, 22), 0, 255).astype(np.uint8)

    def hue(p):
        a, b = lab(p)[120, 60, 1:]
        return float(np.degrees(np.arctan2(b, a)))

    m, _ = blend.blend(o, redder)
    assert abs(hue(m) - hue(o)) < 3 < abs(hue(redder) - hue(o))


@pytest.mark.parametrize("value", [(0, 0, 0), (128, 128, 128), (255, 255, 255), (40, 90, 200)])
def test_one_flat_colour(value):
    o = np.full((48, 64, 3), value, np.uint8)
    m, _ = blend.blend(o, pushed(o))
    assert m.shape == o.shape and np.ptp(m.reshape(-1, 3), axis=0).max() <= 2


@pytest.mark.parametrize("size", [(2, 2), (7, 9), (2600, 3900)])
def test_tiny_and_very_large(size):
    o = picture(*size)
    m, _ = blend.blend(o, pushed(o))
    assert m.shape == o.shape


def test_a_large_picture_is_blended_like_a_small_one():
    o = picture(1200, 1800)
    o2 = cv2.resize(o, (3600, 2400), interpolation=cv2.INTER_CUBIC)
    small = blend.blend(o, pushed(o))[0]
    large = cv2.resize(blend.blend(o2, pushed(o2))[0], (1800, 1200), interpolation=cv2.INTER_AREA)
    assert np.abs(lab(small) - lab(large)).mean() < 1.0


def test_a_dark_face_keeps_the_lift():
    o = picture(low=5, high=40)
    o[0:60, :] = 220
    a = pushed(o, gain=1.5, lift=20)
    box = (0.3, 0.4, 0.3, 0.4)
    plain, _ = blend.blend(o, a)
    faced, did = blend.blend(o, a, [box, (-0.2, -0.2, 0.1, 0.1)])
    assert did["faces"] == 1
    assert lab(faced)[144, 144, 0] >= lab(plain)[144, 144, 0]


def stages(look):
    return PL.apply_options(PL.BEST, dict(look=look) if look else {})


def test_only_best_on_a_non_raw_gets_it_and_raws_keep_their_keys():
    best, named = stages(None), stages("auto5")
    asked = next(s for s in best if s["stage"] == "look")
    assert asked.get("best") and "best" not in next(s for s in named if s["stage"] == "look")
    assert PL.normalize(best) == best  # stored and read again, it is still "best"
    by_name = (
        stages(asked["variant"])
        if asked["variant"] != "auto8"
        else [{k: v for k, v in s.items() if k != "best"} for s in best]
    )
    assert PL.stage_key("a", "v", best) == PL.stage_key("a", "v", by_name)  # a raw: the same picture either way
    assert PL.stage_key("a", "v", best, rendered=True) != PL.stage_key("a", "v", by_name, rendered=True)


def test_masks_enlarged_a_strip_at_a_time_match_the_whole_mask():
    mask = np.random.default_rng(3).random((45, 60)).astype(np.float32)
    whole = cv2.resize(mask, (200, 150), interpolation=cv2.INTER_LINEAR)
    strips = np.vstack([blend._enlarged(mask, (150, 200), y, min(64, 150 - y)) for y in range(0, 150, 64)])
    assert np.abs(strips - whole).max() < 0.04  # warpAffine places pixels on a 1/32 grid
