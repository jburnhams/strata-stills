import numpy as np

from stratastills import pipeline as PL
from stratastills.look import guard


def picture(low, high, shift=0):
    """A ramp of lightness with a colour cast `shift` levels wide."""
    x = np.linspace(low, high, 256 * 256).reshape(256, 256)
    return np.clip(np.dstack([x - shift, x, x + shift]), 0, 255).astype(np.uint8)


def test_a_dull_dark_picture_keeps_its_lift_and_a_bright_colourful_one_does_not():
    _, dull = guard.limit(picture(10, 80, 4), picture(30, 100, 7))
    _, rich = guard.limit(picture(100, 180, 60), picture(120, 200, 75))
    assert dull["saturation"] > rich["saturation"]
    assert abs(dull["brightness"]) < abs(rich["brightness"])


def test_no_change_stays_no_change():
    p = picture(40, 200, 10)
    out, did = guard.limit(p, p.copy())
    assert did == dict(saturation=1.0, brightness=0.0, contrast=1.0)
    assert np.abs(out.astype(int) - p).max() <= 2


def test_only_non_raw_keys_change():
    st = PL.normalize(PL.BEST)
    with_guard = PL.stage_key("a", "v", st, rendered=True)
    assert with_guard != PL.stage_key("a", "v", st)
    assert "guard" not in PL._keyed(st[-2], False) and PL._keyed(st[-2], True)["guard"] == PL.GUARD
