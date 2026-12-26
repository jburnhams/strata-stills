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


def chroma_and_l(bgr):
    lab = guard._lab(bgr)
    return float(np.hypot(lab[..., 1], lab[..., 2]).mean()), float(lab[..., 0].mean()), float(lab[..., 0].std())


def test_the_pixels_move_back_toward_the_source():
    source, out = picture(100, 200, 40), picture(80, 240, 60)
    held, did = guard.limit(source, out)
    c, m, s = chroma_and_l(held)
    c1, m1, s1 = chroma_and_l(out)
    _, _, s0 = chroma_and_l(source)
    assert c < c1 and m < m1 and s0 < s < s1 and did["contrast"] < 1


def test_darkening_and_desaturation_are_left_alone():
    _, did = guard.limit(picture(100, 200, 40), picture(80, 180, 20))
    assert did["saturation"] == 1.0 and abs(did["brightness"]) < 0.5


def test_no_colour_is_added_to_a_black_and_white_source():
    held, _ = guard.limit(picture(20, 220), picture(20, 220, 25))
    assert chroma_and_l(held)[0] < 1.0


def test_a_flat_picture_is_not_blown_up():
    flat = np.full((64, 64, 3), 120, np.uint8)
    for source, out in ((flat, picture(60, 200)), (picture(60, 200), flat)):
        held, did = guard.limit(source, out)
        assert did["contrast"] == 1.0 and np.isfinite(did["saturation"])
        assert held.shape == out.shape


def test_only_non_raw_keys_change():
    st = PL.normalize(PL.BEST)
    with_guard = PL.stage_key("a", "v", st, rendered=True)
    assert with_guard != PL.stage_key("a", "v", st)
    assert "guard" not in PL._keyed(st[-2], False) and PL._keyed(st[-2], True)["guard"] == PL.GUARD
    assert "guard" not in PL._keyed(dict(stage="look", variant="none"), True)
