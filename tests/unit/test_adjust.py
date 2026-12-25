import numpy as np
import pytest

from stratastills import adjust as A


def luma(display):
    lin = np.where(display <= 0.04045, display / 12.92, ((display + 0.055) / 1.055) ** 2.4)
    return float(lin @ np.array(A._LUMA))


def grey(v, **k):
    return A.apply(np.full((1, 1, 3), v, np.float32), **k)[0, 0].astype(np.float64)


def test_nothing_asked_changes_nothing():
    rgb = np.random.default_rng(0).random((20, 30, 3)).astype(np.float32)
    assert np.abs(A.apply(rgb) - rgb).max() < 1e-4


def test_each_setting_moves_what_it_says():
    base = grey(0.4)
    assert luma(grey(0.4, brightness=0.5)) == pytest.approx(luma(base) * 2**0.5, rel=2e-3)
    assert luma(grey(0.4, brightness=-0.5)) == pytest.approx(luma(base) * 2**-0.5, rel=2e-3)
    r, g, b = grey(0.4, warmth=0.4)
    assert r > g > b
    r, g, b = grey(0.4, warmth=-0.4)
    assert r < g < b
    r, g, b = grey(0.4, tint=0.3)
    assert r == b > g
    r, g, b = grey(0.4, tint=-0.3)
    assert r == b < g


@pytest.mark.parametrize("k", [dict(warmth=0.8), dict(warmth=-0.8), dict(tint=0.6), dict(tint=-0.6)])
def test_colour_does_not_change_the_brightness_of_a_grey(k):
    assert luma(grey(0.4, **k)) == pytest.approx(luma(grey(0.4)), rel=2e-3)


@pytest.mark.parametrize("gain", [0.25, 0.7, 1.0, 1.1, 1.62, 4.0])
def test_the_curve_only_rises_without_jumps_and_keeps_white_white(gain):
    y = A.curve(np.linspace(0, 1, 4096), gain)
    assert (np.diff(y) > 0).all() and y[0] == pytest.approx(0, abs=1e-6)
    assert y[-1] == pytest.approx(1)
    assert np.diff(A.curve(np.linspace(0, 1, 256), gain))[-16:].max() * 255 < 8  # no visible steps next to white


def test_the_same_numbers_as_the_browser():
    """web/tests/unit/correction.test.ts holds correction.ts to these: the preview shows what will be made."""
    g = A.gains(0.5, 0.3, -0.2)
    assert g == pytest.approx(SAME["gains"], abs=1e-5)
    assert [float(A.curve(x, k)) for k in g for x in (0.02, 0.4, 0.9)] == pytest.approx(SAME["curve"], abs=1e-5)
    assert [float(A.curve(x, 0.5)) for x in (0.02, 0.4, 0.7, 0.9)] == pytest.approx(SAME["darker"], abs=1e-5)


def test_words():
    assert A.words(brightness=0.3, tint=-0.05) == "brightness +0.3 · tint -0.05"


SAME = dict(
    gains=[1.397905, 1.447202, 1.135452],
    curve=[0.027958, 0.468151, 0.958547, 0.028944, 0.475761, 0.961736, 0.022709, 0.424732, 0.929936],
    darker=[0.01, 0.285865, 0.52152, 0.775281],
)
