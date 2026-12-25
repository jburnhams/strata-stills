"""The person's own correction of a finished picture: brightness, warmth and tint, applied AFTER the look (pipeline stage `adjust`).

After the look because the look places the picture's lightness itself: it maps the tones it is given to the ones it predicts, so an exposure set in the develop is
mostly undone by it. The three settings were chosen from the misses of auto5 (docs/progress.md 2026-12-24): one gain per channel in linear light, the best such gain
for each picture took the median difference to the person's own final from 6.1 to 3.9 dE2000 and the pictures worse than the camera's from 14 % to 2 %.

Every channel has one curve of its own value only, with no other pixel or channel in it. So a lookup table is the exact answer here, and the browser can show the
correction on the picture already made before anything is generated (an SVG transfer table: web/src/correction.ts is the same arithmetic, and the two test suites
hold both to the same numbers: change them together and bump VERSION)."""

import numpy as np

VERSION = 1
LIMITS = dict(brightness=2.0, warmth=1.0, tint=1.0)  # in stops, both ways
KNEE = 0.6  # linear light: above it a brightened channel rolls off to white instead of clipping; a darkened one leaves the plain gain from KNEE * gain up
_LUMA = (0.2126, 0.7152, 0.0722)


def gains(brightness=0.0, warmth=0.0, tint=0.0):
    """The linear gain of (red, green, blue). Brightness is stops; warmth is the stops red gains over blue; tint the stops green loses to the other two (positive:
    magenta, negative: green). Warmth and tint keep a grey's luminance, so they do not change the brightness."""
    r, g, b = 2 ** (warmth / 2 + tint / 3), 2 ** (-2 * tint / 3), 2 ** (-warmth / 2 + tint / 3)
    k = 2**brightness / (_LUMA[0] * r + _LUMA[1] * g + _LUMA[2] * b)
    return r * k, g * k, b * k


def curve(x, gain):
    """A channel's display value (sRGB, 0..1) after a linear gain. White stays white
    either way. Over 1 it rolls off from KNEE. Under 1 it is the plain gain up to a knee and climbs back to white above it: with the plain gain all the way a lamp darkened by 1.7 stops
    was a grey disc (2026-12-25, on real pictures). That knee comes down with the gain, so a strong darkening climbs over more of the range and not in a few steep levels."""
    x = np.clip(np.asarray(x, np.float64), 0, 1)
    y = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4) * gain
    if gain > 1:
        top = (gain - KNEE) / (1 - KNEE)  # where white lands, in units of the room above the knee
        u = np.maximum(y - KNEE, 0) / (1 - KNEE)
        y = np.where(y > KNEE, KNEE + (1 - KNEE) * u / (1 + (1 - 1 / top) * u), y)
    elif gain < 1:
        k = KNEE * gain  # of the input
        u = np.maximum(y / gain - k, 0) / (1 - k)
        p = gain * (1 - k) / (1 - k * gain)  # the slope that carries the plain gain on at the knee
        y = np.where(u > 0, k * gain + (1 - k * gain) * p * u / (1 - (1 - p) * u), y)
    return np.where(y <= 0.0031308, y * 12.92, 1.055 * np.maximum(y, 1e-12) ** (1 / 2.4) - 0.055)


def apply(rgb, brightness=0.0, warmth=0.0, tint=0.0):
    """The corrected copy of a float (H, W, 3) display-encoded picture, through a 16 bit table per channel."""
    levels = np.linspace(0, 1, 65536)
    out = np.empty(rgb.shape, np.float32)
    for c, g in enumerate(gains(brightness, warmth, tint)):
        table = curve(levels, g).astype(np.float32)
        out[..., c] = table[(np.clip(rgb[..., c], 0, 1) * 65535 + 0.5).astype(np.uint16)]
    return out


def words(brightness=0.0, warmth=0.0, tint=0.0):
    """'brightness +0.3 · warmth -0.1': the settings that are not zero."""
    return " · ".join(f"{k} {v:+g}" for k, v in dict(brightness=brightness, warmth=warmth, tint=tint).items() if v)
