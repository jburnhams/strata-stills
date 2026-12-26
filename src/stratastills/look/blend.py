"""The selective blend: what `best` gives an already processed picture (JPEG, TIFF, PNG), which the camera or phone has toned once. Raws never come here.

The finished look is laid over the source at about half effect where that is safe, and held back where full strength went wrong on marked pictures:
  night      black stays black, noise in dark parts is not lifted, coloured stage light is left
  daylight   a picture already using the whole tonal range is moved less
  colour     little is added where the source is already colourful; a black and white source gets none
  skin       keeps the source's colour
  cast       a clear colour cast that the look takes toward neutral keeps the correction
  faces      a dark face keeps the look's lift
A flat or faded picture keeps the recovery. The numbers were set by hand against the person's marks (docs/progress.md), not trained.

The picture is measured, and the soft masks made, on a copy at most WORK long; only the per-pixel mix is done at full size, so a large picture is treated as
a small one is. It runs on the CPU whatever made the look."""

import cv2
import numpy as np

WORK = 1800  # the long side everything is measured at: the size of the pictures the person judged
GREY = 3.0  # a source whose chroma is under this nearly everywhere is black and white
STRIP = 256  # rows mixed at a time
SKIN = (48.0, 18.0)  # CIELAB hue of skin and its spread, degrees


def _lab(bgr):
    return cv2.cvtColor(bgr.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


def _ramp(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def _blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def _hue(a, b):
    return np.degrees(np.arctan2(b, a)) % 360


def _band(hue, centre, width):
    return np.exp(-0.5 * (((hue - centre + 180) % 360 - 180) / width) ** 2)


def _medians(a, b, where):
    return np.array([np.median(a[where]), np.median(b[where])])


def _measure(lo, la, faces):
    """(numbers about the whole picture, soft masks) from the source's and the look's CIELAB pictures."""
    L = lo[..., 0]
    h, w = L.shape
    long = max(h, w)
    ao, bo = lo[..., 1], lo[..., 2]
    aa, ba = la[..., 1], la[..., 2]
    soft = _blur(L, long * 0.008)
    p1, p5, p99 = (float(np.percentile(L, q)) for q in (1, 5, 99))
    # night, gig, flash: much of the frame near black beside bright things
    night = float(_ramp(np.mean(L < 15), 0.10, 0.30) * _ramp(p99, 55, 75))
    full = float(_ramp(p99 - p5, 55, 80) * _ramp(np.median(L), 30, 45))  # daylight that already uses the range
    flat = float(1 - _ramp(np.std(L), 12, 20))  # flat or faded: keep the recovery
    local = np.abs(_blur(L, long * 0.015) - L)
    quiet = local <= np.quantile(local, 0.3)
    noisy = float(_ramp(np.std((L - _blur(L, 1))[quiet]), 0.5, 1.6))
    lift = _blur(la[..., 0] - L, long * 0.015)
    dark = 1 - _ramp(soft, 12, 40)
    share = 1 - dark * max(night * 0.95, noisy * 0.6, full * 0.6)  # lift kept, per pixel
    face = np.zeros_like(L)
    lifted = 0
    for x, y, bw, bh in faces:
        s = L[max(int(y * h), 0) : max(int((y + bh) * h), 0), max(int(x * w), 0) : max(int((x + bw) * w), 0)]
        if s.size and np.median(s) < 45:
            centre = (int((x + bw / 2) * w), int((y + bh / 2) * h))
            cv2.ellipse(face, centre, (int(bw * w * 0.7), int(bh * h * 0.7)), 0, 0, 360, 1, -1)
            lifted += 1
    if lifted:
        face = _blur(face, long * 0.02)
    share = np.maximum(share, face)
    overall = np.maximum(1 - 0.5 * night - 0.3 * full * (1 - flat), face)

    chroma = np.hypot(ao, bo)
    grey = bool(np.quantile(chroma, 0.95) < GREY)
    neutral = (chroma < 15) & (L > 20) & (L < 90)
    cast, shift, real = np.zeros(2), np.zeros(2), 0.0
    if neutral.mean() > 0.02:
        cast, shift = _medians(ao, bo, neutral), _medians(aa - ao, ba - bo, neutral)
        if float(np.dot(shift, cast)) < 0:  # only a move toward neutral is a fix
            real = float(_ramp(np.hypot(*cast), 3, 8))
    strong_cast = 0.0  # a strong cast leaves few near-neutrals: judged on the rest too
    usable = (L > 20) & (L < 92) & (chroma < 45)
    if usable.mean() > 0.05:
        wide, moved = _medians(ao, bo, usable), _medians(aa - ao, ba - bo, usable)
        if float(np.dot(moved, wide)) < 0:
            strong_cast = float(_ramp(np.hypot(*wide), 9, 20) * _ramp(np.hypot(*moved), 3, 8))
    strong_cast *= 1 - night  # coloured stage light is not a cast

    aos, bos = _blur(ao, long * 0.006), _blur(bo, long * 0.006)
    around = np.hypot(aos, bos)
    hue = _hue(aos, bos)
    vivid = np.clip(_band(hue, 135, 30) + _band(hue, 270, 35) + _band(hue, 30, 18), 0, 1)  # greens, blues, reds
    keep = (0.8 - 0.6 * _ramp(around, 10, 40)) * (1 - 0.5 * vivid * _ramp(around, 15, 35))  # of added saturation
    skin = _band(hue, *SKIN) * _ramp(chroma, 8, 16) * (1 - _ramp(chroma, 45, 60)) * _ramp(L, 20, 35)
    skin = _blur(skin.astype(np.float32), long * 0.004)

    numbers = dict(
        night=night,
        full=full,
        flat=flat,
        noisy=noisy,
        real=real,
        strong_cast=strong_cast,
        shift=shift,
        grey=grey,
        faces=lifted,
    )
    fields = dict(lift=lift, soft=soft, share=share, overall=overall, keep=keep, skin=skin)
    return numbers, {k: np.asarray(v, np.float32) for k, v in fields.items()}


def _shrunk(bgr):
    k = WORK / max(bgr.shape[:2])
    return cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else bgr


def _mix(lo, la, n, f):
    """Rows of the blended picture (uint8 BGR) from the same rows of the CIELAB pictures and of the masks."""
    night, full, flat, noisy = n["night"], n["full"], n["flat"], n["noisy"]
    L = lo[..., 0]
    d = la[..., 0] - L
    lift, soft = f["lift"], f["soft"]
    detail = (d - lift) * (1 - 0.7 * max(full, noisy, night) * (1 - flat))
    moved = np.maximum(lift, 0) * f["share"] + np.minimum(lift, 0) * (1 - night * (1 - _ramp(soft, 40, 70)))
    L2 = L + moved * f["overall"] + detail
    L2 += night * (1 - _ramp(soft, 4, 20)) * (L - L2)  # in a night scene what was black stays black

    if n["grey"]:
        a2, b2 = lo[..., 1], lo[..., 2]
    else:
        ao, bo, aa, ba = lo[..., 1], lo[..., 2], la[..., 1], la[..., 2]
        Co, Ca = np.hypot(ao, bo), np.hypot(aa, ba)
        C2 = np.where(Ca > Co, Co + (Ca - Co) * f["keep"], Co + (Ca - Co) * 0.6)
        k = C2 / np.maximum(Ca, 1e-3)
        fix_a, fix_b = n["real"] * n["shift"]
        a2, b2 = aa * k + fix_a * 0.5, ba * k + fix_b * 0.5
        skin = f["skin"]
        a2 = a2 * (1 - skin) + (ao + np.minimum(aa - ao, 0) * 0.4 + fix_a) * skin  # no added red
        b2 = b2 * (1 - skin) + (bo + np.maximum(ba - bo, 0) * 0.3 + fix_b) * skin  # no cooler
        s = n["strong_cast"]
        a2, b2 = a2 * (1 - s) + aa * s, b2 * (1 - s) + ba * s

    mixed = cv2.cvtColor(np.dstack([np.clip(L2, 0, 100), a2, b2]).astype(np.float32), cv2.COLOR_LAB2BGR)
    return np.clip(mixed * 255 + 0.5, 0, 255).astype(np.uint8)


def _enlarged(mask, shape, top, rows):
    """Rows `top` to `top + rows` of `mask` scaled (linearly) to `shape`: only a strip of a large mask is ever held."""
    sy, sx = mask.shape[0] / shape[0], mask.shape[1] / shape[1]
    where = np.float32([[sx, 0, 0.5 * sx - 0.5], [0, sy, (top + 0.5) * sy - 0.5]])
    return cv2.warpAffine(
        mask, where, (shape[1], rows), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
    )


def blend(source, out, faces=()):
    """`out` (the look's picture, uint8 BGR) laid selectively over `source` (the picture it started from, same size). `faces`: boxes (x, y, w, h) as
    fractions. (picture, what was done)."""
    small = _shrunk(source)
    n, f = _measure(_lab(small), _lab(_shrunk(out)), faces)
    mixed = np.empty_like(source)
    for y in range(
        0, source.shape[0], STRIP
    ):  # in strips: a large picture's working arrays would not stay in cache, or small
        rows = slice(y, y + STRIP)
        masks = {
            k: v[rows] if small is source else _enlarged(v, source.shape[:2], y, mixed[rows].shape[0])
            for k, v in f.items()
        }
        mixed[rows] = _mix(_lab(source[rows]), _lab(out[rows]), n, masks)
    did = {k: round(float(n[k]), 2) for k in ("night", "full", "flat", "noisy")}
    did["cast"] = round(max(n["real"], n["strong_cast"]), 2)
    did["grey"], did["faces"] = n["grey"], n["faces"]
    return mixed, did


def words(did):
    """What the blend did, for the person."""
    why = [
        ("a night or flash scene, so black stays black", did["night"] >= 0.5),
        ("already using the whole range", did["full"] >= 0.5),
    ]
    why += [
        ("noisy, so dark parts are lifted less", did["noisy"] >= 0.5),
        ("flat, so the recovery is kept", did["flat"] >= 0.5),
    ]
    why += [("a colour cast is corrected", did["cast"] >= 0.5), ("black and white, so no colour is added", did["grey"])]
    why += [("a dark face keeps its lift", did["faces"] > 0)]
    said = [t for t, yes in why if yes]
    return "blended with the original" + (f" ({'; '.join(said)})" if said else "")
