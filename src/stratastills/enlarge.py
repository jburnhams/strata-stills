"""Enlarging the finished picture when the size asked for is more than it has, with strata-models' `upscale` role (RealPLKSR with a back-projection: chosen by eye on 2026-12-27 against Real-ESRGAN x2plus and a plain resize).

It is the last thing done to the picture's pixels, after the look, the correction, levelling and any crop, so that what the model adds is not then toned and sharpened over, and only what is kept is enlarged.
Only a size asked for in pixels that is larger than the source does it: no size asked for changes nothing, and a picture that is not enlarged keeps the key and pixels it had.
The model works at 4x; the role resizes its answer to the size asked for (down as a rule, up by Lanczos for the remainder of a larger factor).
The result is a cached working picture in the project; the source is only read."""

import hashlib
import os
import tempfile

import cv2
import numpy as np
from strata_python.clients import models

from stratastills import images

VERSION = 1  # part of the key of every enlarged picture
MAX_MP = 26  # a source over this is not enlarged: the model works at 4x in memory, which would be over 400 MP
AWAY = (models.Unavailable, TimeoutError, ConnectionError)  # the service was not there or busy: worth trying again


def plan(path, mode, size, frame=1.0):
    """None to leave the picture alone, else {to, why}: the long side to make.
    `mode`: 'auto', 'off' or a forced long side; `size`: the resize stage's ('auto', 'native', a number as text, or None); `frame`: the share of the source's long side the finished picture
    keeps (the lens's image circle today; a crop stage, when there is one, gives its share here)."""
    if mode == "off" or os.environ.get("STRATASTILLS_ENLARGE", "1") == "0":
        return None
    if mode == "auto" and size in (None, "auto", "native"):
        return None
    try:
        w, h = images.dims(path)
    except Exception:
        return None
    if w * h * frame**2 > MAX_MP * 1e6:
        return None
    long = round(max(w, h) * frame)
    to = int(size if mode == "auto" else mode)
    why = f"the size asked for ({to} px) is more than the picture has ({long} px)" if mode == "auto" else "as asked"
    return dict(to=to, why=why) if to > long else None  # never smaller than the source


def _backproject(big, small):
    """Half of what the enlargement, reduced again, differs from its source by is added back: the model keeps the source's tones and places. float32, 0..1."""
    d = small - cv2.resize(big, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA)
    return np.clip(big + 0.5 * cv2.resize(d, (big.shape[1], big.shape[0]), interpolation=cv2.INTER_CUBIC), 0, 1)


def enlarge(project_dir, rgb, to):
    """(the picture, what was done): `rgb` (float32, 0..1) enlarged so that its long side is `to`, float32, from the cache when it was made before.
    The model is given 8 bits; what it gives is corrected against the float source, so smooth areas keep the source's own tones (for a 16-bit export).
    Raises when strata-models cannot do it (AWAY: worth another try)."""
    h, w = rgb.shape[:2]
    k = to / max(w, h)
    ow, oh = round(w * k), round(h * k)
    src = np.ascontiguousarray(np.clip(rgb, 0, 1)[..., ::-1].astype(np.float32))
    tag = hashlib.sha1(src.tobytes() + f"{src.shape} {ow} {oh} {VERSION}".encode()).hexdigest()[:20]
    cached = images.cache_path(project_dir, "enlarged-" + tag, ".png")
    info = dict(to=max(ow, oh), from_long=max(w, h))
    if os.path.exists(cached):
        got = cv2.imread(cached, cv2.IMREAD_UNCHANGED)
        if got is not None and got.shape[:2] == (oh, ow):
            return got[..., ::-1].astype(np.float32) / 65535, info
    with tempfile.TemporaryDirectory(dir=os.path.dirname(cached)) as d:
        inp, out = os.path.join(d, "in.png"), os.path.join(d, "out.png")
        cv2.imwrite(inp, (src * 255 + 0.5).astype(np.uint8))
        r = models.run("upscale", dict(image=inp, out=out, width=ow, height=oh), app="strata-stills", priority="normal")
        got = cv2.imread(str(r.get("path") or out))
        if got is None or got.shape[:2] != (oh, ow):
            raise RuntimeError("the upscale role gave no picture of the size asked for")
    got = _backproject(got.astype(np.float32) / 255, src)
    tmp = cached[:-4] + f".{os.getpid()}.tmp.png"
    cv2.imwrite(tmp, (got * 65535 + 0.5).astype(np.uint16))
    os.replace(tmp, cached)
    return got[..., ::-1].copy(), dict(info, model=r.get("model"))
