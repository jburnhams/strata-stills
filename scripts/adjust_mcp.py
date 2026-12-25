"""The correction controls (adjust.py) offered to a model over MCP (strata_python.mcp), one endpoint per picture and variant, for scripts/adjust_experiment.py.

  /<pid>/global-*   apply(brightness, warmth, tint) returns the corrected picture; finish(...) records the choice
  /<pid>/once     finish only: the model has seen the picture and gets no second look
  /<pid>/local    as global, plus `local`: the same three and a contrast, inside a mask (face, ellipse, gradient, tonal range)

A tool call carries no state between calls: every call gives the whole set of settings, applied to the untouched auto5."""

import base64
import json
import os
import threading
import time

import cv2
import numpy as np
from fastapi import FastAPI
from strata_python.mcp import McpServer, tool_err

from stratastills import adjust

KEYS = ("brightness", "warmth", "tint")
REGIONS = ("face", "not_face", "ellipse", "outside_ellipse", "gradient", "shadows", "midtones", "highlights")
ARMS = tuple(f"{v}-{e}" for v in ("global", "once", "local", "bold", "boldlocal") for e in ("low", "medium"))
_write = threading.Lock()


def _smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def mask(rgb, e, faces):
    """The (H, W) weight, 0..1, of one local edit. `rgb` is the float picture the tonal ranges are read from; coordinates are fractions of the frame."""
    h, w = rgb.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = x / w, y / h
    region = e.get("region")
    if region in ("face", "not_face"):
        m = np.zeros((h, w), np.float32)
        for f in faces:
            fx, fy, fw, fh = f["box"]
            d = np.hypot((x - fx - fw / 2) / (fw * 0.65), (y - fy - fh / 2) / (fh * 0.75))
            m = np.maximum(m, _smooth((1.35 - d) / 0.6))
        return m if region == "face" else 1 - m
    if region in ("ellipse", "outside_ellipse"):
        cx, cy, rx, ry = (float(e[k]) for k in ("cx", "cy", "rx", "ry"))
        d = np.hypot((x - cx) / max(rx, 0.01), (y - cy) / max(ry, 0.01))
        feather = min(max(float(e.get("feather", 0.5)), 0.05), 1.0)
        m = _smooth((1 + feather / 2 - d) / feather)
        return m if region == "ellipse" else 1 - m
    if region == "gradient":  # 1 at (x0, y0) falling to 0 at (x1, y1)
        x0, y0, x1, y1 = (float(e[k]) for k in ("x0", "y0", "x1", "y1"))
        vx, vy = (x1 - x0) * w, (y1 - y0) * h
        t = ((x - x0) * w * vx + (y - y0) * h * vy) / max(vx * vx + vy * vy, 1e-6)
        return 1 - _smooth(t)
    lum = cv2.GaussianBlur((rgb @ np.float32([0.2126, 0.7152, 0.0722])), (0, 0), max(h, w) / 200)
    if region == "shadows":
        return 1 - _smooth((lum - 0.15) / 0.35)
    if region == "highlights":
        return _smooth((lum - 0.5) / 0.35)
    if region == "midtones":
        return _smooth((lum - 0.1) / 0.3) * (1 - _smooth((lum - 0.6) / 0.3))
    raise ValueError(f"region must be one of {', '.join(REGIONS)}")


def render(rgb, settings, faces):
    """The picture with a tool call's settings: the global correction, then each local edit blended in through its mask, in order."""
    out = adjust.apply(rgb, *(settings[k] for k in KEYS))
    for e in settings.get("local") or []:
        m = mask(out, e, faces)
        changed = adjust.apply(out, *(_limit(e, k) for k in KEYS))
        contrast = min(max(float(e.get("contrast", 0)), -1.0), 1.0)
        if contrast and m.sum() > 1:
            pivot = float((changed.mean(2) * m).sum() / m.sum())
            changed = np.clip(pivot + (changed - pivot) * 2 ** (contrast * 0.6), 0, 1)
        out = out + (changed - out) * m[..., None]
    return np.float32(out)


def _limit(args, k):
    v = float(args.get(k, 0) or 0)
    return min(max(v, -adjust.LIMITS[k]), adjust.LIMITS[k])


def jpeg_block(bgr):
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    assert ok
    return dict(type="image", mimeType="image/jpeg", data=base64.b64encode(buf).decode())


def schema(local):
    num = lambda k, what: dict(type="number", minimum=-adjust.LIMITS[k], maximum=adjust.LIMITS[k], description=what)
    props = dict(
        brightness=num("brightness", "Stops of exposure; positive is brighter."),
        warmth=num(
            "warmth", "Stops red gains over blue; positive is warmer (more orange), negative cooler (more blue)."
        ),
        tint=num("tint", "Positive is more magenta (less green), negative more green."),
    )
    if local:
        edit = dict(
            type="object",
            properties=dict(
                props,
                contrast=dict(type="number", minimum=-1, maximum=1),
                region=dict(type="string", enum=list(REGIONS)),
                **{k: dict(type="number") for k in ("cx", "cy", "rx", "ry", "feather", "x0", "y0", "x1", "y1")},
            ),
            required=["region"],
        )
        props = dict(
            props,
            local=dict(
                type="array",
                maxItems=6,
                items=edit,
                description="Local edits applied after the global three. Coordinates are fractions of the frame (0,0 top left). "
                "face / not_face: the detected faces. ellipse / outside_ellipse: centre cx,cy, radii rx,ry, feather 0.05..1. "
                "gradient: full at x0,y0, none at x1,y1. shadows / midtones / highlights: by tone, over the whole frame.",
            ),
        )
    return dict(type="object", properties=props, required=list(KEYS), additionalProperties=False)


def build_app(pictures, results):
    """`pictures`: the folder scripts/adjust_data.py made; `results`: the JSON lines file every call is appended to."""
    app = FastAPI()

    def log(row):
        with _write, open(results, "a") as f:
            f.write(json.dumps(row) + "\n")

    def add(pid, arm):
        variant = arm.split("-")[0]
        d = os.path.join(pictures, pid)
        faces = json.load(open(os.path.join(d, "faces.json")))
        base = cv2.imread(os.path.join(d, "auto5.png"))[..., ::-1].astype(np.float32) / 255
        server = McpServer(name="strata-stills-adjust", version="1")

        def handler(tool):
            def run(args):
                t = time.time()
                try:
                    settings = {k: _limit(args, k) for k in KEYS}
                    local = args.get("local") or []
                    if isinstance(local, str):
                        local = json.loads(local)
                    if variant.endswith("local") and local:
                        settings["local"] = local
                    pic = render(base, settings, faces) if tool == "apply" else None
                    if tool == "finish":
                        render(base[::8, ::8], settings, faces)  # a bad mask is said now, not at scoring
                except (ValueError, KeyError, TypeError, AttributeError) as e:
                    return tool_err(f"Bad settings: {e}. Regions: {', '.join(REGIONS)}.")
                log(dict(pid=pid, arm=arm, tool=tool, settings=settings, at=t))
                if tool == "finish":
                    return dict(content=[dict(type="text", text="Recorded. Now call Complete.")], isError=False)
                bgr = np.uint8(np.clip(pic[..., ::-1] * 255 + 0.5, 0, 255))
                text = dict(type="text", text=f"auto5 with {json.dumps(settings)}:")
                return dict(content=[text, jpeg_block(bgr)], isError=False)

            return run

        if variant != "once":
            server.register_tool(
                "apply",
                "Render the untouched automatic picture with these settings and return it, so that you can look. Settings replace the previous ones; they do not add up.",
                schema(variant.endswith("local")),
                handler("apply"),
            )
        server.register_tool(
            "finish", "Record your final settings.", schema(variant.endswith("local")), handler("finish")
        )
        server.mount(app, path=f"/{pid}/{arm}")

    for pid in sorted(p for p in os.listdir(pictures) if os.path.isdir(os.path.join(pictures, p))):
        if os.path.exists(os.path.join(pictures, pid, "faces.json")):
            for arm in ARMS:
                add(pid, arm)
    return app
