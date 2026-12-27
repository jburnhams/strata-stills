"""Pipelines: making a finished picture out of a source variant is a sequence of STAGES, each with its own settings and its own version, so a pipeline is just data: a config (a list of stage settings) that can be saved as a named PRESET, run on one item from the app, or applied by RULES to every item of a source folder.

  develop   read the source at full size: a raw is developed (develop.py), any other still is read as it is                          settings: highlight_contrast, exposure ('auto', 'camera', 'match' or stops from the camera's), recover (local tone: 'auto' or 0..1), lens ('auto' or 'off'), denoise ('auto', 'ai', 'chroma', 'off')
  level     turn the picture square to the scene (transforms.py), measured on the working picture, applied at full size              (no settings; leave the stage out to skip it)
  resize    the size to make it: 'auto' (the detail limit measured on the picture itself, detail.py), 'native', or a long side in px   settings: size
  sharpen   a Wiener filter built from the measured blur of this very picture, luminance only, no halos                               settings: amount (1 undoes the blur; 1.5 is as crisp as a camera JPEG; 'auto', the default, is SHARPEN_AMOUNT on a raw and nothing on a JPEG, TIFF or PNG, which was sharpened when it was made)
  look      the person's learned look (stratastills.look: auto1, auto5, auto7, auto8, the arena's versions; 'best' look.BEST (auto8), or auto5 where it cannot be made; 'none' our neutral picture)   settings: variant
  adjust    the person's own correction after the look (adjust.py): brightness, warmth, tint; left out when all are 0             settings: brightness, warmth, tint (stops)
  encode    JPEG (4:4:4; quality 90 by default, or 'auto' = the lowest whose error the picture's own noise hides, jpeg_quality.py) or 16 bit TIFF      settings: format, quality

`develop` comes first and `encode` last; the others are in that order and each appears at most once. A generated picture is a new VARIANT of the item (projects.generated_variants), identified by the KEY of the stage settings that made it (item, source variant, every stage's settings and version):
asking for the same thing again finds the existing variant instead of making another, which is what greys Generate out in the app.

Presets: built in (BUILTIN: 'best' is the default and needs nothing chosen) or the person's own, saved as JSON under `<settings home>/pipelines/`. RULES in project.json (`auto`: [{source: <source id or '*'>, pipeline: <preset>, variant: <optional source variant id>}]) say which presets to apply to which source folders;
`apply_rules` generates what is missing, so adding a folder and pressing one button gives the preferred variants of every picture in it.

Nothing is ever written into a source folder."""

import contextlib
import datetime as dt
import hashlib
import json
import math
import os
import re

import cv2
import numpy as np

from stratastills import (
    adjust,
    detail,
    develop,
    enlarge,
    gpu,
    images,
    inputs,
    jpeg_quality,
    lensfundb,
    match,
    preview,
    settings,
    sizeplan,
    transforms,
)
from stratastills import (
    export as X,
)
from stratastills import (
    projects as P,
)

DEFAULT_QUALITY = 90  # the JPEG quality of the built-in presets: chosen by the user from side-by-side crops of q85 to q99 (docs/progress.md); 'auto' (jpeg_quality.py) stays available in the Advanced panel
SHARPEN_AMOUNT = 2.0  # 2026-10-30: 3.0 -> 2.0 with detail.KNEE 0.03 in place of the hard clamp (amount 3 went far past the measured blur and the clamp cut it back, so thin lines came out as flat stepped bands and low-contrast fur as flat cells; docs/progress.md). Earlier: chosen with scripts/sharpen_sweep.py + compare_detail.py against RawTherapee, darktable and the camera JPEG (docs/progress.md): with the roll-off and overshoot of detail.py at 3.0 the sharpness is the camera JPEG's on the A7C set and RawTherapee's on the DJI set, with less overshoot than either
ORDER = (
    "develop",
    "level",
    "resize",
    "sharpen",
    "look",
    "adjust",
    "encode",
)  # the look last (but for the person's own correction of it), on the finished picture: what the arena's versions were voted on (the look applied to our sharpened neutral picture), so the arena and a project make the same picture
LABELS = dict(
    develop="Develop",
    look="Look",
    level="Level",
    resize="Size",
    sharpen="Sharpen",
    adjust="Correction",
    encode="Encode",
)


# ---- the stages -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------


def _num(params, k, lo, hi, default):
    try:
        v = round(float(params.get(k, default)), 3)
    except (TypeError, ValueError):
        raise P.ProjectError(f"{k} must be a number")
    if not lo <= v <= hi:
        raise P.ProjectError(f"{k} must be between {lo:g} and {hi:g}")
    return v


def _exposure(v):
    """'auto' (the tone of the camera's own JPEG of the picture when the raw has a usable one, as 'match' below; else the median of the picture is brought to a fixed lightness), 'camera' (the exposure the camera's own JPEG has: needs the device's tone curve, see inputs.py), 'match' (the tone of the camera's own JPEG of this very picture, found from the preview inside the raw: tonematch.py; the curve is kept in the record of the picture) or a number of stops added to the camera's exposure; 0 is 'camera'."""
    if str(v).lower() in ("auto", "camera", "match"):
        return str(v).lower()
    try:
        n = round(float(v), 2)
    except (TypeError, ValueError):
        raise P.ProjectError("develop exposure is 'auto', 'camera' or a number of stops")
    if not -5 <= n <= 5:
        raise P.ProjectError("exposure must be between -5 and 5 stops")
    return "camera" if n == 0 else n


def _denoise(v):
    """The noise clean-up of the develop: 'auto' (the classical clean-up, colour noise and fringes taken out edge-aware and the luminance grain cored band by band, both driven by the noise the device's profile says each pixel has; and the learned model on top where the picture's own noise is high: blind_noise >= AUTO_AI_NOISE, about ISO 2500 and up), 'classical' (never the model), 'ai' (always the model), 'chroma' (colour only), 'off'. Only 'auto' is meant for use: the others are for tests and tuning."""
    if str(v).lower() not in ("auto", "ai", "classical", "chroma", "off"):
        raise P.ProjectError("develop denoise is 'auto', 'ai', 'classical', 'chroma' or 'off'")
    return str(v).lower()


def _lens(v):
    """'auto': all the lens correction there is for the file is applied (a DNG's own opcodes; for another raw the camera's own shading, distortion and colour-fringe tables, else the lensfun profile of its lens: lenscorr.py, lensfundb.py); 'off': none; 'shading' or 'geometry' (distortion and colour fringes): only that; 'camera': what the camera's own JPEG shows (geometry when its distortion setting is on, never the shading: the setting the parity with the JPEGs is measured with)."""
    if str(v).lower() not in ("auto", "off", "camera", "geometry", "shading"):
        raise P.ProjectError("develop lens is 'auto', 'off', 'camera', 'geometry' or 'shading'")
    return str(v).lower()


def _recover(v):
    """How hard the local tone step squeezes bright regions and lifts shadows: 'auto' (0.35, but 0 with `exposure: match`: the matched tone is the camera's own global curve, and a local tone step on top of it moved the highlights and shadows away from the camera's JPEG: DSC00449-00451 colour difference 4.1 -> 2.3), or a number from 0 to 1."""
    if str(v).lower() == "auto":
        return "auto"
    try:
        n = round(float(v), 3)
    except (TypeError, ValueError):
        raise P.ProjectError("develop recover is 'auto' or a number from 0 to 1")
    if not 0 <= n <= 1:
        raise P.ProjectError("recover must be between 0 and 1")
    return n


def _frame(v):
    v = str(v).lower()
    if v not in ("auto", "full"):
        raise P.ProjectError(
            "develop frame is 'full' (the whole picture, the default: framing is decided later) or 'auto' (crop to the part of the picture the lens covers)"
        )
    return v


def _develop_params(p):
    m = str(p.get("match", "auto")).lower()
    if m not in ("auto", "off"):
        raise P.ProjectError("develop match is 'auto' or 'off'")
    return dict(
        highlight_contrast=_num(p, "highlight_contrast", 0, 3, develop.HIGHLIGHT_CONTRAST),
        match=m,
        exposure=_exposure(p.get("exposure", "auto")),
        recover=_recover(p.get("recover", "auto")),
        lens=_lens(p.get("lens", "auto")),
        denoise=_denoise(p.get("denoise", "auto")),
        frame=_frame(p.get("frame", "full")),
    )  # match: a merged panorama is brought to the levels of its neighbouring frames (match.py)


def _look_params(p):
    from stratastills import look

    v = str(p.get("variant", look.DEFAULT)).lower()
    instead = p.get("instead")  # the version "best" meant when it could not be made: kept for the record
    best = v == look.DEFAULT or v in look.RETIRED or bool(p.get("best"))  # "the best", not a version by name
    if v == look.DEFAULT or v in look.RETIRED:
        v = look.best()  # resolved here, so a picture's key names the version it was made with
        instead = look.BEST if v != look.BEST else None
    if v not in look.VARIANTS + ("none",):
        raise P.ProjectError(f"look is one of best, {', '.join(look.VARIANTS)} or none")
    # auto8's weights are outside the look's version (so that adding them changed no other picture): they are part of ITS pictures' key
    asked = dict(best=True) if best and v != "none" else {}
    if v != "auto8":
        return dict(variant=v, **asked, **(dict(instead=instead) if instead and v == look.FALLBACK else {}))
    weights = look.lut_id()
    if weights is None:  # asked for by name: better said now than a picture left without its look
        raise P.ProjectError("auto8 has no weights here (scripts/export_look_bundle.py --add-lut)")
    return dict(variant=v, model=weights, **asked)


def _level_params(p):
    return dict(
        nadir=bool(p.get("nadir", False))
    )  # straight-down shots are not levelled unless asked: their lines (roofs, kerbs) are weak evidence


def _enlarge(v):
    """'auto' (enlarge.py: when the size asked for is more than the source has), 'off', or a long side in px to make (for tests and tuning)."""
    v = str(v).lower()
    if v in ("auto", "off"):
        return v
    try:
        n = int(float(v))
    except ValueError:
        raise P.ProjectError("resize enlarge is 'auto', 'off' or a size in pixels")
    if not 64 <= n <= 20000:
        raise P.ProjectError("resize enlarge must be between 64 and 20000 px")
    return n


def _resize_params(p):
    s = str(p.get("size", "auto")).lower()
    enlarging = _enlarge(p.get("enlarge", "auto"))
    if s in ("auto", "native"):
        return dict(size=s, enlarge=enlarging)
    try:
        n = int(float(s))
    except ValueError:
        raise P.ProjectError(f"bad size {s!r}")
    if n < 64:
        raise P.ProjectError("the size is too small")
    return dict(size=str(n), enlarge=enlarging)


def _sharpen_params(p):
    if p.get("amount", "auto") == "auto":
        return dict(amount="auto")
    return dict(amount=_num(p, "amount", 0, 4, SHARPEN_AMOUNT))


def _adjust_params(p):
    return {k: _num(p, k, -lim, lim, 0) for k, lim in adjust.LIMITS.items()}


def _encode_params(p):
    fmt = p.get("format", "jpeg")
    if fmt not in X.FORMATS:
        raise P.ProjectError(f"unknown format {fmt!r}")
    q = p.get("quality", DEFAULT_QUALITY)
    if fmt == "tiff":
        return dict(
            format="tiff", quality="auto"
        )  # a TIFF has no quality: a setting that does nothing must not make a different key
    if str(q).lower() == "auto":
        return dict(format="jpeg", quality="auto")
    try:
        q = int(q)
    except (TypeError, ValueError):
        raise P.ProjectError("the JPEG quality must be a number or auto")
    if not 60 <= q <= 100:
        raise P.ProjectError("the JPEG quality must be between 60 and 100")
    return dict(format="jpeg", quality=q)


PARAMS = dict(
    develop=_develop_params,
    look=_look_params,
    level=_level_params,
    resize=_resize_params,
    sharpen=_sharpen_params,
    adjust=_adjust_params,
    encode=_encode_params,
)


def version(stage):
    """The version of a stage's code: part of a picture's key, so a change of the recipe is a different picture."""
    if stage == "look":
        from stratastills import look

        return look.version()  # the code's version and the bundle's models: a new bundle is a different picture
    return dict(
        develop=develop.VERSION,
        level=transforms.VERSION["level"],
        resize=1000 * detail.TILE + 3,
        sharpen=7,
        adjust=adjust.VERSION,
        encode=4,
    )[stage]  # encode 4: nvJPEG output checked, so a corrupt file made by version 3 is generated again


class State:
    """What flows through the stages of one run."""

    def __init__(self, pid, iid, item, variant, say):
        self.pid, self.iid, self.item, self.variant, self.say = pid, iid, item, variant, say
        self.path = variant["path"]
        self._rgb = None
        self.dev = None
        self.final_hw = None
        self.native = None
        self.scale = 1.0
        self._res = None
        self.rec = dict(steps=[])
        self.quality = None
        self.file = None
        self.analysis = None
        self.enlarge = None  # enlarge.plan of this source, carried out on the finished picture
        self.geometry = []  # what the stages did to the frame (crop, turn), so the look can find the camera preview's faces in the picture (look.map_faces)

    @property
    def rgb(self):
        """The picture as a float32 (H, W, 3) array. From resize on it may live on the card instead (`dev`, a (3, H, W) tensor: resize, sharpen and the JPEG encoder then hand it on without a trip to the CPU and back); asking for the array downloads it once."""
        if self._rgb is None and self.dev is not None:
            self._rgb = gpu.to_numpy(self.dev)
        return self._rgb

    @rgb.setter
    def rgb(self, v):
        self._rgb = v
        self.dev = None

    def set_dev(self, t):
        self.dev = t
        self._rgb = None

    def hw(self):
        return (
            tuple(self.dev.shape[1:])
            if self.dev is not None
            else tuple(self._rgb.shape[:2])
            if self._rgb is not None
            else self.final_hw
        )

    @property
    def res(self):
        if self._res is None:
            self.say("measuring the real detail")
            self._res = X.measure_detail(self.pid, self.path, luma=self.analysis)
        return self._res


def _reference_picture(item):
    """A developed (half size) neighbouring frame to match a panorama to: its raw when it has one, else its JPEG."""
    v = next((x for x in item["variants"] if x["kind"] == "raw"), None) or next(
        (x for x in item["variants"] if x["kind"] == "jpeg"), None
    )
    if v is None:
        return None
    if X._is_camera_raw(v["path"]):
        return develop.develop(v["path"], half=True)
    return images.load(v["path"], 100000)[:, :, ::-1].astype(np.float32) / 255.0


def _centre(a, f):
    h, w = a.shape[:2]
    nh, nw = round(h * f), round(w * f)
    y, x = (h - nh) // 2, (w - nw) // 2
    return a[y : y + nh, x : x + nw]


def crop_to_image_circle(st, frame):
    """`frame: auto`: a lens made for a smaller sensor (an APS-C lens on a full frame body) only lights a circle; the rest of the picture is black falloff that no correction can bring back, so the picture is cropped (centred, same shape) to the largest rectangle inside the circle. `full` keeps everything (debugging)."""
    f = lensfundb.image_circle(st.path) if frame == "auto" else 1.0
    if f >= 1.0:
        return
    st.rgb = np.ascontiguousarray(_centre(st.rgb, f))
    getattr(st, "geometry", []).append(("centre", f))  # (a test may pass a bare state)
    if st.analysis is not None:
        st.analysis = np.ascontiguousarray(_centre(st.analysis, f))
    st.rec["frame"] = dict(
        applied=True, fraction=f, reason="the lens was made for a smaller sensor: cropped to the part it covers"
    )


def run_develop(st, p):
    st.say("developing the full-size picture")
    an = {}
    ev = p.get("exposure", "auto")
    kw = {}
    lens = p.get("lens", "auto")
    kw["lens"] = lens
    kw["denoise"] = p.get("denoise", "auto")
    rec = p.get("recover", "auto")
    raw = X._is_camera_raw(st.path)
    matching = ev in ("auto", "match") and raw
    if matching:
        st.say("matching the tone of the camera JPEG")
        kw["tone"] = "match"
        kw["recover"] = (
            rec  # the tone of the camera's own JPEG of this picture (the preview in the raw), found by the develop itself (on the card when there is one) and kept with the picture so that it can be adjusted later; `auto` falls back to the fixed lightness rule when the file has no usable preview, `match` to the camera's exposure
        )
    else:
        kw["recover"] = 0.35 if rec == "auto" else rec
    st.rgb, how = (
        X._read_full(st.path, analysis=an, highlight_contrast=p["highlight_contrast"], ev=ev, **kw)
        if X._is_camera_raw(st.path)
        else X._read_full(st.path)
    )
    st.analysis = an.get("luma")
    if matching:
        tone = an.get("tone")
        st.rec["tone"] = (
            dict(source="the JPEG inside the raw", **tone)
            if tone
            else dict(
                source=None,
                reason="no usable preview in the file (or it does not agree with the raw): "
                + (
                    "the exposure is set by the picture itself"
                    if ev == "auto"
                    else "the camera exposure and the device tone curve are used"
                ),
            )
        )
    if raw:
        crop_to_image_circle(st, p.get("frame", "full"))
    st.rec["input"] = inputs.describe(st.path)
    st.rec["steps"].append(how)
    h, w = st.rgb.shape[:2]
    st.native = [w, h]
    st.rec["native"] = [w, h]
    if (
        p.get("match", "auto") == "auto" and st.rec["input"]["kind"] == "linear-dng"
    ):  # a merge is exposed by its own content: bring it to the levels of the frames it was made from
        refs = match.references(st.item, P.source_items(st.pid, st.item["id"].partition("~")[0]))
        if not refs:
            st.rec["match"] = dict(applied=False, reason="no neighbouring frames found by time stamp")
            return
        st.say("matching the levels of the neighbouring frames")
        pics = [r for r in (_reference_picture(it) for it in refs) if r is not None]
        st.rgb, rec = match.match_levels(st.rgb, pics)
        st.rec["match"] = dict(rec, references=[it["stem"] for it in refs])
        if rec["applied"]:
            st.rec["steps"].append(
                f"levels matched to {', '.join(it['stem'] for it in refs)} ({rec['points']} points, rms {rec['rms_before']:.3f} -> {rec['rms_after']:.3f})"
            )


def run_enlarge(st):
    """The last step on the pixels, before the file is written: what enlarge.plan asked for, if the finished picture is still smaller than that. When it cannot be done the picture is left as it is and the record says so; `retry` is true when only the service was away (it is then made again later), false when the service tried and failed (it is not)."""
    plan = st.enlarge
    if not plan or plan["to"] <= max(st.hw()):
        return
    st.say("enlarging")
    try:
        out, did = enlarge.enlarge(P.folder(st.pid), st.rgb, plan["to"])
    except Exception as e:
        retry = isinstance(e, enlarge.AWAY)
        st.rec["enlarge"] = dict(applied=False, retry=retry, why=plan["why"], reason=str(e)[:200])
        st.rec["steps"].append(f"not enlarged ({plan['why']}): {str(e)[:120]}")
        return
    st.rgb = out
    st.rec["enlarge"] = dict(applied=True, why=plan["why"], **did)
    st.rec["size"] = dict(long_side=did["to"], why=plan["why"])
    st.rec["steps"].append(f"enlarged from {did['from_long']} to {did['to']} px: {plan['why']}")


def run_look(st, p):
    """The person's learned look on the finished picture (stratastills.look): after resize and sharpen, as the arena's versions were made. Its inputs come from the camera's preview of this picture (features, faces) and the strata-models service (faces, CLIP); without a look bundle the picture is left as developed and the record says why."""
    from stratastills import gpu, look
    from stratastills.look import blend

    if p["variant"] == "none":
        return
    try:
        b = look.bundle()
    except look.LookUnavailable as e:
        st.rec["look"] = dict(applied=False, variant=p["variant"], reason=str(e))
        st.rec["steps"].append(f"look {p['variant']} not applied: {e}")
        return
    variant, instead, why = p["variant"], p.get("instead"), None
    if instead:
        why = f"{instead}'s weights are missing or unreadable here"
    if variant == "auto8":
        try:
            b.lut()
        except Exception as e:
            if gpu.cuda_broken(e) or gpu.is_oom(
                e
            ):  # the card's trouble, not the weights': the picture fails and is made again
                raise
            variant, instead, why = look.FALLBACK, variant, str(e)
    st.say(f"applying your look ({variant})")
    pv = look.preview(st.path)
    ex, meta = look.exif(st.path)
    emb = look.clip_embedding(pv)
    fl = look.map_faces(look.faces(pv), getattr(st, "geometry", []))
    x = look.feature_row(pv, ex, meta, emb, b)
    rgb = st.rgb
    neu = np.ascontiguousarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)[..., ::-1])
    try:
        out, did = look.render(variant, neu, x, fl, b)
    except look.LookUnavailable as e:
        st.rec["look"] = dict(applied=False, variant=variant, reason=str(e))
        st.rec["steps"].append(f"look {variant} not applied: {e}")
        return
    # `best` on an already toned picture is blended with it (look/blend.py); a version asked for by name is left whole, as the arena shows it
    if p.get("best") and st.rec.get("input", {}).get("kind") == "rendered":
        out, did["blend"] = blend.blend(neu, out, [f["box"] for f in fl if f["real"] >= 0.5])
    st.rgb = out[..., ::-1].astype(np.float32) / 255
    st.rec["look"] = dict(
        applied=True,
        variant=variant,
        **(dict(instead_of=instead, reason=why) if instead else {}),
        faces=len(fl),
        real_faces=sum(f["real"] >= 0.5 for f in fl),
        clip=emb is not None,
        **{
            k: v
            for k, v in did.items()
            if k in ("transform", "chroma_scale", "cast", "sliders", "face_dL", "face_target", "face_shift_ab", "blend")
        },
    )
    st.rec["steps"].append(
        f"your look ({variant}{f', in place of {instead}: {why}' if instead else ''})"
        + ("" if emb is not None else ", without CLIP (strata-models not running)")
        + (f", {len(fl)} face{'s' if len(fl) != 1 else ''}" if fl else "")
        + (f", {blend.words(did['blend'])}" if "blend" in did else "")
    )


def run_adjust(st, p):
    """The person's brightness, warmth and tint on the finished picture (adjust.py), whatever look it has."""
    st.say("applying your correction")
    st.rgb = adjust.apply(st.rgb, **p)
    st.rec["steps"].append(f"your correction ({adjust.words(**p)})")


def run_level(st, p):
    st.say("levelling")
    if (
        st.analysis is not None
    ):  # the tilt is measured on the analysis luminance the develop pass already made (reduced to 2048 px): no second develop
        a = st.analysis
        k = min(1.0, 2048 / max(a.shape))
        small = cv2.resize(a, (round(a.shape[1] * k), round(a.shape[0] * k)), interpolation=cv2.INTER_AREA)
        info = transforms.level_info(
            (small * 255 + 0.5).astype(np.uint8), dict(preview._ctx(st.item), level_nadir=p["nadir"])
        )
    else:
        work = images.working(P.folder(st.pid), st.path, preview.WORK_PX)
        info = transforms.apply("level", work, dict(preview._ctx(st.item), level_nadir=p["nadir"]))[1]
    st.rec["level"] = {k: info[k] for k in ("applied", "angle", "confidence", "reason") if k in info}
    if info.get("applied"):
        h, w = st.rgb.shape[:2]
        getattr(st, "geometry", []).append(("rotate", info["angle"], w, h))
        st.rgb = transforms.rotate_fill(st.rgb, info["angle"])
        st.rec["steps"].append(f"levelled by {info['angle']:+.2f} degrees")


def run_resize(st, p):
    res = st.res
    st.rec["detail"] = {
        k: res.get(k) for k in ("ok", "f50", "f30", "f20", "scale50", "scale30", "scale20", "recommended", "alpha")
    }
    h, w = st.rgb.shape[:2]
    long_native = max(w, h)
    out_long, why = X.choose_size(p["size"], long_native, res)
    if p["size"] in (None, "auto"):  # the folder's size for pictures of this native size, so they all come out alike
        try:
            fs = sizeplan.folder_size(
                st.pid, st.item, (w, h), lambda path: X.measure_detail(st.pid, path), lambda it: source_variant(it)
            )
        except Exception:
            fs = None
        if fs:
            out_long, why = (
                fs,
                "the detail limit measured over this folder (median of a sample of its pictures of this size)",
            )
    floor = sizeplan.min_share(st.rec.get("input", {}).get("kind"))
    if p["size"] in (None, "auto") and out_long < floor * long_native:
        out_long, why = math.ceil(floor * long_native), f"{floor:.0%} of the native size: auto never goes below it"
    if p["size"] in (None, "auto"):
        ow, oh = sizeplan.output_dims(w, h, out_long)  # tidy dimensions; a size asked for in pixels is made exactly
    else:
        ow, oh = (out_long, max(1, round(h * out_long / w))) if w >= h else (max(1, round(w * out_long / h)), out_long)
    st.scale = max(ow, oh) / long_native
    st.rec["size"] = dict(long_side=max(ow, oh), why=why)
    if (ow, oh) != (w, h):
        st.say("resizing")
        _resize(st, ow, oh)
        st.rec["steps"].append(f"resized to {ow}x{oh}")


def _resize(st, ow, oh):
    """Resize the picture to ow x oh: Lanczos (OpenCV's 8 taps) above half size, area averaging below. On the card (gpu.resize_cv_lanczos4 / resize_cv_area, equal to OpenCV's to 1e-6) when the picture is already there (`st.dev`); otherwise OpenCV on the CPU, the reference, which is faster than sending the full-size array over just to resize it (measured on the RTX 3060: 0.08-0.24 s for 6000 px against 0.2-0.3 s with the upload and download, the PCIe copy of a 290 MB float picture being the cost; the card only wins when develop hands its result over without leaving it). The resized picture then goes to the card once, small, for sharpen and encode."""
    lanczos = st.scale > 0.5
    if st.dev is not None:
        try:
            with gpu.slot():
                st.set_dev(
                    gpu.resize_cv_lanczos4(st.dev, (oh, ow)) if lanczos else gpu.resize_cv_area(st.dev, (oh, ow))
                )
                return
        except Exception as e:
            if not gpu.is_oom(e):
                raise
            gpu.free()
    st.rgb = cv2.resize(st.rgb, (ow, oh), interpolation=cv2.INTER_LANCZOS4 if lanczos else cv2.INTER_AREA)


def run_sharpen(st, p):
    amount = p["amount"]
    if amount == "auto":
        if st.rec.get("input", {}).get("kind") == "rendered":
            st.rec["steps"].append("not sharpened: the source was already sharpened when it was made")
            st.rec["sharpen_skipped"] = True
            return
        amount = SHARPEN_AMOUNT
    res = st.res
    if not res.get("ok"):
        st.rec["steps"].append("not sharpened: too little texture to measure the blur")
        return
    st.say("sharpening to the measured blur")
    out = detail.sharpen_picture(
        st.dev if st.dev is not None else st.rgb,
        np.array(res["freq"]),
        np.array(res["mtf"]),
        st.scale,
        amount=amount,
        keep_on_device=gpu.available(),
    )
    if isinstance(out, np.ndarray):
        st.rgb = out
    else:
        st.set_dev(out)
    st.rec["steps"].append(f"sharpened with the Wiener filter of the measured MTF (amount {amount:g})")


def run_encode(st, p, out_base):
    fmt = p["format"]
    quality = None
    if fmt == "jpeg":
        if p["quality"] == "auto":
            st.say("choosing the JPEG quality")
            quality, qi = jpeg_quality.choose_quality(X.to_u8(st.rgb))
            st.rec["quality_info"] = qi
            st.rec["steps"].append(
                f"JPEG quality {quality} chosen automatically (error {qi.get('rms')} against a target of {qi.get('target')} grey levels; the picture's own noise is {qi.get('sigma')})"
            )
        else:
            quality = int(p["quality"])
            st.rec["steps"].append(f"JPEG quality {quality} as asked")
    out = out_base + (".tif" if fmt == "tiff" else ".jpg")
    st.say("writing")
    st.final_hw = st.hw()
    X.write_picture(out, st.dev if st.dev is not None and fmt == "jpeg" else st.rgb, fmt, quality, X._exif_of(st.item))
    st.file = out
    st.quality = quality
    st.dev = None


# ---- configs and presets --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

BEST = [
    dict(stage="develop"),
    dict(stage="level"),
    dict(stage="resize", size="auto"),
    dict(stage="sharpen", amount="auto"),
    dict(stage="look", variant="best"),
    dict(stage="encode", format="jpeg", quality=DEFAULT_QUALITY),
]
BUILTIN = {
    "best": dict(label="Best quality (automatic, your look)", stages=BEST),
    "archive": dict(
        label="Archive: 16 bit TIFF, native size, as developed",
        stages=[
            dict(stage="develop"),
            dict(stage="level"),
            dict(stage="resize", size="native"),
            dict(stage="encode", format="tiff"),
        ],
    ),
    "web": dict(
        label="Web: 2048 px JPEG",
        stages=[
            dict(stage="develop"),
            dict(stage="level"),
            dict(stage="resize", size="2048"),
            dict(stage="sharpen", amount=1.0),
            dict(stage="encode", format="jpeg", quality=DEFAULT_QUALITY),
        ],
    ),
    "neutral": dict(
        label="Neutral develop (no look)",
        stages=[s for s in BEST if s["stage"] != "look"],
    ),  # the arena's 'neutral': what the look starts from
}
DEFAULT_PRESET = "best"


def normalize(stages):
    """The stage settings with every default filled in and every value checked, as a new list [{stage, ...settings}]. `develop` must be first and `encode` last, the others in ORDER and at most once; an unknown stage or setting is refused. A correction of nothing (`adjust` all 0) is left out, so it is the same picture, with the same key, as no correction."""
    out = []
    last = -1
    for s in stages or []:
        name = s.get("stage")
        if name not in PARAMS:
            raise P.ProjectError(f"unknown stage {name!r} (one of {', '.join(ORDER)})")
        k = ORDER.index(name)
        if k <= last:
            raise P.ProjectError(f"stage {name!r} is out of order or repeated (the order is {', '.join(ORDER)})")
        known = set(PARAMS[name]({})) | ({"model", "instead", "best"} if name == "look" else set())
        extra = set(s) - {"stage"} - known
        if extra:
            raise P.ProjectError(f"stage {name!r} has no setting {sorted(extra)[0]!r}")
        last = k
        p = PARAMS[name](s)
        if name == "adjust" and not any(p.values()):
            continue
        out.append(dict(stage=name, **p))
    if not out or out[0]["stage"] != "develop" or out[-1]["stage"] != "encode":
        raise P.ProjectError("a pipeline starts with develop and ends with encode")
    return out


def apply_options(stages, options):
    """The stages with the Advanced panel's flat options laid over them (only those given): look (a variant, or 'none' to leave the stage out), size, format, quality, level (False removes the stage), sharpen (False removes it), sharpen_amount, highlight_contrast, brightness, warmth, tint (the person's correction). Returns a new, normalised list."""
    st = [dict(s) for s in stages]
    o = dict(options or {})
    unknown = set(o) - {
        "size",
        "format",
        "quality",
        "level",
        "sharpen",
        "sharpen_amount",
        "highlight_contrast",
        "match",
        "exposure",
        "recover",
        "lens",
        "denoise",
        "frame",
        "enlarge",
        "look",
        *adjust.LIMITS,
    }
    if unknown:
        raise P.ProjectError(f"unknown option {sorted(unknown)[0]!r}")

    def get(name):
        return next((s for s in st if s["stage"] == name), None)

    def ensure(name, **kw):
        s = get(name)
        if s is None:
            s = dict(stage=name)
            st.append(s)
            st.sort(key=lambda x: ORDER.index(x["stage"]))
        s.update(kw)
        return s

    if o.get("highlight_contrast") is not None:
        ensure("develop", highlight_contrast=o["highlight_contrast"])
    if o.get("match") is not None:
        ensure("develop", match=o["match"])
    if o.get("exposure") is not None:
        ensure("develop", exposure=o["exposure"])
    if o.get("recover") is not None:
        ensure("develop", recover=o["recover"])
    if o.get("lens") is not None:
        ensure("develop", lens=o["lens"])
    if o.get("denoise") is not None:
        ensure("develop", denoise=o["denoise"])
    if o.get("frame") is not None:
        ensure("develop", frame=o["frame"])
    if o.get("enlarge") is not None:
        ensure("resize", enlarge=o["enlarge"])
    if o.get("look") == "none":
        st = [s for s in st if s["stage"] != "look"]
    elif o.get("look") is not None:
        st = [s for s in st if s["stage"] != "look"]  # nothing of the look it replaces is kept
        ensure("look", variant=o["look"])
    if o.get("size") is not None:
        ensure("resize", size=o["size"])
    if o.get("level") is False:
        st = [s for s in st if s["stage"] != "level"]
    elif o.get("level") is True:
        ensure("level")
    if o.get("sharpen") is False:
        st = [s for s in st if s["stage"] != "sharpen"]
    elif o.get("sharpen") is True or o.get("sharpen_amount") is not None:
        ensure("sharpen", **({"amount": o["sharpen_amount"]} if o.get("sharpen_amount") is not None else {}))
    fix = {k: o[k] for k in adjust.LIMITS if o.get(k) is not None}
    if fix:
        ensure("adjust", **fix)
    if o.get("format") is not None:
        ensure("encode", format=o["format"])
    if o.get("quality") is not None:
        ensure("encode", quality=o["quality"])
    return normalize(st)


def _preset_dir():
    return os.path.join(settings.home(), "pipelines")


def _safe(name):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,40}", name or ""):
        raise P.ProjectError("a preset name is lower-case letters, digits, - and _ (up to 41)")
    return name


def _presets():
    from stratastills import presets_store

    return presets_store.get()  # the files (default) or, switched on in settings, schema `photos` (presets_store.py)


def list_presets():
    """[{name, label, builtin, stages}]: the built-in presets, then the person's own (a saved preset of the same name as a built-in one is not allowed)."""
    out = [dict(name=n, label=d["label"], builtin=True, stages=normalize(d["stages"])) for n, d in BUILTIN.items()]
    for r in _presets().list():
        if r["name"] in BUILTIN:
            continue
        try:
            out.append(dict(name=r["name"], label=r["label"], builtin=False, stages=normalize(r["stages"])))
        except (KeyError, P.ProjectError):
            continue
    return out


def get_preset(name):
    for p in list_presets():
        if p["name"] == name:
            return p
    raise P.ProjectError(f"no pipeline preset {name!r}")


def save_preset(name, label, stages):
    name = _safe(name)
    if name in BUILTIN:
        raise P.ProjectError(f"{name!r} is a built-in preset: save yours under another name")
    _presets().save(name, label or name, normalize(stages))
    return get_preset(name)


def delete_preset(name):
    if name in BUILTIN:
        raise P.ProjectError("a built-in preset cannot be deleted")
    if not _presets().delete(_safe(name)):
        raise P.ProjectError(f"no pipeline preset {name!r}")


def resolve(preset=None, options=None, stages=None):
    """The normalised stages to run: `stages` if given, else the preset (default 'best') with the flat `options` laid over it."""
    if stages is not None:
        return normalize(stages)
    return apply_options(get_preset(preset or DEFAULT_PRESET)["stages"], options)


BLEND = 1  # look/blend.py, part of a non-raw picture's key only: raws keep theirs


def _keyed(s, rendered):
    """A stage's settings as they go into the key: what makes no difference to the picture is left out, and 'auto' sharpening of a raw is the number it stands for (the key it had before 'auto')."""
    out = {
        k: v
        for k, v in s.items()
        if k not in ("instead", "best")  # "best" changes the picture of a non-raw only (below)
        and k != "enlarge"  # what it does to THIS picture is in the key as its plan (stage_key)
        and not (k in ("match", "exposure", "recover", "lens", "denoise") and v == "auto")
    }
    if s["stage"] == "sharpen" and s["amount"] == "auto" and not rendered:
        out["amount"] = SHARPEN_AMOUNT
    if s["stage"] == "look" and rendered and s.get("best"):
        out["blend"] = BLEND
    return out


def is_rendered(variant):
    """Whether a source variant is an already processed picture (JPEG, TIFF, PNG) rather than a raw (a DNG included, also one made by an editor: its variant kind is 'derived')."""
    return not images.is_camera_raw(variant["path"])


def enlarge_plan(variant, stages):
    """What enlarge.py would do to this source with these (normalised) stages, or None."""
    d = {s["stage"]: s for s in stages}
    r = d.get("resize")
    if not r:
        return None
    frame = lensfundb.image_circle(variant["path"]) if d["develop"].get("frame") == "auto" else 1.0
    return enlarge.plan(variant["path"], r["enlarge"], r["size"], frame)


def key_for(iid, variant, stages):
    """stage_key() of this source variant, its colour and its enlargement included."""
    return stage_key(
        iid,
        variant["id"],
        stages,
        is_rendered(variant),
        images.colour_key(variant["path"]),
        enlarge_plan(variant, stages),
    )


def stage_key(iid, variant_id, stages, rendered=False, colour=(), enlarged=None):
    """A short identity of what is made: the item, the source variant, and every stage's settings and version. `rendered`: is_rendered of the source variant. `colour`: images.colour_key of its file."""
    return hashlib.sha1(
        json.dumps(
            [
                iid,
                variant_id,
                [(_keyed(s, rendered), version(s["stage"])) for s in normalize(stages)],
                *colour,
                *([["enlarge", enlarge.VERSION, enlarged["to"]]] if enlarged else []),
            ],
            sort_keys=True,
        ).encode()
    ).hexdigest()[:10]


def summary(stages):
    """One line for a person: 'JPEG, auto quality · 6016 px auto · levelled · sharpened 1.5' (from the stage settings)."""
    d = {s["stage"]: s for s in stages}
    e = d["encode"]
    parts = [
        "TIFF 16 bit"
        if e["format"] == "tiff"
        else f"JPEG {'auto quality' if e['quality'] == 'auto' else 'q' + str(e['quality'])}"
    ]
    r = d.get("resize")
    parts.append("size " + ({"auto": "auto", "native": "native"}.get(r["size"], r["size"] + " px") if r else "native"))
    if d.get("look", {}).get("variant", "none") != "none":
        parts.append(f"look {d['look']['variant']}")
    if "level" in d:
        parts.append("levelled")
    if "sharpen" in d:
        a = d["sharpen"]["amount"]
        parts.append(f"sharpened {SHARPEN_AMOUNT if a == 'auto' else a:g}")
    if d["develop"]["highlight_contrast"] != develop.HIGHLIGHT_CONTRAST:
        parts.append(f"highlight contrast {d['develop']['highlight_contrast']:g}")
    if d["develop"].get("lens", "auto") == "off":
        parts.append("no lens correction")
    ex = d["develop"].get("exposure", "auto")
    if ex != "auto":
        parts.append(
            {"camera": "camera exposure", "match": "matched to the camera JPEG"}.get(ex)
            or f"camera exposure {ex:+g} EV"
        )
    if "adjust" in d:
        parts.append(adjust.words(**{k: d["adjust"][k] for k in adjust.LIMITS}))
    return " · ".join(parts)


def _as_applied(stages, rec):
    """The stages naming the look that was really applied (run_look may have fallen back), for the summary."""
    used = rec.get("look", {})
    if rec.get("sharpen_skipped"):
        stages = [s for s in stages if s["stage"] != "sharpen"]
    return [dict(s, variant=used["variant"]) if s["stage"] == "look" and used.get("instead_of") else s for s in stages]


def summary_for(pid, iid, variant, stages):
    """summary() of what will happen to this source: automatic sharpening is left out for one that will not get it."""
    if is_rendered(source_variant(P.get_item(pid, iid), variant)):
        stages = [s for s in stages if not (s["stage"] == "sharpen" and s["amount"] == "auto")]
    return summary(stages)


# ---- running ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------


def source_variant(item, variant=None):
    """The variant to make a picture from: the one asked for, else the item's primary, else (if the primary is itself a generated one) the best source file. Never a generated variant."""
    vs = {v["id"]: v for v in item["variants"]}
    if variant is not None:
        if variant not in vs:
            raise P.ProjectError(f"item {item['id']!r} has no variant {variant!r}")
        v = vs[variant]
    else:
        v = vs.get(item["primary"])
        if v is None or v["kind"] == "generated":
            v = next((x for x in item["variants"] if x["kind"] != "generated"), None)
    if v is None or v["kind"] == "generated":
        raise P.ProjectError("there is no source picture to generate from")
    return v


def find_existing(pid, iid, variant=None, stages=None, preset=None, options=None):
    """(key, existing generated variant or None) for these settings: what the app asks before it offers Generate."""
    st = resolve(preset, options, stages)
    item = P.get_item(pid, iid)
    v = source_variant(item, variant)
    key = key_for(iid, v, st)
    return key, next((g for g in item["variants"] if g["kind"] == "generated" and g.get("key") == key), None)


STAGE_WORDS = dict(
    develop="Developing",
    level="Levelling",
    resize="Resizing",
    sharpen="Sharpening",
    look="Applying the look",
    adjust="Correcting",
    encode="Encoding",
)


def run_stages(state, st, iid, vid, folder, base, on_stage=None):
    """Run the stages on `state` as a strata_python.workflow pipeline: each stage needs the one before (a failed stage stops the rest and is raised), reports its
    progress to the job running it (`tasks.report_progress`: 'Sharpening', 4 of 6) and is timed. The last stage's key is the picture's own (`stage_key`), the
    others' are it with their name. The records stay in memory (the picture's sidecar is the lasting record) and hand the working picture along as it is
    (`json=False`). -> the stages' records, in order."""
    from strata_python.workflow import MemoryStore, Pipeline, step

    runners = dict(
        develop=run_develop, look=run_look, level=run_level, resize=run_resize, sharpen=run_sharpen, adjust=run_adjust
    )
    index = {s["stage"]: i for i, s in enumerate(st)}

    def stage(s):
        p = {k: val for k, val in s.items() if k != "stage"}

        def run(ctx):
            a0 = gpu.allocations()
            if s["stage"] == "encode":
                run_enlarge(state)
                os.makedirs(folder, exist_ok=True)
                run_encode(state, p, base)
            else:
                runners[s["stage"]](state, p)
            a1 = gpu.allocations()
            ctx.measure(gpu=None if a0 is None or a1 is None else a1 > a0)
            if on_stage:
                on_stage(s["stage"], state)

        i = index[s["stage"]]
        return step(
            s["stage"],
            run,
            version=version(s["stage"]),
            needs=(st[i - 1]["stage"],) if i else (),
            label=STAGE_WORDS.get(s["stage"], s["stage"]),
        )

    source = source_variant(state.item, vid)
    picture = stage_key(iid, vid, st, is_rendered(source), images.colour_key(source["path"]))
    last = st[-1]["stage"]
    flow = Pipeline(
        "generate",
        [stage(s) for s in st],
        key=lambda pipeline, s, inputs, needs: picture if s.name == last else f"{picture}:{s.name}",
        json=False,
    )
    store = MemoryStore()
    flow.advance(store, iid, {}, state)
    return [store.load(iid)[name] for name in flow.names]


def generate(
    pid, iid, variant=None, preset=None, options=None, stages=None, progress=None, on_stage=None, copied_from=None
):
    """Run a pipeline on a source variant and return the record of the new generated variant (`key`, `file`, `stages`, ...; `existing` True if these exact settings had been generated before, in which case nothing is done). `progress(text)` is called as the steps go; `on_stage(name, state)` after each stage (scripts/build_report.py takes the picture as it is at every stage). `copied_from`: the {item, key} whose correction this picture was given (`copy_correction`), kept in its record: a copied correction is not the person's judgement of THIS picture."""
    say = progress or (lambda t: None)
    st = resolve(preset, options, stages)
    item = P.get_item(pid, iid)
    v = source_variant(item, variant)
    plan = enlarge_plan(v, st)
    key = stage_key(iid, v["id"], st, is_rendered(v), images.colour_key(v["path"]), plan)
    d = P.generated_dir(pid, iid)
    base = os.path.join(d, key)
    if any(g["kind"] == "generated" and g.get("key") == key for g in item["variants"]):
        r = P.read_sidecar(pid, iid, key)
        if r is not None:
            return dict(r, existing=True)
    state = State(pid, iid, item, v, say)
    state.enlarge = plan
    state.rec["timing"] = [
        dict(stage=r.stage, seconds=round(r.elapsed_s, 2), gpu=r.metrics.get("gpu"))
        for r in run_stages(state, st, iid, v["id"], d, base, on_stage)
    ]  # per stage: seconds, and whether the card was used (gpu.allocations went up; None: cannot tell)
    if state.rec.get("enlarge", {}).get("retry"):
        # made without it: kept under the plain key, so that the enlarged one is still to be made
        key = stage_key(iid, v["id"], st, is_rendered(v), images.colour_key(v["path"]))
        plain = os.path.join(d, key) + os.path.splitext(state.file)[1]
        os.replace(state.file, plain)
        state.file = plain
    rec = dict(
        state.rec,
        version=1,
        key=key,
        created=dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        item=iid,
        stem=item["stem"],
        source_variant=v["id"],
        source=v["path"],
        preset=preset,
        stages=st,
        summary=summary(_as_applied(st, state.rec)),
        output=[int(state.hw()[1]), int(state.hw()[0])],
        file=state.file,
        bytes=os.path.getsize(state.file),
        format=st[-1]["format"],
        quality=state.quality,
        existing=False,
    )
    if copied_from:
        rec["copied_from"] = copied_from
    P.save_sidecar(pid, iid, key, rec)
    return rec


def copy_correction(pid, iid, variant, items):
    """What to make so that `items` get the correction of the generated picture `variant` of `iid`: [(item id, source variant id, stages, copied_from, the existing variant or None)], with all of that
    picture's settings (its look, size and format too, so the frames match). The source is the same kind of file as the picture came from where the other item has it."""
    have = next((v for v in P.get_item(pid, iid)["variants"] if v["id"] == variant and v["kind"] == "generated"), None)
    if have is None:
        raise P.ProjectError(f"item {iid!r} has no generated picture {variant!r}")
    st = normalize(have["stages"])
    if not any(s["stage"] == "adjust" for s in st):
        raise P.ProjectError("this picture has no correction to copy")
    out = []
    for other in dict.fromkeys(items):
        if other == iid:
            continue
        it = P.get_item(pid, other)
        same = have.get("source_variant")
        v = source_variant(it, same if any(x["id"] == same for x in it["variants"]) else None)
        key = key_for(other, v, st)
        made = next((g for g in it["variants"] if g["kind"] == "generated" and g.get("key") == key), None)
        out.append((other, v["id"], st, dict(item=iid, key=have["key"]), made))
    return out


# ---- rules: apply presets to source folders ---------------------------------------------------------------------------------------------------------------------------------------------------------------


def rules(pid):
    return P.load(pid).get("auto", [])


def set_rules(pid, new):
    """Save the project's auto-apply rules: [{source: <source id or '*'>, pipeline: <preset name>, variant: <optional source variant id>}] (each checked)."""
    clean = []
    for r in new or []:
        get_preset(r.get("pipeline"))
        src = r.get("source", "*")
        if src != "*":
            P._source(pid, src)
        clean.append(
            {
                k: v
                for k, v in dict(source=src, pipeline=r["pipeline"], variant=r.get("variant") or None).items()
                if v is not None
            }
        )
    doc = P.load(pid)
    doc["auto"] = clean
    P._save(doc)
    return clean


def pending(pid):
    """What applying the rules would generate: [(item id, source variant id, preset name)] for every still and panorama of the sources a rule names whose settings have no generated variant yet."""
    out = []
    for r in rules(pid):
        stages = get_preset(r["pipeline"])["stages"]
        for s in P.source_summaries(pid):
            if r["source"] not in ("*", s["id"]) or not s["reachable"]:
                continue
            for it in P.source_items(pid, s["id"]):
                if it["kind"] == "video":
                    continue
                try:
                    v = source_variant(it, r.get("variant"))
                except P.ProjectError:
                    continue
                key = key_for(it["id"], v, stages)
                if not any(g["kind"] == "generated" and g.get("key") == key for g in it["variants"]):
                    out.append((it["id"], v["id"], r["pipeline"]))
    return out


def apply_rules(pid, progress=None, stop=lambda: False, workers=None):
    """Generate everything the rules ask for and is missing, several pictures at once; returns {done, failed: [(item, message)], total, workers}. `progress(done, total, text)` is called as pictures finish and as the running ones move on; `stop()` is polled before each picture is started (those already running finish).
    `workers`: how many at once (default resources.auto_workers: 2 with a GPU, where the device slots (gpu.slots) decide how many are on the card and the CPU parts of the others (decode, encode, files, the network share) overlap its work; fewer without one). One picture is made by one thread and distinct pictures write distinct files, so nothing is shared."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from stratastills import gpu, resources

    todo = pending(pid)
    total = len(todo)
    done = [0]
    failed = []
    lock = threading.Lock()
    n = max(1, workers or resources.auto_workers(gpu.available()))

    broken = []  # a sticky CUDA error seen by any worker: the queued pictures are skipped (they would all fail) and it is raised at the end

    def work(iid, vid, name):
        if stop() or broken:
            return
        short = iid.split("~")[-1]
        try:
            generate(
                pid,
                iid,
                vid,
                name,
                progress=lambda t: progress and progress(done[0] + len(failed), total, f"{short}: {t}"),
            )
        except Exception as e:
            with lock:
                failed.append((iid, str(e)))
            if gpu.cuda_broken(e):
                broken.append(e)  # the CUDA context is unusable: every later picture would fail too
        else:
            with lock:
                done[0] += 1
        if progress:
            progress(done[0] + len(failed), total, f"{short} done")

    with (
        gpu.lease(f"{total} pictures") if todo else contextlib.nullcontext(),
        resources.batch(n),
        gpu.batch(n) if gpu.available() else contextlib.nullcontext(),
        ThreadPoolExecutor(n) as ex,
    ):
        list(ex.map(lambda a: work(*a), todo))
    if broken:
        raise broken[0]
    return dict(done=done[0], failed=failed, total=total, workers=n)
