"""The person's past judgements as a test of the look: render every judged picture with the code checked out and compare it with what they picked.

    python scripts/regression.py --set DIR run --name today          # the first run is the baseline
    python scripts/regression.py --set DIR run --name mine           # after a change
    python scripts/regression.py --set DIR compare --base today --name mine [--part tune|held|all]

DIR is PRIVATE and stays out of git (it holds the pictures, their paths and the answers). It has `set.json`, one entry per judgement:
    {id, source, date, raw: the source file, shown: {name: {file, version}}, win: a name of `shown`, "same" or "none", bad: [names]}
A judgement a later one replaces carries `superseded: <that one's id>`: it stays in the file and is not tested.
The neutral picture and the look's inputs of each source are cached in DIR/cache, so a run costs one look a picture.
A judgement is a KEEP when a version that looks like the baseline won, was called the same or was marked fine, a FIX when such a
version lost or was marked bad, and UNKNOWN when nothing shown looks like the baseline (reported as toward or away, never pass/fail).
FAIL if a keep visibly (score over VISIBLE) moves away from the picked picture; everything it cannot call is listed for the person's eye.
Tune on the `tune` shoots (60 %); look at `held` only for the final candidate."""

import argparse
import collections
import hashlib
import importlib.util
import json
import os
import pickle
import sys

import cv2
import numpy as np

from stratastills import develop, images, look, settings

SIDE = 1400
STEP = 1.0  # how much nearer to (or further from) the picked picture counts as a change of side

_spec = importlib.util.spec_from_file_location(
    "arena_round_crops", os.path.join(os.path.dirname(__file__), "arena_round_crops.py")
)
crops = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(crops)


def key(path):
    return hashlib.sha1(path.encode()).hexdigest()[:16]


def part(raw):
    """'tune' or 'held', by shoot (the folder), so near-identical frames are never on both sides."""
    return "tune" if int(hashlib.sha1(os.path.dirname(raw).encode()).hexdigest(), 16) % 10 < 6 else "held"


def score(a, b):
    """The arena's visible-difference score: the whole frame, or half the worst area."""
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    d = np.linalg.norm(crops.lab(a) - crops.lab(b), axis=2).astype(np.float32)
    return max(
        float(d.mean()), crops.AREA_WEIGHT * max((m for k, _, m in crops.boxes(d, []) if k == "area"), default=0.0)
    )


def align(im, ref):
    """`im` in `ref`'s frame (a crop or a level apart), else only resized to it."""
    orb = cv2.ORB_create(3000)
    grey = lambda i: cv2.createCLAHE(3).apply(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY))
    ka, da = orb.detectAndCompute(grey(im), None)
    kb, db = orb.detectAndCompute(grey(ref), None)
    size = (ref.shape[1], ref.shape[0])
    if da is not None and db is not None:
        m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
        if len(m) >= 25:
            h, inl = cv2.findHomography(
                np.float32([ka[x.queryIdx].pt for x in m]), np.float32([kb[x.trainIdx].pt for x in m]), cv2.RANSAC, 3
            )
            if h is not None and inl.sum() >= 25:
                out = cv2.warpPerspective(im, h, size)
                seen = cv2.warpPerspective(np.full(im.shape[:2], 255, np.uint8), h, size) > 0
                return np.where(seen[..., None], out, ref)
    return cv2.resize(im, size, interpolation=cv2.INTER_AREA)


def measures(im):
    lab = crops.lab(im)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return dict(
        sharp=float(np.abs(cv2.Laplacian(g, cv2.CV_32F)).mean()),
        saturation=float(np.hypot(lab[..., 1], lab[..., 2]).mean()),
        lightness=float(lab[..., 0].mean()),
        clipped=float((im.max(2) >= 253).mean() * 100),
    )


def inputs(folder, raw, bundle):
    p = os.path.join(folder, "cache", key(raw) + ".pkl")
    if os.path.exists(p):
        with open(p, "rb") as f:
            return pickle.load(f)  # our own cache
    pv = look.preview(raw)
    ex, meta = look.exif(raw)
    x = look.feature_row(pv, ex, meta, look.clip_embedding(pv), bundle)
    if images.is_camera_raw(raw):
        im = develop.develop(raw, half=True, ev="auto", tone="match", denoise="off", lens="auto", recover="auto")[
            ..., ::-1
        ]
        im = np.clip(im * 255 + 0.5, 0, 255).astype(np.uint8)
    else:
        im = images.load(raw, SIDE)
    k = SIDE / max(im.shape[:2])
    if k < 1:
        im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    d = dict(neu=np.ascontiguousarray(im), x=x, faces=look.faces(pv))
    with open(p, "wb") as f:
        pickle.dump(d, f)
    return d


def run(folder, judged, name):
    """Render each judged source once with the code checked out, into DIR/runs/<name>/."""
    bundle = look.Bundle(settings.look_dir())
    out = os.path.join(folder, "runs", name)
    os.makedirs(out, exist_ok=True)
    os.makedirs(os.path.join(folder, "cache"), exist_ok=True)
    blend = importlib.util.find_spec("stratastills.look.blend") and importlib.import_module("stratastills.look.blend")
    failed = []
    for raw in sorted({j["raw"] for j in judged}):
        p = os.path.join(out, key(raw) + ".jpg")
        if os.path.exists(p):
            continue
        try:
            d = inputs(folder, raw, bundle)
            im = look.render(look.BEST, d["neu"], d["x"], d["faces"], bundle)[0]
            if blend and not images.is_camera_raw(raw):  # what `best` does to an already processed picture
                im = blend.blend(d["neu"], im, [face["box"] for face in d["faces"]])[0]
            cv2.imwrite(p, im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        except Exception as e:  # one broken file must not stop the rest
            failed.append(f"{key(raw)} {type(e).__name__}: {e}")
            print("FAILED", failed[-1], flush=True)
    print(f"{name}: rendered; {len(failed)} failed")


def judge(j, base, new, shown):
    """(group, verdict) of one judgement; `shown` are its pictures in the baseline's frame.

    keep: a version that looks like the baseline won, was called the same, or was marked fine. fix: it was shown and lost, or was
    marked bad. unknown: nothing shown looks like the baseline, so the answer can neither pass nor fail a change."""
    mine = {n: score(base, v) for n, v in shown.items()}
    mine = {n: s for n, s in mine.items() if s <= crops.VISIBLE}
    win, liked = j["win"], shown.get(j["win"])
    if not mine:
        group = "unknown"
    elif win in mine and win not in j["bad"]:
        group = "keep"
    elif liked is not None or any(n in j["bad"] for n in mine):
        group = "fix"
    elif win == "same" or (win == "none" and not j["bad"]):
        group, liked = "keep", shown[min(mine, key=mine.get)]
    else:
        group = "unknown"
    if new is None or score(base, new) <= crops.VISIBLE:
        return group, "unchanged"
    if liked is None:
        return group, "needs your eye"
    move = score(new, liked) - score(base, liked)
    if group == "unknown":
        return group, "toward" if move < -STEP else "away" if move > STEP else "sideways"
    return group, "fixed" if move < -STEP else "worse" if move > STEP else "needs your eye"


def compare(folder, judged, base, name, which):
    table = collections.Counter()
    listed, deltas, skipped = [], collections.defaultdict(list), 0
    for j in judged:
        if which != "all" and part(j["raw"]) != which:
            continue
        a = cv2.imread(os.path.join(folder, "runs", base, key(j["raw"]) + ".jpg"))
        b = None if name == base else cv2.imread(os.path.join(folder, "runs", name, key(j["raw"]) + ".jpg"))
        shown = {n: cv2.imread(s["file"]) for n, s in j["shown"].items()}
        if a is None or (name != base and b is None) or any(v is None for v in shown.values()):
            skipped += 1
            continue
        group, verdict = judge(j, a, b, {n: align(v, a) for n, v in shown.items()})
        cached = os.path.join(folder, "cache", key(j["raw"]) + ".pkl")
        with open(cached, "rb") as f:
            faces = "faces" if pickle.load(f)["faces"] else "no faces"
        for k in (j["source"], "raw" if images.is_camera_raw(j["raw"]) else "not raw", faces, "all"):
            table[k, group, verdict] += 1
        if b is not None and verdict != "unchanged":
            listed.append(f"{group:5} {verdict:14} {j['id']}")
            for k, v in measures(b).items():
                deltas[k].append(v - measures(a)[k])
    for k in sorted({x[0] for x in table}):
        print(f"{k:16}", "  ".join(f"{g}/{v} {n}" for (kk, g, v), n in sorted(table.items()) if kk == k))
    print(f"skipped {skipped}")
    if listed:
        print("\n".join(listed))
        print("median change of those listed:", {k: round(float(np.median(v)), 2) for k, v in deltas.items()})
    bad = table["all", "keep", "worse"]
    checked = sum(n for (k, g, _), n in table.items() if k == "all" and g == "keep")
    if skipped or not checked:  # a picture that could not be compared must not read as one that was fine
        print(f"FAIL: incomplete, {skipped} judgements could not be compared and {checked} kept ones were checked")
        return 1
    print(f"{'FAIL' if bad else 'PASS'}: {bad} of {checked} kept judgements moved visibly away from the picked picture")
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--set", required=True, help="the private folder with set.json")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--name", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--base", required=True)
    c.add_argument("--name", required=True)
    c.add_argument("--part", choices=("tune", "held", "all"), default="tune")
    a = ap.parse_args(argv)
    folder = os.path.expanduser(a.set)
    with open(os.path.join(folder, "set.json")) as f:
        judged = [j for j in json.load(f) if not j.get("superseded")]
    if a.cmd == "run":
        run(folder, judged, a.name)
        return 0
    return compare(folder, judged, a.base, a.name, a.part)


if __name__ == "__main__":
    sys.exit(main())
