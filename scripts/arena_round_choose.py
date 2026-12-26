"""Choose the photos of a new arena round before any version of them is looked at. PRIVATE pictures.

  python scripts/arena_round_choose.py --raws DIR --finals DIR --yardstick <out/consistency_...> --used <marks and pages' json> --pool <pool.json> --out DIR

Edited photos come from the held-out shoots, never-edited ones only from recent shoots with no final at all (older leftovers are mostly rejects). Blurred and badly
exposed frames, one scene twice and anything the nudity filter holds back are left out. Balanced over camera, lens, year, light and shoot."""

import argparse
import collections
import datetime as dt
import json
import math
import os
import random
import re
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from stratastills import images, look, nsfw
from stratastills.look import face_first as FF

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
for a in ("raws", "finals", "yardstick", "used", "pool", "out"):
    ap.add_argument("--" + a, required=True)
ap.add_argument("--edited", type=int, default=120)
ap.add_argument("--unedited", type=int, default=55)
ap.add_argument("--since", default="2025-07-01", help="never-edited photos only from this date on")
ap.add_argument(
    "--add-faces",
    type=int,
    default=0,
    help="add this many pictures with a real usable face to --out's chosen.json (scenes not in it yet)",
)
args = ap.parse_args()
Y, M, OUT = args.yardstick, args.used, args.out
EDITED, UNEDITED, SINCE = args.edited, args.unedited, args.since


def scenes(meta, emb, gap=1800):
    """A scene number per photo: near in time and alike (CLIP) is one scene."""
    order = sorted(range(len(meta)), key=lambda i: str(meta[i].get("DateTimeOriginal")))
    of, last, n = {}, None, 0
    for i in order:
        t = when(str(meta[i].get("DateTimeOriginal") or "1970:01:01 00:00:00"))
        if (
            last is None
            or meta[i]["shoot"] != meta[last[0]]["shoot"]
            or (t - last[1]).total_seconds() > gap
            or float(emb[i] @ emb[last[0]]) < 0.85 * float(np.linalg.norm(emb[i]) * np.linalg.norm(emb[last[0]]))
        ):
            n += 1
        of[i] = n
        last = (i, t)
    return of


rng = random.Random(26)

z = np.load(Y + "/heldout.npz")
ids, emb = z["ids"], z["emb"]
meta = json.load(open(Y + "/heldout_meta.json"))
used = {int(k.rsplit("-", 1)[1]) for k in json.load(open(M + "/marks.json"))}
idx = set()
for n in ("facecmp", "facecmp2"):
    idx |= {p["i"] for p in json.load(open(f"{M}/{n}.json"))["pictures"]}
idx |= {p["i"] for p in json.load(open(M + "/wbcheck.json"))} | set(json.load(open(M + "/wrong_pair.json")))
paste = json.load(open(M + "/paste.json"))
idx |= {i for p in paste["pairs"] for i in p}
old = set(json.load(open(args.pool)))


def name(raw, date):
    return f"{date}_{os.path.splitext(os.path.basename(raw))[0]}".replace(" ", "")


def quality(raw):
    """(preview, why it is left out or None): a rule that sees only the camera's own picture."""
    pv = images.preview_bgr(raw, 1600)
    if pv is None:
        return None, "no preview"
    g = cv2.cvtColor(pv, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=1024 / max(g.shape), fy=1024 / max(g.shape), interpolation=cv2.INTER_AREA)
    mean, hi, lo = g.mean(), (g >= 250).mean(), (g <= 5).mean()
    lap = cv2.Laplacian(cv2.GaussianBlur(g, (3, 3), 0).astype(np.float32), cv2.CV_32F)
    h, w = lap.shape
    tiles = [
        lap[r * h // 8 : (r + 1) * h // 8, c * w // 8 : (c + 1) * w // 8].var() for r in range(8) for c in range(8)
    ]
    if mean < 22 or mean > 225 or hi > 0.2 or lo > 0.45:
        return pv, "exposure"
    if np.percentile(tiles, 95) < 60:
        return pv, "blurred"
    return pv, None


def when(s):
    return dt.datetime.strptime(s[:19], "%Y:%m:%d %H:%M:%S")


def light(x):
    try:
        ev = math.log2(float(x["FNumber"]) ** 2 / float(x["ExposureTime"])) - math.log2(float(x["ISO"]) / 100)
    except (KeyError, ValueError, ZeroDivisionError, TypeError):
        return "unknown"
    return "bright" if ev >= 11 else "indoor" if ev >= 6 else "low"


dropped = collections.Counter()
need_face = False


def pick(cands, want, per_shoot):
    """Balanced over camera, lens, year and shoot, not in proportion to the archive: each time the candidate whose
    camera, lens, year, light and shoot are least taken, at random among equals. One per scene."""
    rng.shuffle(cands)
    out, scene_seen, n = [], set(), collections.Counter()
    while len(out) < want:
        open_ = [c for c in cands if c["scene"] not in scene_seen and n["shoot", c["shoot"]] < per_shoot]
        if not open_:
            break
        c = min(
            open_,
            key=lambda c: (
                3 * n["camera", c["camera"]]
                + 2 * n["lens", c["lens"]]
                + 2 * n["year", c["year"]]
                + n["light", c["light"]]
                + 3 * n["shoot", c["shoot"]]
                + rng.random()
            ),
        )
        cands.remove(c)
        pv, why = quality(c["raw"])
        if why is None:
            f = f"{OUT}/check.jpg"
            cv2.imwrite(f, pv)
            if nsfw.flagged(f):
                why = "nudity filter"
            elif need_face and (FF.main_face(look.faces(pv)) or {}).get("lm") is None:
                why = "no usable face"
        if why:
            dropped[why] += 1
            continue
        scene_seen.add(c["scene"])
        for k in ("camera", "lens", "year", "light", "shoot"):
            n[k, c[k]] += 1
        out.append(c)
    return out


of = scenes(meta, emb)
edited = []
for i, m in enumerate(meta):
    date = os.path.basename(m["shoot"])[:10]
    if i in idx or int(ids[i]) in used or not os.path.exists(m["raw"]) or name(m["raw"], date) in old:
        continue
    x = dict(FNumber=m.get("FNumber"), ExposureTime=m.get("ExposureTime"), ISO=m.get("ISO"))
    edited.append(
        dict(
            pic=name(m["raw"], date),
            raw=m["raw"],
            shoot=m["shoot"],
            scene=f"e{of[i]}",
            camera=m.get("Model") or "?",
            lens=m.get("LensModel") or "?",
            year=date[:4],
            light=light(x),
            edited=True,
        )
    )

finals = set()
for root, _, fs in os.walk(args.finals):
    m = re.search(r"\d{4}-\d{2}-\d{2}", root)
    if m and any(f.lower().endswith((".jpg", ".jpeg", ".tif")) for f in fs):
        finals.add(m.group(0))
raws = []
for root, _, fs in os.walk(args.raws):
    m = re.search(r"\d{4}-\d{2}-\d{2}", root)
    if m and m.group(0) >= SINCE and m.group(0) not in finals:
        raws += [
            (os.path.join(root, f), m.group(0))
            for f in fs
            if f.lower().endswith((".arw", ".cr2", ".dng", ".nef", ".cr3"))
        ]
raws.sort()
ex = json.loads(
    subprocess.run(
        [
            "exiftool",
            "-j",
            "-n",
            "-Model",
            "-LensModel",
            "-DateTimeOriginal",
            "-FNumber",
            "-ExposureTime",
            "-ISO",
            *[r for r, _ in raws],
        ],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
)
ex = {e["SourceFile"]: e for e in ex}
un, last = [], {}
for raw, date in sorted(raws, key=lambda r: (r[1], str(ex.get(r[0], {}).get("DateTimeOriginal", "")))):
    e = ex.get(raw, {})
    try:
        t = when(str(e["DateTimeOriginal"]))
    except (KeyError, ValueError):
        dropped["no capture time"] += 1
        continue
    prev = last.get(date)
    scene = prev[1] if prev and (t - prev[0]).total_seconds() < 300 else f"u{date}-{t:%H%M%S}"
    last[date] = (t, scene)
    un.append(
        dict(
            pic=name(raw, date),
            raw=raw,
            shoot=date,
            scene=scene,
            camera=str(e.get("Model") or "?"),
            lens=str(e.get("LensModel") or "?"),
            year=date[:4],
            light=light(e),
            edited=False,
        )
    )
print(
    "candidates: edited",
    len(edited),
    "never edited",
    len(un),
    "from",
    len({c["shoot"] for c in un}),
    "shoots",
    flush=True,
)
print("never-edited cameras", collections.Counter(c["camera"] for c in un), flush=True)
if args.add_faces:
    # the face step changes nothing on a picture without a face, so those two versions need more pictures with one
    chosen = json.load(open(OUT + "/chosen.json"))
    have = {c["raw"] for c in chosen}
    taken = {c["scene"] for c in un + edited if c["raw"] in have}
    rest = [c for c in un + edited if c["raw"] not in have and c["scene"] not in taken]
    need_face = True
    more = pick(rest, args.add_faces, 12)
    print("added with a face", len(more), flush=True)
    chosen += more
else:
    chosen = pick(un, UNEDITED, 8)
    print("never edited chosen", len(chosen), flush=True)
    chosen += pick(edited, EDITED, 3)
json.dump(chosen, open(OUT + "/chosen.json", "w"), indent=1)
os.path.exists(OUT + "/check.jpg") and os.remove(OUT + "/check.jpg")
print(len(chosen), "dropped", dict(dropped))
for k in ("edited", "camera", "lens", "year", "light"):
    print(k, dict(collections.Counter(c[k] for c in chosen).most_common()))
