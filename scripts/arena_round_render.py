"""Render the photos of a new arena round: the whole frame, the same for every version, and how visibly each pair differs. PRIVATE pictures.

  python scripts/arena_round_render.py --chosen chosen.json --bundle <look bundle> --out DIR      (resumes where it stopped)

"lut" is auto8's table without its face step: judged in the arena only, not a version the app offers."""

import argparse
import hashlib
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from stratastills import develop, look

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
for a in ("chosen", "bundle", "out"):
    ap.add_argument("--" + a, required=True)
args = ap.parse_args()
OUT = args.out
IMG = f"{OUT}/img"
os.makedirs(IMG, exist_ok=True)
CANDIDATES = ("auto5", "auto7", "auto8", "lut")
DISPLAY = 1400
chosen = json.load(open(args.chosen))
b = look.Bundle(args.bundle)
done = json.load(open(OUT + "/done.json")) if os.path.exists(OUT + "/done.json") else {}


def lab(a):
    return cv2.cvtColor(
        np.float32(cv2.resize(a, None, fx=0.3, fy=0.3, interpolation=cv2.INTER_AREA)) / 255, cv2.COLOR_BGR2LAB
    )


for n, c in enumerate(chosen):
    pic = c["pic"]
    if pic in done:
        continue
    t = time.time()
    try:
        pv = look.preview(c["raw"])
        ex, meta = look.exif(c["raw"])
        x = look.feature_row(pv, ex, meta, look.clip_embedding(pv), b)
        faces = look.faces(pv)
        half = develop.develop(c["raw"], half=True, ev="auto", tone="match", denoise="off", lens="auto", recover="auto")
        s = DISPLAY / max(half.shape[:2])
        half = cv2.resize(half, (round(half.shape[1] * s), round(half.shape[0] * s)), interpolation=cv2.INTER_AREA)
        neu = np.clip(half[..., ::-1] * 255 + 0.5, 0, 255).astype(np.uint8)
        out = {v: look.render(v, neu, x, faces, b)[0] for v in ("auto5", "auto7", "auto8")}
        out["lut"] = look.render("auto8", neu, x, [], b)[0]  # no faces: the table alone
    except Exception as e:  # one broken file must not stop the rest; listed at the end
        print("FAILED", pic, type(e).__name__, e, flush=True)
        continue
    entries, labs = {}, {}
    for v, im in out.items():
        data = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        # opaque file names: a path never says which version it is
        h = hashlib.sha1(data).hexdigest()[:16]
        open(f"{IMG}/{h}.jpg", "wb").write(data)
        entries[v] = dict(file=f"img/{h}.jpg", hash=h)
        labs[v] = lab(im)
    differs = {
        f"{a}|{d}": round(float(np.linalg.norm(labs[a] - labs[d], axis=2).mean()), 2)
        for i, a in enumerate(CANDIDATES)
        for d in CANDIDATES[i + 1 :]
    }
    done[pic] = dict(entries=entries, differs=differs, face=any(f.get("real", 1) > 0.5 for f in faces))
    json.dump(done, open(OUT + "/done.json.tmp", "w"))
    os.replace(OUT + "/done.json.tmp", OUT + "/done.json")
    print(n + 1, len(chosen), round(time.time() - t, 1), flush=True)
