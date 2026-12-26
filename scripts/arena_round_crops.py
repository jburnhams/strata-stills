"""Close-ups for a running arena round, and how visibly each pair differs where it matters. PRIVATE pictures.

  python scripts/arena_round_crops.py --chosen chosen.json --bundle <look bundle> --full DIR [--arena DIR]

Renders every round picture's versions at the raw's half size into DIR (resumes where it stopped), then writes
<arena>/crops-<round>.json and the close-ups in <arena>/img/round<round>-crops/. It changes no round picture, vote or
round.json. The close-ups of a pair are the same boxes on both sides: up to two faces, then the areas that differ most."""

import argparse
import hashlib
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from stratastills import develop, look, settings

FACES, AREAS = 2, 3
AREA = 0.16  # side of a difference close-up, of the picture's long side
SMALL = 700  # long side the differences are measured on
CROP = 720  # long side of a saved close-up
# A pair's score is the largest of the whole-frame difference and these shares of the strongest face's and area's: on the first
# answers the face difference told picks from "same" as well as the frame's did, the area's hardly.
FACE_WEIGHT, AREA_WEIGHT = 0.8, 0.5
VISIBLE = 3.0  # pairs scoring under this are not shown


def render(c, b, out):
    """The versions of one picture at half size, and its faces (fraction boxes)."""
    pv = look.preview(c["raw"])
    ex, meta = look.exif(c["raw"])
    x = look.feature_row(pv, ex, meta, look.clip_embedding(pv), b)
    faces = look.faces(pv)
    half = develop.develop(c["raw"], half=True, ev="auto", tone="match", denoise="off", lens="auto", recover="auto")
    neu = np.clip(half[..., ::-1] * 255 + 0.5, 0, 255).astype(np.uint8)
    for v in ("auto5", "auto7", "auto8", "lut"):
        im = look.render("auto8" if v == "lut" else v, neu, x, [] if v == "lut" else faces, b)[0]
        cv2.imwrite(f"{out}/{v}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    with open(f"{out}/faces.json.tmp", "w") as h:
        json.dump([f["box"] for f in faces if f.get("real", 1) > 0.5], h)
    os.replace(f"{out}/faces.json.tmp", f"{out}/faces.json")  # last: its presence says the picture is done


def lab(im):
    k = SMALL / max(im.shape[:2])
    im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(np.float32(im) / 255, cv2.COLOR_BGR2LAB)


def square(cx, cy, side, W, H):
    """A square of `side` pixels around (cx, cy), moved inside the picture."""
    side = int(min(side, W, H))
    x = int(min(max(cx - side / 2, 0), W - side))
    y = int(min(max(cy - side / 2, 0), H - side))
    return x, y, side, side


def overlap(a, b):
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0) / min(a[2] * a[3], b[2] * b[3])


def boxes(diff, faces):
    """[(kind, (x, y, w, h) in diff's pixels, mean difference inside)]: faces first, then the areas that differ most."""
    H, W = diff.shape
    long = max(H, W)
    got = []
    for fx, fy, fw, fh in faces[:FACES]:
        inner = diff[int(fy * H) : int((fy + fh) * H) + 1, int(fx * W) : int((fx + fw) * W) + 1]
        if inner.size:
            box = square((fx + fw / 2) * W, (fy + fh / 2) * H, max(fw * W, fh * H, 0.05 * long) * 1.6, W, H)
            got.append(("face", box, float(inner.mean())))
    side = int(min(AREA * long, H, W))
    mean = cv2.boxFilter(diff, -1, (side, side), borderType=cv2.BORDER_REFLECT)
    free = mean.copy()
    n = 0
    while n < AREAS and free.max() > 0:
        cy, cx = np.unravel_index(int(free.argmax()), free.shape)
        box = square(cx, cy, side, W, H)
        free[max(cy - side // 2, 0) : cy + side // 2 + 1, max(cx - side // 2, 0) : cx + side // 2 + 1] = 0
        if any(overlap(box, g[1]) > 0.2 for g in got):
            continue
        x, y, w, h = box
        got.append(("area", box, float(diff[y : y + h, x : x + w].mean())))
        n += 1
    return got


def measure(out, pairs):
    """{pair: {frame, face, area, boxes}} for one rendered picture."""
    ims = {v: cv2.imread(f"{out}/{v}.jpg") for v in sorted({v for p in pairs for v in p.split("|")})}
    with open(f"{out}/faces.json") as h:
        faces = json.load(h)
    labs = {v: lab(im) for v, im in ims.items()}
    got = {}
    for p in pairs:
        a, b = p.split("|")
        diff = np.linalg.norm(labs[a] - labs[b], axis=2).astype(np.float32)
        bs = boxes(diff, faces)
        got[p] = dict(
            frame=float(diff.mean()),
            face=max((d for k, _, d in bs if k == "face"), default=0.0),
            area=max((d for k, _, d in bs if k == "area"), default=0.0),
            boxes=[
                (k, [x / diff.shape[1], y / diff.shape[0], w / diff.shape[1], w_h / diff.shape[0]])
                for k, (x, y, w, w_h), _ in bs
            ],
        )
    return ims, got


def cut(im, box, dest):
    H, W = im.shape[:2]
    x, y, w, h = box
    part = im[round(y * H) : round((y + h) * H), round(x * W) : round((x + w) * W)]
    k = CROP / max(part.shape[:2])
    if k < 1:
        part = cv2.resize(part, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    data = cv2.imencode(".jpg", part, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
    name = hashlib.sha1(data).hexdigest()[:20] + ".jpg"  # never says which version it is
    with open(os.path.join(dest, name), "wb") as f:
        f.write(data)
    return name


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for a in ("chosen", "bundle", "full"):
        ap.add_argument("--" + a, required=True)
    ap.add_argument("--arena", default=settings.arena_dir())
    ap.add_argument("--ready", action="store_true", help="use only the pictures rendered so far (run again later)")
    ap.add_argument("--part", help="I/N: only render every N-th picture from the I-th (to run several at once)")
    args = ap.parse_args()
    with open(os.path.join(args.arena, "round.json"), encoding="utf8") as h:
        rnd = json.load(h)
    with open(args.chosen, encoding="utf8") as h:
        chosen = {c["pic"]: c for c in json.load(h)}
    b = look.Bundle(args.bundle)
    if args.part:
        i, of = map(int, args.part.split("/"))
        for item in sorted(rnd["items"], key=lambda t: -max(t["differs"].values(), default=0))[
            i::of
        ]:  # likeliest first
            out = os.path.join(args.full, item["pic"])
            os.makedirs(out, exist_ok=True)
            if not os.path.exists(f"{out}/faces.json"):
                try:
                    render(chosen[item["pic"]], b, out)
                    print("rendered", item["pic"], flush=True)
                except Exception as e:
                    print("FAILED", item["pic"], type(e).__name__, e, flush=True)
        return 0
    folder = f"img/round{rnd['name']}-crops"
    dest = os.path.join(args.arena, folder)
    os.makedirs(dest, exist_ok=True)
    pics, failed = {}, []
    for n, item in enumerate(rnd["items"]):
        pic, t = item["pic"], time.time()
        out = os.path.join(args.full, pic)
        os.makedirs(out, exist_ok=True)
        try:
            if not os.path.exists(f"{out}/faces.json"):
                if args.ready:
                    continue
                render(chosen[pic], b, out)
            ims, got = measure(out, list(item["differs"]))
            for p, m in got.items():
                a, c = p.split("|")
                m["boxes"] = [
                    dict(
                        kind=k,
                        box=[round(v, 4) for v in box],
                        files={v: f"{folder}/{cut(ims[v], box, dest)}" for v in (a, c)},
                    )
                    for k, box in m["boxes"]
                ]
                m["score"] = max(m["frame"], FACE_WEIGHT * m["face"], AREA_WEIGHT * m["area"])
                for key in ("score", "frame", "face", "area"):
                    m[key] = round(m[key], 2)
            pics[pic] = got
        except Exception as e:  # one broken file must not stop the rest; listed at the end
            failed.append(pic)
            print("FAILED", pic, type(e).__name__, e, flush=True)
        print(n + 1, len(rnd["items"]), round(time.time() - t, 1), flush=True)
    f = os.path.join(args.arena, f"crops-{rnd['name']}.json")
    with open(f + ".tmp", "w", encoding="utf8") as h:
        json.dump(dict(visible=VISIBLE, pics=pics), h)
    os.replace(f + ".tmp", f)
    print("done", len(pics), "failed", failed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
