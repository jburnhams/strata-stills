"""Make a round of crop proposals to pick from (page #/crops): train a ranker on the person's own Lightroom crops and propose five crops of pictures from
shoots it never saw.  Needs candidates/personal/catalogue.json (scripts/lr_dataset.py), exiftool and strata-models (faces).

  python scripts/crop_round.py [--n 60] [--train 2500] [--out <crops_dir>] [--seed N] [--data <candidates/personal>]

Held out: every shoot whose name hashes to 0 mod 4; the ranker sees none of them. Pictures the nudity filter holds back are never used. Previews and faces
are cached in <out>/cache (resumable). Everything written is private. Picks train nothing."""

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "src")]
import lr_dataset

from stratastills import crops, crops_round, nsfw, settings
from stratastills.look.features import num, orient

SHOWN = 1616  # the long side of the pictures of a round


def shoot(r):
    return os.path.dirname(r["final"])


def held_out(r):
    return int(hashlib.sha1(shoot(r).encode()).hexdigest(), 16) % 4 == 0


def their_crop(x, W, H, o):
    """(box in the upright frame as fractions, whether it is a real crop) of a catalogue row; W, H are the sensor's. The small turn is left out of the box."""
    if str(x.get("HasCrop")) not in ("1", "True"):
        return (0.0, 0.0, 1.0, 1.0), False
    left, top, right, bottom = (
        num(x.get(k), d) for k, d in (("CropLeft", 0), ("CropTop", 0), ("CropRight", 1), ("CropBottom", 1))
    )
    angle = math.radians(num(x.get("CropAngle"), 0))
    cx, cy, dx, dy = (left + right) / 2, (top + bottom) / 2, W * (right - left), H * (bottom - top)
    c, s = math.cos(angle), math.sin(angle)
    dx, dy = abs(dx * c + dy * s) / W, abs(-dx * s + dy * c) / H
    b = (cx - dx / 2, cy - dy / 2, cx + dx / 2, cy + dy / 2)
    if o == 6:
        b = (1 - b[3], b[0], 1 - b[1], b[2])
    elif o == 8:
        b = (b[1], 1 - b[2], b[3], 1 - b[0])
    elif o == 3:
        b = (1 - b[2], 1 - b[3], 1 - b[0], 1 - b[1])
    zoom = abs(math.cos(angle)) + abs(math.sin(angle)) * max(W / H, H / W)  # what the turn alone takes
    changed = abs((dx * W / (dy * H)) / (W / H) - 1) > 0.02
    return b, dx * dy * zoom * zoom < 0.97 or changed


def previews(rows, ids, folder, long_side):
    """folder/<i>.jpg, the camera's preview upright, for every id that lacks it; returns {i: (orientation, sensor width, height)}."""
    os.makedirs(folder, exist_ok=True)
    info = {}
    for k in range(0, len(ids), 100):
        part = ids[k : k + 100]
        raws = [rows[i]["raw"] for i in part]
        out = subprocess.run(
            [
                "exiftool",
                "-q",
                "-json",
                "-n",
                "-Orientation",
                "-ImageWidth",
                "-ImageHeight",
                "-ExifImageWidth",
                "-ExifImageHeight",
                *raws,
            ],
            capture_output=True,
            text=True,
        ).stdout
        exif = {e["SourceFile"]: e for e in json.loads(out or "[]")}
        for i in part:
            e = exif.get(rows[i]["raw"], {})
            W, H = e.get("ExifImageWidth") or e.get("ImageWidth"), e.get("ExifImageHeight") or e.get("ImageHeight")
            if not W or not H:
                continue
            info[i] = (int(e.get("Orientation") or 1), W, H)
            f = os.path.join(folder, f"{i}.jpg")
            if os.path.exists(f):
                continue
            data = subprocess.run(["exiftool", "-b", "-PreviewImage", rows[i]["raw"]], capture_output=True).stdout
            im = (
                cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
                if data
                else None
            )
            if im is None:
                continue
            im = orient(im, info[i][0])
            s = min(1.0, long_side / max(im.shape[:2]))
            cv2.imwrite(
                f, cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88]
            )
        print(f"previews {min(k + 100, len(ids))}/{len(ids)}", flush=True)
    return {i: v for i, v in info.items() if os.path.exists(os.path.join(folder, f"{i}.jpg"))}


def faces(ids, folder, cache):
    """{i: faces of the whole frame} from strata-models, kept in the cache file."""
    from strata_python.clients import models

    got = {}
    if os.path.exists(cache):
        with open(cache) as f:
            got = {e["i"]: e["faces"] for e in map(json.loads, f)}
    todo = [i for i in ids if i not in got]
    for k in range(0, len(todo), 50):
        part = todo[k : k + 50]
        paths = [os.path.join(folder, f"{i}.jpg") for i in part]
        res = models.faces(
            None, "strata-stills", priority="low", paths=paths, fields=["bbox", "det_score", "landmark_3d_68"]
        )
        with open(cache, "a") as f:
            for i, g in zip(part, res["images"]):
                W, H = g["width"], g["height"]
                got[i] = [
                    dict(
                        box=[x["bbox"][0] / W, x["bbox"][1] / H, x["bbox"][2] / W, x["bbox"][3] / H],
                        score=x["det_score"],
                        lm=[[p[0] / W, p[1] / H] for p in x.get("landmark_3d_68") or []],
                    )
                    for x in g["faces"]
                ]
                f.write(json.dumps(dict(i=i, faces=got[i])) + "\n")
        print(f"faces {k + len(part)}/{len(todo)}", flush=True)
    return got


class Data:
    def __init__(self, folder, info, found):
        self.folder, self.info, self.found = folder, info, found

    def shape(self, i):
        """The upright width and height."""
        o, W, H = self.info[i]
        return (H, W) if o in (6, 8) else (W, H)

    def picture(self, i):
        return crops.integrals(cv2.imread(os.path.join(self.folder, f"{i}.jpg")))

    def propose(self, model, i, aspects):
        W, H = self.shape(i)
        boxes = np.concatenate([crops.candidates(W, H, a) for a in aspects])
        score = model.predict(crops.features(boxes, crops.faces_of(self.found[i]), self.picture(i)))
        return boxes, crops.different(boxes, score)


def train(data, rows, ids, rng):
    from xgboost import XGBRegressor

    X, y = [], []
    for i in ids:
        o, W, H = data.info[i]
        box, real = their_crop(rows[i], W, H, o)
        if not real:
            continue
        w, h = data.shape(i)
        boxes = crops.candidates(w, h, (box[2] - box[0]) * w / ((box[3] - box[1]) * h))
        near = crops.iou(boxes, box)
        pick = np.unique(
            np.concatenate([np.argsort(-near)[:40], rng.choice(len(boxes), min(110, len(boxes)), replace=False)])
        )
        X.append(crops.features(boxes[pick], crops.faces_of(data.found[i]), data.picture(i)))
        y.append(near[pick])
    print(f"training on {len(X)} crops", flush=True)
    model = XGBRegressor(n_estimators=150, max_depth=6, learning_rate=0.08, subsample=0.7, colsample_bytree=0.7)
    return model.fit(np.concatenate(X), np.concatenate(y))


def report(data, rows, ids, model):
    """On held-out real crops: how often one of five is close to theirs, with and without the other shapes."""
    hits = {"own shape only": [], "own, 4:3 and square": []}
    for i in ids:
        o, W, H = data.info[i]
        box, real = their_crop(rows[i], W, H, o)
        if not real:
            continue
        w, h = data.shape(i)
        for name, aspects in (("own shape only", [w / h]), ("own, 4:3 and square", crops.shapes(w, h))):
            boxes, top = data.propose(model, i, aspects)
            hits[name].append(crops.iou(boxes[top], box).max() >= 0.8)
    for name, v in hits.items():
        print(f"held out, {name}: one of five within IoU 0.8 of theirs on {100 * np.mean(v):.0f}% of {len(v)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument(
        "--train", type=int, default=2500, help="pictures sampled for training (about 6 in 10 have a real crop)"
    )
    ap.add_argument("--check", type=int, default=400, help="held-out pictures to report on")
    ap.add_argument("--out", default=settings.crops_dir())
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--data", default=lr_dataset.OUT, help="where catalogue.json is (candidates/personal)")
    a = ap.parse_args(argv)
    cache = os.path.join(a.out, "cache")
    os.makedirs(os.path.join(a.out, "pictures"), exist_ok=True)
    os.environ["STRATASTILLS_HOME"] = os.path.join(cache, "home")  # the filter's own cache, in files
    if crops_round.load(a.out):
        old = crops_round.load(a.out)
        print(f"replacing round {old['id']}: {len(crops_round.answers(a.out, old['id']))} answers stay in picks.jsonl")
    lr_dataset.OUT = a.data
    rows = lr_dataset.load_catalogue()
    rng, pick = np.random.default_rng(a.seed), random.Random(a.seed)
    out_ids = [i for i, r in enumerate(rows) if held_out(r)]
    in_ids = [i for i, r in enumerate(rows) if not held_out(r)]
    seen = []
    if os.path.exists(os.path.join(cache, "faces.jsonl")):  # pictures already looked at cost nothing to use again
        with open(os.path.join(cache, "faces.jsonl")) as f:
            seen = [json.loads(line)["i"] for line in f]
    known, keep = set(seen), set(in_ids)
    training = [i for i in seen if i in keep][: a.train]
    training += pick.sample([i for i in in_ids if i not in known], max(0, a.train - len(training)))
    outs = set(out_ids)
    check = [i for i in seen if i in outs][: a.check]
    check += pick.sample([i for i in out_ids if i not in known], max(0, a.check - len(check)))
    folder = os.path.join(cache, "prev")
    info = previews(rows, training + check, folder, 1024)
    found = faces(list(info), folder, os.path.join(cache, "faces.jsonl"))
    data = Data(folder, info, found)
    model = train(data, rows, [i for i in training if i in info], rng)
    report(data, rows, [i for i in check if i in info], model)

    chosen = []
    for i in pick.sample([i for i in out_ids if i not in set(check)], len(out_ids) - len(set(check))):
        if len(chosen) == a.n:
            break
        if nsfw.flagged(rows[i]["final"]):
            continue
        with tempfile.TemporaryDirectory() as tmp:
            got = previews(rows, [i], tmp, SHOWN)
            if i not in got or nsfw.flagged(os.path.join(tmp, f"{i}.jpg")):
                continue
            name = hashlib.sha1(rows[i]["raw"].encode()).hexdigest()[:12]
            shutil.copy(os.path.join(tmp, f"{i}.jpg"), os.path.join(a.out, "pictures", name + ".jpg"))
            info.update(got)
        chosen.append((i, name))
    paths = os.path.join(cache, "shown")
    os.makedirs(paths, exist_ok=True)
    for i, name in chosen:
        shutil.copy(os.path.join(a.out, "pictures", name + ".jpg"), os.path.join(paths, f"{i}.jpg"))
    found = faces([i for i, _ in chosen], paths, os.path.join(cache, "faces.jsonl"))
    data = Data(paths, info, found)
    items = []
    for i, name in chosen:
        w, h = data.shape(i)
        boxes, top = data.propose(model, i, crops.shapes(w, h))
        im = cv2.imread(os.path.join(paths, f"{i}.jpg"))
        items.append(
            dict(
                id=name,
                width=im.shape[1],
                height=im.shape[0],
                boxes=[[round(float(v), 4) for v in boxes[j]] for j in top],
            )
        )
    rid = time.strftime("%Y%m%d-%H%M%S")
    with open(os.path.join(a.out, "round.json.tmp"), "w") as f:
        json.dump(dict(id=rid, items=items), f)
    os.replace(os.path.join(a.out, "round.json.tmp"), os.path.join(a.out, "round.json"))
    print(f"round {rid}: {len(items)} pictures in {a.out}")


if __name__ == "__main__":
    main()
