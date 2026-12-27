"""Make a round of crop proposals to pick from (page #/crops): train one ranker over angle and crop together on the person's own Lightroom edits, report how it
does on shoots it never saw and which composition rules it leans on, then propose the best three different ones of each shape for pictures from those shoots.
Needs candidates/personal/catalogue.json (scripts/lr_dataset.py), exiftool and strata-models (faces).

  python scripts/crop_round.py [--n 25] [--train 2500] [--check 400] [--out <crops_dir>] [--seed N] [--data <candidates/personal>]

Pictures are known by a hash of their raw's path (key), so a remade catalogue cannot pair an old preview or detection with another picture. Detections are
read from <out>/cache2, one JSON object a line, {i: key, ...}: faces.jsonl (made here, through strata-models), lines.jsonl (made
here), roll.jsonl {i, roll, unc: GeoCalib's correction and its uncertainty, degrees} and people.jsonl {i, people, objects: a pose and object detector's}. The
last two are optional and made outside this repo; the pictures still missing them are listed in cache2/need.json ([[i, preview]]), and with --need-only the
script stops there. reviewed.json (optional, a list of keys) names pictures whose shoots are left out of the check.

gate.jsonl {i, p: how sure a separate rule is that the picture would be cropped}, also optional and made outside, only orders the page (crops before the frame
when very sure).

Held out: every shoot whose name hashes to 0 mod 4; the ranker sees none of them. Pictures the nudity filter holds back are never used. Everything written is
private. Picks train nothing."""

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

from stratastills import composition, crops, crops_round, nsfw, settings, transforms
from stratastills.look.features import num, orient

SHOWN = 1616  # the long side of the pictures of a round
ANGLE_SCALE = 1.5  # degrees: how fast a candidate stops counting as theirs when its angle is off


def key(r):
    return hashlib.sha1(r["raw"].encode()).hexdigest()[:12]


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


def their_edit(x, W, H, o):
    """(angle, box in the frame turned by it, whether they changed the framing at all) of a catalogue row."""
    box, real = their_crop(x, W, H, o)
    angle = num(x.get("CropAngle"), 0) if str(x.get("HasCrop")) in ("1", "True") else 0.0
    if not real and abs(angle) < 0.1:
        return 0.0, (0.0, 0.0, 1.0, 1.0), False
    w, h = (H, W) if o in (6, 8) else (W, H)
    cx, cy = crops.turn_points([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2], angle, w, h)[0]
    bw, bh = box[2] - box[0], box[3] - box[1]
    return angle, (float(cx - bw / 2), float(cy - bh / 2), float(cx + bw / 2), float(cy + bh / 2)), True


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


def cached(path):
    """{i: row} of a JSON-lines cache; empty when there is none."""
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {e["i"]: e for e in map(json.loads, f)}


def faces(ids, folder, cache):
    """{key: faces of the whole frame} from strata-models, kept in the cache file."""
    from strata_python.clients import models

    got = {i: e["faces"] for i, e in cached(cache).items()}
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


def lines(ids, folder, cache):
    """{i: the straight-line level estimate}, kept in the cache file."""
    got = cached(cache)
    for i in ids:
        if i in got:
            continue
        gray = cv2.imread(os.path.join(folder, f"{i}.jpg"), cv2.IMREAD_GRAYSCALE)
        r = transforms.estimate_level(gray, False)
        got[i] = dict(i=i, angle=r["angle"], confidence=r["confidence"])
        with open(cache, "a") as f:
            f.write(json.dumps(got[i]) + "\n")
    return got


class Data:
    """The pictures looked at: where their previews are and what was found on them."""

    def __init__(self, folder, info, cache):
        self.folder, self.info, self.cache = folder, info, cache
        self.reload()

    def reload(self):
        self.faces, self.lines, self.roll, self.people = (
            cached(os.path.join(self.cache, f"{n}.jsonl")) for n in ("faces", "lines", "roll", "people")
        )

    def shape(self, i):
        """The upright width and height."""
        o, W, H = self.info[i]
        return (H, W) if o in (6, 8) else (W, H)

    def found(self, i):
        roll, people, line = self.roll.get(i), self.people.get(i, {}), self.lines.get(i)
        return crops.Found(
            faces=self.faces.get(i, {}).get("faces", []),
            people=people.get("people", []),
            objects=people.get("objects", []),
            roll=-roll["roll"] if roll else math.nan,  # GeoCalib gives the roll; the correction is its opposite
            roll_unsure=roll["unc"] if roll else math.nan,
            tilt=line["angle"] if line else math.nan,
            tilt_agree=line["confidence"] if line else math.nan,
        )

    def picture(self, i):
        """The preview, at the size of the upright frame's shape."""
        return cv2.imread(os.path.join(self.folder, f"{i}.jpg"))


def measure(data, i, aspects):
    """Every candidate of a picture: (angle of each, boxes, features); aspects None means all the shapes."""
    w, h = data.shape(i)
    found, im = data.found(i), data.picture(i)
    turns, boxes, X = [], [], []
    for a in crops.angles(found):
        b = np.concatenate([crops.candidates(w, h, v, a) for v in aspects or crops.shapes(w, h).values()])
        turns.append(np.full(len(b), a))
        boxes.append(b)
        X.append(composition.features(crops.scene(im, found, a), b))
    return np.concatenate(turns), np.concatenate(boxes), np.concatenate(X)


def quality(turns, boxes, angle, box):
    """How close each candidate is to an edit: the overlap of the boxes, less for an angle that is off."""
    return crops.iou(boxes, box) * np.exp(-(((turns - angle) / ANGLE_SCALE) ** 2))


def edit_of(data, rows, i):
    o, W, H = data.info[i]
    return their_edit(rows[i], W, H, o)


def aspect_of(data, i, box):
    w, h = data.shape(i)
    return (box[2] - box[0]) * w / ((box[3] - box[1]) * h)


def train(data, rows, ids, rng):
    from xgboost import XGBRegressor

    X, y = [], []
    for k, i in enumerate(ids):
        angle, box, changed = edit_of(data, rows, i)
        if not changed:
            continue
        turns, boxes, feats = measure(data, i, [aspect_of(data, i, box)])
        if not len(boxes):
            continue
        near = quality(turns, boxes, angle, box)
        pick = np.unique(
            np.concatenate([np.argsort(-near)[:40], rng.choice(len(boxes), min(120, len(boxes)), replace=False)])
        )
        X.append(feats[pick])
        y.append(near[pick])
        if k % 100 == 0:
            print(f"measured {k}/{len(ids)}", flush=True)
    print(f"training on {len(X)} edits", flush=True)
    model = XGBRegressor(
        n_estimators=200, max_depth=6, learning_rate=0.06, subsample=0.7, colsample_bytree=0.7, n_jobs=4
    )
    return model.fit(np.concatenate(X), np.concatenate(y))


def report(data, rows, ids, model, rng):
    """On held-out edits, the shape theirs has given: how often one and one of five proposals are close to theirs in box and angle, the angle's error, and how
    much is lost when what one rule says is shuffled among a picture's candidates."""
    names = np.array(composition.columns())
    hit1, hit5, q, rule_q, err, base = [], [], [], {n: [] for n in composition.RULES}, {}, []
    for i in ids:
        angle, box, changed = edit_of(data, rows, i)
        if not changed:
            continue
        turns, boxes, X = measure(data, i, [aspect_of(data, i, box)])
        if not len(boxes):
            continue
        near = quality(turns, boxes, angle, box)
        score = model.predict(X)
        top = crops.different(boxes, turns, score)
        close = (crops.iou(boxes, box) >= 0.8) & (np.abs(turns - angle) <= 1)
        hit1.append(close[top[0]])
        hit5.append(close[top].any())
        q.append(near[top[0]])
        base.append(crops.iou(np.array([[0, 0, 1, 1]]), box)[0] >= 0.8 and abs(angle) <= 1)
        found = data.found(i)
        for name, v in (
            ("the ranker's first", turns[top[0]]),
            ("no turn", 0),
            ("GeoCalib", found.roll),
            ("lines", found.tilt),
        ):
            if math.isfinite(v):
                err.setdefault(name, []).append((abs(v - angle), abs(angle) >= 0.5))
        for name in rule_q:
            cols = np.nonzero(names == name)[0]
            Z = X.copy()
            Z[:, cols] = X[np.ix_(rng.permutation(len(X)), cols)]
            rule_q[name].append(near[int(np.argmax(model.predict(Z)))])
    out = dict(
        pictures=len(q),
        first_close=float(np.mean(hit1)),
        five_close=float(np.mean(hit5)),
        as_taken_close=float(np.mean(base)),
        angle_error={
            k: dict(
                all=float(np.mean([e for e, _ in v])), turned=float(np.mean([e for e, t in v if t] or [0])), n=len(v)
            )
            for k, v in err.items()
        },
        first_quality=float(np.mean(q)),
        lost_when_shuffled={n: float(np.mean(q) - np.mean(v)) for n, v in rule_q.items()},
    )
    print(json.dumps(out, indent=1), flush=True)
    return out


def why(model, X, chosen):
    """For each chosen candidate, the rules that most raised its score above the picture's average."""
    from xgboost import DMatrix

    names = np.array(composition.columns())
    booster = model.get_booster()
    every = booster.predict(DMatrix(X), pred_contribs=True)[:, :-1].mean(0)
    out = []
    for row in booster.predict(DMatrix(X[chosen]), pred_contribs=True)[:, :-1] - every:
        by = {n: float(row[names == n].sum()) for n in composition.RULES}
        out.append([n for n, v in sorted(by.items(), key=lambda e: -e[1])[:3] if v > 0.005])
    return out


def ratios(data, i, model):
    """[{name, proposals: [{angle, box, why}]}] for every shape of a picture (a shape that repeats one listed is left out)."""
    w, h = data.shape(i)
    turns, boxes, X, shape, listed = [], [], [], [], []
    for name, v in crops.shapes(w, h).items():
        if any(abs(v / u - 1) < 0.02 for _, u in listed):
            continue
        t, b, f = measure(data, i, [v])
        if name == "original":  # a crop that keeps nearly all, unturned, is the frame as taken
            keep = (t != 0) | ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) <= crops.NEAR_WHOLE)
            t, b, f = t[keep], b[keep], f[keep]
        listed.append((name, v))
        turns.append(t)
        boxes.append(b)
        X.append(f)
        shape.append(np.full(len(b), len(listed) - 1))
    turns, boxes, X, shape = (np.concatenate(v) for v in (turns, boxes, X, shape))
    score = model.predict(X)
    out = []
    for k, (name, _) in enumerate(listed):
        where = np.nonzero(shape == k)[0]
        top = [int(where[j]) for j in crops.different(boxes[where], turns[where], score[where], 3)]
        reasons = why(model, X, top)
        out.append(
            dict(
                name=name,
                proposals=[
                    dict(
                        angle=round(float(turns[j]), 2),
                        box=[round(float(v), 4) for v in boxes[j]],
                        why=r,
                    )
                    for j, r in zip(top, reasons)
                ],
            )
        )
    return out


def look(rows, ids, data):
    """Faces and lines of the pictures, read from or added to the cache."""
    faces(ids, data.folder, os.path.join(data.cache, "faces.jsonl"))
    lines(ids, data.folder, os.path.join(data.cache, "lines.jsonl"))
    data.reload()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--train", type=int, default=2500, help="pictures sampled for training")
    ap.add_argument("--check", type=int, default=400, help="held-out pictures to report on")
    ap.add_argument("--out", default=settings.crops_dir())
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--data", default=lr_dataset.OUT, help="where catalogue.json is (candidates/personal)")
    ap.add_argument(
        "--need-only", action="store_true", help="stop after listing the pictures without outside detections"
    )
    a = ap.parse_args(argv)
    cache = os.path.join(a.out, "cache2")
    os.makedirs(os.path.join(a.out, "pictures"), exist_ok=True)
    os.environ["STRATASTILLS_HOME"] = os.path.join(cache, "home")  # the filter's own cache, in files
    cv2.setNumThreads(1)
    lr_dataset.OUT = a.data
    rows = {key(r): r for r in lr_dataset.load_catalogue()}
    rng, pick = np.random.default_rng(a.seed), random.Random(a.seed)
    seen = sorted(
        set(cached(os.path.join(cache, "faces.jsonl"))) & set(rows)
    )  # pictures already looked at cost nothing to use again
    detected = set(cached(os.path.join(cache, "people.jsonl")))
    seen.sort(key=lambda i: i not in detected)  # and those with every detection first
    reviewed = []
    if os.path.exists(os.path.join(cache, "reviewed.json")):
        with open(os.path.join(cache, "reviewed.json")) as f:
            reviewed = json.load(f)
    spoilt = {shoot(rows[i]) for i in reviewed if i in rows}
    picked = os.path.join(
        cache, "chosen.json"
    )  # the round's pictures, kept: the outside detections are made between two runs
    chosen = []
    if os.path.exists(picked):
        with open(picked) as f:
            chosen = [i for i in json.load(f) if i in rows][: a.n]
    spoilt |= {shoot(rows[i]) for i in chosen}  # nothing from their shoots is trained or checked on (they are held out)
    out_ids = [i for i, r in rows.items() if held_out(r)]
    in_ids = [i for i, r in rows.items() if not held_out(r)]
    keep, outs, known = set(in_ids), set(out_ids), set(seen)
    training = [i for i in seen if i in keep][: a.train]
    training += pick.sample([i for i in in_ids if i not in known], max(0, a.train - len(training)))
    check = [i for i in seen if i in outs and shoot(rows[i]) not in spoilt][: a.check]
    fresh = [i for i in out_ids if i not in known and shoot(rows[i]) not in spoilt]
    check += pick.sample(fresh, max(0, a.check - len(check)))

    # the round's pictures: one a shoot, from held-out shoots neither checked on nor shown before
    used = {shoot(rows[i]) for i in check} | spoilt
    first = os.path.join(a.out, "round.json")  # pictures already answered in the first round are not shown again
    if os.path.exists(first):
        with open(first) as f:
            used |= {shoot(rows[x["id"]]) for x in json.load(f)["items"] if x["id"] in rows}
    chosen = list(chosen)
    pool = random.Random(a.seed + 1).sample(out_ids, len(out_ids))
    big = os.path.join(cache, "shown")
    for i in pool:
        if len(chosen) == a.n:
            break
        if shoot(rows[i]) in used or nsfw.flagged(rows[i]["final"]):
            continue
        with tempfile.TemporaryDirectory() as tmp:
            got = previews(rows, [i], tmp, SHOWN)
            if i not in got or nsfw.flagged(os.path.join(tmp, f"{i}.jpg")):
                continue
            os.makedirs(big, exist_ok=True)
            shutil.copy(os.path.join(tmp, f"{i}.jpg"), os.path.join(big, f"{i}.jpg"))
        used.add(shoot(rows[i]))
        chosen.append(i)
    with open(picked, "w") as f:
        json.dump(chosen, f)
    previews(rows, chosen, big, SHOWN)

    folder = os.path.join(cache, "prev")
    info = previews(rows, training + check, folder, 1024)
    data = Data(folder, info, cache)
    look(rows, list(info), data)
    shown_info = previews(rows, chosen, big, SHOWN)
    for i in chosen:  # the small preview is what is measured, the same as in training
        im = cv2.imread(os.path.join(big, f"{i}.jpg"))
        s = 1024 / max(im.shape[:2])
        cv2.imwrite(os.path.join(folder, f"{i}.jpg"), cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
    data.info.update(shown_info)
    look(rows, chosen, data)
    need = [
        [i, os.path.join(folder, f"{i}.jpg")]
        for i in dict.fromkeys([*info, *chosen])
        if i not in data.roll or i not in data.people
    ]
    with open(os.path.join(cache, "need.json"), "w") as f:
        json.dump(need, f)
    print(f"{len(need)} pictures without GeoCalib or people and objects (cache2/need.json)")
    if a.need_only:
        return

    model = train(data, rows, [i for i in training if i in info], rng)
    measured = report(data, rows, [i for i in check if i in info], model, rng)
    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump(measured, f, indent=1)
    model.save_model(os.path.join(a.out, "ranker.json"))
    items = []
    gate = cached(os.path.join(cache, "gate.jsonl"))
    for i in chosen:
        shutil.copy(os.path.join(big, f"{i}.jpg"), os.path.join(a.out, "pictures", i + ".jpg"))
        w, h = data.shape(i)
        item = dict(id=i, width=w, height=h, ratios=ratios(data, i, model))
        if i in gate:
            item["crop_confidence"] = round(float(gate[i]["p"]), 3)
        items.append(item)
    rid = time.strftime("%Y%m%d-%H%M%S")
    path = os.path.join(a.out, crops_round.ROUND)
    with open(path + ".tmp", "w") as f:
        json.dump(dict(id=rid, items=items), f)
    os.replace(path + ".tmp", path)
    print(f"round {rid}: {len(items)} pictures in {a.out}")


if __name__ == "__main__":
    main()
