"""Face tuning on top of the LUT model, against the real auto5 and auto7: auto5's own face anchor as it is, or face_first's step with its skin target trained on the model's OUT-OF-FOLD answers. PRIVATE pictures, all under --data.

  python scripts/adjust_face.py --data <data> --live <checkout> --yardstick <out/consistency_20261224>     (needs adjust_lutnet.py clean --run fold0 and fold1, the "convnext" model,
                                                                                                          misses/x.npy and pairs/exclude.json)

Everything is scored at 128 px (the pairs the model was trained on), enlarged four times to find the skin. The strengths and the better of the two LUT arms are chosen on the validation shoots; the held-out pictures are scored once."""

import argparse
import glob
import itertools
import json
import os
import pickle
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "src"), HERE]
import adjust_lutnet as N

from stratastills.look import face_first as FF

SIZE = 512


def predict(args, name, part, x, norm):
    import torch

    saved = torch.load(os.path.join(args.data, "lutnet", name + ".pt"), map_location="cpu")
    model = N.Model(saved["cfg"], x.shape[1])
    model.net.load_state_dict(saved["state"])
    return N.outputs(model, N.tensors(part, "", torch.device("cpu")), torch.from_numpy(norm(x)), torch.device("cpu"))


big = lambda a: cv2.resize(a, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)


def prepared(out, neu, fin, x, face):
    """The skin of the three pictures and what the target model is given, or None when there is not enough skin."""
    o = big(out)
    m = FF.skin_mask(o.shape, face["lm"])
    so, sn, sf = (FF.skin(FF.lab(p), m) for p in (o, big(neu), big(fin)))
    if so is None or sn is None or sf is None:
        return None
    return dict(f=FF.features(np.asarray(x, np.float64), face, so, sn), so=so, sf=sf, mask=m)


small = lambda a: cv2.resize(a, (128, 128), interpolation=cv2.INTER_AREA)
ARMS = ("auto5", "auto7", "lut", "lut+anchor5", "lut+skin", "lut+auto7", "lut+auto7r")
FACED = ARMS[3:]  # the LUT arms with a face step: the LUT picture itself where there is no usable face


class App:
    """The app's own face steps on a thumb. `faces` are the catalogue's detections; the colour the camera gave each face is read from the camera's thumb, as the app reads it from the camera's preview."""

    def __init__(self):
        from stratastills import look
        from stratastills.look import apply as A
        from stratastills.look import features as F

        self.look, self.A, self.F = look, A, F
        self.b = look.Bundle(os.path.expanduser("~/models/strata-stills/look"))

    def faces(self, found, cam):
        got = []
        for f in sorted((f for f in found if f["score"] >= 0.5), key=lambda f: -f["box"][2] * f["box"][3]):
            c = big(cam)
            px = [v * SIZE for v in f["box"]]
            stats = self.F.face_stats(c, tuple(px))
            if stats is not None:
                got.append(dict(f, cam=stats))
        return got

    def run(self, neu, x, fl):
        """-> (auto5, auto7, auto5's face anchor or None)"""
        p = self.look.predictions(x, fl, self.b)
        cam = dict(zip(self.b.names, x))
        five = self.A.apply_look(
            neu, p["pred"], cam, colour=self.look.neutral_params(neu, x, self.b), face=p["face"], gpu=False
        )[0]
        main = FF.main_face(fl)
        seven = five
        if main is not None and len(main.get("lm", ())):
            seven = small(FF.apply(big(five), big(neu), x, main, self.b.skin())[0])
        return five, seven, p["face"]


def arms(app, tuned, found, neu, x, camthumb, out):
    """Every arm on one picture. Without a real face the LUT arms are the LUT picture itself."""
    fl = app.faces(found, camthumb)
    five, seven, anchor = app.run(neu, x, fl)
    got = dict.fromkeys(ARMS, out)
    got["auto5"], got["auto7"] = five, seven
    main = FF.main_face(found)
    if main is None:
        return got
    if anchor is not None:
        got["lut+anchor5"] = app.A.anchor_face(out, anchor["box"], anchor["target"])[0]
    got["lut+skin"] = step(out, neu, x, main, *tuned["lut+skin"])
    got["lut+auto7"] = step(got["lut+anchor5"], neu, x, main, app.b.skin(), FF.GLOBAL, FF.LOCAL)
    got["lut+auto7r"] = step(got["lut+anchor5"], neu, x, main, *tuned["lut+auto7r"])
    return got


def step(pic, neu, x, main, models, glob, local):
    """face_first's step on a thumb."""
    got, did = FF.apply(big(pic), big(neu), x, main, models, glob, local)
    return small(got) if did else pic


def face_distance(pic, p):
    s = FF.skin(FF.lab(big(pic)), p["mask"])
    return float(np.linalg.norm((p["so"] if s is None else s) - p["sf"]))


def main():
    import lr_dataset as D
    import lr_look as K
    import xgboost as xgb

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for k in ("data", "live", "yardstick"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument(
        "--resume", action="store_true", help="use the skin targets already fitted (lutnet/skin_target.pkl)"
    )
    args = ap.parse_args()
    D.OUT = os.path.join(args.live, "candidates", "personal")
    K._flagged_mask = lambda paths: np.zeros(len(paths), bool)
    rows, X, names, Y, idx, G = K.load()
    by_features = {X[r].tobytes(): int(i) for r, i in enumerate(idx)}
    faces = pickle.load(open(os.path.join(D.OUT, "faces2.pkl"), "rb"))
    bad = {int(i) for i in json.load(open(os.path.join(args.data, "pairs", "exclude.json")))}
    d, norm = N.data_of(args)
    d = {k: d[k] for k in ("neu", "a5", "fin", "x", "shoot", "val")}
    ids = np.array([by_features[x.tobytes()] for x in d["x"]])
    face_of = [FF.main_face(faces.get(str(i), [])) for i in ids]
    has = np.array([f is not None and i not in bad for f, i in zip(face_of, ids)])

    app = App()
    camt = {}
    for f in sorted(glob.glob(os.path.join(D.OUT, "thumbs", "t*.npz"))):
        t = np.load(f)
        camt.update({int(i): c for i, c in zip(t["idx"], t["cam"])})

    def anchored(out, i):
        """auto5's face anchor on a LUT picture of training or validation row `i`."""
        fl = app.faces(faces.get(str(int(ids[i])), []), camt[int(ids[i])])
        face = app.look.predictions(d["x"][i], fl, app.b)["face"] if fl else None
        return out if face is None else app.A.anchor_face(out, face["box"], face["target"])[0]

    # training faces: each shoot's answers from the model that did not see it (the shoot halves of adjust_lutnet.clean); once as they are, once after the anchor
    fit_ix = np.flatnonzero(~d["val"] & np.array([int(i) not in bad for i in ids]))
    shoots = np.random.default_rng(7).permutation(np.unique(d["shoot"][fit_ix]))
    train = {"lut+skin": [], "lut+auto7r": []}
    saved = os.path.join(args.data, "lutnet", "skin_target.pkl")
    kept = pickle.load(open(saved, "rb")) if args.resume else None
    for n in () if kept else (0, 1):
        ix = np.flatnonzero(has & ~d["val"] & np.isin(d["shoot"], shoots[n::2]))
        out = predict(args, f"clean_fold{1 - n}", {k: d[k][ix] for k in ("neu", "a5", "fin")}, d["x"][ix], norm)
        for k, i in enumerate(ix):
            for name, pic in (("lut+skin", out[k]), ("lut+auto7r", anchored(out[k], i))):
                p = prepared(pic, d["neu"][i], d["fin"][i], d["x"][i], face_of[i])
                if p is not None:
                    train[name].append(p)

    def fit(got):
        F, T = np.array([p["f"] for p in got]), np.array([p["sf"] - p["so"] for p in got])
        return [
            xgb.XGBRegressor(
                n_estimators=500,
                max_depth=4,
                learning_rate=0.03,
                subsample=0.8,
                colsample_bytree=0.4,
                tree_method="hist",
                n_jobs=4,
            ).fit(F, T[:, c])
            for c in range(3)
        ]

    models = {name: kept[name][0] if kept else fit(got) for name, got in train.items()}
    for m in models.values():  # one row at a time: threads only get in each other's way
        for one in m:
            one.set_params(n_jobs=1)

    # validation: each retrained step's strengths, then which LUT arm
    ix = np.flatnonzero(has & d["val"])
    outs = predict(args, "convnext", {k: d[k][ix] for k in ("neu", "a5", "fin")}, d["x"][ix], norm)
    val = []
    for k, i in enumerate(ix):
        p = prepared(outs[k], d["neu"][i], d["fin"][i], d["x"][i], face_of[i])
        if p is not None:
            val.append(dict(p, i=int(i), out=outs[k], anchor=anchored(outs[k], i)))
    fin = np.array([d["fin"][p["i"]] for p in val])

    def score(pics):
        dist = [face_distance(a, p) for a, p in zip(pics, val)]
        return float(N.de_all(np.array(pics), fin).mean()), float(np.mean(dist))

    def stepped(under, m, g, loc):
        return score([step(p[under], d["neu"][p["i"]], d["x"][p["i"]], face_of[p["i"]], m, g, loc) for p in val])

    scores, tuned = {"lut": score([p["out"] for p in val])}, {}
    scores["lut+anchor5"] = score([p["anchor"] for p in val])
    scores["lut+auto7"] = stepped("anchor", app.b.skin(), FF.GLOBAL, FF.LOCAL)
    for name, under in (("lut+skin", "out"), ("lut+auto7r", "anchor")):
        # the step may cost the whole picture a hundredth over what it is applied to (the anchored picture already costs more than the LUT's)
        limit = scores["lut" if under == "out" else "lut+anchor5"][0] + 0.01
        if kept and name == "lut+skin":
            _, g, loc = kept[name]
            whole, face = stepped(under, models[name], g, loc)
        else:
            tried = []
            for g, loc in itertools.product((0.0, 0.25, 0.5, 0.75), (0.0, 0.3, 0.6, 1.0)):
                whole, face = stepped(under, models[name], g, loc)
                tried.append((face if whole <= limit else 1e9, g, loc, whole, face))
            _, g, loc, whole, face = min(tried)
        scores[name], tuned[name] = (whole, face), (models[name], g, loc)
    pickle.dump(tuned, open(os.path.join(args.data, "lutnet", "skin_target.pkl"), "wb"))
    best = min(("lut+anchor5", "lut+auto7", "lut+auto7r"), key=lambda n: sum(scores[n]))
    print(f"train faces {len(train['lut+skin']) or 'as fitted before'}, validation faces {len(val)}")
    for name, (whole, face) in scores.items():
        how = f" (strengths {tuned[name][1:]})" if name in tuned else ""
        print(f"  validation {name:12s} face {face:.2f} whole {whole:.2f}{how}")
    print("chosen", best, flush=True)

    # held-out, once
    h = np.load(os.path.join(args.yardstick, "heldout.npz"))
    h = {k: h[k] for k in ("neu", "a5", "fin", "cam", "ids")}
    meta = json.load(open(os.path.join(args.yardstick, "heldout_meta.json")))
    X_h = np.load(os.path.join(args.data, "misses", "x.npy"))
    keep = [k for k, i in enumerate(h["ids"]) if int(i) not in bad]
    outs = predict(args, "convnext", {k: h[k][keep] for k in ("neu", "a5", "fin")}, X_h[keep], norm)
    res = {a: np.zeros(len(keep)) for a in ARMS}
    fd = {a: np.full(len(keep), np.nan) for a in ARMS}
    faced, tung, differ = np.zeros(len(keep), bool), np.zeros(len(keep), bool), 0
    pictures = {a: [] for a in ARMS}
    for n, k in enumerate(keep):
        found = faces.get(str(int(h["ids"][k])), [])
        if any(f["score"] >= 0.5 for f in found):
            got = arms(app, tuned, found, h["neu"][k], X_h[k], h["cam"][k], outs[n])
        else:  # auto5 and auto7 have no face to act on: the yardstick's own render is auto5
            got = dict.fromkeys(ARMS, outs[n])
            got["auto5"] = got["auto7"] = h["a5"][k]
        main = FF.main_face(found)
        p = None if main is None else prepared(outs[n], h["neu"][k], h["fin"][k], X_h[k], main)
        faced[n] = p is not None
        wb = [float(v) for v in str(meta[k].get("WB_RGGBLevels", "1 1 1 1")).split()]
        tung[n] = wb[0] / wb[3] < 0.9
        if p is None:  # no usable face: the LUT arms are the LUT picture
            got.update(dict.fromkeys(FACED, outs[n]))
        differ += p is None and any(not np.array_equal(got[a], outs[n]) for a in FACED)
        for a in ARMS:
            pictures[a].append(got[a])
            if p is not None:
                fd[a][n] = face_distance(got[a], p)
    fin = h["fin"][keep]
    for a in ARMS:
        res[a] = N.de_all(np.array(pictures[a]), fin)
    yard = N.de_all(h["a5"][keep], fin)
    print(
        f"\nall {len(keep)} clean held-out: auto5 without the face anchor (used before) {yard.mean():.2f}, real auto5 {res['auto5'].mean():.2f}, LUT {res['lut'].mean():.2f}"
    )
    print(f"pictures without a usable face whose LUT arm differs from LUT alone: {differ}")
    groups = (
        ("all", np.ones(len(keep), bool)),
        ("with a face", faced),
        ("without", ~faced),
        ("tungsten with a face", faced & tung),
    )
    for label, m in groups:
        print(
            f"\n{label} (n={m.sum()}): face mean/median | whole mean, above 10 | against real auto5: whole better/worse by > 1, face better/worse by > 2"
        )
        for a in ARMS:
            w, f = res[a][m], fd[a][m]
            r = res["auto5"][m]
            line = f"  {a:12s} "
            line += "      -      " if np.isnan(f).all() else f"{np.nanmean(f):5.2f} / {np.nanmedian(f):5.2f}"
            line += f" | {w.mean():5.2f}, {np.mean(w > 10):.1%} | {int((w < r - 1).sum())}/{int((w > r + 1).sum())}"
            if not np.isnan(f).all():
                d5 = f - fd["auto5"][m]
                line += f", {int((d5 < -2).sum())}/{int((d5 > 2).sum())}"
            print(line)
    np.savez(os.path.join(args.data, "lutnet", "face_eval.npz"), keep=keep, faced=faced, tungsten=tung, best=best)


if __name__ == "__main__":
    main()
