"""Face anchoring (look/face_first) on top of the LUT model, its skin target trained on the model's OUT-OF-FOLD answers. PRIVATE pictures, all under --data.

  python scripts/adjust_face.py --data <data> --live <checkout> --yardstick <out/consistency_20261224>     (needs adjust_lutnet.py clean --run fold0 and fold1, the "convnext" model,
                                                                                                          misses/x.npy and pairs/exclude.json)

Everything is at 128 px (the pairs the model was trained on), enlarged four times to find the skin. The step's strengths are chosen on the validation shoots; the held-out pictures are scored once."""

import argparse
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


def anchored(out, face, mask, need, glob, local, lum):
    """face_first.apply's step with `need` (L, a, b) already predicted; `lum` also moves the face's lightness that much of the way."""
    Lo = FF.lab(big(out))
    wl = np.clip(Lo[..., 0] / 20, 0, 1)[..., None]
    L2 = Lo.copy()
    L2[..., 1:] += glob * need[1:] * wl
    r = max(3, int(0.25 * max(face["box"][2] * SIZE, face["box"][3] * SIZE)))
    fm = cv2.GaussianBlur(
        cv2.dilate(mask.astype(np.uint8), np.ones((r, r), np.uint8)).astype(np.float32), (0, 0), r / 2
    )[..., None]
    L2[..., 1:] += local * (1 - glob) * need[1:] * fm
    L2[..., :1] += lum * need[0] * fm
    got = np.clip(cv2.cvtColor(L2, cv2.COLOR_LAB2BGR) * 255 + 0.5, 0, 255).astype(np.uint8)
    return cv2.resize(got, (128, 128), interpolation=cv2.INTER_AREA), FF.skin(FF.lab(got), mask)


def main():
    import lr_dataset as D
    import lr_look as K
    import xgboost as xgb

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for k in ("data", "live", "yardstick"):
        ap.add_argument("--" + k, required=True)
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

    # training faces: each shoot's answers from the model that did not see it (the shoot halves of adjust_lutnet.clean)
    fit_ix = np.flatnonzero(~d["val"] & np.array([int(i) not in bad for i in ids]))
    shoots = np.random.default_rng(7).permutation(np.unique(d["shoot"][fit_ix]))
    parts = {}
    for n in (0, 1):
        ix = np.flatnonzero(has & ~d["val"] & np.isin(d["shoot"], shoots[n::2]))
        part = {k: d[k][ix] for k in ("neu", "a5", "fin")}
        parts[n] = (ix, predict(args, f"clean_fold{1 - n}", part, d["x"][ix], norm))
    ix = np.flatnonzero(has & d["val"])
    parts["val"] = (ix, predict(args, "convnext", {k: d[k][ix] for k in ("neu", "a5", "fin")}, d["x"][ix], norm))

    def gather(ix, out):
        got = []
        for k, i in enumerate(ix):
            p = prepared(out[k], d["neu"][i], d["fin"][i], d["x"][i], face_of[i])
            if p is not None:
                got.append(dict(p, out=out[k], neu=d["neu"][i], fin=d["fin"][i], face=face_of[i]))
        return got

    train = gather(*parts[0]) + gather(*parts[1])
    val = gather(*parts["val"])
    F, T = np.array([p["f"] for p in train]), np.array([p["sf"] - p["so"] for p in train])
    models = [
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
    pickle.dump(models, open(os.path.join(args.data, "lutnet", "skin_target.pkl"), "wb"))

    def run(part, glob, local, lum):
        need = np.stack([m.predict(np.array([p["f"] for p in part])) for m in models], 1)
        pics, skins = zip(*[anchored(p["out"], p["face"], p["mask"], n, glob, local, lum) for p, n in zip(part, need)])
        face = np.array([np.linalg.norm((p["so"] if s is None else s) - p["sf"]) for p, s in zip(part, skins)])
        return N.de_all(np.array(pics), np.array([p["fin"] for p in part])), face

    before = lambda part: (
        N.de_all(np.array([p["out"] for p in part]), np.array([p["fin"] for p in part])),
        np.array([np.linalg.norm(p["so"] - p["sf"]) for p in part]),
    )
    w0, f0 = before(val)
    tried = []
    for g, l, lum in itertools.product((0.0, 0.25, 0.5, 0.75), (0.0, 0.3, 0.6, 1.0), (0.0, 0.4)):
        w, f = run(val, g, l, lum)
        # a right face, at no more cost to the whole picture than a hundredth
        tried.append((f.mean() if w.mean() <= w0.mean() + 0.01 else 1e9, w.mean(), g, l, lum))
    _, _, g, l, lum = min(tried)
    print(
        f"train faces {len(train)}, validation faces {len(val)}; chosen on validation: global {g}, local {l}, lightness {lum}",
        flush=True,
    )

    # held-out, once
    h = np.load(os.path.join(args.yardstick, "heldout.npz"))
    meta = json.load(open(os.path.join(args.yardstick, "heldout_meta.json")))
    hids = h["ids"]
    X_h = np.load(os.path.join(args.data, "misses", "x.npy"))
    keep = [k for k, i in enumerate(hids) if int(i) not in bad and FF.main_face(faces.get(str(int(i)), [])) is not None]
    part = {k: h[k][keep] for k in ("neu", "a5", "fin")}
    outs = predict(args, "convnext", part, X_h[keep], norm)
    test = []
    for n, k in enumerate(keep):
        face = FF.main_face(faces[str(int(hids[k]))])
        p = prepared(outs[n], part["neu"][n], part["fin"][n], X_h[k], face)
        if p is None:
            continue
        wb = [float(v) for v in str(meta[k].get("WB_RGGBLevels", "1 1 1 1")).split()]
        test.append(
            dict(
                p,
                out=outs[n],
                neu=part["neu"][n],
                fin=part["fin"][n],
                face=face,
                a5=part["a5"][n],
                tungsten=wb[0] / wb[3] < 0.9,
            )
        )
    fin = np.array([p["fin"] for p in test])
    a5w = N.de_all(np.array([p["a5"] for p in test]), fin)
    a5f = []
    for p in test:
        s = FF.skin(FF.lab(big(p["a5"])), p["mask"])
        a5f.append(np.linalg.norm((p["so"] if s is None else s) - p["sf"]))
    a5f = np.array(a5f)
    results = dict(
        auto5=(a5w, a5f),
        model=before(test),
        anchored=run(test, g, l, lum),
        anchored_default=run(test, FF.GLOBAL, FF.LOCAL, 0.0),
    )
    old = os.path.join(args.live, "out", "cache", "lr-skin-target.pkl")
    if os.path.exists(old):
        keepm, models = models, pickle.load(open(old, "rb"))
        results["old_target"] = run(test, FF.GLOBAL, FF.LOCAL, 0.0)
        models = keepm
    tung = np.array([p["tungsten"] for p in test])
    base_w, base_f = results["model"]
    good = base_w < 5
    for label, m in (("all held-out faces", np.ones(len(test), bool)), ("tungsten", tung), ("not tungsten", ~tung)):
        print(f"\n{label} (n={m.sum()}): face colour distance mean/median | whole picture mean, above 10")
        for name, (w, f) in results.items():
            print(
                f"  {name:17s} face {f[m].mean():5.2f} / {np.median(f[m]):5.2f} | whole {w[m].mean():5.2f}, {np.mean(w[m] > 10):.1%}"
            )
    print(f"\nharm against the model alone, on its good pictures (dE under 5, n={good.sum()}):")
    for name in ("anchored", "anchored_default", "old_target"):
        if name in results:
            w, f = results[name]
            print(
                f"  {name:17s} whole worse by > 1: {np.mean(w[good] > base_w[good] + 1):.1%}; face worse by > 2 (all faces): {np.mean(f > base_f + 2):.1%}; face better by > 2: {np.mean(f < base_f - 2):.1%}"
            )


if __name__ == "__main__":
    main()
