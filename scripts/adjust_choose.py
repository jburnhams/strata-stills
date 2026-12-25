"""Held-out scores without the excluded pairs, and several answers per picture: what a perfect chooser would get and what a learned one gets.

python scripts/adjust_choose.py --data <data> --yardstick <out/consistency_20261224>   (needs adjust_misses.py measure and adjust_lutnet.py clean first)"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "src"), HERE]
import adjust_lutnet as N
import adjust_misses as M


def predict(args, name, z, x):
    """(n, k, h, w, 3) answers of a saved model."""
    import torch

    _, norm = N.data_of(args)
    saved = torch.load(os.path.join(args.data, "lutnet", name + ".pt"), map_location="cpu")
    model = N.Model(saved["cfg"], x.shape[1])
    model.net.load_state_dict(saved["state"])
    out = N.outputs(model, N.tensors(z, "", torch.device("cpu")), torch.from_numpy(norm(x)), torch.device("cpu"))
    return out[:, None] if out.ndim == 4 else out


def seen(outs, a5):
    """What a chooser can know about each answer: its own statistics, how far it is from auto5, and how far the answers are from each other."""
    st = lambda p: list(M.stats(p).values())
    mid = outs.mean(1).round().astype(np.uint8)
    far = np.stack([N.de_all(outs[:, k], a5) for k in range(outs.shape[1])], 1)
    apart = np.stack([N.de_all(outs[:, k], mid) for k in range(outs.shape[1])], 1)
    return np.array(
        [[st(p) + [far[i, k], apart[i, k]] for k, p in enumerate(row)] for i, row in enumerate(outs)], np.float32
    )


def scores(v, miss):
    return f"mean {v.mean():.2f}, median {np.median(v):.2f}, p90 {np.percentile(v, 90):.2f}, above 10 {np.mean(v > 10):.1%}; on auto5's misses {v[miss].mean():.2f}"


def main():
    import xgboost as xgb

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--yardstick", required=True)
    args = ap.parse_args()
    z = np.load(os.path.join(args.yardstick, "heldout.npz"))
    z = {k: z[k] for k in ("neu", "a5", "fin", "ids")}
    x = np.load(os.path.join(args.data, "misses", "x.npy"))
    bad = {int(i) for i in json.load(open(os.path.join(args.data, "pairs", "exclude.json")))}
    ok = np.array([int(i) not in bad for i in z["ids"]])
    print("held-out", len(ok), "excluded", int((~ok).sum()))
    z = {k: v[ok] for k, v in z.items()}
    x = x[ok]
    a5 = N.de_all(z["a5"], z["fin"])
    miss, good = a5 > 10, a5 < 5
    print("auto5       ", scores(a5, miss))
    train = np.load(os.path.join(args.data, "lutnet", "train.npz"))
    v = train["val"]
    val = {k: train[k][v] for k in ("neu", "a5", "fin")}
    per = {}
    for name in ("both", "grid", "convnext", "clean_base", "clean_grid", "clean_hyp3"):
        if not os.path.exists(os.path.join(args.data, "lutnet", name + ".pt")):
            continue
        outs = predict(args, name, z, x)
        k = outs.shape[1]
        e = np.stack([N.de_all(outs[:, i], z["fin"]) for i in range(k)], 1)
        if k == 1:
            per[name] = e[:, 0]
            print(
                f"{name:12s}",
                scores(e[:, 0], miss),
                f"; good pictures made worse by > 1: {np.mean(e[good, 0] > a5[good] + 1):.1%}",
            )
            continue
        for i in range(k):
            print(
                f"{name} answer {i + 1} alone", scores(e[:, i], miss), f"; nearest on {np.mean(e.argmin(1) == i):.0%}"
            )
        print(f"{name} average ", scores(N.de_all(outs.mean(1).round().astype(np.uint8), z["fin"]), miss))
        print(f"{name} perfect chooser", scores(e.min(1), miss))
        ov = predict(args, name, val, train["x"][v])
        ev = np.stack([N.de_all(ov[:, i], val["fin"]) for i in range(k)], 1)
        rows = lambda o, a, feats: np.concatenate(
            [np.repeat(feats[:, None], k, 1), seen(o, a), np.tile(np.eye(k, dtype=np.float32), (len(o), 1, 1))], 2
        )
        Fv, F = rows(ov, val["a5"], train["x"][v]), rows(outs, z["a5"], x)
        # each answer's error against the others' mean for that picture: the chooser only has to rank them
        m = xgb.XGBRegressor(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.3,
            tree_method="hist",
            n_jobs=4,
        )
        m.fit(Fv.reshape(-1, Fv.shape[2]), (ev - ev.mean(1, keepdims=True)).ravel())
        pick = m.predict(F.reshape(-1, F.shape[2])).reshape(len(F), k).argmin(1)
        got = e[np.arange(len(e)), pick]
        per[name] = got
        print(
            f"{name} learned chooser",
            scores(got, miss),
            f"; picks the nearest on {np.mean(pick == e.argmin(1)):.0%}; good pictures worse than auto5 by > 1: {np.mean(got[good] > a5[good] + 1):.1%}",
        )
        np.savez(os.path.join(args.data, "misses", name + "_test.npz"), outs=outs, err=e, pick=pick, ids=z["ids"])


if __name__ == "__main__":
    main()
