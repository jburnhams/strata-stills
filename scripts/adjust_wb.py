"""White balance failures without the person's final: a picture whose colour cast is unlike anything they ever finished. PRIVATE pictures, all under --data.

  python scripts/adjust_wb.py measure --data <data> --yardstick <out/consistency_20261224>

The reference and the threshold come from the finals of the TRAINING shoots only; the person's good/bad marks (misses/marks.json) are read only to check the measure."""

import argparse
import json
import os

import cv2
import numpy as np

NAMES = ("a", "b", "median a", "median b", "greys a", "greys b", "lights a", "lights b")
LEVEL = 97  # flagged: further from their usual colour than this share of their own training finals


def cast(bgr):
    """The colour balance of a picture (CIELAB a, b): all of it, its middle pixel, its least coloured quarter (what should be grey) and its brightest tenth."""
    lab = cv2.cvtColor(np.float32(bgr) / 255, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    lab = lab[(lab[:, 0] > 8) & (lab[:, 0] < 98)] if ((lab[:, 0] > 8) & (lab[:, 0] < 98)).sum() > 200 else lab
    L, ab = lab[:, 0], lab[:, 1:]
    C = np.hypot(ab[:, 0], ab[:, 1])
    greys = ab[np.percentile(C, 25) >= C]
    lights = ab[np.percentile(L, 90) <= L]
    return np.concatenate([ab.mean(0), np.median(ab, 0), greys.mean(0), lights.mean(0)])


class Usual:
    """Where their finals' casts lie (a trimmed mean and covariance) and how far out LEVEL % of them are."""

    def __init__(self, finals):
        X = np.array([cast(p) for p in finals])
        keep = np.ones(len(X), bool)
        for _ in range(4):
            self.mean, self.inv = X[keep].mean(0), np.linalg.inv(np.cov(X[keep].T) + 0.05 * np.eye(X.shape[1]))
            keep = self.distance(X) <= np.percentile(self.distance(X), 90)
        self.threshold = float(np.percentile(self.distance(X), LEVEL))

    def distance(self, X):
        d = np.atleast_2d(X) - self.mean
        return np.sqrt(np.einsum("ni,ij,nj->n", d, self.inv, d))

    def score(self, pictures):
        return self.distance(np.array([cast(p) for p in pictures]))


def auc(score, y):
    order = np.argsort(score)
    rank = np.empty(len(y))
    rank[order] = np.arange(1, len(y) + 1)
    pos = y.sum()
    return float((rank[y].sum() - pos * (pos + 1) / 2) / (pos * (len(y) - pos)))


def green_magenta(pictures, train_fin):
    """The rule: the brightest tenth of the picture is greener or more magenta than in 98 % of their training finals (`lights a` outside 1-99 %). -> flags, how far outside"""
    lo, hi = np.percentile([cast(p)[6] for p in train_fin], [1, 99])
    a = np.array([cast(p)[6] for p in pictures])
    over = np.maximum(lo - a, a - hi)
    return over > 0, over


def scenes(order, meta, emb):
    """One of each scene: near-identical frames of a shoot (same folder, embeddings within 0.9) count once. -> scene number by index"""
    unit = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
    heads, of = [], {}
    for i in order:
        same = [
            n for n, h in enumerate(heads) if meta[h]["shoot"] == meta[i]["shoot"] and float(unit[i] @ unit[h]) > 0.9
        ]
        of[i] = same[0] if same else len(heads)
        if not same:
            heads.append(i)
    return of


def page(args):
    """About 60 pictures to mark: likely failures (one per scene, none of the 100 already marked) and as many taken at random, shuffled, nothing saying which."""
    import adjust_data_render as R
    from adjust_misses import PAGE, SCRIPT

    base = os.path.join(args.data, "misses")
    z = np.load(os.path.join(args.yardstick, "heldout.npz"))
    meta = json.load(open(os.path.join(args.yardstick, "heldout_meta.json")))
    w = np.load(os.path.join(base, "wb.npz"))
    worst, flag, over = w["worst"], w["gm_auto5"], w["gm_over_auto5"]
    of = scenes(range(len(meta)), meta, z["emb"])
    seen = {of[i] for i in np.flatnonzero(worst)}
    rng = np.random.default_rng(11)
    picked = []
    for group, order in (
        ("flagged", [i for i in np.argsort(-over) if flag[i]]),
        ("random", rng.permutation(len(meta))),
    ):
        n = 0
        for i in order:
            i = int(i)
            if n < args.each and of[i] not in seen and not worst[i] and os.path.exists(meta[i]["raw"]):
                seen.add(of[i])
                picked.append((i, group))
                n += 1
        print(group, n)
    rng.shuffle(picked)
    os.makedirs(args.out, exist_ok=True)
    head = PAGE.replace("The 100 worst misses", "Is the white balance wrong?")
    out = [
        head,
        "<h1>Is the white balance wrong?</h1><p>One picture each, as auto5 (today's default) makes it. <b>Good</b>: the white balance is fine. <b>Bad</b>: the colour is wrong. Judge only the colour balance; tap again to clear.</p>",
        "<div id=bar><b id=n></b><span id=msg></span></div>",
    ]
    records = []
    for n, (i, group) in enumerate(picked, 1):
        pic = R.auto5(args.live, meta[i]["raw"], f"wb{n:02d}")
        name = f"w{n:02d}.jpg"
        cv2.imwrite(os.path.join(args.out, name), pic, [cv2.IMWRITE_JPEG_QUALITY, 90])
        key = f"wbcheck-{int(z['ids'][i])}"
        records.append(dict(n=n, i=i, key=key, group=group, scene=of[i]))
        out.append(
            f"<section class=p data-pic='{key}'><b>#{n}</b><a href={name}><img loading=lazy style='max-height:85vh;width:auto;max-width:100%' src={name}></a><button data-v=good>Good</button><button data-v=bad>Bad</button></section>"
        )
        print(n, flush=True)
    json.dump(records, open(os.path.join(base, "wbcheck.json"), "w"), indent=1)
    open(os.path.join(args.out, "wb.html"), "w").write("\n".join(out + [SCRIPT]))


def measure(args):
    base = os.path.join(args.data, "misses")
    train = np.load(os.path.join(args.data, "lutnet", "train.npz"))
    usual = Usual(train["fin"])
    z = np.load(os.path.join(args.yardstick, "heldout.npz"))
    ids, a5, fin, cam, neu = (z[k] for k in ("ids", "a5", "fin", "cam", "neu"))
    lut = np.load(os.path.join(base, "lut.npy"))
    recs = json.load(open(os.path.join(base, "records.json")))["records"]
    marks = json.load(open(os.path.join(base, "marks.json")))
    bad_ids = {int(k.split("-")[1]) for k, v in marks.items() if k.startswith("misses-") and v.get("rating") == "bad"}
    marked = np.array([f"misses-{int(i)}" in marks for i in ids])
    bad = np.array([int(i) in bad_ids for i in ids])
    scores = {
        n: usual.score(p) for n, p in (("auto5", a5), ("lut", lut), ("yours", fin), ("camera", cam), ("neutral", neu))
    }
    wrong = np.array([r["faults"].count("wrong pairing") > 0 for r in recs])
    T = usual.threshold
    print(f"threshold {T:.2f}: {LEVEL} % of {len(train['fin'])} training finals lie inside")
    y = bad[marked]
    for n in ("auto5", "lut"):
        s = scores[n][marked]
        f = s > T
        print(
            f"{n}: against the marks: AUC {auc(s, y):.2f}; flags {f.sum()} of 100 marked: {int((f & y).sum())} of {int(y.sum())} bad, {int((f & ~y).sum())} of {int((~y).sum())} good"
        )
    for i, name in enumerate(NAMES):  # single numbers, to see what carries it
        v = np.array([abs(cast(p)[i] - usual.mean[i]) for p in a5[marked]])
        print(f"   |{name}| alone: AUC {auc(v, y):.2f}")
    for n, s in scores.items():
        print(f"all held-out, {n:8s}: flagged {int((s > T).sum()):4d} of {len(s)} ({np.mean(s > T):.1%})")
    worst = np.zeros(len(ids), bool)
    worst[np.argsort([-r["de_auto5"] for r in recs])[:100]] = True
    for n in ("auto5", "lut"):
        f = scores[n] > T
        print(
            f"{n}: flagged outside the worst 100: {int((f & ~worst).sum())}; of those, the finals are flagged too (their own intended cast): {int((f & ~worst & (scores['yours'] > T)).sum())}"
        )
    of = scenes(range(len(ids)), json.load(open(os.path.join(args.yardstick, "heldout_meta.json"))), z["emb"])
    count = lambda f: f"{int(f.sum())} pictures, {len({of[i] for i in np.flatnonzero(f)})} scenes"
    print("marked bad:", count(bad))
    gm = {}
    for n, pics in (("auto5", a5), ("lut", lut), ("yours", fin)):
        f, over = green_magenta(pics, train["fin"])
        gm[n] = f, over
        print(
            f"green-magenta {n}: all {count(f)}; bad {count(f & bad)}; good {count(f & marked & ~bad)}; outside the worst 100 {count(f & ~worst)}"
        )
    scores.update(gm_auto5=gm["auto5"][0], gm_over_auto5=gm["auto5"][1], gm_lut=gm["lut"][0])
    np.savez(
        os.path.join(base, "wb.npz"), threshold=T, mean=usual.mean, inv=usual.inv, worst=worst, wrong=wrong, **scores
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["measure", "page"])
    ap.add_argument("--live")
    ap.add_argument("--out")
    ap.add_argument("--each", type=int, default=30)
    ap.add_argument("--data", required=True)
    ap.add_argument("--yardstick", required=True)
    args = ap.parse_args()
    dict(measure=measure, page=page)[args.step](args)


if __name__ == "__main__":
    main()
