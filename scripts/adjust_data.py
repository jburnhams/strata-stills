"""Pictures for the adjust experiment (scripts/adjust_experiment.py): a fixed sample of held-out catalogue pictures, each rendered as our neutral develop and as auto5.
PRIVATE: everything it writes is the person's own pictures; keep --out outside the repository.

  python scripts/adjust_data.py --live <checkout with candidates/personal> --yardstick <out/consistency_20261224> --out <folder>

Per picture <id>/: auto5.png, neutral.png and final.png (1024 px long side; the first two cut to the person's crop and laid on the final, so that a mask placed on the
picture the model sees is scored where it was placed; the model is never shown final.png), faces.json (strata-models, on auto5.png). The sample: 20 bad misses of auto5 (at least 8 in warm indoor light), 8 middling, 8 already good, one picture per shoot, seed 7."""

import argparse
import collections
import datetime as dt
import json
import os
import sys

import cv2
import numpy as np

ap = argparse.ArgumentParser()
for a in ("--live", "--yardstick", "--out"):
    ap.add_argument(a, required=True)
ap.add_argument(
    "--set",
    choices=["sample", "dev", "random"],
    default="sample",
    help="dev: 24 others to tune on; random: 40 taken at random",
)
ap.add_argument("--not-of", help="a sample.json whose shoots are left alone")
args = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "src"), HERE]
import build_lr_report as LRR
import lr_dataset as D

from stratastills import develop, look, pipeline

D.OUT = os.path.join(args.live, "candidates", "personal")
rows = D.load_catalogue()
z = np.load(os.path.join(args.yardstick, "heldout.npz"))
meta = json.load(open(os.path.join(args.yardstick, "heldout_meta.json")))
de = np.load(os.path.join(args.yardstick, "err.npz"))["a5_de"]


def warm(m):
    w = [float(x) for x in str(m.get("WB_RGGBLevels", "1 1 1 1")).split()]
    return w[0] / w[3] < 0.9


rng = np.random.default_rng(7)
order = rng.permutation(len(de))
q25, q45, q65, q85 = np.percentile(de, [25, 45, 65, 85])
# the held-out shoots are few (a tenth), so the other sets may share a shoot with the main sample, never a picture or one taken within five minutes of it
picked, per_shoot = [], collections.Counter()
taken = [meta[r["heldout"]] for r in json.load(open(args.not_of))] if args.not_of else []


def when(m):
    return dt.datetime.strptime(m.get("DateTimeOriginal", "1900:01:01 00:00:00")[:19], "%Y:%m:%d %H:%M:%S").timestamp()


plans = dict(
    sample=(
        ("miss-warm", 8, lambda i: de[i] > q85 and warm(meta[i])),
        ("miss", 12, lambda i: de[i] > q85 and not warm(meta[i])),
        ("middle", 8, lambda i: q45 < de[i] < q65),
        ("good", 8, lambda i: de[i] < q25),
    ),
    dev=(
        ("miss-warm", 5, lambda i: de[i] > q85 and warm(meta[i])),
        ("miss", 7, lambda i: de[i] > q85 and not warm(meta[i])),
        ("middle", 6, lambda i: q45 < de[i] < q65),
        ("good", 6, lambda i: de[i] < q25),
    ),
    random=(("random", 40, lambda i: True),),
)
for group, n, want in plans[args.set]:
    got = 0
    for i in order:
        if got == n:
            break
        near = any(abs(when(meta[i]) - when(t)) < 300 for t in taken)
        most = 1 if args.set == "sample" else 4
        if (
            per_shoot[meta[i]["shoot"]] < most
            and not near
            and want(i)
            and os.path.exists(meta[i]["raw"])
            and os.path.exists(meta[i]["final"])
        ):
            per_shoot[meta[i]["shoot"]] += 1
            taken.append(meta[i])
            picked.append((int(i), group))
            got += 1
os.makedirs(args.out, exist_ok=True)
ex = D.exif_of([meta[i]["raw"] for i, _ in picked])


def fit_long(a, side):
    k = side / max(a.shape[:2])
    return cv2.resize(a, (round(a.shape[1] * k), round(a.shape[0] * k)), interpolation=cv2.INTER_AREA) if k < 1 else a


u8 = lambda rgb: np.clip(rgb[..., ::-1] * 255 + 0.5, 0, 255).astype(np.uint8)
records = []
for n, (i, group) in enumerate(picked):
    m, pid = meta[i], f"p{n:02d}"
    d = os.path.join(args.out, pid)
    if not os.path.exists(os.path.join(d, "final.png")):
        os.makedirs(d, exist_ok=True)
        st = pipeline.State("adjust-exp", pid, dict(id=pid, variants=[]), dict(path=m["raw"]), lambda *_: None)
        # the half size develop with the 'best' preset's tone (lr_neutral_thumbs.fast_neutral): at 1024 px it is the same picture, several times sooner
        half = develop.develop(m["raw"], half=True, ev="auto", tone="match", denoise="off", lens="auto", recover="auto")
        st.rgb = fit_long(half, 2048).astype(np.float32)
        neutral = u8(st.rgb)
        pipeline.run_look(st, dict(variant="auto5"))
        assert st.rec["look"]["applied"] and st.rec["look"]["clip"], st.rec["look"]
        auto5 = u8(st.rgb)
        row = rows[m["id"]]
        o = ex.get(m["raw"], {}).get("Orientation", 1)
        fin = fit_long(cv2.imread(m["final"], cv2.IMREAD_REDUCED_COLOR_4), 1024)
        for name, pic in (("auto5", auto5), ("neutral", neutral)):
            aligned, _ = LRR.to_final(D.unorient(pic, o), row, o, fin)
            cv2.imwrite(os.path.join(d, name + ".png"), aligned)
        cv2.imwrite(os.path.join(d, "final.png"), fin)
        json.dump(
            look.faces(cv2.imread(os.path.join(d, "auto5.png"))),
            open(os.path.join(d, "faces.json"), "w"),
            default=float,
        )
    records.append(
        dict(
            pid=pid,
            group=group,
            heldout=i,
            catalogue=m["id"],
            shoot=m["shoot"],
            warm=warm(m),
            yardstick_a5=float(de[i]),
        )
    )
    print(pid, group, round(float(de[i]), 1), flush=True)
    json.dump(records, open(os.path.join(args.out, "sample.json"), "w"), indent=1)
