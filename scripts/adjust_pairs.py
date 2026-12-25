"""Raw/final pairs that are not the same picture, over the whole catalogue (training shoots included). The pairing files are only read; an exclusion list is written.

python scripts/adjust_pairs.py measure --live <checkout> --data <data>   capture times of both files, and how well their structure matches after a small alignment
python scripts/adjust_pairs.py write --data <data>                        <data>/pairs/exclude.json: {catalogue index: reason}"""

import argparse
import datetime as dt
import glob
import json
import os
import subprocess

import cv2
import numpy as np


def times(paths):
    out = {}
    for s in range(0, len(paths), 500):
        got = subprocess.run(
            ["exiftool", "-fast2", "-j", "-DateTimeOriginal", "-@", "-"],
            input="\n".join(paths[s : s + 500]),
            capture_output=True,
            text=True,
        ).stdout
        out.update({d["SourceFile"]: d.get("DateTimeOriginal") for d in json.loads(got or "[]")})
        print("times", s + 500, len(paths), flush=True)
    return out


def apart(a, b):
    """Seconds between two EXIF times that a clock set to another time zone would not explain."""
    try:
        d = abs(
            (
                dt.datetime.strptime(a[:19], "%Y:%m:%d %H:%M:%S") - dt.datetime.strptime(b[:19], "%Y:%m:%d %H:%M:%S")
            ).total_seconds()
        )
    except (TypeError, ValueError):
        return None
    return 0.0 if d <= 2 or (d <= 14 * 3600 and min(d % 3600, 3600 - d % 3600) <= 2) else d


def edges(a):
    g = cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.2)
    e = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return e / (cv2.GaussianBlur(e, (0, 0), 8) + 4)


def match(neu, fin):
    """(upright, turned): the best correlation of the final's middle (at a few sizes) anywhere over the neutral's structure, as it is and turned or mirrored any other way."""
    base = cv2.copyMakeBorder(edges(neu), 8, 8, 8, 8, cv2.BORDER_CONSTANT)
    f = edges(fin)
    found = []
    for way, turned in enumerate(np.rot90(g, k) for g in (f, f[:, ::-1]) for k in range(4)):
        best = -1.0
        for scale in (0.8, 0.9, 1.0, 1.1, 1.25):
            t = cv2.resize(np.ascontiguousarray(turned), None, fx=scale, fy=scale)
            m = max(0, (t.shape[0] - 96) // 2)
            t = t[m : t.shape[0] - m, m : t.shape[1] - m] if m else t[8:-8, 8:-8]
            best = max(best, float(cv2.matchTemplate(base, t, cv2.TM_CCOEFF_NORMED).max()))
        found.append(best)
    return found[0], max(found[1:])


def reason(r):
    """Why a pair should not be used, or None. A few seconds apart with the same picture in both is a neighbouring frame: kept."""
    if r["apart"] and (r["apart"] > 60 or r["score"] < 0.6):
        return "another photo (capture times apart)"
    if r["turned"] > max(0.5, r["score"] + 0.2):
        return "turned or mirrored"
    return None


def measure(args):
    personal = os.path.join(args.live, "candidates", "personal")
    # nthumbs' idx counts the rows lr_dataset.load_catalogue keeps
    cat = [
        r for r in json.load(open(os.path.join(personal, "catalogue.json"))) if "error" not in r and "Exposure2012" in r
    ]
    z = [np.load(f) for f in sorted(glob.glob(os.path.join(personal, "nthumbs", "t*.npz")))]
    neu, fin, ids = (np.concatenate([a[k] for a in z]) for k in ("neu", "fin", "idx"))
    os.makedirs(os.path.join(args.data, "pairs"), exist_ok=True)
    scores = {int(i): match(n, f) for i, n, f in zip(ids, neu, fin)}
    np.savez(os.path.join(args.data, "pairs", "thumbs.npz"), neu=neu, fin=fin, ids=ids)
    print("matched", len(scores), flush=True)
    taken = times([cat[i][k] for i in scores for k in ("final", "raw")])
    rows = {
        i: dict(
            score=s,
            turned=u,
            apart=apart(taken.get(cat[i]["final"]), taken.get(cat[i]["raw"])),
            shoot=os.path.dirname(cat[i]["final"]),
        )
        for i, (s, u) in scores.items()
    }
    json.dump(rows, open(os.path.join(args.data, "pairs", "measured.json"), "w"))
    s = np.array([r["score"] for r in rows.values()])
    late = np.array([bool(r["apart"]) for r in rows.values()])
    print(
        f"{len(rows)} pairs, times apart {late.sum()}, without a time {sum(r['apart'] is None for r in rows.values())}"
    )
    for t in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4):
        print(f"score below {t}: {np.sum(s < t)} ({np.sum((s < t) & late)} of them with times apart)")
    print(
        "scores where the times disagree: percentiles 10/50/90",
        np.percentile(s[late], [10, 50, 90]) if late.any() else None,
    )
    print("scores where they agree: percentiles 0.5/1/5/50", np.percentile(s[~late], [0.5, 1, 5, 50]))


def write(args):
    rows = json.load(open(os.path.join(args.data, "pairs", "measured.json")))
    out = {i: reason(r) for i, r in rows.items() if reason(r)}
    json.dump(out, open(os.path.join(args.data, "pairs", "exclude.json"), "w"), indent=0)
    for why in sorted(set(out.values())):
        print(why, sum(v == why for v in out.values()))
    print(len(out), "excluded of", len(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["measure", "write"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--live")
    args = ap.parse_args()
    dict(measure=measure, write=write)[args.step](args)


if __name__ == "__main__":
    main()
