"""The same controls used BEFORE the look: brighten, warm or tint our neutral picture, then apply auto5 on top. Can that neutralise a picture so that the look lands?
Follows scripts/adjust_experiment.py (same pictures, same scoring). PRIVATE pictures.

  python scripts/adjust_prelook.py cache --data <data>    (each picture's shot features from its raw, as the pipeline computes them; needs strata-models for CLIP)
  python scripts/adjust_prelook.py fit --data <data>      (the best three controls before the look, fitted to the final: the ceiling)
  python scripts/adjust_prelook.py serve --data <data>    (MCP on 127.0.0.1:8392: /<pid>/pre-low shows each try with the look on it, /<pid>/neut-low one blind answer)
  <strata-agent python> scripts/adjust_runs.py --data <data> --arms pre-low,neut-low --port 8392
  python scripts/adjust_prelook.py score --data <data>"""

import argparse
import json
import os
import sys
import threading
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "src"), HERE]
import adjust_experiment as E
import adjust_mcp as AM

from stratastills import adjust, look

_cache = {}
_lock = threading.Lock()


def inputs(data, pid):
    """(our neutral on the person's crop as uint8 BGR, features, faces, predictions)."""
    with _lock:
        if (data, pid) not in _cache:
            d = os.path.join(data, "pictures", pid)
            neu = cv2.imread(os.path.join(d, "neutral.png"))
            x = np.load(os.path.join(d, "x.npy"))
            fl = json.load(open(os.path.join(d, "faces.json")))
            _cache[data, pid] = (neu, x, fl, look.predictions(x, fl, look.bundle()))
        return _cache[data, pid]


def looked(data, pid, settings, side=None):
    """auto5 applied to the corrected neutral, as float RGB."""
    neu, x, fl, preds = inputs(data, pid)
    if side:
        k = side / max(neu.shape[:2])
        neu = cv2.resize(neu, (round(neu.shape[1] * k), round(neu.shape[0] * k)), interpolation=cv2.INTER_AREA)
    rgb = adjust.apply(neu[..., ::-1].astype(np.float32) / 255, *(settings[k] for k in AM.KEYS))
    bgr = np.ascontiguousarray(np.uint8(np.clip(rgb[..., ::-1] * 255 + 0.5, 0, 255)))
    out, _ = look.render("auto5", bgr, x, fl, look.bundle(), preds=preds, gpu=False)
    return out[..., ::-1].astype(np.float32) / 255


def sample(data):
    return json.load(open(os.path.join(data, "pictures", "sample.json")))


def cache(args):
    meta = json.load(open(os.path.join(args.yardstick, "heldout_meta.json")))
    for r in sample(args.data):
        raw = meta[r["heldout"]]["raw"]
        pv = look.preview(raw)
        ex, full = look.exif(raw)
        emb = look.clip_embedding(pv)
        assert emb is not None, "strata-models is not answering"
        np.save(
            os.path.join(args.data, "pictures", r["pid"], "x.npy"), look.feature_row(pv, ex, full, emb, look.bundle())
        )
        print(r["pid"], flush=True)


def fit(args):
    from scipy.optimize import minimize

    path = os.path.join(args.data, "fit_pre.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    lim = np.array([adjust.LIMITS[k] for k in AM.KEYS])
    for r in sample(args.data):
        pid = r["pid"]
        if pid in out:
            continue
        fin = E.load(args.data, pid, "final")
        clip = lambda p: dict(zip(AM.KEYS, np.clip(p, -lim, lim)))
        loss = lambda p: E.error(looked(args.data, pid, clip(p), 384), fin)
        start = np.zeros(3)
        got = minimize(
            loss,
            start,
            method="Nelder-Mead",
            options=dict(
                initial_simplex=np.vstack([start, start + np.eye(3) * 0.6]), xatol=0.03, fatol=0.01, maxiter=120
            ),
        )
        best = {k: round(float(v), 3) for k, v in clip(got.x).items()}
        out[pid] = dict(
            zero=E.error(looked(args.data, pid, clip(start)), fin),
            best=E.error(looked(args.data, pid, best), fin),
            values=best,
        )
        print(pid, out[pid], flush=True)
        json.dump(out, open(path, "w"), indent=1)


def build_app(data):
    from fastapi import FastAPI
    from strata_python.mcp import McpServer, tool_err

    app = FastAPI()

    def add(pid, arm):
        server = McpServer(name="strata-stills-prelook", version="1")

        def handler(tool):
            def run(args):
                try:
                    settings = {k: AM._limit(args, k) for k in AM.KEYS}
                    pic = looked(data, pid, settings) if tool == "apply" else None
                except (ValueError, TypeError) as e:
                    return tool_err(f"Bad settings: {e}")
                with AM._write, open(os.path.join(data, "calls.jsonl"), "a") as f:
                    f.write(json.dumps(dict(pid=pid, arm=arm, tool=tool, settings=settings, at=time.time())) + "\n")
                if pic is None:
                    return dict(content=[dict(type="text", text="Recorded. Now call Complete.")], isError=False)
                bgr = np.uint8(np.clip(pic[..., ::-1] * 255 + 0.5, 0, 255))
                return dict(
                    content=[
                        dict(
                            type="text", text=f"The automatic edit of the picture corrected by {json.dumps(settings)}:"
                        ),
                        AM.jpeg_block(bgr),
                    ],
                    isError=False,
                )

            return run

        if arm.startswith("pre"):
            server.register_tool(
                "apply",
                "Correct the input with these settings, run the automatic edit on it and return the result. Settings replace the previous ones.",
                AM.schema(False),
                handler("apply"),
            )
        server.register_tool("finish", "Record your final settings.", AM.schema(False), handler("finish"))
        server.mount(app, path=f"/{pid}/{arm}")

    for r in sample(data):
        d = os.path.join(data, "pictures", r["pid"])
        bgr = np.uint8(np.clip(looked(data, r["pid"], dict.fromkeys(AM.KEYS, 0.0))[..., ::-1] * 255 + 0.5, 0, 255))
        cv2.imwrite(os.path.join(d, "looked.png"), bgr)
        for arm in ("pre-low", "neut-low"):
            add(r["pid"], arm)
    return app


def score(args):
    ceil = json.load(open(os.path.join(args.data, "fit_pre.json")))
    after = json.load(open(os.path.join(args.data, "fit.json")))["pictures"]
    got = E.choices(args.data)
    arms = ("pre-low", "neut-low")
    de = {
        (p, a): E.error(looked(args.data, p, got[p, a]["settings"]), E.load(args.data, p, "final"))
        for p in ceil
        for a in arms
        if (p, a) in got
    }
    groups = dict(
        all=lambda r: True,
        misses=lambda r: r["group"].startswith("miss"),
        warm_misses=lambda r: r["group"] == "miss-warm",
        good=lambda r: r["group"] == "good",
    )
    for name, want in groups.items():
        pids = [r["pid"] for r in sample(args.data) if want(r)]
        print(f"\n## {name} (n={len(pids)}): mean / median dE2000")
        base = np.array([ceil[p]["zero"] for p in pids])
        for label, v in (
            ("auto5 (pipeline render)", [after[p]["auto5"] for p in pids]),
            ("look on neutral, no controls", base),
            ("best controls BEFORE look", [ceil[p]["best"] for p in pids]),
            ("best controls AFTER look", [after[p]["sliders"] for p in pids]),
        ):
            print(f"  {label:30s} {np.mean(v):5.2f} / {np.median(v):5.2f}")
        for a in arms:
            v = np.array([de[p, a] for p in pids if (p, a) in de])
            b = np.array([ceil[p]["zero"] for p in pids if (p, a) in de])
            mag = {
                k: round(float(np.mean([abs(got[p, a]["settings"][k]) for p in pids if (p, a) in de])), 2)
                for k in AM.KEYS
            }
            print(
                f"  Sonnet {a:23s} {v.mean():5.2f} / {np.median(v):5.2f}  n={len(v)} better>0.5 {int((v < b - 0.5).sum())} worse>0.5 {int((v > b + 0.5).sum())} |settings| {mag}"
            )
    print(
        "\n|best before-look settings| mean",
        {k: round(float(np.mean([abs(c["values"][k]) for c in ceil.values()])), 2) for k in AM.KEYS},
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["cache", "fit", "serve", "score"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--yardstick")
    args = ap.parse_args()
    if args.step == "serve":
        import uvicorn

        uvicorn.run(build_app(args.data), host="127.0.0.1", port=8392, log_level="warning")
    else:
        dict(cache=cache, fit=fit, score=score)[args.step](args)


if __name__ == "__main__":
    main()
