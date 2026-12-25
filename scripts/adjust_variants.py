"""Other ways of asking the model for the correction (follows scripts/adjust_experiment.py): what it is shown, what it is told and which controls it has. PRIVATE pictures.

  python scripts/adjust_variants.py build --data <root>     (<root>/pictures, <root>/dev, <root>/random, each made by adjust_data.py; <root>/lutnet/train.npz for the examples)
  python scripts/adjust_variants.py serve --data <root>     (MCP on 127.0.0.1:8393)
  <strata-agent python> scripts/adjust_runs.py --data <root>/dev --arms vplain-low,vstats-low,... --port 8393
  python scripts/adjust_variants.py score --data <root>     (every set and arm, and Sonnet's settings multiplied)

Tune on dev; the sample and the random set only confirm."""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "src"), HERE]
import adjust_experiment as E
import adjust_mcp as AM
import adjust_runs_text as TXT

from stratastills import adjust

SETS = ("sample", "dev", "random")
MORE = ("contrast", "shadows", "highlights", "saturation")
VARIANTS = ("vplain", "vstats", "vfew", "vtaste", "vgrid", "vrich", "vbest")
# vbest combines what helped most on dev
BEST_OF = ("few", "rich")  # chosen on dev; stats hurt, taste and the grid did nothing

TASTE = """What this photographer's finished pictures are like, from many of them: bright and open, with the subject (faces above all) clearly lit even when the room or the sky is not; shadows lifted enough to read but blacks kept solid; punchy, saturated colour, especially reds, blues and greens; clean whites; skies kept deep and detailed rather than pale. They do not neutralise the light of a place: lamp-lit and stage pictures stay warm and coloured. Their typical finished picture, on a 0..100 lightness scale, has its darkest 5 % at about 13, its middle at about 51, its brightest 5 % at about 84, and a mean chroma of about 17."""


def folder(root, name):
    return root if name == "sample" else os.path.join(root, name)


def records(root, name):
    return json.load(open(os.path.join(folder(root, name), "pictures", "sample.json")))


def stats(rgb):
    lab = cv2.cvtColor(np.float32(rgb), cv2.COLOR_RGB2LAB)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    h = np.histogram(L, bins=10, range=(0, 100))[0] / L.size
    return (
        f"Measured on the picture: lightness (0..100) 5th percentile {np.percentile(L, 5):.0f}, median {np.median(L):.0f}, 95th {np.percentile(L, 95):.0f}; "
        f"clipped to black {np.mean(rgb.max(2) < 0.02):.1%}, to white {np.mean(rgb.min(2) > 0.98):.1%}; mean a* {a.mean():+.1f} (green-magenta), b* {b.mean():+.1f} (blue-yellow), "
        f"chroma {np.hypot(a, b).mean():.1f}; histogram of lightness in tenths, dark to light: {' '.join(f'{x:.0%}' for x in h)}."
    )


def rich(rgb, s):
    """The three controls, then contrast, shadows, highlights and saturation (each -1..1)."""
    out = adjust.apply(rgb, *(s.get(k, 0.0) for k in AM.KEYS))
    if s.get("shadows") or s.get("highlights"):
        lum = cv2.GaussianBlur(out @ np.float32([0.2126, 0.7152, 0.0722]), (0, 0), max(out.shape[:2]) / 200)[..., None]
        out = out + s.get("shadows", 0) * 0.25 * (1 - AM._smooth((lum - 0.05) / 0.55)) * (1 - out) * np.minimum(
            out * 8, 1
        )
        out = out + s.get("highlights", 0) * 0.2 * AM._smooth((lum - 0.4) / 0.5) * out * np.minimum((1 - out) * 8, 1)
    if s.get("contrast"):
        x = np.clip(out, 0, 1)
        curve = x * x * (3 - 2 * x)
        out = x + s["contrast"] * 0.6 * (curve - x)
    if s.get("saturation"):
        grey = (out @ np.float32([0.2126, 0.7152, 0.0722]))[..., None]
        out = grey + (out - grey) * (1 + 0.5 * s["saturation"])
    return np.float32(np.clip(out, 0, 1))


def u8(rgb):
    return np.uint8(np.clip(rgb[..., ::-1] * 255 + 0.5, 0, 255))


def fit_box(a, w, h):
    k = min(w / a.shape[1], h / a.shape[0])
    a = cv2.resize(a, (int(a.shape[1] * k), int(a.shape[0] * k)), interpolation=cv2.INTER_AREA)
    c = np.zeros((h, w, 3), np.uint8)
    c[(h - a.shape[0]) // 2 :][: a.shape[0], (w - a.shape[1]) // 2 :][:, : a.shape[1]] = a
    return c


def label(a, text):
    cv2.putText(a, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(a, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return a


def examples(train, norm, x, aspect):
    """The four training pictures most like this one by shot features, one per shoot: the automatic edit beside the person's own."""
    near = np.argsort(((train["n"] - norm(x[None])[0]) ** 2).sum(1))
    seen, rows = set(), []
    for i in near:
        if train["shoot"][i] in seen:
            continue
        seen.add(train["shoot"][i])
        w, h = (320, 214) if aspect >= 1 else (214, 320)
        pair = [cv2.resize(train[k][i], (w, h), interpolation=cv2.INTER_CUBIC) for k in ("a5", "fin")]
        rows.append(
            np.hstack(
                [
                    label(pair[0], f"example {len(rows) + 1}: automatic"),
                    np.zeros((h, 8, 3), np.uint8),
                    label(pair[1], "theirs"),
                ]
            )
        )
        if len(rows) == 4:
            return np.vstack([np.vstack([r, np.zeros((8, r.shape[1], 3), np.uint8)]) for r in rows])


def grid(rgb):
    h, w = rgb.shape[:2]
    k = 420 / max(h, w)
    small = cv2.resize(rgb, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
    rows = []
    for br in (0.5, 0.0, -0.5):
        cells = [
            label(u8(adjust.apply(small, br, wm, 0)), f"brightness {br:+} warmth {wm:+}") for wm in (-0.35, 0.0, 0.35)
        ]
        rows.append(np.hstack([np.hstack([c, np.zeros((c.shape[0], 6, 3), np.uint8)]) for c in cells]))
    return np.vstack([np.vstack([r, np.zeros((6, r.shape[1], 3), np.uint8)]) for r in rows])


def parts(variant):
    return set(BEST_OF) if variant == "vbest" else {variant[1:]}


def build(args):
    z = np.load(os.path.join(args.data, "lutnet", "train.npz"))
    mu, sd = np.nanmean(z["x"], 0), np.nanstd(z["x"], 0) + 1e-6
    norm = lambda x: np.nan_to_num((x - mu) / sd).clip(-5, 5)
    train = dict(n=norm(z["x"]), shoot=z["shoot"], a5=z["a5"], fin=z["fin"])
    for name in SETS:
        spec = {}
        for r in records(args.data, name):
            d = os.path.join(folder(args.data, name), "pictures", r["pid"])
            auto = E.load(folder(args.data, name), r["pid"], "auto5")
            x = np.load(os.path.join(d, "x.npy"))
            cv2.imwrite(os.path.join(d, "v_auto.jpg"), u8(auto), [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(
                os.path.join(d, "v_few.jpg"),
                examples(train, norm, x, auto.shape[1] / auto.shape[0]),
                [cv2.IMWRITE_JPEG_QUALITY, 92],
            )
            cv2.imwrite(os.path.join(d, "v_grid.jpg"), grid(auto), [cv2.IMWRITE_JPEG_QUALITY, 92])
            for v in VARIANTS:
                p = parts(v)
                system = (
                    TXT.COMMON
                    + ("\n" + TASTE if "taste" in p else "")
                    + (TXT.RICH if "rich" in p else "")
                    + TXT.END["iterate"]
                )
                message, images = "Here is the automatic edit (all settings 0). Finish it.", ["v_auto.jpg"]
                if "stats" in p:
                    message += "\n" + stats(auto)
                if "few" in p:
                    images.append("v_few.jpg")
                    message += "\nThe second picture shows four of their other pictures most like this one: the automatic edit (left) and what they made of it (right). Note how they differ, and do the same kind of thing where it applies."
                if "grid" in p:
                    images.append("v_grid.jpg")
                    message += "\nThe second picture shows the first with nine settings. Choose the best of them (the middle one is unchanged), then refine it with `apply`."
                spec.setdefault(v, {})[r["pid"]] = dict(
                    system=system, message=message, images=images, url=f"{name}/{r['pid']}/{v}-low"
                )
        json.dump(spec, open(os.path.join(folder(args.data, name), "variants.json"), "w"))
        print(name, len(records(args.data, name)), flush=True)


def build_app(root):
    from fastapi import FastAPI
    from strata_python.mcp import McpServer, tool_err

    app = FastAPI()

    def add(name, pid, variant):
        data = folder(root, name)
        more = "rich" in parts(variant)
        base = E.load(data, pid, "auto5")
        server = McpServer(name="strata-stills-variants", version="1")
        schema = AM.schema(False)
        if more:
            for k in MORE:
                schema["properties"][k] = dict(type="number", minimum=-1, maximum=1)

        def handler(tool):
            def run(args):
                try:
                    settings = {k: AM._limit(args, k) for k in AM.KEYS}
                    if more:
                        settings.update({k: min(max(float(args.get(k, 0) or 0), -1.0), 1.0) for k in MORE})
                except (ValueError, TypeError) as e:
                    return tool_err(f"Bad settings: {e}")
                with AM._write, open(os.path.join(data, "calls.jsonl"), "a") as f:
                    f.write(
                        json.dumps(dict(pid=pid, arm=f"{variant}-low", tool=tool, settings=settings, at=time.time()))
                        + "\n"
                    )
                if tool == "finish":
                    return dict(content=[dict(type="text", text="Recorded. Now call Complete.")], isError=False)
                pic = rich(base, settings)
                text = f"auto5 with {json.dumps(settings)}:"
                if "stats" in parts(variant):
                    text += "\n" + stats(pic)
                return dict(content=[dict(type="text", text=text), AM.jpeg_block(u8(pic))], isError=False)

            return run

        server.register_tool(
            "apply",
            "Render the untouched automatic picture with these settings and return it. Settings replace the previous ones.",
            schema,
            handler("apply"),
        )
        server.register_tool("finish", "Record your final settings.", schema, handler("finish"))
        server.mount(app, path=f"/{name}/{pid}/{variant}-low")

    for name in SETS:
        for r in records(root, name):
            for v in VARIANTS:
                add(name, r["pid"], v)
    return app


def score(args):
    out = {}
    for name in SETS:
        data = folder(args.data, name)
        if not os.path.exists(os.path.join(data, "runs.jsonl")):
            continue
        rec = records(args.data, name)
        got = {
            k: v for k, v in E.choices(data).items() if k[1].split("-")[0] not in ("pre", "neut", "local", "boldlocal")
        }
        arms = sorted({a for _, a in got})
        pics = {r["pid"]: (E.load(data, r["pid"], "auto5"), E.load(data, r["pid"], "final"), r["group"]) for r in rec}
        a5 = {p: E.error(a, f) for p, (a, f, _) in pics.items()}
        print(
            f"\n## {name} (n={len(rec)}); auto5 mean {np.mean(list(a5.values())):.2f} median {np.median(list(a5.values())):.2f}"
        )
        for arm in arms:
            have = [p for p in pics if (p, arm) in got]
            res = {}
            for k in (1, 1.5, 2, 3, 5):
                v = []
                for p in have:
                    s = {
                        key: float(np.clip(k * x, -1, 1)) if key != "brightness" else float(np.clip(k * x, -2, 2))
                        for key, x in got[p, arm]["settings"].items()
                        if key != "local"
                    }
                    v.append(E.error(rich(pics[p][0], s), pics[p][1]))
                res[k] = np.array(v)
            base = np.array([a5[p] for p in have])
            v = res[1]
            good = np.array([pics[p][2] == "good" for p in have])
            out[f"{name}|{arm}"] = dict(
                n=len(have),
                mean=float(v.mean()),
                median=float(np.median(v)),
                auto5=float(base.mean()),
                per_picture={p: float(x) for p, x in zip(have, v)},
                times={str(k): float(r.mean()) for k, r in res.items()},
            )
            print(
                f"  {arm:18s} {v.mean():5.2f} / {np.median(v):5.2f} (n={len(have)}, auto5 {base.mean():.2f}) better {int((v < base - 0.5).sum())} worse {int((v > base + 0.5).sum())} good-worse {int((v[good] > base[good] + 0.5).sum())}/{int(good.sum())}"
                f" | settings x1.5 {res[1.5].mean():.2f}, x2 {res[2].mean():.2f}, x3 {res[3].mean():.2f}, x5 {res[5].mean():.2f}"
            )
    json.dump(out, open(os.path.join(args.data, "variants_scores.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["build", "serve", "score"])
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    if args.step == "serve":
        import uvicorn

        uvicorn.run(build_app(args.data), host="127.0.0.1", port=8393, log_level="warning")
    else:
        dict(build=build, score=score)[args.step](args)


if __name__ == "__main__":
    main()
