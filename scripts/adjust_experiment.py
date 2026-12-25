"""Can a language model choose the correction (adjust.py)? Measured against the person's own finals on a fixed held-out sample. PRIVATE pictures: keep --data outside the repository.

  1. python scripts/adjust_data.py --live <checkout> --yardstick <out/consistency_20261224> --out <data>/pictures
  2. python scripts/adjust_experiment.py serve --data <data>          (the MCP tools, adjust_mcp.py, on 127.0.0.1:8391)
  3. <strata-agent python> scripts/adjust_runs.py --data <data> --arms global-low,once-low,global-medium,local-low
  4. python scripts/adjust_experiment.py fit --data <data> --live <checkout> --yardstick <out/consistency_20261224>   (the ceilings: best three sliders, best 3D LUT, a small image-adaptive LUT model)
  5. python scripts/adjust_experiment.py score --data <data>          (scores.json and the tables)
  6. python scripts/adjust_experiment.py sheet --data <data> --arm global-low

Errors are mean dE2000 to the person's final at 128 x 128 with a 1 px blur, as the 2026-12-24 consistency check measured."""

import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "src"), HERE]
import adjust_mcp as AM

from stratastills import adjust


def load(data, pid, name, side=None):
    a = cv2.imread(os.path.join(data, "pictures", pid, name + ".png"))
    if side:
        a = cv2.resize(a, (side, side), interpolation=cv2.INTER_AREA)
    return a[..., ::-1].astype(np.float32) / 255


def lab(rgb):
    return cv2.GaussianBlur(cv2.cvtColor(np.float32(rgb), cv2.COLOR_RGB2LAB), (0, 0), 1.0)


def de2000(x, f):
    L1, a1, b1 = [f[..., i].astype(np.float64) for i in range(3)]
    L2, a2, b2 = [x[..., i].astype(np.float64) for i in range(3)]
    Cm = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    G = 0.5 * (1 - np.sqrt(Cm**7 / (Cm**7 + 25**7)))
    a1, a2 = (1 + G) * a1, (1 + G) * a2
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    h1, h2 = np.degrees(np.arctan2(b1, a1)) % 360, np.degrees(np.arctan2(b2, a2)) % 360
    dL, dC = L2 - L1, C2 - C1
    dh = h2 - h1
    dh = np.where(C1 * C2 == 0, 0, dh - 360 * (dh > 180) + 360 * (dh < -180))
    dH = 2 * np.sqrt(C1 * C2) * np.sin(np.radians(dh / 2))
    Lm, Cp, hs = (L1 + L2) / 2, (C1 + C2) / 2, h1 + h2
    hm = np.where(np.abs(h1 - h2) <= 180, hs / 2, np.where(hs < 360, (hs + 360) / 2, (hs - 360) / 2))
    hm = np.where(C1 * C2 == 0, hs, hm)
    T = (
        1
        - 0.17 * np.cos(np.radians(hm - 30))
        + 0.24 * np.cos(np.radians(2 * hm))
        + 0.32 * np.cos(np.radians(3 * hm + 6))
        - 0.2 * np.cos(np.radians(4 * hm - 63))
    )
    RC = 2 * np.sqrt(Cp**7 / (Cp**7 + 25**7))
    RT = -np.sin(np.radians(60 * np.exp(-(((hm - 275) / 25) ** 2)))) * RC
    SL = 1 + 0.015 * (Lm - 50) ** 2 / np.sqrt(20 + (Lm - 50) ** 2)
    SC, SH = 1 + 0.045 * Cp, 1 + 0.015 * Cp * T
    return float(np.sqrt((dL / SL) ** 2 + (dC / SC) ** 2 + (dH / SH) ** 2 + RT * (dC / SC) * (dH / SH)).mean())


def error(rgb, fin):
    sq = lambda a: (
        np.uint8(np.clip(cv2.resize(a, (128, 128), interpolation=cv2.INTER_AREA) * 255 + 0.5, 0, 255)).astype(
            np.float32
        )
        / 255
    )
    return de2000(lab(sq(rgb)), lab(sq(fin)))


def best_sliders(base, fin):
    from scipy.optimize import minimize

    b, f = (cv2.resize(a, (128, 128), interpolation=cv2.INTER_AREA) for a in (base, fin))
    lim = np.array([adjust.LIMITS[k] for k in AM.KEYS])
    loss = lambda p: error(adjust.apply(b, *np.clip(p, -lim, lim)), f)
    start = np.zeros(3)
    r = minimize(
        loss,
        start,
        method="Nelder-Mead",
        options=dict(initial_simplex=np.vstack([start, start + np.eye(3) * 0.4]), xatol=0.01, fatol=0.002, maxiter=400),
    )
    return np.clip(r.x, -lim, lim)


# ---- LUTs: torch on the CPU (the card is strata-models') ----
def torch_bits():
    import torch

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    N = 17
    g = torch.linspace(0, 1, N)
    identity = torch.stack(torch.meshgrid(g, g, g, indexing="ij")[::-1])  # (3 [r,g,b], B, G, R)

    def apply(lut, x):  # lut (n,3,N,N,N), x (n,h,w,3) rgb
        grid = x[:, None] * 2 - 1
        return torch.nn.functional.grid_sample(lut, grid, align_corners=True)[:, :, 0].permute(0, 2, 3, 1)

    M = torch.tensor(
        [[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]]
    ) / torch.tensor([[0.95047], [1.0], [1.08883]])

    def tolab(x):
        x = x.clamp(1e-4, 1)
        lin = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
        t = lin @ M.T
        f = torch.where(t > 0.008856, t.clamp(min=0.008856) ** (1 / 3), 7.787 * t + 16 / 116)
        return torch.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)

    def loss(out, fin):
        a, b = tolab(out), tolab(fin)
        w = 1 / (1 + 0.045 * torch.hypot(b[..., 1], b[..., 2]))
        d = a - b
        return torch.sqrt(d[..., 0] ** 2 + (w * d[..., 1]) ** 2 + (w * d[..., 2]) ** 2 + 1).mean((1, 2))

    def smooth(res):  # second differences of the residual along each axis
        return sum((res.diff(n=2, dim=d) ** 2).mean() for d in (-1, -2, -3))

    return torch, apply, identity, loss, smooth


def best_lut(base, fin):
    torch, apply, identity, loss, smooth = torch_bits()
    x, f = (torch.from_numpy(cv2.resize(a, (192, 192), interpolation=cv2.INTER_AREA))[None] for a in (base, fin))
    res = torch.zeros(1, *identity.shape, requires_grad=True)
    opt = torch.optim.Adam([res], lr=0.02)
    for it in range(250):
        for group in opt.param_groups:
            group["lr"] = 0.02 * (1 - it / 260)
        total = loss(apply(identity + res, x), f).sum() + 300 * smooth(res) + 0.5 * (res**2).mean()
        opt.zero_grad()
        total.backward()
        opt.step()
    return (identity + res).detach()


def lut_on(lut, rgb):
    torch, apply, *_ = torch_bits()
    return apply(lut, torch.from_numpy(np.float32(rgb))[None])[0].numpy().clip(0, 1)


def adaptive(data, live, pids, sample, yardstick=None):
    """A basis-LUT model (8 LUTs, their weights from the shot features and a small copy of our neutral) trained on the 128 px neutral/final pairs of every shoot the
    look trains on, applied to the sample (all held-out shoots) from the neutral render."""
    import lr_dataset as D
    import lr_look as K

    torch, apply, identity, loss, smooth = torch_bits()
    D.OUT = os.path.join(live, "candidates", "personal")
    K._flagged_mask = lambda paths: np.zeros(len(paths), bool)
    rows, X, names, Y, idx, G = K.load()
    row_of = {int(i): r for r, i in enumerate(idx)}
    z = [np.load(f) for f in sorted(glob.glob(os.path.join(D.OUT, "nthumbs", "t*.npz")))]
    neu, fin, ids = (np.concatenate([a[k] for a in z]) for k in ("neu", "fin", "idx"))
    keep = [k for k, i in enumerate(ids) if int(i) in row_of and not K.test_shoot(G[row_of[int(i)]])]
    mu, sd = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-6
    feats = lambda rs: np.nan_to_num((X[rs] - mu) / sd).clip(-5, 5).astype(np.float32)
    small = lambda a: cv2.resize(a, (64, 64), interpolation=cv2.INTER_AREA)
    xs = torch.from_numpy(np.stack([small(neu[k][..., ::-1].astype(np.float32) / 255) for k in keep]))
    ys = torch.from_numpy(np.stack([small(fin[k][..., ::-1].astype(np.float32) / 255) for k in keep]))
    tiny = lambda x: torch.nn.functional.adaptive_avg_pool2d(x.permute(0, 3, 1, 2), 8).flatten(1) - 0.45
    F = torch.cat([torch.from_numpy(feats([row_of[int(ids[k])] for k in keep])), tiny(xs)], 1)
    torch.manual_seed(1)
    K_ = 8
    net = torch.nn.Sequential(
        torch.nn.Linear(F.shape[1], 128),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.3),
        torch.nn.Linear(128, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, K_),
    )
    basis = torch.nn.Parameter(torch.randn(K_, *identity.shape) * 0.01)
    shared = torch.nn.Parameter(torch.zeros_like(identity))
    opt = torch.optim.AdamW(
        [dict(params=net.parameters(), lr=1e-3, weight_decay=0.05), dict(params=[basis, shared], lr=4e-3)]
    )
    epochs = 25
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [2e-3, 8e-3], total_steps=epochs * ((len(keep) + 63) // 64))
    make = lambda f: identity + shared + torch.einsum("nk,kcxyz->ncxyz", net(f), basis)
    for ep in range(epochs):
        tot = 0.0
        for b in torch.randperm(len(keep)).split(64):
            l = loss(apply(make(F[b]), xs[b]), ys[b]).mean()
            (l + 20 * (smooth(basis) + smooth(shared))).backward()
            opt.step()
            sch.step()
            opt.zero_grad()
            tot += float(l.detach()) * len(b)
        print("adaptive epoch", ep, round(tot / len(keep), 3), flush=True)
    net.eval()
    out = {}
    by_cat = {r["pid"]: r["catalogue"] for r in sample}
    for pid in pids:
        x = load(data, pid, "neutral")
        t = torch.from_numpy(small(x))[None]
        with torch.no_grad():
            lut = make(torch.cat([torch.from_numpy(feats([row_of[by_cat[pid]]])), tiny(t)], 1))
        out[pid] = error(lut_on(lut, x), load(data, pid, "final"))
    if yardstick:  # the sample was picked by auto5's error, which flatters anything else: the same model on 1,200 held-out pictures taken at random
        h = np.load(os.path.join(yardstick, "heldout.npz"))
        sel = np.load(os.path.join(yardstick, "sel.npy"))
        hn, ha, hf, hi = (h[k][sel] for k in ("neu", "a5", "fin", "ids"))
        rgb = lambda a: a[..., ::-1].astype(np.float32) / 255
        res = []
        for n_, a_, f_, i in zip(hn, ha, hf, hi):
            x = rgb(n_)
            t = torch.from_numpy(small(x).copy())[None]
            with torch.no_grad():
                lut = make(torch.cat([torch.from_numpy(feats([row_of[int(i)]])), tiny(t)], 1))
            res.append((error(rgb(a_), rgb(f_)), error(lut_on(lut, x), rgb(f_))))
        res = np.array(res)
        summary = dict(
            n=len(res),
            auto5=[float(np.median(res[:, 0])), float(res[:, 0].mean())],
            adaptive_lut=[float(np.median(res[:, 1])), float(res[:, 1].mean())],
            better=float((res[:, 1] < res[:, 0] - 0.5).mean()),
            worse=float((res[:, 1] > res[:, 0] + 0.5).mean()),
        )
        json.dump(summary, open(os.path.join(data, "unselected.json"), "w"), indent=1)
        print("unselected", summary, flush=True)
    return out, len(keep)


def fit(args):
    sample = json.load(open(os.path.join(args.data, "pictures", "sample.json")))
    pids = [r["pid"] for r in sample]
    path = os.path.join(args.data, "fit.json")
    out = json.load(open(path))["pictures"] if os.path.exists(path) else {}
    save = lambda n=None: json.dump(dict(trained_on=n, pictures=out), open(path, "w"), indent=1)
    for pid in pids:
        if pid in out:
            continue
        a5, neu, fin = (load(args.data, pid, n) for n in ("auto5", "neutral", "final"))
        p = best_sliders(a5, fin)
        out[pid] = dict(
            auto5=error(a5, fin),
            neutral=error(neu, fin),
            sliders=error(adjust.apply(a5, *p), fin),
            sliders_values=[round(float(v), 3) for v in p],
            lut_auto5=error(lut_on(best_lut(a5, fin), a5), fin),
            lut_neutral=error(lut_on(best_lut(neu, fin), neu), fin),
        )
        print(pid, {k: round(v, 2) for k, v in out[pid].items() if not isinstance(v, list)}, flush=True)
        save()
    model, n = adaptive(args.data, args.live, pids, sample, args.yardstick)
    for pid in pids:
        out[pid]["adaptive_lut"] = model[pid]
    save(n)


def choices(data):
    """{(pid, arm): the settings of the run's last finish, else of its last apply} and its counts of looks."""
    calls = [json.loads(x) for x in open(os.path.join(data, "calls.jsonl"))]
    runs = [json.loads(x) for x in open(os.path.join(data, "runs.jsonl"))]
    got = {}
    for r in runs:
        mine = [c for c in calls if c["pid"] == r["pid"] and c["arm"] == r["arm"]]
        if not mine:
            continue
        last = ([c for c in mine if c["tool"] == "finish"] or mine)[-1]
        got[r["pid"], r["arm"]] = dict(
            settings=last["settings"],
            looks=sum(c["tool"] == "apply" for c in mine),
            finished=last["tool"] == "finish",
            seconds=r["seconds"],
            run=r["run"],
            status=r["status"],
        )
    return got


def chosen_picture(data, pid, settings):
    faces = json.load(open(os.path.join(data, "pictures", pid, "faces.json")))
    return AM.render(load(data, pid, "auto5"), settings, faces)


def score(args):
    sample = json.load(open(os.path.join(args.data, "pictures", "sample.json")))
    fitted = json.load(open(os.path.join(args.data, "fit.json")))["pictures"]
    got = {
        k: v for k, v in choices(args.data).items() if k[1].split("-")[0] not in ("pre", "neut")
    }  # before-look arms: adjust_prelook.py score
    arms = sorted({a for _, a in got})
    for (pid, arm), c in got.items():
        c["de"] = error(chosen_picture(args.data, pid, c["settings"]), load(args.data, pid, "final"))
    json.dump({f"{p}|{a}": c for (p, a), c in got.items()}, open(os.path.join(args.data, "scores.json"), "w"), indent=1)
    groups = dict(
        all=lambda r: True,
        misses=lambda r: r["group"].startswith("miss"),
        warm_misses=lambda r: r["group"] == "miss-warm",
        middle=lambda r: r["group"] == "middle",
        good=lambda r: r["group"] == "good",
    )
    for name, want in groups.items():
        pids = [r["pid"] for r in sample if want(r)]
        print(f"\n## {name} (n={len(pids)}): median / mean dE2000 to the person's final")
        for k in ("auto5", "sliders", "lut_auto5", "neutral", "lut_neutral", "adaptive_lut"):
            v = [fitted[p][k] for p in pids]
            print(f"  {k:16s} {np.median(v):5.2f} / {np.mean(v):5.2f}")
        for arm in arms:
            have = [p for p in pids if (p, arm) in got]
            if not have:
                continue
            v = np.array([got[p, arm]["de"] for p in have])
            a = np.array([fitted[p]["auto5"] for p in have])
            lut = np.array([fitted[p]["lut_auto5"] for p in have])
            print(
                f"  {arm:16s} {np.median(v):5.2f} / {np.mean(v):5.2f}  (n={len(v)}, auto5 on these {np.median(a):.2f} / {a.mean():.2f}) better>0.5 {int((v < a - 0.5).sum())}, worse>0.5 {int((v > a + 0.5).sum())}, "
                f"untouched {sum(not any(got[p, arm]['settings'].get(k) for k in AM.KEYS) and not got[p, arm]['settings'].get('local') for p in have)}, beyond LUT ceiling {int((v < lut - 0.1).sum())}, "
                f"looks {np.mean([got[p, arm]['looks'] for p in have]):.1f}, seconds {np.median([got[p, arm]['seconds'] for p in have]):.0f}"
            )


def sheet(args):
    sample = {r["pid"]: r for r in json.load(open(os.path.join(args.data, "pictures", "sample.json")))}
    fitted = json.load(open(os.path.join(args.data, "fit.json")))["pictures"]
    s = json.load(open(os.path.join(args.data, "scores.json")))
    arms = args.arm.split(",")
    have = [p for p in sample if all(f"{p}|{a}" in s for a in arms)]
    gain = sorted(have, key=lambda p: fitted[p]["auto5"] - s[f"{p}|{arms[0]}"]["de"], reverse=True)
    good = [p for p in gain if sample[p]["group"] == "good"]
    ends = gain[:5] + gain[-5:]
    good = [p for p in good if p not in ends]
    pick = (
        [("best", p) for p in gain[:5]]
        + [("worst", p) for p in gain[-5:]]
        + [("already good", p) for p in good[:2] + good[-2:]]
    )

    def cell(rgb, text):
        a = np.uint8(rgb[..., ::-1] * 255 + 0.5)
        h, w = a.shape[:2]
        k = min(480 / w, 360 / h)
        a = cv2.resize(a, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
        c = np.full((390, 484, 3), 32, np.uint8)
        c[: a.shape[0], 2 : 2 + a.shape[1]] = a
        cv2.putText(c, text, (6, 381), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        return c

    lines = []
    for why, p in pick:
        row = [cell(load(args.data, p, "auto5"), f"{p} {why}: auto5 {fitted[p]['auto5']:.1f}")]
        for arm in arms:
            c = s[f"{p}|{arm}"]
            st = c["settings"]
            row.append(
                cell(
                    chosen_picture(args.data, p, st),
                    f"Sonnet {arm} {c['de']:.1f} ({st['brightness']:+.1f} {st['warmth']:+.1f} {st['tint']:+.1f}{' +local' if st.get('local') else ''})",
                )
            )
        row.append(cell(load(args.data, p, "final"), f"yours (best sliders {fitted[p]['sliders']:.1f})"))
        lines.append(np.hstack(row))
    out = os.path.join(args.data, "contact_sheet.jpg")
    cv2.imwrite(out, np.vstack(lines), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["serve", "fit", "score", "sheet"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--live")
    ap.add_argument("--yardstick")
    ap.add_argument("--arm", default="global-low")
    ap.add_argument("--port", type=int, default=8391)
    args = ap.parse_args()
    if args.step == "serve":
        import uvicorn

        app = AM.build_app(os.path.join(args.data, "pictures"), os.path.join(args.data, "calls.jsonl"))
        uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    else:
        dict(fit=fit, score=score, sheet=sheet)[args.step](args)


if __name__ == "__main__":
    main()
