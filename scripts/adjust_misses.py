"""Why do the automatic pictures miss? Held-out shoots only. PRIVATE: everything written under --data or --sheets is the person's own pictures.

python scripts/adjust_misses.py measure --data <data> --live <checkout> --yardstick <out/consistency_20261224> --model <lutnet name>
    per held-out picture: errors of auto5 and the model, how the person's final differs from each, what can be seen beforehand; then the distribution, the noise floor,
    the direction of the misses, the groups and how well each group can be told apart without the final
python scripts/adjust_misses.py sheets --data <data> --sheets <folder>      (the worst 100 by auto5: camera / auto5 / model / final, with an index page)"""

import argparse
import datetime as dt
import html
import json
import os
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "src"), HERE]
import adjust_experiment as E
import adjust_lutnet as N


def stats(bgr):
    lab = cv2.cvtColor(np.float32(bgr) / 255, cv2.COLOR_BGR2LAB)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    return dict(
        L=float(np.median(L)),
        lo=float(np.percentile(L, 5)),
        hi=float(np.percentile(L, 95)),
        C=float(np.hypot(a, b).mean()),
        a=float(a.mean()),
        b=float(b.mean()),
    )


def predict(args, z, x):
    import torch

    d, norm = N.data_of(args)
    saved = torch.load(os.path.join(args.data, "lutnet", args.model + ".pt"), map_location="cpu")
    model = N.Model(saved["cfg"], x.shape[1])
    model.net.load_state_dict(saved["state"])
    t = N.tensors(z, "", torch.device("cpu"))
    return N.outputs(model, t, torch.from_numpy(norm(x)), torch.device("cpu"))


def when(m):
    try:
        return dt.datetime.strptime(m["DateTimeOriginal"][:19], "%Y:%m:%d %H:%M:%S").timestamp()
    except (KeyError, ValueError):
        return None


def measure(args):
    import lr_dataset as D
    import lr_look as K

    D.OUT = os.path.join(args.live, "candidates", "personal")
    K._flagged_mask = lambda paths: np.zeros(len(paths), bool)
    rows, X, names, Y, idx, G = K.load()
    row_of = {int(i): r for r, i in enumerate(idx)}
    z = np.load(os.path.join(args.yardstick, "heldout.npz"))
    meta = json.load(open(os.path.join(args.yardstick, "heldout_meta.json")))
    z = {k: z[k] for k in ("cam", "neu", "a5", "fin", "ids")}
    n = len(meta)
    x = X[[row_of[int(i)] for i in z["ids"]]]
    out = os.path.join(args.data, "misses")
    lut = predict(args, z, x)
    np.save(os.path.join(out, "lut.npy"), lut)
    de = dict(auto5=N.de_all(z["a5"], z["fin"]), lut=N.de_all(lut, z["fin"]))
    S = {
        k: [stats(p) for p in v]
        for k, v in (("auto5", z["a5"]), ("lut", lut), ("fin", z["fin"]), ("neu", z["neu"]), ("cam", z["cam"]))
    }
    recs = []
    for i, m in enumerate(meta):
        cat = rows[int(z["ids"][i])]
        wb = [float(v) for v in str(m.get("WB_RGGBLevels", "1 1 1 1")).split()]
        fin, neu = z["fin"][i], z["neu"][i]
        edges = lambda a: cv2.Canny(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), 60, 140).astype(np.float32)
        align = float(
            np.corrcoef(
                cv2.GaussianBlur(edges(fin), (0, 0), 3).ravel(), cv2.GaussianBlur(edges(neu), (0, 0), 3).ravel()
            )[0, 1]
        )
        faults = []
        if S["fin"][i]["C"] < 4:
            faults.append("black and white")
        if "Look" in cat or str(cat.get("ConvertToGrayscale")) == "True":
            faults.append("creative preset")
        if not align > 0.25:
            faults.append("framing differs")
        recs.append(
            dict(
                i=i,
                shoot=m["shoot"],
                de_auto5=float(de["auto5"][i]),
                de_lut=float(de["lut"][i]),
                faults=faults,
                local=any(
                    k in cat
                    for k in (
                        "GradientBasedCorrections",
                        "PaintBasedCorrections",
                        "MaskGroupBasedCorrections",
                        "CircularGradientBasedCorrections",
                    )
                ),
                vignette=float(str(cat.get("PostCropVignetteAmount", 0)).replace("+", "")),
                ev=m.get("LightValue"),
                iso=m.get("ISO") or 0,
                tungsten=wb[0] / wb[3] < 0.9,
                flash=bool(int(m.get("Flash") or 0) & 1),
                faces=float(x[i][names.index("faces")]) if "faces" in names else None,
                hour=int(m["DateTimeOriginal"][11:13]) if m.get("DateTimeOriginal") else None,
                **{f"{k}_{s}": v[i][s] for k, v in S.items() for s in v[i]},
            )
        )
    json.dump(dict(names=names, records=recs, lutmodel=args.model), open(os.path.join(out, "records.json"), "w"))
    np.save(os.path.join(out, "x.npy"), x)
    report(args, recs, x, z, meta)


def distribution(v):
    v = np.sort(v)
    total = v.sum()
    out = [
        f"mean {v.mean():.2f}, median {np.median(v):.2f}, p75 {np.percentile(v, 75):.2f}, p90 {np.percentile(v, 90):.2f}, p95 {np.percentile(v, 95):.2f}"
    ]
    out.append(
        "  above: "
        + ", ".join(
            f"{t}: {np.mean(v > t):.0%} of pictures, {v[v > t].sum() / total:.0%} of total error"
            for t in (6, 8, 10, 15)
        )
    )
    out.append(
        "  mean without the worst "
        + ", ".join(f"{p}%: {v[: int(len(v) * (1 - p / 100))].mean():.2f}" for p in (5, 10, 15))
    )
    med = np.median(v)
    out.append(
        "  mean if every picture above T were brought to the median: "
        + ", ".join(f"T={t}: {np.where(v > t, med, v).mean():.2f}" for t in (8, 10, 15))
    )
    return "\n".join(out)


def quick_lut(base, fin):
    """E.best_lut at 128 px and fewer steps: hundreds are fitted here, on a busy machine."""
    torch, apply, identity, loss, smooth = E.torch_bits()
    torch.set_num_threads(1)
    x, f = torch.from_numpy(base)[None], torch.from_numpy(fin)[None]
    res = torch.zeros(1, *identity.shape, requires_grad=True)
    opt = torch.optim.Adam([res], lr=0.03)
    for _ in range(120):
        total = loss(apply(identity + res, x), f).sum() + 300 * smooth(res) + 0.5 * (res**2).mean()
        opt.zero_grad()
        total.backward()
        opt.step()
    return (identity + res).detach()


def neighbours(z, meta):
    order = sorted(range(len(meta)), key=lambda i: (meta[i]["shoot"], when(meta[i]) or 0))
    pairs = []
    for i, j in zip(order, order[1:]):
        a, b = meta[i], meta[j]
        if a["shoot"] != b["shoot"] or when(a) is None or when(b) is None or abs(when(a) - when(b)) > 60:
            continue
        if any(a.get(k) != b.get(k) for k in ("ISO", "FNumber", "ExposureTime", "Model")):
            continue
        if N.de_all(z["neu"][i : i + 1], z["neu"][j : j + 1])[0] < 8:
            pairs.append((i, j))
    pairs = [pairs[k] for k in np.random.default_rng(2).permutation(len(pairs))[:60]]
    return pairs


def noise_floor(z, meta, recs):
    """Neighbours within a minute in the same shoot, taken with the same settings and looking alike as raws: what was done to one, done to the other."""
    pairs = neighbours(z, meta)
    small = lambda a: cv2.resize(a, (128, 128)).astype(np.float32)[..., ::-1] / 255
    own, theirs, finals, raws = [], [], [], []
    for i, j in pairs:
        for p, q in ((i, j), (j, i)):
            lp = quick_lut(small(z["neu"][p]), small(z["fin"][p]))
            lq = quick_lut(small(z["neu"][q]), small(z["fin"][q]))
            own.append(E.error(E.lut_on(lp, small(z["neu"][p])), small(z["fin"][p])))
            theirs.append(E.error(E.lut_on(lq, small(z["neu"][p])), small(z["fin"][p])))
        finals.append(N.de_all(z["fin"][i : i + 1], z["fin"][j : j + 1])[0])
        raws.append(N.de_all(z["neu"][i : i + 1], z["neu"][j : j + 1])[0])
    own, theirs = np.array(own), np.array(theirs)
    model = np.array([recs[p]["de_auto5"] for ij in pairs for p in ij])
    return (
        f"noise floor, {len(pairs)} neighbour pairs (same shoot and settings, under 60 s, raws alike: median dE {np.median(raws):.1f}):\n"
        f"  the two finals differ by median {np.median(finals):.2f} (p90 {np.percentile(finals, 90):.2f}); this includes the change of framing and content\n"
        f"  applying to a picture the LUT that reproduces its neighbour's edit: median {np.median(theirs):.2f}, mean {theirs.mean():.2f}, p90 {np.percentile(theirs, 90):.2f}, above 10: {np.mean(theirs > 10):.0%}; its own fitted LUT: median {np.median(own):.2f}\n"
        f"  auto5 on the same pictures: median {np.median(model):.2f}, mean {model.mean():.2f}, p90 {np.percentile(model, 90):.2f}, above 10: {np.mean(model > 10):.0%}"
    )


def direction(r, k):
    """How the person's final differs from the model's picture: in lightness, warmth and colour."""
    dL, db, dC = r["fin_L"] - r[f"{k}_L"], r["fin_b"] - r[f"{k}_b"], r["fin_C"] - r[f"{k}_C"]
    return dict(darker=dL < -5, brighter=dL > 5, warmer=db > 3, cooler=db < -3, richer=dC > 3, plainer=dC < -3)


def groups_needed(r):
    d = direction(r, "auto5")
    g = [
        name
        for name, key in (
            ("too bright", "darker"),
            ("too dark", "brighter"),
            ("too cool", "warmer"),
            ("too warm", "cooler"),
            ("too flat", "richer"),
            ("too strong", "plainer"),
        )
        if d[key]
    ]
    if abs(r["fin_a"] - r["auto5_a"]) > 2.5:
        g.append("tint")
    if abs((r["fin_hi"] - r["fin_lo"]) - (r["auto5_hi"] - r["auto5_lo"])) > 10:
        g.append("contrast")
    return g or ["local or subtle"]


VISIBLE = dict(
    tungsten=lambda r: r["tungsten"],
    low_light=lambda r: r["ev"] is not None and r["ev"] < 7,
    night=lambda r: r["hour"] is not None and (r["hour"] >= 19 or r["hour"] < 6) and (r["ev"] or 9) < 8,
    faces=lambda r: (r["faces"] or 0) > 0,
    stage_colour=lambda r: r["cam_C"] > 25 and (r["ev"] or 99) < 9,
    backlit=lambda r: r["cam_hi"] > 90 and r["cam_L"] < 35,
    flash=lambda r: r["flash"],
    bright_day=lambda r: r["ev"] is not None and r["ev"] >= 12,
)


def recognisable(x, extra, y, shoot):
    """AUC of telling a group from what is known before editing (shot features and the pictures' own statistics), seven folds by shoot."""
    import xgboost as xgb

    F = np.hstack([x, extra]).astype(np.float32)
    u = np.unique(shoot)
    fold_of = dict(zip(np.random.default_rng(0).permutation(u), np.arange(len(u)) % 7))
    f = np.array([fold_of[s] for s in shoot])
    score = np.zeros(len(y))
    for k in range(7):
        m = xgb.XGBClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.3,
            tree_method="hist",
            n_jobs=2,
        )
        m.fit(F[f != k], y[f != k])
        score[f == k] = m.predict_proba(F[f == k])[:, 1]
    order = np.argsort(score)
    rank = np.empty(len(y))
    rank[order] = np.arange(1, len(y) + 1)
    pos = y.sum()
    return float((rank[y == 1].sum() - pos * (pos + 1) / 2) / (pos * (len(y) - pos)))


def wrong_pairs(meta):
    """Finals whose capture time is not the raw's (whole-hour clock shifts allowed): a final named like another camera's raw."""
    out = subprocess.run(
        ["exiftool", "-j", "-DateTimeOriginal", "-@", "-"],
        input="\n".join(m["final"] for m in meta),
        capture_output=True,
        text=True,
    ).stdout
    taken = {d["SourceFile"]: d.get("DateTimeOriginal") for d in json.loads(out)}
    bad = set()
    for i, m in enumerate(meta):
        a, b = taken.get(m["final"]), m.get("DateTimeOriginal")
        if a and b:
            d = abs(when(dict(DateTimeOriginal=a)) - when(m))
            if d > 2 and not (d <= 14 * 3600 and min(d % 3600, 3600 - d % 3600) <= 2):
                bad.add(i)
    return bad


def report(args, recs, x, z, meta):
    for i in wrong_pairs(meta):
        if "wrong pairing" not in recs[i]["faults"]:
            recs[i]["faults"].append("wrong pairing")
    a, l = (np.array([r[k] for r in recs]) for k in ("de_auto5", "de_lut"))
    n = len(recs)
    lines = [
        f"held-out pictures: {n}, shoots: {len({r['shoot'] for r in recs})}",
        "auto5: " + distribution(a),
        "LUT model: " + distribution(l),
    ]
    for t in (8, 10):
        both = np.mean((a > t) & (l > t))
        lines.append(
            f"misses above {t}: auto5 {np.mean(a > t):.1%}, model {np.mean(l > t):.1%}, both {both:.1%} (chance if unrelated {np.mean(a > t) * np.mean(l > t):.1%}); rank correlation of the errors {np.corrcoef(a.argsort().argsort(), l.argsort().argsort())[0, 1]:.2f}"
        )
    top = np.argsort(a)[::-1]
    shoots = {}
    for i in top[: n // 10]:
        shoots[recs[i]["shoot"]] = shoots.get(recs[i]["shoot"], 0) + 1
    lines.append(
        f"the worst tenth of auto5 comes from {len(shoots)} shoots; the five with most hold {sum(sorted(shoots.values())[::-1][:5]) / (n // 10):.0%} of it"
    )
    floor = os.path.join(args.data, "misses", "floor.txt")
    if not (os.path.exists(floor) and os.path.getsize(floor)):
        found = noise_floor(z, meta, recs)
        open(floor, "w").write(found)
    lines.append(open(floor).read())
    print("\n".join(lines), flush=True)
    clean = [r for r in recs if not r["faults"]]
    for key, k, T in (("auto5", "auto5", 10), ("LUT model", "lut", 10)):
        miss = [r for r in clean if r[f"de_{k}"] > T]
        rest = [r for r in clean if r[f"de_{k}"] <= T]
        lines.append(
            f"\ndirection, {key}, misses above {T} (n={len(miss)}) against the rest (n={len(rest)}): share where the final is ... than the model's"
        )
        for d in ("darker", "brighter", "warmer", "cooler", "richer", "plainer"):
            lines.append(
                f"  {d:9s} {np.mean([direction(r, k)[d] for r in miss]):5.0%}  {np.mean([direction(r, k)[d] for r in rest]):5.0%}"
            )
        kept = lambda r: (
            (direction(r, k)["darker"] or direction(r, k)["warmer"] or direction(r, k)["richer"])
            and not (direction(r, k)["brighter"] or direction(r, k)["cooler"] or direction(r, k)["plainer"])
        )
        under = lambda r: (
            (direction(r, k)["brighter"] or direction(r, k)["cooler"] or direction(r, k)["plainer"])
            and not (direction(r, k)["darker"] or direction(r, k)["warmer"] or direction(r, k)["richer"])
        )
        for label, f in (
            ("mood kept (only darker/warmer/richer)", kept),
            ("we under-corrected (only brighter/cooler/plainer)", under),
        ):
            lines.append(
                f"  {label}: misses {np.mean([f(r) for r in miss]):.0%}, rest {np.mean([f(r) for r in rest]):.0%}"
            )
    lines.append("\ndata faults: share of all pictures / of auto5 misses above 10")
    for f in ("wrong pairing", "black and white", "creative preset", "framing differs"):
        lines.append(
            f"  {f}: {np.mean([f in r['faults'] for r in recs]):.1%} / {np.mean([f in r['faults'] for r in recs if r['de_auto5'] > 10]):.1%}"
        )
    lines.append(
        f"  local masks: {np.mean([r['local'] for r in recs]):.1%} / {np.mean([r['local'] for r in recs if r['de_auto5'] > 10]):.1%}"
    )
    miss = np.array([r["de_auto5"] > 10 for r in recs])
    shoot = np.array([r["shoot"] for r in recs])
    extra = np.array(
        [
            [r[f"{k}_{s}"] for k in ("cam", "neu", "auto5") for s in ("L", "lo", "hi", "C", "a", "b")]
            + [r["ev"] or 0, r["iso"], r["tungsten"], r["flash"], r["hour"] or 0]
            for r in recs
        ],
        float,
    )
    lines.append(
        f"\nrecognising a miss (auto5 above 10) beforehand: AUC {recognisable(x, extra, miss.astype(int), shoot):.2f}"
    )
    lines.append(
        "\ncorrection needed (not exclusive): share of all / of misses above 10 / AUC of recognising it beforehand / cross with what is visible"
    )
    need = [groups_needed(r) for r in recs]
    for g in (
        "too bright",
        "too dark",
        "too warm",
        "too cool",
        "too flat",
        "too strong",
        "tint",
        "contrast",
        "local or subtle",
    ):
        y = np.array([g in gs for gs in need], int)
        cross = ", ".join(
            f"{v} {np.mean([g in need[i] for i, r in enumerate(recs) if miss[i] and f(r)]):.0%}"
            for v, f in VISIBLE.items()
            if sum(miss[i] and f(r) for i, r in enumerate(recs)) >= 15
        )
        lines.append(
            f"  {g:16s} {y.mean():5.0%} {y[miss].mean():5.0%}  AUC {recognisable(x, extra, y, shoot):.2f} | among misses, by visible group: {cross}"
        )
    lines.append(
        "\nvisible groups: pictures / mean auto5 / mean model / share above 10 (auto5) / share of all the misses"
    )
    for v, f in VISIBLE.items():
        m = np.array([f(r) for r in recs])
        if m.sum():
            lines.append(
                f"  {v:13s} {m.sum():5d}  {a[m].mean():5.2f}  {l[m].mean():5.2f}  {np.mean(a[m] > 10):4.0%}  {(miss & m).sum() / miss.sum():4.0%}"
            )
    text = "\n".join(lines)
    open(os.path.join(args.data, "misses", "report.txt"), "w").write(text + "\n")
    print(text, flush=True)


def again(args):
    """The report from the saved measurements."""
    data = json.load(open(os.path.join(args.data, "misses", "records.json")))
    meta = json.load(open(os.path.join(args.yardstick, "heldout_meta.json")))
    z = np.load(os.path.join(args.yardstick, "heldout.npz"))
    z = {k: z[k] for k in ("neu", "a5", "fin")}
    report(args, data["records"], np.load(os.path.join(args.data, "misses", "x.npy")), z, meta)


PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>The 100 worst misses</title>
<style>body{background:#111;color:#ddd;font:15px/1.4 system-ui,sans-serif;margin:0;padding:8px}img{width:100%;height:auto;display:block}.p{border-top:1px solid #333;padding:8px 0;max-width:1200px}.c{display:grid;grid-template-columns:repeat(4,1fr);gap:4px}
@media(max-width:700px){.c{grid-template-columns:repeat(2,1fr)}}figure{margin:0}figcaption{font-size:12px;color:#aaa}button{font:inherit;min-width:88px;min-height:44px;margin:6px 8px 0 0;border:1px solid #555;border-radius:6px;background:#222;color:#ddd}
button.on[data-v=good]{background:#2e7d32;border-color:#2e7d32;color:#fff}button.on[data-v=bad]{background:#b3261e;border-color:#b3261e;color:#fff}#bar{position:sticky;top:0;background:#111;padding:6px 0;z-index:1}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #444;padding:3px}</style>
"""
# the marks are kept by the app's report flags (PUT /api/report-flags/<report>/<pic>). The server takes only its own two report names, so they sit in the neutral report's
# file under "misses-<catalogue index>": that report's page counts only its own pictures, and nothing that trains a model reads the flags.
SCRIPT = """<script>(()=>{const API=location.pathname.split('/report/')[0]+'/api/report-flags/neutral';let F={};
const say=t=>document.getElementById('msg').textContent=t;
const paint=()=>{let g=0,b=0;document.querySelectorAll('.p').forEach(p=>{const r=(F[p.dataset.pic]||{}).rating||'';g+=r==='good';b+=r==='bad';p.querySelectorAll('button').forEach(x=>{x.classList.toggle('on',x.dataset.v===r);x.setAttribute('aria-pressed',x.dataset.v===r)})});
document.getElementById('n').textContent=(g+b)+' of '+document.querySelectorAll('.p').length+' marked ('+g+' good, '+b+' bad)'};
document.addEventListener('click',async e=>{const x=e.target.closest('button[data-v]');if(!x)return;const p=x.closest('.p').dataset.pic,now=(F[p]||{}).rating||'',rating=now===x.dataset.v?'':x.dataset.v;
const was=F[p];if(rating)F[p]={rating:rating};else delete F[p];paint();
try{const r=await fetch(API+'/'+p,{method:'PUT',keepalive:true,headers:{'Content-Type':'application/json'},body:JSON.stringify({flag:true,rating:rating,reasons:[],note:'',status:'open'})});if(!r.ok)throw 0;say('')}catch(err){if(was)F[p]=was;else delete F[p];paint();say(' - NOT SAVED: reload and sign in again')}});
fetch(API).then(r=>{if(!r.ok)throw 0;return r.json()}).then(j=>{F=j;paint()}).catch(()=>say(' - marks could not be read'))})()</script>"""


def sheets(args):
    z = np.load(os.path.join(args.yardstick, "heldout.npz"))
    meta = json.load(open(os.path.join(args.yardstick, "heldout_meta.json")))
    z = {k: z[k] for k in ("cam", "a5", "fin", "ids")}
    base = os.path.join(args.data, "misses")
    data = json.load(open(os.path.join(base, "records.json")))
    recs, lut = data["records"], np.load(os.path.join(base, "lut.npy"))
    worst = sorted(range(len(recs)), key=lambda i: -recs[i]["de_auto5"])[:100]
    os.makedirs(args.sheets, exist_ok=True)
    reasons = os.path.join(base, "reasons.html")  # the reasons judged by eye, when written
    page = [
        PAGE,
        "<h1>The 100 worst misses</h1><p>The held-out pictures auto5 misses most: camera, auto5, the LUT model, yours. Numbers are dE2000 to yours; b/w/t are the brightness, warmth and tint that would bring auto5 closest. Tap Good or Bad to mark a picture; tap it again to clear.</p>",
    ]
    if os.path.exists(reasons):
        page.append("<details><summary>Why, as judged by eye</summary>" + open(reasons).read() + "</details>")
    page.append("<div id=bar><b id=n></b><span id=msg></span></div>")
    for rank, i in enumerate(worst, 1):
        r, m = recs[i], meta[i]
        size = cv2.imread(m["final"], cv2.IMREAD_REDUCED_COLOR_8)
        aspect = size.shape[1] / size.shape[0] if size is not None else 1.5
        w, h = (400, int(400 / aspect)) if aspect >= 1 else (int(400 * aspect), 400)
        small = lambda a: a.astype(np.float32)[..., ::-1] / 255
        p = E.best_sliders(small(z["a5"][i]), small(z["fin"][i]))
        cells = []
        for k, (pic, text) in enumerate(
            (
                (z["cam"][i], "camera"),
                (z["a5"][i], f"auto5 {r['de_auto5']:.1f}"),
                (lut[i], f"model {r['de_lut']:.1f}"),
                (z["fin"][i], f"yours b{p[0]:+.1f} w{p[1]:+.1f} t{p[2]:+.1f}"),
            )
        ):
            name = f"m{rank:03d}_{k}.jpg"
            cv2.imwrite(
                os.path.join(args.sheets, name),
                cv2.resize(pic, (w, h), interpolation=cv2.INTER_CUBIC),
                [cv2.IMWRITE_JPEG_QUALITY, 88],
            )
            cells.append(
                f"<figure><a href={name}><img loading=lazy width={w} height={h} src={name}></a><figcaption>{html.escape(text)}</figcaption></figure>"
            )
        key = f"misses-{int(z['ids'][i])}"
        page.append(
            f"<section class=p data-pic='{key}'><b>#{rank}</b><div class=c>{''.join(cells)}</div><button data-v=good>Good</button><button data-v=bad>Bad</button></section>"
        )
    open(os.path.join(args.sheets, "index.html"), "w").write("\n".join(page + [SCRIPT]))
    print(args.sheets)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["measure", "report", "sheets"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--live")
    ap.add_argument("--yardstick")
    ap.add_argument("--model", default="convnext")
    ap.add_argument("--sheets")
    args = ap.parse_args()
    dict(measure=measure, report=again, sheets=sheets)[args.step](args)


if __name__ == "__main__":
    main()
