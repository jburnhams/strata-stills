"""The real auto5 beside the best LUT + face arm, full size, on random held-out pictures: a blind left / right page. PRIVATE pictures.

  python scripts/adjust_facepage.py --data <data> --yardstick <out/consistency_20261224> --live <checkout> --app <checkout of branch claude/lut-look-auto8> --out <folder>

Needs adjust_face.py (lutnet/face_eval.npz, skin_target.pkl), the private bundle with lut-net.pt (<data>/bundle) and the strata-models service (faces). The marks are
report flags "facecmp-<catalogue index>": rating good = left, bad = right, medium = same. Which side is which is in <data>/misses/facecmp.json, not on the page."""

import argparse
import importlib
import json
import os
import pickle
import sys

import cv2
import numpy as np

# a dropped connection leaves a lazy picture broken for good: ask again, a few times, and whenever the phone comes back
RETRY = """<script>(()=>{const again=i=>{const n=(+i.dataset.n||0)+1;if(n>8)return;i.dataset.n=n;setTimeout(()=>{i.src=i.getAttribute('src').split('?')[0]+'?r='+n},1000*n)};
const broken=i=>i.complete&&!i.naturalWidth;document.addEventListener('error',e=>{if(e.target.tagName==='IMG')again(e.target)},true);
const sweep=()=>document.querySelectorAll('.p img').forEach(i=>{if(broken(i)){i.dataset.n=0;again(i)}});addEventListener('load',sweep);addEventListener('online',sweep);
document.addEventListener('visibilitychange',()=>{if(!document.hidden)sweep()})})()</script>"""
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument(
    "--largest",
    action="store_true",
    help="the short second page: unshown scenes where the two differ most, and the clear pairs of the first left unvoted",
)
ap.add_argument("--clear", type=float, default=4.0, help="mean Lab difference from which a pair is clearly different")
for a in ("data", "yardstick", "live", "app", "out"):
    ap.add_argument("--" + a, required=True)
args = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(args.app, "src"), HERE]
# auto8 lives in the app checkout: loaded first, as the other experiment scripts put this checkout's src in front
importlib.import_module("stratastills.look")
from adjust_misses import PAGE, SCRIPT
from adjust_wb import scenes

from stratastills import develop, look
from stratastills.look import apply as A
from stratastills.look import face_first as FF

z = np.load(os.path.join(args.yardstick, "heldout.npz"))
ids, emb = z["ids"], z["emb"]
meta = json.load(open(os.path.join(args.yardstick, "heldout_meta.json")))
X = np.load(os.path.join(args.data, "misses", "x.npy"))
ev = np.load(os.path.join(args.data, "lutnet", "face_eval.npz"))
best = str(ev["best"])
tuned = pickle.load(open(os.path.join(args.data, "lutnet", "skin_target.pkl"), "rb"))
b = look.Bundle(os.path.join(args.data, "bundle"))

of = scenes(range(len(meta)), meta, emb)
rng = np.random.default_rng(22 if args.largest else 21)
keep, faced, tung = ev["keep"], ev["faced"], ev["tungsten"]
seen, picked, carried = set(), [], {}
name, prefix = ("facecmp2", "g") if args.largest else ("facecmp", "f")
if args.largest:
    # ranked by how far the LUT picture is from auto5 on the 128 px copies, never by the person's edit
    lut = np.load(os.path.join(args.data, "misses", "lut.npy"))
    a5 = z["a5"]
    lab = lambda a: cv2.cvtColor(np.float32(a) / 255, cv2.COLOR_BGR2LAB)
    size = {int(k): float(np.linalg.norm(lab(a5[k]) - lab(lut[k]), axis=2).mean()) for k in keep}
    first = json.load(open(os.path.join(args.data, "misses", "facecmp.json")))
    marks = json.load(open(os.path.join(args.data, "misses", "marks.json")))
    seen = {of[p["i"]] for p in first["pictures"]}
    for p in first["pictures"]:
        if f"facecmp-{p['catalogue']}" not in marks and p["apart"] >= args.clear:
            carried[p["i"]] = p
            picked.append((p["i"], p["group"]))
    groups = (
        ("tungsten face", faced & tung, 4),
        ("face", faced & ~tung, 4),
        ("tungsten no face", ~faced & tung, 3),
        ("no face", ~faced & ~tung, 9),
    )
    for group, mask, want in groups:
        n = 0
        for j in sorted(np.flatnonzero(mask), key=lambda j: -size[int(keep[j])]):
            k = int(keep[j])
            if n < want and of[k] not in seen and os.path.exists(meta[k]["raw"]):
                seen.add(of[k])
                picked.append((k, group))
                n += 1
        print(group, n)
else:
    for group, mask, want in (("tungsten face", faced & tung, 12), ("face", faced, 32), ("no face", ~faced, 8)):
        n = 0
        for j in rng.permutation(np.flatnonzero(mask)):
            k = int(keep[j])
            if n < want and of[k] not in seen and os.path.exists(meta[k]["raw"]):
                seen.add(of[k])
                picked.append((k, group))
                n += 1
        print(group, n)
rng.shuffle(picked)

os.makedirs(args.out, exist_ok=True)
assert "auto8" in look.VARIANTS, look.__file__
css = PAGE.replace("The 100 worst misses", "Which is better?").replace(
    "</style>",
    ".c{grid-template-columns:1fr 1fr}@media(max-width:700px){.c{grid-template-columns:1fr}}.p{max-width:1800px}.p img{max-height:88vh;width:auto;max-width:100%;margin:auto}button.on[data-v]{background:#1565c0;border-color:#1565c0;color:#fff}</style>",
)
page = [
    css,
    "<h1>Which is better?</h1><p>The same picture finished two ways. Choose <b>Left</b>, <b>Right</b> or <b>Same</b>; tap again to clear. On a phone the left one is on top. Tap a picture to see it alone.</p>",
    "<div id=bar><b id=n></b><span id=msg></span></div>",
]
records, left_out, n = [], [], 0
# the neutrals first, then every face detection one after the other: the face models are loaded once, not between each two renders
work = os.path.join(args.data, "facepage")
os.makedirs(work, exist_ok=True)
for k, _ in picked:
    f = os.path.join(work, f"{k}.png")
    if not os.path.exists(f):
        half = develop.develop(
            meta[k]["raw"], half=True, ev="auto", tone="match", denoise="off", lens="auto", recover="auto"
        )
        s = 1024 / max(half.shape[:2])
        half = cv2.resize(half, (round(half.shape[1] * s), round(half.shape[0] * s)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(f, np.clip(half[..., ::-1] * 255 + 0.5, 0, 255).astype(np.uint8))
        print("developed", k, flush=True)
found = {}
for k, _ in picked:
    f = os.path.join(work, f"{k}.json")
    if not os.path.exists(f):
        json.dump(look.faces(cv2.imread(os.path.join(work, f"{k}.png"))), open(f, "w"), default=float)
        print("faces", k, flush=True)
    found[k] = json.load(open(f))
assert any(found.values()), "no face in any picture: is strata-models answering?"

for k, group in picked:
    neu = cv2.imread(os.path.join(work, f"{k}.png"))
    fl = found[k]
    five = look.render("auto5", neu, X[k], fl, b, gpu=False)[0]
    new = look.render("auto8", neu, X[k], fl, b, gpu=False)[0]
    main = FF.main_face(fl)
    if main is not None and main.get("lm"):
        face = look.predictions(X[k], fl, b)["face"]
        new = A.anchor_face(new, face["box"], face["target"])[0]
        if best == "lut+auto7":
            new = FF.apply(new, neu, X[k], main, b.skin())[0]
        elif best == "lut+auto7r":
            new = FF.apply(new, neu, X[k], main, *tuned[best])[0]
    lab = lambda a: cv2.cvtColor(np.float32(a) / 255, cv2.COLOR_BGR2LAB)
    apart = float(np.linalg.norm(lab(five) - lab(new), axis=2).mean())
    rec = dict(i=k, catalogue=int(ids[k]), group=group, apart=apart, face=main is not None)
    cv2.imwrite(os.path.join(args.out, f"c{k}_five.png"), five)
    cv2.imwrite(os.path.join(args.out, f"c{k}_new.png"), new)
    if apart < (args.clear if args.largest else 1.0):
        left_out.append(rec)
        continue
    n += 1
    flip = bool(rng.integers(2))
    if k in carried:  # the same sides as on the first page: a vote there and here mean the same
        flip = carried[k]["left"] == "new"
    for side, pic in zip("lr", (new, five) if flip else (five, new)):
        cv2.imwrite(os.path.join(args.out, f"{prefix}{n:02d}{side}.jpg"), pic, [cv2.IMWRITE_JPEG_QUALITY, 92])
    records.append(dict(rec, n=n, left="new" if flip else "auto5"))
    cells = "".join(
        f"<figure><a href={prefix}{n:02d}{side}.jpg><img loading=lazy src={prefix}{n:02d}{side}.jpg></a><figcaption>{name}</figcaption></figure>"
        for side, name in (("l", "Left"), ("r", "Right"))
    )
    page.append(
        f"<section class=p data-pic='facecmp-{int(ids[k])}'><b>#{n}</b><div class=c>{cells}</div><button data-v=good>Left</button><button data-v=bad>Right</button><button data-v=medium>Same</button></section>"
    )
    print(n, flush=True)
script = (
    SCRIPT.replace("let g=0,b=0;", "let t=0;")
    .replace("g+=r==='good';b+=r==='bad';", "t+=!!r;")
    .replace(
        "(g+b)+' of '+document.querySelectorAll('.p').length+' marked ('+g+' good, '+b+' bad)'",
        "t+' of '+document.querySelectorAll('.p').length+' chosen'",
    )
)
assert "t+=!!r" in script and "chosen" in script
json.dump(
    dict(best=best, pictures=records, left_out=left_out),
    open(os.path.join(args.data, "misses", name + ".json"), "w"),
    indent=1,
)
open(os.path.join(args.out, "faces2.html" if args.largest else "faces.html"), "w").write(
    "\n".join(page + [script, RETRY])
)
print("shown", len(records), "left out as indistinguishable", len(left_out))
