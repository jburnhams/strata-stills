"""Fixes for white balance failures, applied only to the pictures scripts/adjust_wb.py suspects (green-magenta rule on auto5). PRIVATE pictures, all under --data.

  render  auto5 at full size for every suspect (stills' environment)
  ask     Sonnet on each, and on as many unsuspected: is the white balance wrong, and which way? (strata-agent's environment, STRATA_DB_LIVE=1)
  score   each fix against the person's final, and before/after sheets (stills' environment)

The bounds come from the finals of the training shoots; the person's marks are only used to report."""

import argparse
import io
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# a direction is turned into one fixed step in CIELAB (a, b): what the picture has too much of is taken away
STEPS = dict(green=(1, 0), magenta=(-1, 0), blue=(0, 1), yellow=(0, -1), orange=(-0.4, -1))
SYSTEM = """You are checking the white balance of one photograph. Say only whether its colour balance is wrong: a cast that nobody would want, such as skin, walls or sky in an unnatural colour. Light that is coloured on purpose (a sunset, a stage, neon, foliage throwing green) is not wrong. Do not judge brightness or contrast. Call `Complete` at once and put exactly one of WB=OK, WB=green, WB=magenta, WB=blue, WB=yellow or WB=orange in what you report, naming the colour the picture has too much of. Use no other tool."""


def paths(data):
    base = os.path.join(data, "misses")
    return base, os.path.join(base, "wbfix")


def load(args):
    base, out = paths(args.data)
    z = np.load(os.path.join(args.yardstick, "heldout.npz"))
    z = {k: z[k] for k in ("ids", "a5", "fin", "cam")}
    meta = json.load(open(os.path.join(args.yardstick, "heldout_meta.json")))
    w = np.load(os.path.join(base, "wb.npz"))
    suspects = [int(i) for i in np.flatnonzero(w["gm_auto5"])]
    marks = json.load(open(os.path.join(base, "marks.json")))
    rating = {}
    for i in range(len(z["ids"])):
        for page in ("misses", "wbcheck"):
            got = marks.get(f"{page}-{int(z['ids'][i])}", {}).get("rating")
            if got:
                rating[i] = got
    flagged = set(suspects)
    suspects = sorted(flagged | {i for i, r in rating.items() if r == "bad"})
    check = json.load(open(os.path.join(base, "wbcheck.json")))
    others = [r["i"] for r in check if r["group"] == "random" and r["i"] not in suspects]
    return base, out, z, meta, suspects, others, rating, flagged


def render(args):
    import adjust_data_render as R
    import cv2

    _, out, _, meta, suspects, others, _, _ = load(args)
    os.makedirs(out, exist_ok=True)
    for i in suspects + others:
        f = os.path.join(out, f"{i}.png")
        if not os.path.exists(f) and os.path.exists(meta[i]["raw"]):
            cv2.imwrite(f, R.auto5(args.live, meta[i]["raw"], f"f{i}"))
            print(i, flush=True)


def said(run):
    return re.findall(
        r"WB\s*=\s*(OK|green|magenta|blue|yellow|orange)", json.loads(run.outcome_json or "{}").get("summary", ""), re.I
    )


def ask(args):
    import threading

    from PIL import Image
    from strataagent import artifacts, db, engine, worker
    from strataagent.models import AgentRun

    _, out, _, _, suspects, others, _, _ = load(args)
    log = os.path.join(out, "runs.jsonl")
    done = {r["i"] for r in map(json.loads, open(log))} if os.path.exists(log) else set()
    todo, live = [i for i in suspects + others if i not in done and os.path.exists(os.path.join(out, f"{i}.png"))], {}

    def drive(run_id):
        with db.session() as s:
            worker.step_one(s, run_id)

    while todo or live:
        while todo and len(live) < 4:
            i = todo.pop(0)
            with db.session() as s:
                jpg = io.BytesIO()
                Image.open(os.path.join(out, f"{i}.png")).convert("RGB").save(jpg, "JPEG", quality=92)
                sha = artifacts.store_bytes(s, jpg.getvalue(), kind="image", media_type="image/jpeg").sha256
                rid = engine.create_run(
                    s,
                    engine.RunSpec(
                        system_prompt=SYSTEM,
                        model="claude-code/sonnet",
                        priority="high",
                        reasoning_effort="low",
                        initial_user_message="Is the white balance wrong, and if so which way?",
                        initial_image_refs=[sha],
                        budgets=engine.RunBudgets(max_turns=4, max_seconds=600),
                        context=dict(experiment="adjust-llm-20261225", arm="wb-low", picture=str(i), set="wb"),
                    ),
                ).id
            live[rid] = i
            threading.Thread(target=drive, args=(rid,), daemon=True).start()
        time.sleep(5)
        with db.session() as s:
            for rid, i in list(live.items()):
                run = s.get(AgentRun, rid)
                if run.status not in engine.TERMINAL_STATUSES:
                    continue
                got = said(run)
                answer = got[-1].lower() if got else None
                with open(log, "a") as f:
                    f.write(json.dumps(dict(i=i, run=rid, status=run.status, answer=answer)) + "\n")
                print(rid, i, run.status, answer, flush=True)
                del live[rid]


def shift(pic, da, db):
    """Move the whole picture's colour, black left alone."""
    import cv2

    lab = cv2.cvtColor(np.float32(pic) / 255, cv2.COLOR_BGR2LAB)
    w = np.clip(lab[..., 0] / 30, 0, 1)
    lab[..., 1] += da * w
    lab[..., 2] += db * w
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR) * 255 + 0.5, 0, 255).astype(np.uint8)


def fixes(pic, cam, answer, bound, usual):
    """The candidate fixes of one suspect. -> name: picture"""
    import adjust_wb as W
    import cv2

    c = W.cast(pic)
    a = c[6]
    pull = bound[0] - a if a < bound[0] else bound[1] - a if a > bound[1] else 0.0
    greys = c[4:6] - usual
    got = dict(edge=shift(pic, pull, 0), usual=shift(pic, usual[0] - a if pull else 0, 0))
    got["greys half"] = shift(pic, *(-0.5 * greys))
    got["greys full"] = shift(pic, *(-greys))
    want = W.cast(cv2.resize(cam, (128, 128)))[:2] - W.cast(cv2.resize(pic, (128, 128)))[:2]
    got["camera colour"] = shift(pic, *want)
    da, db = STEPS.get(answer, (0, 0))
    for size in (8, 16):
        got[f"sonnet {size}"] = shift(pic, da * size, db * size)
    got["edge if sonnet agrees"] = got["edge"] if answer not in (None, "ok") else pic
    return got


def score(args):
    import adjust_wb as W
    import cv2

    base, out, z, _, suspects, others, rating, flagged = load(args)
    train = np.load(os.path.join(args.data, "lutnet", "train.npz"))
    F = np.array([W.cast(p) for p in train["fin"]])
    bound, usual = np.percentile(F[:, 6], [1, 99]), np.median(F[:, 4:6], 0)
    runs = os.path.join(out, "runs.jsonl")
    answers = {r["i"]: r["answer"] for r in map(json.loads, open(runs))}
    mark = rating.get
    for name, group in (("suspects", suspects), ("unsuspected", others)):
        got = [answers.get(i) for i in group]
        print(
            f"Sonnet on {name}: {sum(g not in (None, 'ok') for g in got)} of {len(group)} called wrong; { {g: got.count(g) for g in set(got)} }"
        )
    print(
        f"Sonnet against the marks among suspects: bad called wrong {sum(answers.get(i) not in (None, 'ok') for i in suspects if mark(i) == 'bad')} of {sum(mark(i) == 'bad' for i in suspects)}, good called wrong {sum(answers.get(i) not in (None, 'ok') for i in suspects if mark(i) == 'good')} of {sum(mark(i) == 'good' for i in suspects)}"
    )
    # the colour error: how far the picture's mean (a, b) is from the final's
    err = lambda pic, i: float(
        np.linalg.norm(W.cast(cv2.resize(pic, (128, 128), interpolation=cv2.INTER_AREA))[:2] - W.cast(z["fin"][i])[:2])
    )
    table, pics, moved = {}, {}, {}
    for i in suspects:
        pic = cv2.imread(os.path.join(out, f"{i}.png"))
        if pic is None:
            continue
        got = fixes(pic, z["cam"][i], answers.get(i), bound, usual)
        if i not in flagged:  # the fixes are triggered by the check: what it does not suspect stays as it is
            got = dict.fromkeys(got, pic)
        pics[i] = dict(auto5=pic, **got)
        table[i] = {n: err(p, i) for n, p in pics[i].items()}
        lab = lambda a: cv2.cvtColor(
            np.float32(cv2.resize(a, (256, 256), interpolation=cv2.INTER_AREA)) / 255, cv2.COLOR_BGR2LAB
        )
        moved[i] = {n: float(np.linalg.norm(lab(p) - lab(pic), axis=2).mean()) for n, p in pics[i].items()}
    before = np.array([t["auto5"] for t in table.values()])
    bad = np.array([mark(i) == "bad" for i in table])
    print(
        f"\n{len(table)} suspects ({bad.sum()} marked bad). Colour error to the final, mean: auto5 {before.mean():.1f}, on the bad {before[bad].mean():.1f}"
    )
    print("fix | mean | on the bad | bad: error at least halved | others (error under 8 before): made worse by over 3")
    fine = (before < 8) & ~bad
    good = [i for i in table if mark(i) == "good"]
    print(f"marked good and suspected: {len(good)}; visibly changed = mean colour difference over 3 (Lab) from auto5")
    for n in next(iter(table.values())):
        if n == "auto5":
            continue
        e = np.array([t[n] for t in table.values()])
        print(
            f"{n:22s} {e.mean():5.1f} {e[bad].mean():6.1f}   {int((e[bad] < 0.5 * before[bad]).sum())} of {bad.sum()}   {int((e[fine] > before[fine] + 3).sum())} of {fine.sum()} | good changed {sum(moved[i][n] > 3 for i in good)} of {len(good)}"
        )
    cell = lambda a: cv2.copyMakeBorder(
        cv2.resize(a, (300, 200), interpolation=cv2.INTER_AREA), 3, 3, 3, 3, cv2.BORDER_CONSTANT
    )
    heads = ("auto5", "edge", "greys half", "camera colour", "sonnet 16", "yours")
    top = np.hstack(
        [cv2.putText(np.zeros((30, 306, 3), np.uint8), h, (6, 22), 0, 0.7, (255, 255, 255), 2) for h in heads]
    )
    for title, rows in (
        ("bad", [i for i in table if mark(i) == "bad"]),
        ("rest", [i for i in table if mark(i) != "bad"][:20]),
    ):
        sheet = [top] + [np.hstack([cell(z["fin"][i] if h == "yours" else pics[i][h]) for h in heads]) for i in rows]
        cv2.imwrite(os.path.join(out, f"sheet-{title}.jpg"), np.vstack(sheet))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["render", "ask", "score"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--yardstick", required=True)
    ap.add_argument("--live")
    args = ap.parse_args()
    dict(render=render, ask=ask, score=score)[args.step](args)


if __name__ == "__main__":
    main()
