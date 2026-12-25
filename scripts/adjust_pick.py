"""Sonnet as the chooser among the several answers of the hypotheses model. PRIVATE pictures, all under --data.

python scripts/adjust_pick.py render --data <data>     (stills' environment: each answer on auto5 at full size, shuffled into one sheet per picture)
STRATA_DB_LIVE=1 STRATA_DB_DATABASE=omarchy <strata-agent>/.venv/bin/python scripts/adjust_pick.py ask --data <data>
python scripts/adjust_pick.py score --data <data>"""

import argparse
import io
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = ("", "random")  # the 36 problem and mixed pictures, and 40 unselected ones
SYSTEM = """You are choosing how one photographer would most likely finish a photograph. The sheet shows three finishes of the same picture, labelled A, B and C. Judge brightness, warmth, tint and colour: natural believable colour and skin, keeping the mood of the light (an evening, a stage or a lamp-lit room need not be made neutral noon). Call `Complete` at once, and put exactly one of CHOICE=A, CHOICE=B or CHOICE=C in what you report. Use no other tool."""


def pictures(data):
    for name in SETS:
        root = os.path.join(data, name)
        for r in json.load(open(os.path.join(root, "pictures", "sample.json"))):
            yield name or "sample", root, r


def render(args):
    sys.path[:0] = [os.path.join(HERE, "..", "src"), HERE]
    import adjust_lutnet as N
    import cv2
    import lr_dataset as D
    import lr_look as K
    import torch

    D.OUT = os.path.expanduser("~/code/github/strata-stills/candidates/personal")
    K._flagged_mask = lambda paths: np.zeros(len(paths), bool)
    rows, X, names, Y, idx, G = K.load()
    row_of = {int(i): r for r, i in enumerate(idx)}
    _, norm = N.data_of(args)
    saved = torch.load(os.path.join(args.data, "lutnet", "clean_hyp3.pt"), map_location="cpu")
    model = N.Model(saved["cfg"], X.shape[1])
    model.net.load_state_dict(saved["state"])
    model.net.eval()
    out = os.path.join(args.data, "pick")
    os.makedirs(out, exist_ok=True)
    rng, key = np.random.default_rng(11), []
    rgb = lambda a: torch.from_numpy(a[..., ::-1].copy()).permute(2, 0, 1)[None].float() / 255
    for n, (name, root, r) in enumerate(pictures(args.data)):
        load = lambda f: cv2.imread(os.path.join(root, "pictures", r["pid"], f + ".png"))
        neu, a5, fin = load("neutral"), load("auto5"), load("final")
        small = lambda a: cv2.resize(a, (128, 128), interpolation=cv2.INTER_AREA)
        with torch.no_grad():
            y = model.net(
                [rgb(small(neu)), rgb(small(a5))], torch.from_numpy(norm(X[row_of[r["catalogue"]]][None])), rgb(a5)
            )[0]
        answers = [(c.clamp(0, 1).permute(1, 2, 0).numpy()[..., ::-1] * 255 + 0.5).astype(np.uint8) for c in y]
        target = small(fin)
        err = [float(N.de_all(small(a)[None], target[None])[0]) for a in answers]
        order = [int(i) for i in rng.permutation(len(answers))]
        h, w = a5.shape[:2]
        s = 560 / max(h, w)
        cells = []
        for letter, i in zip("ABC", order):
            c = cv2.resize(answers[i], (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            c = cv2.copyMakeBorder(c, 36, 4, 4, 4, cv2.BORDER_CONSTANT)
            cv2.putText(c, letter, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
            cells.append(c)
        cv2.imwrite(os.path.join(out, f"{n:03d}.png"), np.hstack(cells) if h > w else np.vstack(cells))
        key.append(
            dict(
                n=n,
                set=name,
                pid=r["pid"],
                id=r["catalogue"],
                order=order,
                err=err,
                auto5=float(N.de_all(small(a5)[None], target[None])[0]),
            )
        )
    json.dump(key, open(os.path.join(out, "key.json"), "w"))
    print(len(key), "sheets")


def chosen(run):
    """The letters in what the run reported (not its state, which holds the prompt's own examples)."""
    return re.findall(r"CHOICE\s*=\s*([ABC])", json.loads(run.outcome_json or "{}").get("summary", ""))


def ask(args):
    import threading

    from PIL import Image
    from strataagent import artifacts, db, engine, worker
    from strataagent.models import AgentRun

    out = os.path.join(args.data, "pick")
    key = json.load(open(os.path.join(out, "key.json")))
    log = os.path.join(out, "runs.jsonl")
    done = {r["n"] for r in map(json.loads, open(log))} if os.path.exists(log) else set()
    todo, live = [k for k in key if k["n"] not in done], {}

    def drive(run_id):  # the worker's slots may be full: step it here (adjust_runs.drive)
        with db.session() as s:
            worker.step_one(s, run_id)

    while todo or live:
        while todo and len(live) < 4:
            k = todo.pop(0)
            with db.session() as s:
                jpg = io.BytesIO()
                Image.open(os.path.join(out, f"{k['n']:03d}.png")).convert("RGB").save(jpg, "JPEG", quality=92)
                sha = artifacts.store_bytes(s, jpg.getvalue(), kind="image", media_type="image/jpeg").sha256
                run = engine.create_run(
                    s,
                    engine.RunSpec(
                        system_prompt=SYSTEM,
                        model="claude-code/sonnet",
                        priority="high",
                        reasoning_effort="low",
                        initial_user_message="Which would they most likely have finished it as?",
                        initial_image_refs=[sha],
                        budgets=engine.RunBudgets(max_turns=4, max_seconds=600),
                        context=dict(experiment="adjust-llm-20261225", arm="pick-low", picture=k["pid"], set=k["set"]),
                    ),
                )
                rid = run.id
            live[rid] = k
            threading.Thread(target=drive, args=(rid,), daemon=True).start()
        time.sleep(5)
        with db.session() as s:
            for rid, k in list(live.items()):
                run = s.get(AgentRun, rid)
                if run.status not in engine.TERMINAL_STATUSES:
                    continue
                said = chosen(run)
                choice = said[-1] if said else None
                with open(log, "a") as f:
                    f.write(json.dumps(dict(n=k["n"], run=rid, status=run.status, choice=choice)) + "\n")
                print(rid, k["n"], run.status, choice, flush=True)
                del live[rid]


def score(args):
    out = os.path.join(args.data, "pick")
    key = {k["n"]: k for k in json.load(open(os.path.join(out, "key.json")))}
    runs = [json.loads(line) for line in open(os.path.join(out, "runs.jsonl"))]
    z = np.load(os.path.join(args.data, "misses", "clean_hyp3_test.npz"))
    learned = dict(zip(z["ids"].tolist(), z["pick"].tolist()))
    for name in ("sample", "random", None):
        got = [(key[r["n"]], r) for r in runs if r["choice"] and (name is None or key[r["n"]]["set"] == name)]
        e = np.array([k["err"] for k, _ in got])
        sonnet = np.array([k["err"][k["order"]["ABC".index(r["choice"])]] for k, r in got])
        line = f"{name or 'all'}: n={len(got)} auto5 {np.mean([k['auto5'] for k, _ in got]):.2f} | Sonnet {sonnet.mean():.2f} (picked the nearest {np.mean(sonnet <= e.min(1) + 1e-6):.0%}) | perfect {e.min(1).mean():.2f} | chance {e.mean():.2f} | always answer 3 {e[:, 2].mean():.2f}"
        have = [(k, i) for i, (k, _) in enumerate(got) if k["id"] in learned]
        if have:
            line += f" | learned chooser {np.mean([k['err'][learned[k['id']]] for k, _ in have]):.2f} on {len(have)}"
        print(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["render", "ask", "score"])
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    dict(render=render, ask=ask, score=score)[args.step](args)


if __name__ == "__main__":
    main()
