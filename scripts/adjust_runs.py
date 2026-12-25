"""Queue the model runs of the adjust experiment as ordinary strata-agent runs (tagged `experiment` in their context) and wait for the strata-agent worker to drive them.
Run with strata-agent's environment, while `adjust_experiment.py serve` offers the tools:

  STRATA_DB_LIVE=1 STRATA_DB_DATABASE=omarchy <strata-agent>/.venv/bin/python scripts/adjust_runs.py --data <folder> --arms global-low,once-low [--pictures p00,p01]

An arm is <variant>-<effort>: global (look, adjust, look again), once (one answer, no second look), local (global plus masked edits)."""

import argparse
import io
import json
import os
import threading
import time

from PIL import Image
from sqlalchemy import select
from strataagent import artifacts, db, engine, worker
from strataagent.models import AgentRun

EXPERIMENT = "adjust-llm-20261225"
MODEL = "claude-code/sonnet"
COMMON = """You are finishing one photograph. The attached picture is an automatic edit of a camera raw, made to imitate how one photographer finishes their pictures. It is often good and sometimes off: too dark or bright, too warm (especially indoors under lamps) or too cool, a green or magenta cast. Your job is to choose corrections so that it looks the way that photographer would most likely have finished it: natural, believable colour and skin, well judged brightness, keeping the mood of the light (an evening or a lamp-lit room need not be made neutral noon). If it already looks right, leave every setting at 0: a needless change is worse than none.
Controls: brightness (stops, -2..2), warmth (-1..1, stops red gains over blue), tint (-1..1, positive magenta). Typical useful corrections are 0.1 to 0.6."""
LOCAL = """
You also have local edits (`local`): the same three controls and a contrast (-1..1) inside a mask: the detected faces, an ellipse you place (the subject, a window, a lamp), a gradient (a sky, a floor), or a tonal range (shadows, highlights). Set the global three first, then use local edits where one part needs something the rest does not (a dark face, a blown or dull background, a lamp's orange patch). Soft, modest edits; check for halos and visible mask edges."""
BOLD = """
Be decisive. On pictures like these the automatic edit is often clearly wrong: the photographer's own finish differs from it by about half a stop of brightness and 0.4 of warmth on a typical picture, and sometimes by a stop or more. Leaving everything near 0 is usually a mistake. Ask what a good photographer would do with this picture (how light the subject should be, what the true colour of the whites and skin is), try a strong setting and compare it with a weaker one before you choose."""
MUSTLOCAL = """
Look at each part of the picture separately (subject or faces, background, bright areas, dark areas) and use at least one local edit where any part needs it; try at least two different looks."""
END = dict(
    iterate="\nUse `apply` to see the result of your settings and adjust until satisfied (a few looks, at most 6), then call `finish` with the chosen settings, then `Complete`. Use no other tools.",
    once="\nYou get one answer and will not see the result: call `finish` with your settings, then `Complete`. Use no other tools.",
)


PRE = """You are preparing one photograph for an automatic edit that imitates how one photographer finishes their pictures. The edit works best from a neutral, well exposed input, and you can correct that input: brightness (stops, -2..2), warmth (-1..1, stops red gains over blue) and tint (-1..1, positive magenta). Your aim is a final picture that looks the way that photographer would have finished it: natural believable colour and skin, well judged brightness, keeping the mood of the light. Corrections of 0.3 to 1 are often needed; 0 is right when it already is."""
FIRST = dict(
    pre=(
        "looked.png",
        PRE
        + "\nThe attached picture is the automatic edit of the uncorrected input. `apply` shows the edit of your corrected input (the edit reacts to the input, so a change may come through weaker or differently).",
        "Here is the automatic edit with no correction.",
    ),
    neut=(
        "neutral.png",
        PRE
        + "\nThe attached picture is the input itself, before the edit. Choose the correction that makes it neutral and well exposed: true whites and skin, sensible brightness.",
        "Here is the input.",
    ),
)


def spec(args, pid, arm, image_sha):
    variant, effort = arm.split("-")
    system = (
        COMMON
        + (LOCAL if variant.endswith("local") else "")
        + (BOLD if variant.startswith("bold") else "")
        + (MUSTLOCAL if variant == "boldlocal" else "")
    )
    system += END["once" if variant == "once" else "iterate"]
    message = "Here is the automatic edit (all settings 0). Finish it."
    if variant in FIRST:
        system = FIRST[variant][1] + END["once" if variant == "neut" else "iterate"]
        message = FIRST[variant][2]
    return engine.RunSpec(
        system_prompt=system,
        model=MODEL,
        priority="high",
        reasoning_effort=effort,
        initial_user_message=message,
        initial_image_refs=[image_sha],
        budgets=engine.RunBudgets(max_turns=14 if variant.endswith("local") else 10, max_seconds=900),
        mcp_servers=[f"http://127.0.0.1:{args.port}/{pid}/{arm}"],
        mcp_tools="eager",
        context=dict(experiment=EXPERIMENT, picture=pid, arm=arm),
    )


def drive(run_id):
    """Step the run here: the worker's slots are shared with reviews and authoring, and may be full for an hour. The run's lease keeps the two from both driving it,
    and `acp_concurrency` still counts this process's Claude turns."""

    def go():
        with db.session() as s:
            worker.step_one(s, run_id)

    threading.Thread(target=go, daemon=True).start()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--pictures")
    ap.add_argument("--port", type=int, default=8391)
    ap.add_argument("--at-once", type=int, default=4, help="runs outstanding: the worker's Claude places are shared")
    args = ap.parse_args()
    sample = json.load(open(os.path.join(args.data, "pictures", "sample.json")))
    pids = args.pictures.split(",") if args.pictures else [r["pid"] for r in sample]
    log = os.path.join(args.data, "runs.jsonl")
    done = {(r["pid"], r["arm"]) for r in map(json.loads, open(log))} if os.path.exists(log) else set()
    todo = [(p, a) for a in args.arms.split(",") for p in pids if (p, a) not in done]
    live = {}
    with db.session() as s:  # queued by an earlier start of this script and not yet logged: take them up again
        logged = {r.get("run") for r in map(json.loads, open(log))} if os.path.exists(log) else set()
        for run in s.scalars(select(AgentRun).where(AgentRun.status.not_in(engine.TERMINAL_STATUSES))):
            c = json.loads(run.spec_json).get("context") or {}
            if c.get("experiment") == EXPERIMENT and run.id not in logged:
                live[run.id] = (c["picture"], c["arm"], time.time())
                todo = [t for t in todo if t != (c["picture"], c["arm"])]
                drive(run.id)
    while todo or live:
        while todo and len(live) < args.at_once:
            pid, arm = todo.pop(0)
            jpg = io.BytesIO()
            Image.open(os.path.join(args.data, "pictures", pid, FIRST.get(arm.split("-")[0], ["auto5.png"])[0])).save(
                jpg, "JPEG", quality=92
            )
            with db.session() as s:
                ref = artifacts.store_bytes(s, jpg.getvalue(), kind="image", media_type="image/jpeg")
                run = engine.create_run(s, spec(args, pid, arm, ref.sha256))
                live[run.id] = (pid, arm, time.time())
            drive(live and max(live))
        time.sleep(5)
        with db.session() as s:
            for rid, (pid, arm, t0) in list(live.items()):
                run = s.get(AgentRun, rid)
                if run.status not in engine.TERMINAL_STATUSES:
                    continue
                with open(log, "a") as f:
                    f.write(
                        json.dumps(
                            dict(
                                run=rid,
                                pid=pid,
                                arm=arm,
                                status=run.status,
                                seconds=round((run.updated - run.created).total_seconds(), 1),
                            )
                        )
                        + "\n"
                    )
                print(rid, pid, arm, run.status, round(time.time() - t0), "s", flush=True)
                del live[rid]


if __name__ == "__main__":
    main()
