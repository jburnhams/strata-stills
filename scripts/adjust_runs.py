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

from adjust_runs_text import BOLD, COMMON, END, FIRST, LOCAL, MUSTLOCAL
from PIL import Image
from sqlalchemy import select
from strataagent import artifacts, db, engine, worker
from strataagent.models import AgentRun

EXPERIMENT = "adjust-llm-20261225"
MODEL = "claude-code/sonnet"


def variant_of(args, pid, arm):
    """What adjust_variants.py wrote for this arm and picture, if it is one of its."""
    path = os.path.join(args.data, "variants.json")
    return json.load(open(path)).get(arm.split("-")[0], {}).get(pid) if os.path.exists(path) else None


def spec(args, pid, arm, image_shas):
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
    url = f"{pid}/{arm}"
    own = variant_of(args, pid, arm)
    if own:
        system, message, url = own["system"], own["message"], own["url"]
    return engine.RunSpec(
        system_prompt=system,
        model=MODEL,
        priority="high",
        reasoning_effort=effort,
        initial_user_message=message,
        initial_image_refs=image_shas,
        budgets=engine.RunBudgets(max_turns=14 if variant.endswith("local") else 10, max_seconds=900),
        mcp_servers=[f"http://127.0.0.1:{args.port}/{url}"],
        mcp_tools="eager",
        context=dict(experiment=EXPERIMENT, picture=pid, arm=arm, set=os.path.basename(os.path.abspath(args.data))),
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
            if (
                c.get("experiment") == EXPERIMENT
                and c.get("set", "data") == os.path.basename(os.path.abspath(args.data))
                and run.id not in logged
            ):
                live[run.id] = (c["picture"], c["arm"], time.time())
                todo = [t for t in todo if t != (c["picture"], c["arm"])]
                drive(run.id)
    while todo or live:
        while todo and len(live) < args.at_once:
            pid, arm = todo.pop(0)
            own = variant_of(args, pid, arm)
            names = own["images"] if own else [FIRST.get(arm.split("-")[0], ["auto5.png"])[0]]
            shas = []
            with db.session() as s:
                for name in names:
                    jpg = io.BytesIO()
                    Image.open(os.path.join(args.data, "pictures", pid, name)).convert("RGB").save(
                        jpg, "JPEG", quality=92
                    )
                    shas.append(artifacts.store_bytes(s, jpg.getvalue(), kind="image", media_type="image/jpeg").sha256)
                run = engine.create_run(s, spec(args, pid, arm, shas))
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
