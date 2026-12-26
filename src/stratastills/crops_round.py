"""A round of crop proposals to pick from (page #/crops): private files under settings.crops_dir().

round2.json    {id, items: [{id, width, height, ratios: [{name, proposals: [{angle, box: [l, t, r, b], why: [..]}] best first}]}]}   made by scripts/crop_round.py
pictures/      one JPEG per item, the whole upright frame as taken
answers.jsonl  what was chosen, appended; an undo is a line too. Nothing trains on these.

A box is in fractions of the frame after turning the picture about its centre by `angle` (degrees, positive anticlockwise). Each picture is answered in two
steps: for every shape, the best proposal of that shape (or none); then, of those and the frame as taken, the one preferred. The two are recorded apart, so that
ranking within a shape and preference between shapes can be learnt separately. Round 1 (round.json, picks.jsonl) is left as it is."""

import hashlib
import json
import os
import threading
import time
from typing import Any

from stratastills import crops

_lock = threading.Lock()
ROUND, ANSWERS = "round2.json", "answers.jsonl"
NONE = "none"  # a shape: no proposal of it is right
LEAVE, SKIP = "leave", "skip"  # the last step: the frame as taken; the picture passed over
TURN_LIMIT = 15.0


def load(root: str) -> dict[str, Any] | None:
    try:
        with open(os.path.join(root, ROUND), encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def answers(root: str, round_id: str) -> list[dict[str, Any]]:
    """The answers of a round that stand (an undo takes back the last), oldest first."""
    out: list[dict[str, Any]] = []
    try:
        with open(os.path.join(root, ANSWERS), encoding="utf-8") as f:
            for line in f:
                e = json.loads(line)
                if e["round"] != round_id:
                    continue
                if e.get("undo"):
                    if out:
                        out.pop()
                else:
                    out.append(e)
    except FileNotFoundError:
        pass
    return out


def _append(root: str, event: dict[str, Any]) -> None:
    with open(os.path.join(root, ANSWERS), "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")


def order(round_id: str, item_id: str, ratio: str, n: int) -> list[int]:
    """The order the proposals are shown in: fixed, and unrelated to their rank, so that the place says nothing."""
    return sorted(range(n), key=lambda i: hashlib.sha1(f"{round_id}|{item_id}|{ratio}|{i}".encode()).hexdigest())


def _finished(mine: list[dict[str, Any]]) -> bool:
    return any(a["step"] == "free" for a in mine)


def _item(round_id: str, item: dict[str, Any], mine: list[dict[str, Any]]) -> dict[str, Any]:
    chosen = {a["ratio"]: a for a in mine if a["step"] == "ratio"}
    ratios = []
    for r in item["ratios"]:
        props = [r["proposals"][i] for i in order(round_id, item["id"], r["name"], len(r["proposals"]))]
        a = chosen.get(r["name"])
        answer = None if a is None else {k: a[k] for k in ("choice", "angle", "box") if k in a}
        ratios.append(dict(name=r["name"], proposals=props, answer=answer))
    return dict(id=item["id"], width=item["width"], height=item["height"], ratios=ratios)


def state(root: str) -> dict[str, Any]:
    """{round, done, total, item: the first picture not finished, its proposals as shown and the answers it has so far, or None}."""
    r = load(root)
    if not r:
        return dict(round=None, done=0, total=0, item=None)
    by: dict[str, list[dict[str, Any]]] = {}
    for a in answers(root, r["id"]):
        by.setdefault(a["id"], []).append(a)
    done = sum(_finished(v) for v in by.values())
    item = next((i for i in r["items"] if not _finished(by.get(i["id"], []))), None)
    shown = _item(r["id"], item, by.get(item["id"], [])) if item else None
    return dict(round=r["id"], done=done, total=len(r["items"]), item=shown)


def _turned(angle: float | None, box: list[float] | None, item: dict[str, Any]) -> tuple[float, list[float]]:
    if angle is None or box is None or len(box) != 4 or not -TURN_LIMIT <= angle <= TURN_LIMIT:
        raise ValueError(
            f"an answer with a crop needs angle (within {TURN_LIMIT:g}) and box [left, top, right, bottom]"
        )
    if not (box[0] < box[2] and box[1] < box[3]) or not crops.inside([box], angle, item["width"], item["height"])[0]:
        raise ValueError("the box must lie within the turned picture")
    return float(angle), [float(v) for v in box]


def pick(
    root: str,
    round_id: str,
    item_id: str,
    ratio: str | None,
    choice: int | str,
    ms: int = 0,
    angle: float | None = None,
    box: list[float] | None = None,
) -> None:
    """Record an answer. With `ratio`: the number of a proposal of that shape as shown (with the angle and box chosen, which a nudge may have changed) or NONE.
    Without it, the last step: the name of a shape that has a winner, LEAVE or SKIP. KeyError for an unknown round, item or shape, ValueError for a bad or
    repeated answer."""
    with _lock:
        r = load(root)
        if not r or r["id"] != round_id:
            raise KeyError("the round has changed")
        item = next((i for i in r["items"] if i["id"] == item_id), None)
        if not item:
            raise KeyError("unknown picture")
        mine = [a for a in answers(root, round_id) if a["id"] == item_id]
        if _finished(mine):
            raise ValueError("already answered")
        event: dict[str, Any] = dict(round=round_id, id=item_id, ms=ms, t=round(time.time(), 1))
        if ratio is None:
            winners = {a["ratio"] for a in mine if a["step"] == "ratio" and a["choice"] == "box"}
            if choice not in (LEAVE, SKIP) and choice not in winners:
                raise ValueError("choice is a shape that has a winner, leave or skip")
            event.update(step="free", choice=choice)
        else:
            shape = next((s for s in item["ratios"] if s["name"] == ratio), None)
            if not shape:
                raise KeyError("unknown shape")
            if any(a.get("ratio") == ratio for a in mine):
                raise ValueError("already answered")
            event.update(step="ratio", ratio=ratio)
            if choice == NONE:
                event.update(choice=NONE)
            elif isinstance(choice, int) and 0 <= choice < len(shape["proposals"]):
                rank = order(round_id, item_id, ratio, len(shape["proposals"]))[choice]
                was = shape["proposals"][rank]
                angle, box = _turned(angle, box, item)
                moved = abs(angle - was["angle"]) > 1e-3 or any(abs(a - b) > 1e-3 for a, b in zip(box, was["box"]))
                event.update(choice="box", rank=rank, angle=angle, box=box, shown_angle=was["angle"], nudged=moved)
            else:
                raise ValueError("choice is a proposal's number or none")
        _append(root, event)


def undo(root: str) -> bool:
    """Take back the last answer of the current round; False when there is none."""
    with _lock:
        r = load(root)
        if not r or not answers(root, r["id"]):
            return False
        _append(root, dict(round=r["id"], undo=True, t=round(time.time(), 1)))
        return True


def picture(root: str, item_id: str) -> str | None:
    """The file of an item of the current round; None for anything else."""
    r = load(root)
    if not r or not any(i["id"] == item_id for i in r["items"]):
        return None
    f = os.path.join(root, "pictures", item_id + ".jpg")
    return f if os.path.isfile(f) else None
