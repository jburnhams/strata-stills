"""A round of crop proposals to pick from (page #/crops): private files under settings.crops_dir().

round2.json    {id, items: [{id, width, height, ratios: [{name, proposals: [{angle, box: [l, t, r, b], why: [..]}] best first}], crop_confidence?}]}   made by scripts/crop_round.py
pictures/      one JPEG per item, the whole upright frame as taken
answers.jsonl  what was chosen, appended; an undo is a line too. Nothing trains on these: they are for testing only.
levels.jsonl   what GeoCalib (strata-models, role photo-level) says would level each picture, asked once a picture

A box is in fractions of the frame after turning the picture about its centre by `angle` (degrees, positive anticlockwise). A picture asks one question: the
best proposal of one shape (or none; for the camera's shape, or the frame as taken), or which of the ranker's firsts of every shape, or the frame as taken, is preferred; which question turns round the shapes
and the comparison, picture by picture. Asking for the other shapes makes it the full set: the best of every shape, then the preferred of those. An answer can also be that
there is no real difference (SAME). The angle of any crop can be turned before it is taken; an answer keeps the angle chosen and, apart from it, the level
estimate that was marked on the slider (`level`), when there was a sure one. Each answer
says which question it was (`asked`: a shape, "compare" or "full"), so that ranking within a shape and preference between shapes can be learnt separately.
Round 1 (round.json, picks.jsonl) is left as it is."""

import hashlib
import json
import logging
import math
import os
import threading
import time
from typing import Any

from strata_python.clients import models

from stratastills import crops

_lock = threading.Lock()
ROUND, ANSWERS = "round2.json", "answers.jsonl"
NONE = "none"  # a shape: no proposal of it is right
ORIGINAL = "original"  # the camera's shape, whose question can also be answered with LEAVE
LEAVE, SKIP = "leave", "skip"  # the last step: the frame as taken; the picture passed over
SAME = "same"  # no real difference between what was shown
TURN_LIMIT = 15.0
VERY_SURE = (
    0.9  # of a crop: then the crops are shown before the frame as taken (right 92 times in 100 on unseen shoots)
)
LEVELS = "levels.jsonl"
LEVEL_ROLE = "photo-level"
LEVEL_UNSURE = crops.UNSURE  # degrees of GeoCalib's own uncertainty above which its angle is not shown
LEVEL_WAIT, LEVEL_AGAIN = (
    20.0,
    300.0,
)  # seconds: the longest wait for the estimate; how long after a failure before asking again
_failed: dict[str, float] = {}  # picture file -> when asking about it failed
MORE, COMPARE, FULL = "more", "compare", "full"  # the other shapes asked for; the two questions that are not a shape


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


def _levels(root: str) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    try:
        with open(os.path.join(root, LEVELS), encoding="utf-8") as f:
            for line in f:
                try:
                    e = json.loads(line)
                    out[(e["round"], e["id"])] = e
                except (ValueError, KeyError, TypeError):  # half written: that mark is lost, no answer is
                    continue
    except FileNotFoundError:
        pass
    return out


def _sure(e: dict[str, Any] | None) -> float | None:
    """The turn that levels, when GeoCalib is sure of it and it is one the slider can reach."""
    if not e or not e["uncertainty"] <= LEVEL_UNSURE or not abs(e["turn"]) <= crops.MAX_ANGLE:
        return None
    return round(float(e["turn"]), 2)


def level(root: str, item_id: str) -> float | None:
    """The angle that would level a picture of the current round (positive anticlockwise), or None: not sure enough, or nothing to ask (no strata-models, or
    one without the role). The service's answer is kept; a failure is not, and is tried again after a while."""
    r, path = load(root), picture(root, item_id)
    if not r or not path:
        raise KeyError("unknown picture")
    known = _levels(root).get((r["id"], item_id))
    if known:
        return _sure(known)
    if time.monotonic() - _failed.get(path, -math.inf) < LEVEL_AGAIN:
        return None
    try:
        got = models.run(
            LEVEL_ROLE, {"path": os.path.abspath(path)}, "strata-stills", priority="high", timeout=LEVEL_WAIT
        )
        e = dict(round=r["id"], id=item_id, turn=float(got["turn"]), uncertainty=float(got["roll_uncertainty"]))
    except Exception as ex:  # the mark is a help, never a reason to fail the page
        _failed[path] = time.monotonic()
        logging.getLogger(__name__).info("no level estimate: %s", ex)
        return None
    with _lock, open(os.path.join(root, LEVELS), "a", encoding="utf-8") as f:
        f.write(json.dumps(e) + "\n")
    return _sure(e)


def order(round_id: str, item_id: str, ratio: str, n: int) -> list[int]:
    """The order the proposals are shown in: fixed, and unrelated to their rank, so that the place says nothing."""
    return sorted(range(n), key=lambda i: hashlib.sha1(f"{round_id}|{item_id}|{ratio}|{i}".encode()).hexdigest())


def _question(r: dict[str, Any], item: dict[str, Any], mine: list[dict[str, Any]]) -> str:
    """What this picture asks: a shape's name, COMPARE, or FULL once the other shapes were asked for."""
    if any(a["step"] == MORE for a in mine):
        return FULL
    kinds = [s["name"] for s in item["ratios"]] + [COMPARE]
    return kinds[r["items"].index(item) % len(kinds)]


def _finished(mine: list[dict[str, Any]]) -> bool:
    """One answer finishes a picture, unless the other shapes were asked for: then the preference at the end does. A picture part answered when every shape
    was asked of every picture counts as answered."""
    if any(a["step"] == "free" for a in mine):
        return True
    return any(a["step"] == "ratio" for a in mine) and not any(a["step"] == MORE for a in mine)


def _firsts(item: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The ranker's first proposal of every shape, as answers."""
    return {
        s["name"]: dict(choice="box", angle=s["proposals"][0]["angle"], box=s["proposals"][0]["box"])
        for s in item["ratios"]
        if s["proposals"]
    }


def _item(r: dict[str, Any], item: dict[str, Any], mine: list[dict[str, Any]]) -> dict[str, Any]:
    ask = _question(r, item, mine)
    chosen = _firsts(item) if ask == COMPARE else {a["ratio"]: a for a in mine if a["step"] == "ratio"}
    names = [s["name"] for s in item["ratios"]]
    if ask == COMPARE:  # their places say nothing of the shapes
        names = [names[i] for i in order(r["id"], item["id"], COMPARE, len(names))]
    elif ask != FULL:
        names = [ask]
    ratios = []
    for name in names:
        shape = next(s for s in item["ratios"] if s["name"] == name)
        props = [shape["proposals"][i] for i in order(r["id"], item["id"], name, len(shape["proposals"]))]
        a = chosen.get(name)
        answer = None if a is None else {k: a[k] for k in ("choice", "angle", "box") if k in a}
        ratios.append(dict(name=name, proposals=props, answer=answer))
    kind = ask if ask in (COMPARE, FULL) else "shape"
    sure = item.get("crop_confidence", 0.0) >= VERY_SURE
    return dict(id=item["id"], width=item["width"], height=item["height"], ask=kind, ratios=ratios, crops_first=sure)


def state(root: str) -> dict[str, Any]:
    """{round, done, total, undo: whether there is an answer to take back, item: the first picture not finished, its question, the proposals as shown and the
    answers it has so far, or None}."""
    r = load(root)
    if not r:
        return dict(round=None, done=0, total=0, undo=False, item=None)
    by: dict[str, list[dict[str, Any]]] = {}
    for a in answers(root, r["id"]):
        by.setdefault(a["id"], []).append(a)
    done = sum(_finished(v) for v in by.values())
    item = next((i for i in r["items"] if not _finished(by.get(i["id"], []))), None)
    shown = _item(r, item, by.get(item["id"], [])) if item else None
    return dict(round=r["id"], done=done, total=len(r["items"]), undo=bool(by), item=shown)


def _turned(angle: float | None, box: list[float] | None, item: dict[str, Any]) -> tuple[float, list[float]]:
    if angle is None or box is None or len(box) != 4 or not -TURN_LIMIT <= angle <= TURN_LIMIT:
        raise ValueError(
            f"an answer with a crop needs angle (within {TURN_LIMIT:g}) and box [left, top, right, bottom]"
        )
    if not (box[0] < box[2] and box[1] < box[3]) or not crops.inside([box], angle, item["width"], item["height"])[0]:
        raise ValueError("the box must lie within the turned picture")
    return float(angle), [float(v) for v in box]


def _moved(angle: float, box: list[float], was: dict[str, Any]) -> bool:
    return abs(angle - was["angle"]) > 1e-3 or any(abs(a - b) > 1e-3 for a, b in zip(box, was["box"]))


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
    """Record an answer. With `ratio`: the number of a proposal of that shape as shown (with the angle and box chosen, which a turn may have changed), NONE,
    SAME or, for ORIGINAL, LEAVE. Without it: the name of a shape that has a winner (with angle and box when turned before it was taken), SAME, LEAVE or SKIP; or MORE, to be asked every shape of this picture. KeyError for an unknown round, item or
    shape, ValueError for a bad or repeated answer, or one to a question not asked."""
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
        ask = _question(r, item, mine)
        event: dict[str, Any] = dict(round=round_id, id=item_id, ms=ms, t=round(time.time(), 1), asked=ask)
        marked = _sure(_levels(root).get((round_id, item_id)))
        if marked is not None:
            event.update(level=marked)
        if ratio is None and choice == MORE:
            if ask == FULL:
                raise ValueError("already answered")
            event.update(step=MORE)
        elif ratio is None:
            if ask == COMPARE:
                winners = _firsts(item)
            else:
                winners = {a["ratio"]: a for a in mine if a["step"] == "ratio" and a["choice"] == "box"}
            if choice not in (LEAVE, SKIP, SAME) and choice not in winners:
                raise ValueError("choice is a shape that has a winner, same, leave or skip")
            event.update(step="free", choice=choice)
            if choice in winners:
                was = winners[choice]
                if angle is None and box is None:
                    angle, box = was["angle"], was["box"]
                angle, box = _turned(angle, box, item)
                event.update(angle=angle, box=box, shown_angle=was["angle"], nudged=_moved(angle, box, was))
        else:
            shape = next((s for s in item["ratios"] if s["name"] == ratio), None)
            if not shape:
                raise KeyError("unknown shape")
            if ask not in (FULL, ratio):
                raise ValueError("that shape is not the question for this picture")
            if any(a.get("ratio") == ratio for a in mine):
                raise ValueError("already answered")
            event.update(step="ratio", ratio=ratio)
            if choice in (NONE, SAME) or (choice == LEAVE and ratio == ORIGINAL):  # the frame as taken has that shape
                event.update(choice=choice)
            elif isinstance(choice, int) and 0 <= choice < len(shape["proposals"]):
                rank = order(round_id, item_id, ratio, len(shape["proposals"]))[choice]
                was = shape["proposals"][rank]
                angle, box = _turned(angle, box, item)
                event.update(
                    choice="box",
                    rank=rank,
                    angle=angle,
                    box=box,
                    shown_angle=was["angle"],
                    nudged=_moved(angle, box, was),
                )
            else:
                raise ValueError("choice is a proposal's number, none, same or, for the camera's shape, leave")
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
