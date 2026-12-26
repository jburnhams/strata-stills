"""A round of crop proposals to pick from (page #/crops): private files under settings.crops_dir().

round.json    {id, items: [{id, width, height, boxes: [[l, t, r, b] best first]}]}   made by scripts/crop_round.py
pictures/     one JPEG per item, the whole upright frame
picks.jsonl   what was chosen, appended; an undo is a line too. Nothing trains on these."""

import hashlib
import json
import os
import threading
import time
from typing import Any

_lock = threading.Lock()
LEAVE, NONE, SKIP = "leave", "none", "skip"  # beside a box's number: keep the frame, no proposal is right, passed over


def load(root: str) -> dict[str, Any] | None:
    try:
        with open(os.path.join(root, "round.json"), encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def answers(root: str, round_id: str) -> list[dict[str, Any]]:
    """The answers of a round that stand (an undo takes back the last), oldest first."""
    out: list[dict[str, Any]] = []
    try:
        with open(os.path.join(root, "picks.jsonl"), encoding="utf-8") as f:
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
    with open(os.path.join(root, "picks.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")


def order(round_id: str, item: dict[str, Any]) -> list[int]:
    """The order the boxes are shown in: fixed for an item and unrelated to their rank, so that the place says nothing."""
    return sorted(
        range(len(item["boxes"])), key=lambda i: hashlib.sha1(f"{round_id}|{item['id']}|{i}".encode()).hexdigest()
    )


def state(root: str) -> dict[str, Any]:
    """{round, done, total, item: {id, width, height, boxes (as shown)} or None when there is no round or all is answered}."""
    r = load(root)
    if not r:
        return dict(round=None, done=0, total=0, item=None)
    done = {a["id"] for a in answers(root, r["id"])}
    item = next((i for i in r["items"] if i["id"] not in done), None)
    shown = None
    if item:
        boxes = [item["boxes"][i] for i in order(r["id"], item)]
        shown = dict(id=item["id"], width=item["width"], height=item["height"], boxes=boxes)
    return dict(round=r["id"], done=len(done), total=len(r["items"]), item=shown)


def pick(root: str, round_id: str, item_id: str, choice: int | str, ms: int) -> None:
    """Record an answer: the number of a box as shown, LEAVE, NONE or SKIP. KeyError for an unknown round or item, ValueError for a bad or repeated answer."""
    with _lock:
        r = load(root)
        if not r or r["id"] != round_id:
            raise KeyError("the round has changed")
        item = next((i for i in r["items"] if i["id"] == item_id), None)
        if not item:
            raise KeyError("unknown picture")
        if any(a["id"] == item_id for a in answers(root, round_id)):
            raise ValueError("already answered")
        event: dict[str, Any] = dict(round=round_id, id=item_id, ms=ms, t=round(time.time(), 1))
        if isinstance(choice, int):
            if not 0 <= choice < len(item["boxes"]):
                raise ValueError("no such box")
            rank = order(round_id, item)[choice]
            event.update(choice="box", rank=rank, box=item["boxes"][rank])
        elif choice in (LEAVE, NONE, SKIP):
            event.update(choice=choice)
        else:
            raise ValueError("choice is a box number, leave, none or skip")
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
