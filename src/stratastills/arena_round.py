"""A round of the arena: a fresh set of pictures and candidates, raced to a conclusion (strata_python.versus).

`<arena dir>/round.json` starts one: {"name", "started": unix time, "candidates": [variant, ...], "max_votes", "visible",
"items": [{"pic", "scene", "differs": {"a|b" (names sorted): mean CIELAB distance}, "tags": {...}}]}. Nothing old is
removed: earlier votes, flags and pictures stay where they are; while a round exists the pair choice and the ratings
read only its votes ('best' reads none: look.BEST). Deleting the file goes back to the arena without rounds.

`crops-<name>.json` beside it (scripts/arena_round_crops.py), when there, replaces `differs` with how visibly a pair
differs where it matters (faces and the areas that differ most, not only the whole frame), sets `visible`, and names the
close-ups of each pair; a picture not in it yet is not shown."""

import json
import os
from collections import Counter

from strata_python import versus

EARLY = 20
VISIBLE = 1.0  # difference under which two versions look the same: never shown
NEAR = 0.8  # pictures within this share of the biggest difference left are as good: the choice among them is random


def load(root):
    """The round, or None. An unreadable file is an error: silently falling back would mix rounds."""
    f = os.path.join(root, "round.json")
    if not os.path.isfile(f):
        return None
    with open(f, encoding="utf8") as h:
        rnd = json.load(h)
    c = os.path.join(root, f"crops-{rnd['name']}.json")
    if os.path.isfile(c):
        with open(c, encoding="utf8") as h:
            extra = json.load(h)
        rnd["visible"] = extra["visible"]
        for i in rnd["items"]:
            got = extra["pics"].get(i["pic"], {})
            for key in i["differs"]:
                i["differs"][key] = got[key]["score"] if key in got else 0.0  # no close-ups yet: not shown yet
            i["crops"] = {key: m["boxes"] for key, m in got.items()}
    return rnd


def crops(rnd, pic, a, b):
    """The close-ups of a pair: [{"kind", "box": [x, y, w, h], "files": {version: file}}]."""
    item = next((i for i in rnd["items"] if i["pic"] == pic), {})
    return item.get("crops", {}).get("|".join(sorted((a, b))), [])


def votes_of(rnd, votes):
    """The votes that belong to the round: its pictures, its candidates, cast since it began."""
    pics = {i["pic"] for i in rnd["items"]}
    names = set(rnd["candidates"])
    return [
        v for v in votes if v["pic"] in pics and v["a"] in names and v["b"] in names and v.get("t", 0) >= rnd["started"]
    ]


def casts(rnd, votes):
    return [versus.Cast(v["pic"], v["a"], v["b"], v["winner"]) for v in votes_of(rnd, votes)]


def answered(rnd, votes, pic, a, b):
    """Whether the round already has an answer about this pair of versions of this picture."""
    return any(v["pic"] == pic and {v["a"], v["b"]} == {a, b} for v in votes_of(rnd, votes))


def state(rnd, votes):
    return versus.state(rnd["candidates"], casts(rnd, votes), max_votes=rnd.get("max_votes"))


def items(rnd, pool, blocked=()):
    """The round's pictures as they can be shown now: a version missing from the pool or with an open flag is left out,
    as is a pair whose two files are the same."""
    out = []
    for i in rnd["items"]:
        entries = pool.get(i["pic"]) or {}
        differs = {}
        for key, d in i["differs"].items():
            a, b = key.split("|")
            if a in entries and b in entries and entries[a]["hash"] != entries[b]["hash"]:
                if (i["pic"], a) not in blocked and (i["pic"], b) not in blocked:
                    differs[(a, b)] = d
        out.append(versus.Item(i["pic"], differs, i.get("scene", "")))
    return out


def next_pair(rnd, pool, votes, rng, blocked=(), skipped=()):
    """(picture, left, right), or None when the round is decided or has nothing left to show. `skipped` pairs
    ((picture, a, b), names sorted) are not offered.

    Which two versions is versus.order's choice; which picture depends on the pictures alone, never on who is ahead: the
    biggest difference left first, among near equals the scene judged least, and sides at random."""
    now = state(rnd, votes)
    if now.finished or len(now.alive) < 2:
        return None
    shown = items(rnd, pool, blocked)
    cast = casts(rnd, votes)
    done = {(v.item, *sorted((v.a, v.b))) for v in cast} | set(skipped)
    scene = {i.name: i.scene or i.name for i in shown}
    used = Counter(scene[v.item] for v in cast if v.item in scene)
    visible = rnd.get("visible", VISIBLE)
    for x, y in versus.order(now, rng):
        open_ = [(i.differs[(x, y)], i.name) for i in shown if i.differs.get((x, y), 0) > visible]
        open_ = [(d, n) for d, n in open_ if (n, x, y) not in done]
        if not open_:
            continue
        top = max(d for d, _ in open_)
        near = [n for d, n in open_ if d >= NEAR * top]
        least = min(used[scene[n]] for n in near)
        name = rng.choice([n for n in near if used[scene[n]] == least])
        return (name, x, y) if rng.random() < 0.5 else (name, y, x)
    return None


def _listed(names):
    names = sorted(names)
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def by_group(rnd, votes):
    """How often each version was chosen when shown ("same" counts half), on all pictures and on those tagged hard or
    not. Said only when a round is over, so that it cannot steer the answers."""
    hard = {i["pic"]: i["tags"]["hard"] for i in rnd["items"] if "hard" in i.get("tags", {})}
    if not hard:
        return []
    lines = []
    cast = casts(rnd, votes)
    for name, group in (("All", None), ("Harder", True), ("Ordinary", False)):
        some = [v for v in cast if v.winner in versus.SCORE and (group is None or hard.get(v.item) is group)]
        shares = []
        for c in rnd["candidates"]:
            got = [versus.SCORE[v.winner] if v.a == c else 1 - versus.SCORE[v.winner] for v in some if c in (v.a, v.b)]
            if got:
                shares.append(f"{c} {round(100 * sum(got) / len(got))}% of {len(got)}")
        if shares:
            lines.append(f"{name} pictures, chosen when shown: {', '.join(shares)}.")
    return lines


def progress(rnd, pool, votes):
    """Where the round stands, in the words the page shows."""
    st = state(rnd, votes)
    visible = rnd.get("visible", VISIBLE)
    pairs = [d for i in rnd["items"] for d in i["differs"].values()]
    lines = [f"{st.votes} answer{'' if st.votes == 1 else 's'} so far."]
    finished = st.finished
    if finished is None and next_pair(rnd, pool, votes, __import__("random").Random(0)) is None:
        finished = "out of pictures"
    if finished == "winner":
        lines.append(f"Finished: {st.winner} is preferred.")
    elif finished:
        why = {
            "no difference": "there is no difference that matters between them",
            "out of votes": "the round reached its limit of answers",
            "out of pictures": "no unseen pictures are left to tell them apart",
        }[finished]
        settled = f"{_listed(list(st.out))} {'is' if len(st.out) == 1 else 'are'} out; " if st.out else ""
        lines.append(f"Finished: {settled}{_listed(st.alive)} could not be told apart ({why}).")
    else:
        if st.votes >= EARLY:  # before that, who leads and how far to go are noise
            lines.append(f"{st.alive[0]} is ahead.")
        if st.votes >= EARLY and st.votes_left is not None:
            lines.append(f"Roughly {max(10, round(st.votes_left, -1))} more answers to decide.")
    lines += [
        f"{name} is out: chosen {round(100 * o.share)}% of the time over {o.votes} answers, mostly beaten by {o.best}."
        for name, o in st.out.items()
    ]
    if finished:
        lines += by_group(rnd, votes)
    same = sum(d <= visible for d in pairs)
    if pairs and same:
        lines.append(
            f"{round(100 * same / len(pairs))}% of picture pairs differ too little to judge and are not shown, so a winner is better where versions differ. The biggest differences come first."
        )
    return dict(
        name=rnd["name"],
        finished=finished,
        winner=st.winner,
        leader=st.alive[0] if st.votes else None,
        alive=list(st.alive),
        votes=st.votes,
        votes_left=st.votes_left,
        lines=lines,
    )
