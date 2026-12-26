"""A round of the arena: a fresh set of pictures and candidates, raced to a conclusion (strata_python.versus).

`<arena dir>/round.json` starts one: {"name", "started": unix time, "candidates": [variant, ...], "max_votes", "visible",
"items": [{"pic", "scene", "differs": {"a|b" (names sorted): mean CIELAB distance}, "tags": {...}}]}. Nothing old is
removed: earlier votes, flags and pictures stay where they are; while a round exists the pair choice, the ratings and
'best' read only its votes. Deleting the file goes back to the arena without rounds."""

import json
import os

from strata_python import versus

EARLY = 20
VISIBLE = 1.0  # mean CIELAB distance under which two versions look the same: never shown


def load(root):
    """The round, or None. An unreadable file is an error: silently falling back would mix rounds."""
    f = os.path.join(root, "round.json")
    if not os.path.isfile(f):
        return None
    with open(f, encoding="utf8") as h:
        return json.load(h)


def votes_of(rnd, votes):
    """The votes that belong to the round: its pictures, its candidates, cast since it began."""
    pics = {i["pic"] for i in rnd["items"]}
    names = set(rnd["candidates"])
    return [
        v for v in votes if v["pic"] in pics and v["a"] in names and v["b"] in names and v.get("t", 0) >= rnd["started"]
    ]


def casts(rnd, votes):
    return [versus.Cast(v["pic"], v["a"], v["b"], v["winner"]) for v in votes_of(rnd, votes)]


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
    ((picture, a, b), names sorted) are not offered again."""
    shown = [
        i
        if not skipped
        else versus.Item(i.name, {p: d for p, d in i.differs.items() if (i.name, *p) not in skipped}, i.scene)
        for i in items(rnd, pool, blocked)
    ]
    return versus.next_pair(state(rnd, votes), shown, casts(rnd, votes), rng, visible=rnd.get("visible", VISIBLE))


def _listed(names):
    names = sorted(names)
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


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
    same = sum(d <= visible for d in pairs)
    if pairs and same:
        lines.append(
            f"{round(100 * same / len(pairs))}% of picture pairs look the same and are never shown, so a winner is better where versions differ."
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
