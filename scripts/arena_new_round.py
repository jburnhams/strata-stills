"""Start a new arena round (src/stratastills/arena_round.py) from pictures already rendered: add them to the pool and write round.json. PRIVATE pictures.

  python scripts/arena_new_round.py --chosen chosen.json --rendered done.json --img DIR --name 2 [--arena DIR] [--write]

`chosen` lists the photos with their tags (scripts/arena_round_choose.py), `rendered` what scripts/arena_round_render.py made. Without --write it only says what it
would do. It only adds: pictures go to <arena>/img/round<name>/, pool rows are added to the store the server uses (STRATASTILLS_DATABASE_URL, else pool.json; for the
live database also STRATA_DB_LIVE=1), earlier pictures, votes and flags are not touched. An earlier round.json is kept as round-<its name>.json.

With --add the pictures join the running round <name> instead: its start, candidates, limit and votes stay, and round.json is first copied to
round-<name>.before-add-<time>.json. --tags {picture: true/false} marks the pictures already in it as hard or not."""

import argparse
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from stratastills import arena_store, settings

TAGS = ("camera", "lens", "year", "light", "edited", "hard")


def build(chosen, rendered, name, started):
    """(pool entries, round) for the pictures that were rendered."""
    pool, items = {}, []
    for c in chosen:
        got = rendered.get(c["pic"])
        if not got:
            continue
        pool[c["pic"]] = {
            v: dict(file=f"img/round{name}/{e['hash']}.jpg", hash=e["hash"]) for v, e in got["entries"].items()
        }
        tags = {k: c[k] for k in TAGS if k in c}
        items.append(dict(pic=c["pic"], scene=c["scene"], differs=got["differs"], tags=dict(tags, face=got["face"])))
    candidates = sorted({v for vs in pool.values() for v in vs})
    return pool, dict(name=name, started=started, candidates=candidates, max_votes=500, items=items)


def extend(old, new, tags):
    """The running round `old` with the pictures of `new` that it does not have, and `hard` set from `tags` on its own."""
    have = {i["pic"] for i in old["items"]}
    items = [
        dict(i, tags=dict(i.get("tags", {}), hard=tags[i["pic"]])) if i["pic"] in tags else i for i in old["items"]
    ]
    return dict(old, items=items + [i for i in new["items"] if i["pic"] not in have])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for a in ("chosen", "rendered", "img", "name"):
        ap.add_argument("--" + a, required=True)
    ap.add_argument("--arena", default=settings.arena_dir())
    ap.add_argument("--add", action="store_true", help="add to the running round instead of starting one")
    ap.add_argument("--tags", help="with --add: {picture: hard} for the pictures already in the round")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    chosen, rendered = (json.load(open(f, encoding="utf8")) for f in (a.chosen, a.rendered))
    pool, rnd = build(chosen, rendered, a.name, round(time.time(), 1))
    f = os.path.join(a.arena, "round.json")
    old = None
    if os.path.exists(f):
        with open(f, encoding="utf8") as h:
            old = json.load(h)
    if a.add:
        if not old or old["name"] != a.name:
            print(f"no running round {a.name} to add to")
            return 1
        tags = {}
        if a.tags:
            with open(a.tags, encoding="utf8") as h:
                tags = json.load(h)
        have = {i["pic"] for i in old["items"]}
        pool = {p: v for p, v in pool.items() if p not in have}
        rnd = extend(old, rnd, tags)
    store = arena_store.get()
    print(f"round {a.name}: {len(rnd['items'])} pictures, {', '.join(rnd['candidates'])}; pool in {store.kind}")
    if not a.write:
        print("dry run: nothing written (use --write)")
        return 0
    os.environ["STRATASTILLS_ARENA"] = a.arena
    dest = os.path.join(a.arena, "img", f"round{a.name}")
    os.makedirs(dest, exist_ok=True)
    for vs in pool.values():
        for e in vs.values():
            shutil.copyfile(os.path.join(a.img, f"{e['hash']}.jpg"), os.path.join(a.arena, e["file"]))
    store.add_pictures(pool)
    if a.add:
        shutil.copyfile(f, os.path.join(a.arena, f"round-{a.name}.before-add-{int(time.time())}.json"))
    elif old:
        os.replace(f, os.path.join(a.arena, f"round-{old['name']}.json"))
    with open(f + ".tmp", "w", encoding="utf8") as h:
        json.dump(rnd, h)
    os.replace(f + ".tmp", f)
    print("added" if a.add else "started")
    return 0


if __name__ == "__main__":
    sys.exit(main())
