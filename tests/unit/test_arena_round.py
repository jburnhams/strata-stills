"""The arena's rounds (stratastills.arena_round): only the round's votes count, the old ones stay, and it says when it is done."""

import hashlib
import json
import os
import subprocess
import sys

from fastapi.testclient import TestClient

from stratastills import arena as AR
from stratastills import arena_round as R
from stratastills import look
from stratastills.server.app import create_app


def make(arena, names=("auto5", "auto8"), pics=40, **round_extra):
    (arena / "img").mkdir(parents=True)
    pool = {}
    for p in ["old"] + [f"p{i}" for i in range(pics)]:
        pool[p] = {}
        for n in names:
            data = f"jpg-{p}-{n}".encode()
            (arena / "img" / f"{p}-{n}.jpg").write_bytes(data)
            pool[p][n] = dict(file=f"img/{p}-{n}.jpg", hash=hashlib.sha1(data).hexdigest()[:16])
    (arena / "pool.json").write_text(json.dumps(pool))
    old = dict(pic="old", a=names[0], b=names[1], winner="a", t=1.0, ms=5)
    (arena / "votes.jsonl").write_text(json.dumps(old) + "\n")
    items = [dict(pic=f"p{i}", scene=f"s{i}", differs={"|".join(names): 6.0 if i else 0.2}) for i in range(pics)]
    (arena / "round.json").write_text(
        json.dumps(dict(name="2", started=2.0, candidates=list(names), items=items, **round_extra))
    )
    return pool


def test_a_round_starts_at_no_votes_keeps_the_old_ones_and_finishes(tmp_path, monkeypatch):
    arena = tmp_path / "arena"
    pool = make(arena)
    monkeypatch.setenv("STRATASTILLS_ARENA", str(arena))
    client = TestClient(create_app())
    now = client.get("/api/arena/round").json()["round"]
    assert now["votes"] == 0 and now["finished"] is None and "differ too little" in now["lines"][-1]
    assert client.get("/api/arena/ratings").json()["votes"] == 0
    assert client.get("/api/arena/ratings?all=true").json()["votes"] == 1
    seen = set()
    while (n := client.get("/api/arena/next")).status_code == 200:
        p = n.json()
        left = client.get("/arena/" + p["left"]).content.decode()
        client.get("/arena/" + p["right"])
        pic = left.split("-")[1]
        assert pic not in ("old", "p0") and pic not in seen  # never an old picture, a faint pair or a repeat
        seen.add(pic)
        assert p["pool"] == 40  # the header counts the round, not the old pictures or their votes
        assert p["votes"] == len(seen) - 1
        r = client.post("/api/arena/vote", json=dict(token=p["token"], choice="left" if "auto8" in left else "right"))
        assert r.json()["votes"] == len(seen)
    now = client.get("/api/arena/round").json()["round"]
    assert now["finished"] == "winner" and now["winner"] == "auto8" and "auto8 is preferred" in n.json()["detail"]
    assert any(line.startswith("auto5 is out") for line in now["lines"])
    assert client.get("/api/arena/ratings").json()["votes"] == now["votes"]
    assert client.post("/api/arena/undo").json()["votes"] == now["votes"] - 1
    assert client.get("/api/arena/round").json()["round"]["votes"] == now["votes"] - 1
    assert R.items(R.load(str(arena)), pool, blocked={("p1", "auto8")})[1].differs == {}


def test_a_skipped_pair_is_not_asked_again_and_pictures_can_run_out(tmp_path, monkeypatch):
    arena = tmp_path / "arena"
    make(arena, pics=3)
    monkeypatch.setenv("STRATASTILLS_ARENA", str(arena))
    client = TestClient(create_app())
    for _ in range(2):
        p = client.get("/api/arena/next").json()
        client.post("/api/arena/vote", json=dict(token=p["token"], choice="skip"))
    assert client.get("/api/arena/next").status_code == 404
    assert client.get("/api/arena/next?want=auto8").status_code == 200  # asked for by name: the plain picker


def test_a_new_round_only_adds_to_the_pool(tmp_path, monkeypatch):
    arena, img = tmp_path / "arena", tmp_path / "rendered"
    make(arena, pics=1)
    img.mkdir()
    (img / "abc.jpg").write_bytes(b"new")
    chosen = [dict(pic="n1", scene="s", camera="X", year="2025"), dict(pic="not-rendered", scene="t")]
    rendered = dict(
        n1=dict(entries=dict(auto5=dict(hash="abc"), auto8=dict(hash="abc")), differs={"auto5|auto8": 0.0}, face=False)
    )
    (tmp_path / "chosen.json").write_text(json.dumps(chosen))
    (tmp_path / "done.json").write_text(json.dumps(rendered))
    monkeypatch.setenv("STRATASTILLS_ARENA", str(arena))
    args = [
        "--chosen",
        str(tmp_path / "chosen.json"),
        "--rendered",
        str(tmp_path / "done.json"),
        "--img",
        str(img),
        "--name",
        "3",
        "--arena",
        str(arena),
    ]
    script = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "arena_new_round.py")
    subprocess.run([sys.executable, script, *args], check=True)
    assert R.load(str(arena))["name"] == "2"  # a dry run changes nothing
    subprocess.run([sys.executable, script, *args, "--write"], check=True)
    pool = json.loads((arena / "pool.json").read_text())
    assert set(pool) == {"old", "p0", "n1"}
    assert (arena / "img" / "round3" / "abc.jpg").read_bytes() == b"new"
    now = R.load(str(arena))
    assert now["name"] == "3" and [i["pic"] for i in now["items"]] == ["n1"]
    assert (arena / "round-2.json").exists() and (arena / "votes.jsonl").read_text().count("\n") == 1


def test_best_stays_auto5_until_the_round_has_a_winner_the_app_offers(tmp_path, monkeypatch):
    for winner, names, best in (("auto8", ("auto5", "auto8"), "auto8"), ("lut", ("auto5", "lut"), "auto5")):
        arena = tmp_path / winner / "arena"
        make(arena, names=names, pics=80)
        monkeypatch.setenv("STRATASTILLS_ARENA", str(arena))
        monkeypatch.setattr(look, "versions", lambda: ("auto5", "auto8"))
        rnd = R.load(str(arena))

        def vote(k, winner=winner, rnd=rnd, arena=arena):
            a, b = rnd["candidates"]
            v = dict(pic=f"p{k}", a=a, b=b, winner="a" if a == winner else "b", t=3.0 + k, ms=1)
            with open(arena / "votes.jsonl", "a") as f:
                f.write(json.dumps(v) + "\n")

        def best_now():
            look._round.clear()
            return look.winner()

        vote(0)
        vote(1)
        assert best_now() == "auto5"  # ahead, but nothing is decided
        for k in range(2, 70):
            vote(k)
        assert R.state(R.load(str(arena)), AR.load_votes(str(arena / "votes.jsonl"))).winner == winner
        assert best_now() == best
        look._round.clear()


def test_the_end_says_what_was_settled(tmp_path):
    arena = tmp_path / "arena"
    pool = make(arena, names=("auto5", "auto7", "auto8"), pics=30)
    rnd = R.load(str(arena))
    for i in rnd["items"]:
        i["differs"] = {"auto5|auto8": 6.0, "auto7|auto8": 6.0}
    votes = [dict(pic=f"p{k}", a="auto7", b="auto8", winner="tie", t=3.0 + k, ms=1) for k in range(1, 6)]
    said = R.progress(dict(rnd, max_votes=5), pool, votes)
    assert said["finished"] == "out of votes"
    assert "auto5, auto7 and auto8 could not be told apart (the round reached its limit" in said["lines"][1]


def test_crops_reorder_the_round_by_what_can_be_seen_and_are_served_without_names(tmp_path, monkeypatch):
    arena = tmp_path / "arena"
    make(arena, pics=4)
    (arena / "crop").mkdir()
    for n in ("auto5", "auto8"):
        (arena / "crop" / f"{n}.jpg").write_bytes(f"crop-{n}".encode())
    box = dict(kind="face", box=[0.1, 0.2, 0.3, 0.3], files={n: f"crop/{n}.jpg" for n in ("auto5", "auto8")})
    scores = {"p0": 1.0, "p1": 20.0, "p2": 9.0, "p3": 3.0}
    extra = {p: {"auto5|auto8": dict(score=d, boxes=[box])} for p, d in scores.items()}
    (arena / "crops-2.json").write_text(json.dumps(dict(visible=2.0, pics=extra)))
    monkeypatch.setenv("STRATASTILLS_ARENA", str(arena))
    rnd = R.load(str(arena))
    assert R.crops(rnd, "p1", "auto8", "auto5") == [box] and R.crops(rnd, "nope", "auto5", "auto8") == []
    client = TestClient(create_app())
    seen = []
    while (n := client.get("/api/arena/next")).status_code == 200:
        p = n.json()
        left = client.get("/arena/" + p["left"]).content.decode()
        (crop,) = p["crops"]
        assert "auto" not in json.dumps(crop) and crop["box"] == box["box"]
        assert client.get("/arena/" + crop["left"]).content.decode() == "crop-" + left.split("-")[2].split(".")[0]
        assert client.get("/arena/" + crop["right"]).status_code == 200
        assert client.get(f"/arena/img/{p['token']}/left/1").status_code == 404
        seen.append(left.split("-")[1])
        client.post("/api/arena/vote", json=dict(token=p["token"], choice="tie"))
    assert seen == ["p1", "p2", "p3"]  # biggest first; p0 is under the round's `visible`
    assert client.get("/arena/img/none/left/0").status_code == 404


def test_the_next_pair_is_not_the_one_on_screen(tmp_path, monkeypatch):
    arena = tmp_path / "arena"
    make(arena, pics=3)
    monkeypatch.setenv("STRATASTILLS_ARENA", str(arena))
    client = TestClient(create_app())

    def shown():
        p = client.get("/api/arena/next").json()
        return client.get("/arena/" + p["left"]).content.decode().split("-")[1]

    assert shown() != shown()


def test_hard_and_ordinary_are_told_apart_only_once_the_round_is_over(tmp_path):
    make(tmp_path / "arena", pics=4)
    rnd = R.load(str(tmp_path / "arena"))
    votes = [
        dict(pic="p1", a="auto5", b="auto8", winner="b", t=3.0),
        dict(pic="p2", a="auto8", b="auto5", winner="tie", t=3.0),
    ]
    assert R.by_group(rnd, votes) == []  # untagged
    for i in rnd["items"]:
        i["tags"] = dict(hard=i["pic"] == "p1")
    assert R.by_group(rnd, votes) == [
        "All pictures, chosen when shown: auto5 25% of 2, auto8 75% of 2.",
        "Harder pictures, chosen when shown: auto5 0% of 1, auto8 100% of 1.",
        "Ordinary pictures, chosen when shown: auto5 50% of 1, auto8 50% of 1.",
    ]
    pool = json.loads((tmp_path / "arena" / "pool.json").read_text())
    assert not any("pictures, chosen" in x for x in R.progress(rnd, pool, votes)["lines"])
    done = R.progress(dict(rnd, max_votes=2), pool, votes)["lines"]
    assert any(x.startswith("Harder pictures") for x in done)


def test_adding_pictures_to_a_round_keeps_its_start_and_votes(tmp_path, monkeypatch):
    arena, img = tmp_path / "arena", tmp_path / "rendered"
    make(arena, pics=2)
    monkeypatch.setenv("STRATASTILLS_ARENA", str(arena))
    client = TestClient(create_app())
    p = client.get("/api/arena/next").json()
    client.post("/api/arena/vote", json=dict(token=p["token"], choice="left"))
    before = R.load(str(arena))
    img.mkdir()
    (img / "h1.jpg").write_bytes(b"one")
    chosen = [dict(pic="new", scene="n", hard=True), dict(pic="p0", scene="s0")]
    entry = dict(file="x", hash="h1")
    rendered = {
        c["pic"]: dict(entries=dict(auto5=entry, auto8=entry), differs={"auto5|auto8": 3.0}, face=False) for c in chosen
    }
    (tmp_path / "chosen.json").write_text(json.dumps(chosen))
    (tmp_path / "done.json").write_text(json.dumps(rendered))
    (tmp_path / "tags.json").write_text(json.dumps(dict(p1=False)))
    script = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "arena_new_round.py")
    cmd = [sys.executable, script, "--chosen", str(tmp_path / "chosen.json"), "--rendered", str(tmp_path / "done.json")]
    cmd += [
        "--img",
        str(img),
        "--arena",
        str(arena),
        "--add",
        "--tags",
        str(tmp_path / "tags.json"),
        "--write",
        "--name",
    ]
    assert subprocess.run([*cmd, "9"], capture_output=True).returncode == 1  # not the running round
    subprocess.run([*cmd, "2"], check=True, capture_output=True)
    after = R.load(str(arena))
    assert after["started"] == before["started"] and after["candidates"] == before["candidates"]
    assert [i["pic"] for i in after["items"]] == ["p0", "p1", "new"]
    assert after["items"][1]["tags"] == dict(hard=False) and after["items"][2]["tags"]["hard"] is True
    assert client.get("/api/arena/round").json()["round"]["votes"] == 1
    assert list(arena.glob("round-2.before-add-*.json"))
    assert json.loads((arena / "pool.json").read_text())["p0"]["auto5"]["file"] == "img/p0-auto5.jpg"  # not replaced


def test_pairs_on_any_screen_are_not_handed_out_and_one_answered_elsewhere_counts_once(tmp_path, monkeypatch):
    arena = tmp_path / "arena"
    make(arena, pics=4)
    monkeypatch.setenv("STRATASTILLS_ARENA", str(arena))
    client = TestClient(create_app())

    def shown():
        p = client.get("/api/arena/next").json()
        return p["token"], client.get("/arena/" + p["left"]).content.decode().split("-")[1]

    got = [shown() for _ in range(3)]  # p0 differs too little: three pictures, three screens
    assert len({pic for _, pic in got}) == 3
    token, pic = shown()  # nothing else is left: one of them again
    first = next(t for t, p in got if p == pic)
    assert client.post("/api/arena/vote", json=dict(token=first, choice="tie")).json()["votes"] == 1
    again = client.post("/api/arena/vote", json=dict(token=token, choice="left")).json()
    assert again["skipped"] and again["votes"] == 1
    assert client.get("/api/arena/round").json()["round"]["votes"] == 1
