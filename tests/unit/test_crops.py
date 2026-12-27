"""Crop proposals (crops.py: angle and box together) and the round they are picked from (crops_round.py)."""

import json
import math
import pathlib

import numpy as np
import pytest

from stratastills import composition, crops, crops_round, settings


@pytest.mark.parametrize(("w", "h", "aspect"), [(6000, 4000, 1.5), (6000, 4000, 1.0), (4000, 6000, 4 / 3)])
@pytest.mark.parametrize("angle", [0.0, -3.0])
def test_candidates_have_the_shape_and_show_no_blank_corner(w, h, aspect, angle):
    b = crops.candidates(w, h, aspect, angle)
    assert len(b) > 100
    assert crops.inside(b, angle, w, h).all()
    assert np.allclose((b[:, 2] - b[:, 0]) * w / ((b[:, 3] - b[:, 1]) * h), aspect, rtol=2e-3)


def test_the_whole_frame_is_not_inside_a_turned_picture():
    assert list(crops.inside(np.array([[0, 0, 1, 1], [0.2, 0.2, 0.8, 0.8]]), 3, 600, 400)) == [False, True]


def test_points_turn_as_cv2_turns_the_picture():
    [[x, y]] = crops.turn_points([1.0, 0.5], 90, 400, 400)
    assert (x, y) == pytest.approx((0.5, 0.0))


def test_angles_worth_trying():
    assert crops.angles(crops.Found()) == [0]
    assert crops.angles(crops.Found(roll=2.0, tilt=2.1)) == [0, 2.0, 1.0]
    assert crops.angles(crops.Found(roll=20.0, tilt=math.nan)) == [0]
    assert crops.angles(crops.Found(roll=2.0, roll_unsure=5.0)) == [0]


def test_a_scene_moves_what_was_found_with_the_turn():
    im = np.random.default_rng(1).integers(0, 255, (400, 600, 3), dtype=np.uint8)
    kp = [[0.5, 0.9, 0.9]] * 17
    lm = [[0.0, 0.0]] * 30 + [[0.29, 0.3]]
    found = crops.Found(
        faces=[
            dict(box=[0.1, 0.2, 0.3, 0.5], score=0.9, lm=lm),
            dict(box=[0.5, 0.2, 0.6, 0.4], score=0.9),
            dict(box=[0.8, 0.8, 0.9, 0.9], score=0.2),
        ],
        people=[dict(box=[0.4, 0.1, 0.6, 1.0], kp=kp), dict(box=[0.0, 0.0, 0.1, 0.1])],
        objects=[["person", 0.9, [0, 0, 1, 1]], ["cup", 0.8, [0.1, 0.1, 0.2, 0.2]]],
    )
    s = crops.scene(im, found)
    assert [look for _, look in s.faces] == [1, 0]
    assert (len(s.people), len(s.objects), len(s.joints)) == (2, 1, 8)
    turned = crops.scene(im, found, 5.0)
    assert turned.objects[0][0] != s.objects[0][0]
    boxes = crops.candidates(600, 400, 1.5, 5.0)
    assert composition.features(turned, boxes).shape == (len(boxes), len(composition.columns()))


def test_different_leaves_out_near_copies_unless_the_angle_differs():
    boxes = np.array([[0.1, 0.1, 0.9, 0.9], [0.11, 0.1, 0.91, 0.9], [0.11, 0.1, 0.91, 0.9], [0, 0, 0.5, 0.5]], float)
    turns = np.array([0.0, 0.0, 2.0, 0.0])
    assert crops.different(boxes, turns, np.array([9.0, 3, 2, 1])) == [0, 2, 3]
    assert crops.different(boxes, turns, np.array([9.0, 3, 2, 1]), n=1) == [0]
    assert list(crops.shapes(6000, 4000).values()) == [1.5, 1.0, 5 / 4, 4 / 3, 16 / 9]
    assert crops.shapes(4000, 6000)["4:5"] == 4 / 5


@pytest.fixture
def round_dir(tmp_path, monkeypatch):
    props = [dict(angle=0.0, box=[0, 0, 0.5, 0.5], why=["thirds"]), dict(angle=2.0, box=[0.3, 0.3, 0.7, 0.7], why=[])]
    ratios = [dict(name=n, proposals=props) for n in ("original", "1:1")]
    items = [dict(id=i, width=600, height=400, ratios=ratios) for i in ("a", "b", "c")]
    (tmp_path / "round2.json").write_text(json.dumps(dict(id="r1", items=items)))
    (tmp_path / "pictures").mkdir()
    (tmp_path / "pictures" / "a.jpg").write_bytes(b"jpg")
    monkeypatch.setenv("STRATASTILLS_CROPS", str(tmp_path))
    assert settings.crops_dir() == str(tmp_path)
    return str(tmp_path)


def use(root, ratio, n, item="a", angle=None, box=None):
    shown = next(r for r in crops_round.state(root)["item"]["ratios"] if r["name"] == ratio)["proposals"][n]
    crops_round.pick(root, "r1", item, ratio, n, 5, shown["angle"] if angle is None else angle, box or shown["box"])
    return shown


def test_one_question_a_picture_turning_round_the_shapes_and_the_comparison(round_dir):
    s = crops_round.state(round_dir)
    assert (s["done"], s["undo"], s["item"]["ask"], [r["name"] for r in s["item"]["ratios"]]) == (
        0,
        False,
        "shape",
        ["original"],
    )
    shown = use(round_dir, "original", 0)
    [a] = crops_round.answers(round_dir, "r1")
    assert (a["asked"], a["box"], a["nudged"]) == ("original", shown["box"], False)  # the number is of it as shown
    s = crops_round.state(round_dir)
    assert (s["done"], s["item"]["id"], s["item"]["ask"]) == (1, "b", "shape")
    assert s["item"]["ratios"][0]["name"] == "1:1"
    crops_round.pick(round_dir, "r1", "b", "1:1", "none")
    s = crops_round.state(round_dir)
    assert (s["done"], s["item"]["ask"]) == (2, "compare")
    assert sorted(r["name"] for r in s["item"]["ratios"]) == ["1:1", "original"]
    assert all(r["answer"]["box"] == [0, 0, 0.5, 0.5] for r in s["item"]["ratios"])  # the ranker's first of each
    crops_round.pick(round_dir, "r1", "c", None, "1:1")
    last = crops_round.answers(round_dir, "r1")[-1]
    assert (last["asked"], last["box"]) == ("compare", [0, 0, 0.5, 0.5])
    assert crops_round.state(round_dir)["item"] is None


def test_the_other_shapes_make_the_full_set_answered_and_undone(round_dir):
    crops_round.pick(round_dir, "r1", "a", None, "more")
    s = crops_round.state(round_dir)
    assert (s["item"]["ask"], s["undo"], len(s["item"]["ratios"])) == ("full", True, 2)
    use(round_dir, "original", 0)
    use(round_dir, "1:1", 1, angle=1.0, box=[0.3, 0.3, 0.7, 0.7])
    _, _, b = crops_round.answers(round_dir, "r1")
    assert (b["asked"], b["angle"], b["nudged"]) == ("full", 1.0, True)
    assert crops_round.state(round_dir)["done"] == 0
    crops_round.pick(round_dir, "r1", "a", None, "1:1")
    assert crops_round.state(round_dir)["item"]["id"] == "b"
    while crops_round.undo(round_dir):
        pass
    assert crops_round.state(round_dir)["item"]["ask"] == "shape"


def test_answers_from_when_every_shape_was_asked_still_count(round_dir):
    old = dict(round="r1", id="a", step="ratio", ratio="1:1", choice="none", ms=1, t=1.0)
    (pathlib.Path(round_dir) / "answers.jsonl").write_text(json.dumps(old) + "\n")
    s = crops_round.state(round_dir)
    assert (s["done"], s["item"]["id"]) == (1, "b")


def test_the_frame_as_taken_answers_the_cameras_shape_only(round_dir):
    crops_round.pick(round_dir, "r1", "a", "original", "leave")
    [a] = crops_round.answers(round_dir, "r1")
    assert (a["asked"], a["choice"], "box" in a) == ("original", "leave", False)
    assert crops_round.state(round_dir)["item"]["id"] == "b"
    with pytest.raises(ValueError):
        crops_round.pick(round_dir, "r1", "b", "1:1", "leave")


@pytest.mark.parametrize("choice", ["leave", "skip"])
def test_a_picture_can_be_left_or_skipped_without_a_winner(round_dir, choice):
    crops_round.pick(round_dir, "r1", "a", None, choice)
    [a] = crops_round.answers(round_dir, "r1")
    assert (a["choice"], "box" in a) == (choice, False)
    assert crops_round.state(round_dir)["item"]["id"] == "b"


def test_bad_answers_are_refused(round_dir):
    box = [0.3, 0.3, 0.7, 0.7]
    for args, error in (
        (("r0", "a", "original", "none"), KeyError),
        (("r1", "z", "original", "none"), KeyError),
        (("r1", "a", "3:2", "none"), KeyError),
        (("r1", "a", "1:1", "none"), ValueError),
        (("r1", "a", "original", 7), ValueError),
        (("r1", "a", "original", 0), ValueError),
        (("r1", "a", "original", 0, 0, 40.0, box), ValueError),
        (("r1", "a", "original", 0, 0, 5.0, [0, 0, 1, 1]), ValueError),
        (("r1", "a", None, "1:1"), ValueError),
    ):
        with pytest.raises(error):
            crops_round.pick(round_dir, *args)
    crops_round.pick(round_dir, "r1", "a", "original", "none")
    with pytest.raises(ValueError, match="already"):
        crops_round.pick(round_dir, "r1", "a", "original", "none")
    with pytest.raises(ValueError, match="already"):
        crops_round.pick(round_dir, "r1", "a", None, "more")


def test_only_pictures_of_the_round_are_served(round_dir, tmp_path):
    assert crops_round.picture(round_dir, "a")
    assert crops_round.picture(round_dir, "b") is None  # in the round, no file
    assert crops_round.picture(round_dir, "../round") is None
    assert crops_round.state(str(tmp_path / "nothing"))["round"] is None
    assert not crops_round.undo(str(tmp_path / "nothing"))


def test_server(round_dir):
    from fastapi.testclient import TestClient

    from stratastills.server.app import create_app

    c = TestClient(create_app())
    assert c.get("/crops/").status_code == 200
    assert c.get("/crops", follow_redirects=False).status_code == 307
    assert c.get("/api/crops/next").json()["item"]["id"] == "a"
    assert c.get("/api/crops/image/a").content == b"jpg"
    assert c.get("/api/crops/image/b").status_code == 404
    none = dict(round="r1", id="a", ratio="original", choice="none")
    assert c.post("/api/crops/pick", json=none).status_code == 200
    assert c.post("/api/crops/pick", json=none).status_code == 400
    assert c.post("/api/crops/pick", json=dict(none, round="r9")).status_code == 404
    assert c.get("/api/crops/next").json()["done"] == 1
    assert c.post("/api/crops/undo").json()["done"] == 0
    assert c.post("/api/crops/undo").status_code == 404


def test_level_estimate_is_kept_only_when_asked_successfully_and_shown_only_when_sure(round_dir, monkeypatch):
    calls = []
    answer: dict = {}

    def run(role, params, app, **kw):
        calls.append(role)
        if not answer:
            raise RuntimeError("unknown role")
        return dict(answer)

    monkeypatch.setattr(crops_round.models, "run", run)
    monkeypatch.setattr(crops_round, "_failed", {})
    root = str(round_dir)
    (pathlib.Path(root) / "pictures" / "b.jpg").write_bytes(b"jpg")
    assert crops_round.level(root, "a") is None and crops_round.level(root, "a") is None
    assert calls == ["photo-level"]  # a failure is not asked again at once, nor kept
    crops_round._failed.clear()
    answer.update(turn=-1.234, roll_uncertainty=0.5)
    assert crops_round.level(root, "a") == -1.23 and crops_round.level(root, "a") == -1.23
    assert len(calls) == 2
    answer.update(roll_uncertainty=9.0)
    assert crops_round.level(root, "b") is None  # unsure: no mark
    with pytest.raises(KeyError):
        crops_round.level(root, "nope")


def test_same_and_a_turned_winner_and_the_level_are_recorded(round_dir, monkeypatch):
    monkeypatch.setattr(crops_round.models, "run", lambda *a, **k: dict(turn=1.0, roll_uncertainty=0.2))
    root = str(round_dir)
    crops_round.level(root, "a")
    crops_round.pick(root, "r1", "a", "original", "same")
    said = crops_round.answers(root, "r1")[-1]
    assert said["choice"] == "same" and said["level"] == 1.0
    assert crops_round.state(root)["done"] == 1


def test_a_turned_winner_the_crop_rule_and_a_broken_level_line(round_dir):
    path = pathlib.Path(round_dir) / "round2.json"
    r = json.loads(path.read_text())
    r["items"][0]["crop_confidence"], r["items"][1]["crop_confidence"] = 0.95, 0.6
    path.write_text(json.dumps(r))
    assert crops_round.state(round_dir)["item"]["crops_first"] is True
    (pathlib.Path(round_dir) / "levels.jsonl").write_text('{"round": "r1", "id"')
    crops_round.pick(round_dir, "r1", "a", "original", "none")
    assert crops_round.state(round_dir)["item"]["crops_first"] is False
    crops_round.pick(round_dir, "r1", "b", "1:1", "none")
    shown = crops_round.state(round_dir)["item"]
    assert shown["ask"] == "compare"
    crops_round.pick(round_dir, "r1", "c", None, "1:1", angle=1.0, box=[0.3, 0.3, 0.7, 0.7])
    said = crops_round.answers(round_dir, "r1")[-1]
    assert (said["angle"], said["box"], said["shown_angle"], said["nudged"]) == (1.0, [0.3, 0.3, 0.7, 0.7], 0.0, True)
