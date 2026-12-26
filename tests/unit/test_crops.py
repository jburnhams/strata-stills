"""Crop proposals (crops.py) and the round they are picked from (crops_round.py)."""

import json

import numpy as np
import pytest

from stratastills import crops, crops_round, settings


def face(x0, y0, x1, y1, score=0.9, nose=None):
    lm = [[0.0, 0.0]] * 30 + [[nose if nose is not None else (x0 + x1) / 2, (y0 + y1) / 2]]
    return dict(box=[x0, y0, x1, y1], score=score, lm=lm)


def test_faces_are_filtered_sorted_and_told_apart_by_where_they_look():
    found = [
        face(0.1, 0.1, 0.2, 0.2, nose=0.19),
        face(0.4, 0.2, 0.7, 0.6, nose=0.42),
        face(0.8, 0.8, 0.9, 0.9, score=0.2),
        face(0.5, 0.5, 0.51, 0.51),
        dict(box=[0.2, 0.2, 0.25, 0.3], score=0.9),
    ]
    got = crops.faces_of(found)
    assert [f.look for f in got] == [-1, 1, 0]


@pytest.mark.parametrize(("w", "h", "aspect"), [(6000, 4000, 1.5), (6000, 4000, 1.0), (4000, 6000, 4 / 3)])
def test_candidates_have_the_shape_and_stay_inside(w, h, aspect):
    b = crops.candidates(w, h, aspect)
    assert (b >= 0).all()
    assert (b <= 1).all()
    assert np.allclose((b[:, 2] - b[:, 0]) * w / ((b[:, 3] - b[:, 1]) * h), aspect, rtol=2e-3)


def test_features_have_one_row_per_box_with_or_without_faces():
    im = np.random.default_rng(1).integers(0, 255, (400, 600, 3), dtype=np.uint8)
    pic = crops.integrals(im)
    boxes = crops.candidates(600, 400, 1.5)
    with_face = crops.features(boxes, crops.faces_of([face(0.4, 0.2, 0.6, 0.5)]), pic)
    without = crops.features(boxes, [], pic)
    assert with_face.shape == without.shape
    assert len(with_face) == len(boxes)
    assert np.isfinite(with_face).all()


def test_different_leaves_out_near_copies_and_the_whole_frame():
    boxes = np.array([[0, 0, 1, 1], [0.1, 0.1, 0.9, 0.9], [0.11, 0.1, 0.91, 0.9], [0, 0, 0.5, 0.5]], float)
    assert crops.different(boxes, np.array([9.0, 3, 2, 1])) == [1, 3]
    assert crops.different(boxes, np.array([9.0, 3, 2, 1]), n=1) == [1]
    assert crops.shapes(6000, 4000) == [1.5, 4 / 3, 1.0]
    assert crops.shapes(4000, 6000)[1] == 0.75


@pytest.fixture
def round_dir(tmp_path, monkeypatch):
    items = [dict(id=i, width=600, height=400, boxes=[[0, 0, 0.5, 0.5], [0.5, 0.5, 1, 1]]) for i in ("a", "b")]
    (tmp_path / "round.json").write_text(json.dumps(dict(id="r1", items=items)))
    (tmp_path / "pictures").mkdir()
    (tmp_path / "pictures" / "a.jpg").write_bytes(b"jpg")
    monkeypatch.setenv("STRATASTILLS_CROPS", str(tmp_path))
    assert settings.crops_dir() == str(tmp_path)
    return str(tmp_path)


def test_a_round_is_answered_and_undone(round_dir):
    s = crops_round.state(round_dir)
    assert (s["done"], s["total"], s["item"]["id"]) == (0, 2, "a")
    crops_round.pick(round_dir, "r1", "a", 0, 100)
    [a] = crops_round.answers(round_dir, "r1")
    assert a["box"] == s["item"]["boxes"][0]  # the number is of the box as shown
    assert crops_round.state(round_dir)["item"]["id"] == "b"
    crops_round.pick(round_dir, "r1", "b", "leave", 5)
    assert crops_round.state(round_dir)["item"] is None
    assert crops_round.undo(round_dir)
    assert crops_round.state(round_dir)["item"]["id"] == "b"
    assert crops_round.undo(round_dir)
    assert not crops_round.undo(round_dir)


def test_bad_answers_are_refused(round_dir):
    for args, error in (
        (("r0", "a", 0), KeyError),
        (("r1", "z", 0), KeyError),
        (("r1", "a", 7), ValueError),
        (("r1", "a", "perhaps"), ValueError),
    ):
        with pytest.raises(error):
            crops_round.pick(round_dir, *args, 0)
    crops_round.pick(round_dir, "r1", "a", "skip", 0)
    with pytest.raises(ValueError, match="already"):
        crops_round.pick(round_dir, "r1", "a", "none", 0)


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
    assert c.post("/api/crops/pick", json=dict(round="r1", id="a", choice=1)).json()["done"] == 1
    assert c.post("/api/crops/pick", json=dict(round="r1", id="a", choice=1)).status_code == 400
    assert c.post("/api/crops/pick", json=dict(round="r9", id="a", choice=1)).status_code == 404
    assert c.post("/api/crops/undo").json()["done"] == 0
    assert c.post("/api/crops/undo").status_code == 404
