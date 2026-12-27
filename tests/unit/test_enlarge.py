import cv2
import numpy as np
import pytest
from PIL import Image
from test_detail import texture

from stratastills import enlarge
from stratastills import pipeline as PL
from stratastills import projects as P


@pytest.fixture
def proj(tmp_path, monkeypatch):
    monkeypatch.setenv("STRATASTILLS_PROJECTS", str(tmp_path / "projects"))
    monkeypatch.setenv("STRATASTILLS_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("STRATASTILLS_ENLARGE", "1")
    src = tmp_path / "src"
    src.mkdir()
    y = (texture(800, 600) * 255).astype(np.uint8)
    Image.fromarray(np.dstack([y, y, y])).save(src / "S_0001.JPG")
    d = P.create("E", [str(src)])
    sid = P.source_summaries(d["id"])[0]["id"]
    return d["id"], P.item_id(sid, "S_0001"), str(src / "S_0001.JPG")


def fake_upscale(calls):
    def run(role, params, **kw):
        calls.append((role, params["width"], params["height"]))
        im = cv2.resize(cv2.imread(params["image"]), (params["width"], params["height"]))
        cv2.imwrite(params["out"], im)
        return dict(path=params["out"], model="fake")

    return run


@pytest.mark.parametrize(
    "mode,size,to",
    [
        ("auto", "auto", None),  # no size asked for: nothing changes
        ("auto", None, None),
        ("auto", "600", None),  # less than it has
        ("auto", "1000", 1000),
        ("auto", "9000", 9000),
        ("off", "1000", None),
        (1200, "auto", 1200),
        (100, "auto", None),  # never smaller than the source
    ],
)
def test_plan(proj, mode, size, to):
    _, _, path = proj
    got = enlarge.plan(path, mode, size)
    assert (got and got["to"]) == to


def test_only_an_enlarged_picture_gets_another_key(proj, monkeypatch):
    pid, iid, _ = proj
    calls = []
    monkeypatch.setattr(enlarge.models, "run", fake_upscale(calls))
    bigger = dict(size="1600")
    on, _ = PL.find_existing(pid, iid, options=bigger)
    off, _ = PL.find_existing(pid, iid, options=dict(bigger, enlarge="off"))
    v = PL.source_variant(P.get_item(pid, iid))
    assert on != off == PL.stage_key(iid, v["id"], PL.resolve(options=bigger), True)
    assert PL.find_existing(pid, iid)[0] == PL.stage_key(iid, v["id"], PL.resolve(), True)
    rec = PL.generate(pid, iid, options=bigger)
    assert rec["key"] == on and rec["enlarge"]["applied"] and max(rec["output"]) == 1600
    assert calls == [("upscale", 1600, 1200)] and rec["size"]["long_side"] == 1600
    assert PL.generate(pid, iid, options=bigger)["existing"]


def test_without_the_service_the_picture_is_made_as_before(proj, monkeypatch):
    pid, iid, _ = proj

    def away(*a, **kw):
        raise RuntimeError("not reachable")

    monkeypatch.setattr(enlarge.models, "run", away)
    bigger = dict(size="1600")
    wanted, _ = PL.find_existing(pid, iid, options=bigger)
    rec = PL.generate(pid, iid, options=bigger)
    assert rec["enlarge"]["applied"] is False and "not reachable" in rec["enlarge"]["reason"]
    assert rec["key"] != wanted and max(rec["output"]) <= 800
    calls = []
    monkeypatch.setattr(enlarge.models, "run", fake_upscale(calls))
    assert PL.generate(pid, iid, options=bigger)["key"] == wanted and calls  # made once the service is back
