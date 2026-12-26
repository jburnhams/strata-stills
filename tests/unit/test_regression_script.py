import importlib.util
import json
import os

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "regression", os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "regression.py")
)
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)


def grey(level):
    return np.full((120, 160, 3), level, np.uint8)


def judged(win, bad=()):
    return dict(win=win, bad=list(bad))


def test_a_keep_that_moves_away_is_worse_and_a_fix_that_moves_toward_is_fixed():
    shown = dict(a=grey(100), b=grey(160))
    assert R.judge(judged("a"), grey(100), grey(101), shown) == ("keep", "unchanged")
    assert R.judge(judged("a"), grey(100), grey(130), shown) == ("keep", "worse")
    assert R.judge(judged("b"), grey(100), grey(130), shown) == ("fix", "fixed")
    assert R.judge(judged("same"), grey(100), grey(130), shown) == ("keep", "worse")
    assert R.judge(judged("none", ["a"]), grey(100), None, shown) == ("fix", "unchanged")


def test_what_was_never_shown_can_neither_pass_nor_fail():
    shown = dict(a=grey(160), b=grey(200))
    assert R.judge(judged("a"), grey(100), grey(60), shown) == ("unknown", "away")
    assert R.judge(judged("a"), grey(100), grey(140), shown) == ("unknown", "toward")
    assert R.judge(judged("same"), grey(100), grey(140), shown) == ("unknown", "needs your eye")


def test_shoots_are_split_whole():
    assert R.part("/x/shoot/1.ARW") == R.part("/x/shoot/2.ARW")


def test_a_comparison_with_missing_pictures_or_nothing_to_check_fails(tmp_path):
    missing = [dict(id="a", source="s", raw="/x/shoot/1.ARW", win="a", bad=[], shown={})]
    for judgements in (missing, []):
        assert R.compare(str(tmp_path), judgements, "today", "today", "all") == 1


def test_a_superseded_judgement_is_kept_in_the_file_and_not_tested(tmp_path, monkeypatch):
    old = dict(id="a", superseded="b", raw="/x/a.jpg", source="s", shown={}, win="same", bad=[])
    (tmp_path / "set.json").write_text(json.dumps([old, dict(old, id="b", superseded=None)]))
    seen = []
    monkeypatch.setattr(R, "run", lambda folder, judged, name: seen.extend(j["id"] for j in judged))
    assert R.main(["--set", str(tmp_path), "run", "--name", "n"]) == 0
    assert seen == ["b"]
