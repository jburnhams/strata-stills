"""The doctor's rows that fail the run: a look bundle or denoise weights without the packages they need (2026-12-11: a bare `uv sync` took torch away, every
picture with a look failed and the doctor said ok)."""

import json
import sys

from stratastills import cli, denoise_ai, settings


def bundle(tmp_path, monkeypatch):
    (tmp_path / "manifest.json").write_text(json.dumps(dict(names=[], files={})))
    monkeypatch.setattr(settings, "look_dir", lambda: str(tmp_path))


def test_a_look_bundle_without_torch_is_broken(tmp_path, monkeypatch):
    bundle(tmp_path, monkeypatch)
    monkeypatch.setitem(sys.modules, "torch", None)
    status, text = cli.check_look()
    assert status == "broken" and "--inexact" in text


def test_a_look_bundle_with_torch_is_ok_and_so_is_no_bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "look_dir", lambda: str(tmp_path / "none"))
    assert cli.check_look()[0] == "ok"
    bundle(tmp_path, monkeypatch)
    monkeypatch.setitem(sys.modules, "torch", type(sys)("torch"))
    assert cli.check_look() == ("ok", str(tmp_path))


def test_denoise_weights_without_spandrel_are_broken_and_no_weights_are_fine(monkeypatch):
    monkeypatch.setitem(sys.modules, "spandrel", None)
    monkeypatch.setattr(denoise_ai, "available", lambda *a: True)
    assert cli.check_denoise()[0] == "broken"
    monkeypatch.setattr(denoise_ai, "available", lambda *a: False)
    assert cli.check_denoise()[0] == "ok"
