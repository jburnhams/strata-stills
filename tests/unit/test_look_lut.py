"""auto8 (stratastills/look/lut.py): the lookup table on a picture, and the version's manners around missing weights. Synthetic data; the network is an untrained one."""

import json
import os
import pickle
import sys

import numpy as np
import pytest
import torch

from stratastills import look
from stratastills import pipeline as PL
from stratastills.look import apply as A
from stratastills.look import features as F
from stratastills.look import lut as L

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))
import export_look_bundle as export


class Const:
    def __init__(self, v):
        self.v = v

    def predict(self, X):
        return np.full(len(X), self.v)


def table(f, n=17):
    """A table of shape (3 [r,g,b], B, G, R) that sends each channel through `f`."""
    g = np.linspace(0, 1, n, dtype=np.float32)
    b, gr, r = np.meshgrid(g, g, g, indexing="ij")
    return f(np.stack([r, gr, b])).astype(np.float32)


def noise(h=40, w=60, seed=0):
    return (np.random.default_rng(seed).random((h, w, 3)) * 255).astype(np.uint8)


def test_the_table_that_changes_nothing_changes_nothing():
    im = noise(700, 90)  # more than one strip
    assert np.array_equal(L.apply(im, table(lambda c: c)), im)


def test_a_gradient_stays_a_gradient():
    ramp = np.repeat(np.arange(256, dtype=np.uint8)[None, :, None], 3, 2)
    out = L.apply(ramp, table(lambda c: c**0.8))[0, :, 1].astype(int)
    steps = np.diff(out)
    assert (
        steps >= 0
    ).all() and steps.max() <= 4  # no level of the input jumps into a band (the curve's own slope at black is about 3)
    assert np.abs(out - (np.arange(256) / 255) ** 0.8 * 255)[16:].max() < 1.5


def test_the_card_path_agrees_with_the_reference():
    im, t = noise(), table(lambda c: np.clip(c * 0.9 + 0.05 * c[::-1], 0, 1))
    assert np.abs(L.apply(im, t).astype(int) - L._apply_torch(im, t, "cpu").astype(int)).max() <= 1


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    names = ["a", "b"]
    (tmp_path / "manifest.json").write_text(
        json.dumps(dict(names=names, base_names=names, n_meta=0, n_clip=0, files={"x": "1"}))
    )
    pred = [40.0] * len(F.PCTS) + [40.0] + [0, 0, 20, 30, 20, 40] + [d for _, d in A.SLIDERS]
    pickle.dump([Const(v) for v in pred], open(tmp_path / "look.pkl", "wb"))
    pickle.dump([Const(0.0)] * 3, open(tmp_path / "ftarget.pkl", "wb"))
    monkeypatch.setenv("STRATASTILLS_LOOK", str(tmp_path))
    monkeypatch.setattr(
        look, "neutral_params", lambda neu, x, b=None: None
    )  # the colour network is another test's business
    look._bundles.clear()
    yield look.bundle()
    look._bundles.clear()


def add_weights(bundle, tmp_path):
    """An untrained model (its table: the identity), added as scripts/export_look_bundle.py adds a trained one."""
    cfg = dict(backbone="convnext_tiny", inputs="both", basis=2, size=5)
    net = L._net(cfg, 2)
    with torch.no_grad():
        g = torch.linspace(0, 1, 5)
        net.identity.copy_(torch.stack(torch.meshgrid(g, g, g, indexing="ij")[::-1]))
    torch.save(dict(cfg=cfg, state=net.state_dict()), tmp_path / "model.pt")
    np.savez(tmp_path / "train.npz", x=np.random.default_rng(1).random((10, 2)).astype(np.float32))
    export.add_lut(str(tmp_path / "model.pt"), str(tmp_path / "train.npz"), bundle.path)
    look._bundles.clear()
    return look.bundle()


def test_without_its_weights_auto8_is_not_offered_and_says_why(bundle):
    assert "auto8" not in look.versions() and look.lut_id() is None
    with pytest.raises(look.LookUnavailable, match="auto8 has no weights"):
        look.render("auto8", noise(), np.zeros(2, np.float32), [], bundle)


def test_its_weights_change_no_other_picture_and_are_in_its_own_key(bundle, tmp_path):
    before = look.version()
    other = PL.normalize([dict(stage="develop"), dict(stage="look", variant="auto5"), dict(stage="encode")])
    b = add_weights(bundle, tmp_path)
    assert look.version() == before
    assert PL.normalize([dict(stage="develop"), dict(stage="look", variant="auto5"), dict(stage="encode")]) == other
    mine = PL.normalize([dict(stage="develop"), dict(stage="look", variant="auto8"), dict(stage="encode")])[1]
    assert mine["model"] == b.lut_id() and len(mine["model"]) == 10
    assert look.versions() == look.VARIANTS
    im, x = noise(), np.zeros(2, np.float32)
    out, did = look.render("auto8", im, x, [], b, gpu=False)
    plain = A.apply_look(im, look.predictions(x, [], b)["pred"], dict(zip(b.names, x)), gpu=False)[0]
    assert np.array_equal(out, plain) and did["lut"] == b.lut_id()  # the identity table: the look's own render


def test_best_does_not_take_auto8_without_the_arenas_votes(monkeypatch):
    r = {"auto5": dict(rating=1600, votes=100), "auto8": dict(rating=1900, votes=look.MIN_VOTES - 1)}
    monkeypatch.setattr(look, "ratings", lambda: r)
    assert look.winner() == "auto5"
    r["auto8"]["votes"] = look.MIN_VOTES
    assert look.winner() == "auto8"
