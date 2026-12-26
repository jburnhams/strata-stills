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
    pickle.dump({"lut+auto7r": ([Const(10.0)] * 3, 0.5, 0.6)}, open(tmp_path / "skin.pkl", "wb"))
    export.add_lut(str(tmp_path / "model.pt"), str(tmp_path / "train.npz"), str(tmp_path / "skin.pkl"), bundle.path)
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


def face():
    """A face in the middle of the picture, its 68 landmarks on an oval (all the skin step needs)."""
    t = np.linspace(0, 2 * np.pi, 68, endpoint=False)
    lm = np.stack([0.5 + 0.2 * np.cos(t), 0.5 + 0.25 * np.sin(t)], 1)
    lm[17:68] = 0.5 + (lm[17:68] - 0.5) * 0.15  # brows, eyes, mouth: small, inside the outline
    return dict(
        box=[0.3, 0.25, 0.4, 0.5], lm=lm.tolist(), pose=[0.0, 0.0, 0.0], real=0.99, score=0.9, cam=[60.0, 12.0, 18.0]
    )


def test_a_picture_with_a_face_gets_the_face_treatment_and_one_without_is_the_table_alone(bundle, tmp_path):
    b = add_weights(bundle, tmp_path)
    im, x = np.full((200, 200, 3), 140, np.uint8), np.zeros(2, np.float32)
    bare = look.render("auto8", im, x, [], b, gpu=False)[0]
    unreal, did_unreal = look.render("auto8", im, x, [dict(face(), real=0.1)], b, gpu=False)
    out, did = look.render("auto8", im, x, [face()], b, gpu=False)
    assert "face_shift_ab" in did and not np.array_equal(out, bare)
    assert "face_shift_ab" not in did_unreal and np.array_equal(unreal, bare)


def test_new_weights_are_noticed_without_a_restart(bundle, tmp_path):
    b = add_weights(bundle, tmp_path)
    first = b.lut_id()
    pickle.dump(dict(models=[Const(3.0)] * 3, glob=0.25, local=0.6), open(os.path.join(b.path, L.SKIN_FILE), "wb"))
    assert b.lut_id() != first and b.lut()[1]["glob"] == 0.25


def test_auto8_without_weights_is_refused_by_name_and_auto5_stands_in_when_they_go(bundle, tmp_path, monkeypatch):
    stages = [dict(stage="develop"), dict(stage="look", variant="auto8"), dict(stage="encode")]
    with pytest.raises(PL.P.ProjectError, match="no weights"):
        PL.normalize(stages)
    # the weights taken away between the settings being read and the stage running: auto5 is made instead, and the record says why
    for name in ("preview", "exif", "clip_embedding", "faces", "feature_row"):
        monkeypatch.setattr(
            look,
            name,
            {
                "preview": lambda p: noise(),
                "exif": lambda p: ({}, {}),
                "clip_embedding": lambda pv: None,
                "faces": lambda pv: [],
                "feature_row": lambda *a: np.zeros(2, np.float32),
            }[name],
        )
    st = PL.State("p", "i", {}, {"path": "x.arw"}, lambda m: None)
    st.rgb = noise().astype(np.float32) / 255
    before = st.rgb.copy()
    PL.run_look(st, dict(variant="auto8"))
    rec = st.rec["look"]
    assert (
        rec["applied"] and rec["variant"] == "auto5" and rec["instead_of"] == "auto8" and "no weights" in rec["reason"]
    )
    assert not np.array_equal(st.rgb, before) and "in place of auto8" in st.rec["steps"][-1]
    # "best" settled on auto5 when the settings were read: the record says that too
    st.rgb = before.copy()
    PL.run_look(st, dict(variant="auto5", instead="auto8"))
    assert st.rec["look"]["instead_of"] == "auto8" and "missing or unreadable" in st.rec["look"]["reason"]
    stages = [dict(stage="look", variant="auto8", model="x")]
    assert PL._as_applied(stages, st.rec) == [dict(stage="look", variant="auto5", model="x")]


def test_a_full_card_is_not_taken_for_bad_weights(bundle, monkeypatch):
    for name, value in (("preview", noise()), ("exif", ({}, {})), ("clip_embedding", None), ("faces", [])):
        monkeypatch.setattr(look, name, lambda *a, value=value: value)
    monkeypatch.setattr(look, "feature_row", lambda *a: np.zeros(2, np.float32))
    b = look.bundle()

    def full():
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(b, "lut", full)
    st = PL.State("p", "i", {}, {"path": "x.arw"}, lambda m: None)
    st.rgb = noise().astype(np.float32) / 255
    with pytest.raises(RuntimeError, match="out of memory"):
        PL.run_look(st, dict(variant="auto8"))


def test_unreadable_weights_count_as_missing(bundle, tmp_path, monkeypatch):
    b = add_weights(bundle, tmp_path)

    def refused(*a):
        raise PermissionError("no")

    monkeypatch.setattr(b, "_fresh", refused)
    assert b.lut_id() is None and look.best() == "auto5"
