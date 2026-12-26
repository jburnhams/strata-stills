"""Each composition rule (composition.py) on a made-up scene where the answer is plain."""

import numpy as np
import pytest

from stratastills import composition as C

WHOLE = np.array([[0.0, 0.0, 1.0, 1.0]])


def scene(im=None, **kw):
    im = np.full((400, 600, 3), 100, np.uint8) if im is None else im
    return C.Scene(600, 400, kw.pop("angle", 0.0), *C.integrals(im), **kw)


def one(rule, s, box=WHOLE):
    return [float(v[0]) for v in rule(s, np.array(box, float).reshape(-1, 4))]


def test_where_the_subject_sits():
    s = scene(faces=[((0.3, 0.25, 0.37, 0.4), 1)])
    assert one(C.thirds, s)[0] == pytest.approx(0.335 - 1 / 3)
    assert one(C.centring, s) == pytest.approx([0.165, 0.175])
    assert one(C.headroom, s) == pytest.approx([0.25, 0.6])
    assert one(C.eye_line, s) == pytest.approx([0.31])
    assert one(C.face_size, s) == pytest.approx([0.15])
    assert one(C.gaze_space, s)[0] > 0  # on the left, looking right: room ahead


def test_a_scene_without_faces_uses_the_largest_person_or_thing_or_nothing():
    assert scene(people=[(0.1, 0.1, 0.2, 0.2), (0.4, 0.4, 0.8, 0.9)]).subject() == (0.4, 0.4, 0.8, 0.9)
    assert scene(objects=[(0.0, 0.0, 0.5, 0.5)]).subject() == (0.0, 0.0, 0.5, 0.5)
    empty = scene()
    for rule in (C.thirds, C.centring, C.headroom, C.eye_line, C.gaze_space, C.face_size, C.diagonals):
        assert np.isnan(one(rule, empty)).all()
    assert one(C.faces_kept, empty) == [1, 0, 0, 0]


def test_faces_cut_through_or_left_out():
    s = scene(faces=[((0.4, 0.4, 0.6, 0.6), 0)])
    assert one(C.faces_kept, s, [[0, 0, 0.5, 1]]) == pytest.approx([0.5, 1, 0, 0])
    assert one(C.faces_kept, s, [[0, 0, 0.3, 1]]) == [0, 0, 0, 1]


def test_an_edge_through_a_joint():
    s = scene(joints=np.array([[0.5, 0.6]]))
    assert one(C.joint_cuts, s, [[0, 0, 1, 0.61]]) == [1]
    assert one(C.joint_cuts, s, [[0, 0, 1, 0.9]]) == [0]
    assert one(C.joint_cuts, s, [[0.49, 0, 1, 1]]) == [1]


def test_people_and_objects_cut_by_an_edge_or_dropped():
    s = scene(people=[(0.8, 0.2, 1.0, 0.9)], objects=[(0.0, 0.0, 0.1, 0.1)])
    box = [[0.2, 0.2, 0.85, 1.0]]
    assert one(C.people_clipped, s, box) == pytest.approx([1, 0.25, 0])
    assert one(C.objects_clipped, s, box) == [0, 0, 1]


def test_lines_to_the_corners_and_level_ones():
    s = scene(lines=np.array([[0.0, 0.0, 1.0, 1.0], [0.1, 0.5, 0.9, 0.5], [0.5, 0.1, 0.51, 0.9]]))
    along, leading = one(C.diagonals, s)
    assert along == pytest.approx(1)
    assert leading == pytest.approx(1)
    assert one(C.level_horizon, s)[0] == pytest.approx(0)
    assert one(C.upright_verticals, s)[0] == pytest.approx(1.07, abs=0.05)
    only_slant = scene(lines=np.array([[0.1, 0.1, 0.5, 0.9]]))
    assert np.isnan(one(C.level_horizon, only_slant)[0])
    assert one(C.diagonals, scene(lines=np.array([[0.1, 0.5, 0.9, 0.5]]))) == [0, 0]


def test_clutter_at_the_edge_and_what_is_thrown_away():
    im = np.full((400, 600, 3), 100, np.uint8)
    im[:, 570:] = 255
    for y in range(0, 400, 40):
        im[y : y + 10, 570:] = 0  # busy and bright down the right side
    s = scene(im)
    whole, trimmed = one(C.edge_clutter, s), one(C.edge_clutter, s, [[0, 0, 0.9, 1]])
    assert whole[1] > trimmed[1]  # the worst side's detail
    assert whole[5] > trimmed[5]  # and its brightness
    gone = one(C.removed, s, [[0, 0, 0.9, 1]])
    assert gone[1] > 2  # what the right strip held, against what is kept
    assert one(C.balance, s)[0] > 0.5


def test_the_angle_is_told_with_what_the_estimates_say():
    got = one(C.turn, scene(angle=1.0, roll=1.5, roll_unsure=2.0, tilt=-1.0, tilt_agree=0.4))
    assert got == pytest.approx([1, 1, -0.5, 0.5, 2, 1.5, 2, 2, 0.4, 2.5])


def test_every_column_has_a_rule():
    boxes = np.array([[0, 0, 1, 1], [0.1, 0.1, 0.6, 0.6]], float)
    for s in (scene(), scene(faces=[((0.4, 0.4, 0.6, 0.6), 1)], lines=np.array([[0.0, 0.0, 1.0, 1.0]]))):
        assert C.features(s, boxes).shape == (2, len(C.columns()))
