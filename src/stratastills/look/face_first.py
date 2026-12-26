"""Face first: after the automatic edit, move the picture so the main face's skin lands near the colour the person gives skin, trading a
little whole-picture accuracy for a face that looks right (people see a wrong face at once).

Moved from scripts/lr_face_first.py (which keeps the catalogue's faces and the model file). Faces in the catalogue: candidates/personal/faces2.pkl {catalogue row: [{box (x, y, w, h fractions of the final's frame), lm (68 landmarks, fractions),
pose, score, real (P(real person) from the strata-models face-kind role), kind, by (which look found it)}]}, from the re-detection of
2026-11-09 (plain + padded look, harder looks where Sonnet/CLIP expected more faces). Only real faces (real >= 0.5) are used, so a statue
or a poster never sets the skin colour.

Skin: the face outline from the landmarks (jaw and a strip of forehead) minus eyes, brows and mouth, eroded; its median CIELAB.

Target: XGBoost (out/cache/lr-skin-target.pkl, one model per L/a/b) predicts the final's skin minus the edited picture's skin, from the
picture features (lr_look.load), the edited and the neutral skin colour, the face size and pose; trained on 3,829 training faces with
the network's OUT-OF-FOLD edits (two networks, each trained on half the training shoots), so it learns what the edit actually gets wrong.

Step: the whole picture's a/b moved GLOBAL of the way to the target (kept off the blacks), then the rest of the way LOCAL of it on the
face only, through a mask feathered over a quarter of the face's size. L is left alone.
Held out (861 faces, 512 px): face colour distance 6.76 -> 5.49, whole picture 7.48 -> 7.57; tungsten faces 15.9 -> 11.0, whole 13.7 -> 12.8."""

import cv2
import numpy as np

GLOBAL, LOCAL = 0.5, 0.6
MIN_AREA, MIN_REAL, MIN_SCORE = 0.005, 0.5, 0.5


def main_face(faces):
    """The largest real face of a list of detections ({box, lm, pose, score, real}), or None."""
    fs = [
        f for f in faces if f["real"] >= MIN_REAL and f["score"] >= MIN_SCORE and f["box"][2] * f["box"][3] >= MIN_AREA
    ]
    return max(fs, key=lambda f: f["box"][2] * f["box"][3]) if fs else None


def skin_mask(shape, lm, erode=0.06, window=None):
    """The skin of a face, over the whole frame or only the `window` (x0, y0, x1, y1) of it (the same pixels: the outline's corners are rounded in the frame's coordinates, then moved)."""
    H, W = shape[:2]
    p = np.asarray(lm, np.float32) * [W, H]
    x0, y0, x1, y1 = window or (0, 0, W, H)
    px = lambda a: a.astype(np.int32) - np.array([x0, y0], np.int32)
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    brow = p[17:27]
    top = brow - [0, 0.12 * (p[8, 1] - brow[:, 1].mean())]
    cv2.fillConvexPoly(m, cv2.convexHull(px(np.vstack([p[0:17], top]))), 1)
    w = max(4, int(np.ptp(p[:, 0]) * 0.05))
    for a, b in ((36, 42), (42, 48), (48, 60), (17, 22), (22, 27)):
        cv2.fillConvexPoly(m, cv2.convexHull(px(p[a:b])), 0)
        cv2.polylines(m, [px(p[a:b])], True, 0, w)
    k = max(1, int(np.ptp(p[:, 0]) * erode))
    return cv2.erode(m, np.ones((k, k), np.uint8)) > 0


def radius(shape, box):
    """The feather's size in pixels: a quarter of the face's."""
    H, W = shape[:2]
    return max(3, int(0.25 * max(box[2] * W, box[3] * H)))


def around(shape, lm, r):
    """The part of the picture the face step reads or changes: (x0, y0, x1, y1) holding the outline with its forehead strip, the dilation by `r` and all of the blur's reach (4 sigma = 2 r), so that nothing differs from working on the whole frame."""
    H, W = shape[:2]
    p = np.asarray(lm, np.float32) * [W, H]
    pad = int(3.5 * r) + 8 + int(0.2 * np.ptp(p[:, 1]))  # the last term: the forehead strip above the brows
    x0, y0 = np.clip(p.min(0).astype(int) - pad, 0, [W, H])
    x1, y1 = np.clip(p.max(0).astype(int) + pad + 1, 0, [W, H])
    return int(x0), int(y0), int(x1), int(y1)


def lab(bgr):
    return cv2.cvtColor(bgr.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


def skin(L, m):
    v = L[m]
    v = v[(v[:, 0] > 15) & (v[:, 0] < 95)] if len(v) else v
    return np.median(v, 0) if len(v) >= 20 else None


def features(x, face, so, sn):
    h = lambda s: np.degrees(np.arctan2(s[2], s[1]))
    return np.concatenate(
        [
            x,
            so,
            sn,
            [
                np.hypot(*so[1:]),
                h(so),
                np.hypot(*sn[1:]),
                h(sn),
                np.log(face["box"][2] * face["box"][3]),
                face["pose"][0],
                face["pose"][1],
            ],
        ]
    )


def plan(out_bgr, neu_bgr, x, face, models, local_share):
    """What the step will do, measured on the face's surroundings only: dict(window, need (a, b), target, feather (the local mask over the window), share (`local_share`)), None when there is nothing to do."""
    H, W = out_bgr.shape[:2]
    r = radius(out_bgr.shape, face["box"])
    window = around(out_bgr.shape, face["lm"], r)
    x0, y0, x1, y1 = window
    m = skin_mask(out_bgr.shape, face["lm"], window=window)
    so, sn = skin(lab(out_bgr[y0:y1, x0:x1]), m), skin(lab(neu_bgr[y0:y1, x0:x1]), m)
    if so is None or sn is None:
        return None
    f = features(np.asarray(x, np.float64), face, so, sn)[None]
    target = so + np.array([mm.predict(f)[0] for mm in models])
    need = target[1:] - so[1:]
    if not np.all(np.isfinite(need)):
        return None
    fm = cv2.GaussianBlur(cv2.dilate(m.astype(np.uint8), np.ones((r, r), np.uint8)).astype(np.float32), (0, 0), r / 2)
    return dict(window=window, need=need, target=target, feather=fm[..., None], share=local_share)


def done(p):
    return dict(
        face_target=[round(float(v), 1) for v in p["target"]], face_shift_ab=[round(float(v), 1) for v in p["need"]]
    )


def apply(out_bgr, neu_bgr, x, face, models, glob=GLOBAL, local=LOCAL):
    """`out_bgr` (the edited picture) with its face moved toward the predicted skin; `face` with box/lm as fractions of this frame, `models` the skin-target models (None: the picture as it is). (picture, what was done). look/gpu.py `face_first` is the same step on the device."""
    if models is None:
        return out_bgr, {}
    p = plan(out_bgr, neu_bgr, x, face, models, local * (1 - glob))
    if p is None:
        return out_bgr, {}
    Lo = lab(out_bgr)
    wl = np.clip(Lo[..., 0] / 20, 0, 1)[..., None]
    Lo[..., 1:] += glob * p["need"] * wl
    x0, y0, x1, y1 = p["window"]
    Lo[y0:y1, x0:x1, 1:] += p["share"] * p["need"] * p["feather"]
    out = np.clip(cv2.cvtColor(Lo, cv2.COLOR_LAB2BGR) * 255 + 0.5, 0, 255).astype(np.uint8)
    return out, done(p)
