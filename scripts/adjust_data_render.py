"""A catalogue picture as auto5 really makes it (1024 px long side), from its raw: the render of scripts/adjust_data.py on its own. PRIVATE pictures."""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from stratastills import develop, pipeline


def auto5(live, raw, pid):
    st = pipeline.State("adjust-exp", pid, dict(id=pid, variants=[]), dict(path=raw), lambda *_: None)
    half = develop.develop(raw, half=True, ev="auto", tone="match", denoise="off", lens="auto", recover="auto")
    k = 1024 / max(half.shape[:2])
    if k < 1:
        half = cv2.resize(half, (round(half.shape[1] * k), round(half.shape[0] * k)), interpolation=cv2.INTER_AREA)
    st.rgb = half.astype(np.float32)
    pipeline.run_look(st, dict(variant="auto5"))
    assert st.rec["look"]["applied"], st.rec["look"]
    return np.clip(st.rgb[..., ::-1] * 255 + 0.5, 0, 255).astype(np.uint8)
