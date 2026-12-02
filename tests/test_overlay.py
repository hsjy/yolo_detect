"""画面叠加测试：不关心像素细节，只保证不崩、形状不变、状态文字被画上去。"""
from __future__ import annotations

import numpy as np

from meal_overlay import draw_overlay

WHITE = np.full((120, 160, 3), 255, dtype=np.uint8)


def response(**overrides) -> dict:
    payload = {
        "detections": [
            {"label": "plate", "bbox": [0.2, 0.2, 0.8, 0.8], "confidence": 0.93},
            {"label": "food", "bbox": [0.4, 0.4, 0.6, 0.6], "confidence": 0.81},
        ],
        "state": {"state": "plate_with_food", "plate_present": True, "food_remaining": True},
        "changed": True,
    }
    payload.update(overrides)
    return payload


def test_returns_new_image_with_same_shape():
    original = WHITE.copy()
    annotated = draw_overlay(original, response()["detections"], response()["state"])
    assert annotated.shape == original.shape
    assert annotated.dtype == original.dtype
    # 不修改入参
    assert np.array_equal(original, WHITE)


def test_draws_something():
    annotated = draw_overlay(WHITE, response()["detections"], response()["state"])
    assert not np.array_equal(annotated, WHITE)


def test_empty_detections_and_unknown_state_do_not_crash():
    annotated = draw_overlay(WHITE, [], {"state": "something_new"})
    assert annotated.shape == WHITE.shape


def test_handles_malformed_detections():
    bad = [{"label": "plate"}, {"label": "food", "bbox": [0.1, 0.2]}]
    annotated = draw_overlay(WHITE, bad, {"state": "no_plate", "plate_present": False,
                                          "food_remaining": False})
    assert annotated.shape == WHITE.shape


def test_changed_flag_and_fps_are_accepted():
    annotated = draw_overlay(WHITE, response()["detections"], response()["state"],
                             changed=True, fps=5.0)
    assert annotated.shape == WHITE.shape
