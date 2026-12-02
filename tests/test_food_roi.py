"""盘内颜色兜底测试：合成白盘 + 彩色食物，验证"有食物/空盘"的区分。"""
from __future__ import annotations

import cv2
import numpy as np

from yolo_detect.config import FoodRoiConfig
from yolo_detect.food_roi import FoodRoiEstimator

PLATE_BBOX = (0.2, 0.2, 0.8, 0.8)  # 200x200 图上对应 40..160，正好包住椭圆
WHITE = (230, 230, 230)
TABLE = (60, 60, 60)
ORANGE = (0, 140, 255)


def make_scene(food: tuple[int, int, int] | None = None) -> np.ndarray:
    image = np.full((200, 200, 3), TABLE, dtype=np.uint8)
    cv2.ellipse(image, (100, 100), (60, 60), 0, 0, 360, WHITE, -1)
    if food is not None:
        cv2.circle(image, (food[0], food[1]), food[2], ORANGE, -1)
    return image


def make_estimator(**overrides) -> FoodRoiEstimator:
    defaults = dict(enabled=True, color_distance=35.0, coverage_low=0.05, coverage_full=0.20)
    defaults.update(overrides)
    return FoodRoiEstimator(FoodRoiConfig(**defaults))


def test_food_on_plate_scores_high():
    score, coverage = make_estimator().estimate(make_scene((100, 100, 20)), PLATE_BBOX)
    assert coverage > 0.05
    assert score > 0.5


def test_empty_plate_scores_zero():
    score, coverage = make_estimator().estimate(make_scene(None), PLATE_BBOX)
    assert coverage == 0.0
    assert score == 0.0


def test_food_outside_plate_ellipse_ignored():
    # 画在盘框四角、但椭圆之外：属于桌面，不应算作盘内食物
    score, _ = make_estimator().estimate(make_scene((45, 45, 10)), PLATE_BBOX)
    assert score == 0.0


def test_disabled_estimator_returns_zero():
    score, coverage = make_estimator(enabled=False).estimate(make_scene((100, 100, 20)), PLATE_BBOX)
    assert (score, coverage) == (0.0, 0.0)


def test_tiny_bbox_returns_zero():
    score, coverage = make_estimator().estimate(make_scene((100, 100, 20)), (0.5, 0.5, 0.51, 0.51))
    assert (score, coverage) == (0.0, 0.0)


def test_larger_food_gives_higher_coverage():
    small, _ = make_estimator().estimate(make_scene((100, 100, 10)), PLATE_BBOX)
    large, _ = make_estimator().estimate(make_scene((100, 100, 30)), PLATE_BBOX)
    assert large >= small
