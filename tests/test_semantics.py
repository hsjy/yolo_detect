"""语义层测试：双阈值迟滞、食物是否在盘内、面积过滤、盘内颜色兜底。"""
from __future__ import annotations

import cv2
import numpy as np

from yolo_detect.config import FoodRoiConfig
from yolo_detect.food_roi import FoodRoiEstimator
from yolo_detect.semantics import SemanticAdapter, SemanticConfig, center_in
from yolo_detect.types import LABEL_FOOD, LABEL_PLATE, Detection

PLATE = (0.2, 0.2, 0.8, 0.8)
FOOD_INSIDE = (0.4, 0.4, 0.6, 0.6)
FOOD_OUTSIDE = (0.86, 0.86, 0.98, 0.98)
TINY_PLATE = (0.5, 0.5, 0.52, 0.52)  # 面积 0.0004 < plate_min_area 0.01


def det(label: str, bbox: tuple[float, float, float, float], confidence: float) -> Detection:
    return Detection(label=label, bbox=bbox, confidence=confidence)


def make_adapter(enter: float = 0.40, exit_: float = 0.20) -> SemanticAdapter:
    return SemanticAdapter(SemanticConfig(enter_conf=enter, exit_conf=exit_, plate_min_area=0.01))


def test_plate_and_food_inside():
    adapter = make_adapter()
    obs = adapter.update([det(LABEL_PLATE, PLATE, 0.9), det(LABEL_FOOD, FOOD_INSIDE, 0.8)])
    assert obs.plate_present is True
    assert obs.food_remaining is True
    assert obs.plate_bbox == PLATE


def test_food_outside_plate_is_ignored():
    adapter = make_adapter()
    obs = adapter.update([det(LABEL_PLATE, PLATE, 0.9), det(LABEL_FOOD, FOOD_OUTSIDE, 0.95)])
    assert obs.plate_present is True
    assert obs.food_remaining is False


def test_food_without_plate_is_false():
    adapter = make_adapter()
    obs = adapter.update([det(LABEL_FOOD, FOOD_INSIDE, 0.95)])
    assert obs.plate_present is False
    assert obs.food_remaining is False


def test_below_enter_threshold_never_present():
    adapter = make_adapter()
    obs = adapter.update([det(LABEL_PLATE, PLATE, 0.39)])
    assert obs.plate_present is False


def test_hysteresis_holds_in_band_then_exits():
    adapter = make_adapter(enter=0.40, exit_=0.20)
    assert adapter.update([det(LABEL_PLATE, PLATE, 0.50)]).plate_present is True
    # 落在 0.20~0.40 的保持区：仍是"有盘"
    assert adapter.update([det(LABEL_PLATE, PLATE, 0.30)]).plate_present is True
    # 低于 exit：判消失
    assert adapter.update([det(LABEL_PLATE, PLATE, 0.10)]).plate_present is False


def test_tiny_plate_filtered_by_area():
    adapter = make_adapter()
    obs = adapter.update([det(LABEL_PLATE, TINY_PLATE, 0.99)])
    assert obs.plate_present is False


def test_plate_gone_resets_food_state():
    adapter = make_adapter()
    first = adapter.update([det(LABEL_PLATE, PLATE, 0.9), det(LABEL_FOOD, FOOD_INSIDE, 0.9)])
    assert first.food_remaining is True
    # 盘子消失，食物状态必须归零
    second = adapter.update([])
    assert second.plate_present is False
    assert second.food_remaining is False
    # 盘子重新出现，食物置信度 0.35 低于 enter_conf，不应沿用之前的 true
    third = adapter.update([det(LABEL_PLATE, PLATE, 0.9), det(LABEL_FOOD, FOOD_INSIDE, 0.35)])
    assert third.plate_present is True
    assert third.food_remaining is False


def test_food_below_enter_threshold_not_present():
    adapter = make_adapter()
    obs = adapter.update([det(LABEL_PLATE, PLATE, 0.9), det(LABEL_FOOD, FOOD_INSIDE, 0.30)])
    assert obs.plate_present is True
    assert obs.food_remaining is False


def test_food_has_independent_threshold():
    # 食物阈值放宽到 0.15 后，0.20 的食物应判为"有"
    adapter = SemanticAdapter(SemanticConfig(
        enter_conf=0.40, exit_conf=0.20, plate_min_area=0.01,
        food_enter_conf=0.15, food_exit_conf=0.08,
    ))
    obs = adapter.update([det(LABEL_PLATE, PLATE, 0.9), det(LABEL_FOOD, FOOD_INSIDE, 0.20)])
    assert obs.plate_present is True
    assert obs.food_remaining is True


def test_roi_fallback_detects_food_model_missed():
    # 模型只给出盘子、没有食物框；靠盘内颜色兜底仍应判为"有食物"
    image = np.full((200, 200, 3), 60, dtype=np.uint8)
    cv2.ellipse(image, (100, 100), (60, 60), 0, 0, 360, (230, 230, 230), -1)
    cv2.circle(image, (100, 100), 20, (0, 140, 255), -1)

    adapter = SemanticAdapter(
        SemanticConfig(enter_conf=0.40, exit_conf=0.20, plate_min_area=0.01,
                       food_enter_conf=0.15, food_exit_conf=0.08),
        roi_estimator=FoodRoiEstimator(FoodRoiConfig()),
    )
    obs = adapter.update([det(LABEL_PLATE, PLATE, 0.9)], image)
    assert obs.plate_present is True
    assert obs.food_roi_score > 0.5
    assert obs.food_remaining is True


def test_roi_fallback_empty_plate_stays_empty():
    image = np.full((200, 200, 3), 60, dtype=np.uint8)
    cv2.ellipse(image, (100, 100), (60, 60), 0, 0, 360, (230, 230, 230), -1)

    adapter = SemanticAdapter(
        SemanticConfig(enter_conf=0.40, exit_conf=0.20, plate_min_area=0.01,
                       food_enter_conf=0.15, food_exit_conf=0.08),
        roi_estimator=FoodRoiEstimator(FoodRoiConfig()),
    )
    obs = adapter.update([det(LABEL_PLATE, PLATE, 0.9)], image)
    assert obs.plate_present is True
    assert obs.food_roi_score == 0.0
    assert obs.food_remaining is False


def test_center_in_boundaries():
    assert center_in((0.45, 0.45, 0.55, 0.55), PLATE) is True
    assert center_in((0.75, 0.75, 0.95, 0.95), PLATE) is False
    # 中心恰在边界上算在内
    assert center_in((0.75, 0.75, 0.85, 0.85), PLATE) is True
