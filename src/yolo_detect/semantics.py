"""语义层：把模型框转成二元观测（有没有盘 / 盘上有没有食物）。

职责边界
--------
* 只做几何与置信度判断，不做时序防抖 —— 防抖在 state_machine 里。
* 不做类别细分：多个提示词（plate/dinner plate/dish）统一归为 plate。
* 食物必须落在盘子框内才算"餐盘上的食物"，否则桌上别处的食物会误触发。

双阈值迟滞
----------
单帧置信度会抖：0.41 → 0.38 → 0.43。若只用单阈值，判定会反复跳变。
这里采用"进入用 enter_conf、退出用 exit_conf"的施密特触发：
已存在的目标只有低于 exit_conf 才判消失，two 阈值之间保持原状态。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from yolo_detect.food_roi import FoodRoiEstimator
from yolo_detect.types import (
    LABEL_FOOD,
    LABEL_PLATE,
    Detection,
    Observation,
)


@dataclass(frozen=True)
class SemanticConfig:
    enter_conf: float = 0.40
    exit_conf: float = 0.20
    plate_min_area: float = 0.01
    # 食物的置信度分布与餐盘不同（开放词表对散装食材响应更低），单独阈值；
    # 不填则沿用全局 enter/exit。
    food_enter_conf: float | None = None
    food_exit_conf: float | None = None

    def __post_init__(self) -> None:
        if self.food_enter_conf is None:
            object.__setattr__(self, "food_enter_conf", self.enter_conf)
        if self.food_exit_conf is None:
            object.__setattr__(self, "food_exit_conf", self.exit_conf)
        if self.food_exit_conf > self.food_enter_conf:  # type: ignore[operator]
            raise ValueError("food_exit_conf 不能大于 food_enter_conf")


def _area(bbox: tuple[float, float, float, float]) -> float:
    x1, y1, x2, y2 = bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _center(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def center_in(inner: tuple[float, float, float, float],
              outer: tuple[float, float, float, float]) -> bool:
    """inner 的中心点是否落在 outer 框内。"""
    cx, cy = _center(inner)
    x1, y1, x2, y2 = outer
    return x1 <= cx <= x2 and y1 <= cy <= y2


class _Hysteresis:
    """单个布尔信号的施密特触发。"""

    __slots__ = ("present",)

    def __init__(self, initial: bool = False) -> None:
        self.present = initial

    def update(self, score: float, enter_conf: float, exit_conf: float) -> bool:
        self.present = score >= exit_conf if self.present else score >= enter_conf
        return self.present

    def reset(self) -> None:
        self.present = False


class SemanticAdapter:
    """有状态的语义适配器：跨帧保持迟滞状态。"""

    def __init__(self, cfg: SemanticConfig,
                 roi_estimator: FoodRoiEstimator | None = None) -> None:
        if cfg.exit_conf > cfg.enter_conf:
            raise ValueError("exit_conf 不能大于 enter_conf")
        self._cfg = cfg
        self._roi = roi_estimator
        self._plate = _Hysteresis()
        self._food = _Hysteresis()

    def reset(self) -> None:
        self._plate.reset()
        self._food.reset()

    def update(self, detections: list[Detection],
               image: np.ndarray | None = None) -> Observation:
        plate_dets = [
            d for d in detections
            if d.label == LABEL_PLATE
            and _area(d.bbox) >= self._cfg.plate_min_area
        ]
        best_plate = max(plate_dets, key=lambda d: d.confidence, default=None)
        plate_score = best_plate.confidence if best_plate else 0.0
        plate_present = self._plate.update(
            plate_score, self._cfg.enter_conf, self._cfg.exit_conf
        )

        # 盘子不在时，"盘上还有没有食物"没有意义：食物状态归零并清空迟滞，
        # 避免盘子重新出现时沿用旧的食物状态。
        if not plate_present:
            self._food.reset()
            return Observation(
                plate_present=False,
                food_remaining=False,
                plate_score=plate_score,
                food_score=0.0,
                plate_bbox=None,
                food_roi_score=0.0,
            )

        plate_bbox = best_plate.bbox if best_plate else None
        food_dets = [
            d for d in detections
            if d.label == LABEL_FOOD and plate_bbox is not None and center_in(d.bbox, plate_bbox)
        ]
        food_score = max((d.confidence for d in food_dets), default=0.0)

        # 模型认不出小尺寸/非常见食物时，用盘内颜色偏离兜底；两者取较大值。
        roi_score = 0.0
        if self._roi is not None and image is not None and plate_bbox is not None:
            roi_score, _ = self._roi.estimate(image, plate_bbox)
            food_score = max(food_score, roi_score)

        food_remaining = self._food.update(
            food_score,
            self._cfg.food_enter_conf,  # type: ignore[arg-type]
            self._cfg.food_exit_conf,   # type: ignore[arg-type]
        )

        return Observation(
            plate_present=plate_present,
            food_remaining=food_remaining,
            plate_score=plate_score,
            food_score=food_score,
            plate_bbox=plate_bbox,
            food_roi_score=roi_score,
        )
