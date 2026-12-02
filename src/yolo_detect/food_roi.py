"""盘内 ROI 食物兜底：用颜色偏离判断"盘子上有没有东西"。

为什么需要它
------------
YOLO-World 是开放词表检测器，但对**小尺寸、非常见形态**的食物召回很差。
实测：白盘装 4 块橙色食物，盘检测 0.69，食物在 conf=0.01 下最高只有 0.026，
无论怎么调阈值都检不出来。而需求只要求判断"有没有"，不要求认出食材。

思路
----
既然盘子已经能稳定检出，就只看盘子内部：
1. 在盘框内取内切椭圆（排除矩形四角的桌面）；
2. 用椭圆外圈的一环像素估计"盘面本色"（中位数，抗食物占比影响）；
3. 计算内圈像素与盘面本色的 Lab 色差，统计超过阈值的像素占比 coverage；
4. coverage 映射到 0~1 分数，交给语义层与模型分数取较大者。

已知局限
--------
* 依赖"食物颜色与盘面有差异"：白盘白米饭这类同色场景会失效；
* 强高光/重阴影可能抬高 coverage，故阈值取得偏高并在配置中可调；
* 这是启发式兜底，不是检测模型，不能替代标注数据后的微调。
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from yolo_detect.config import FoodRoiConfig
from yolo_detect.types import clamp


@dataclass(frozen=True)
class RoiResult:
    score: float
    coverage: float
    bbox: tuple[int, int, int, int] | None  # 盘内"非盘面"像素的外接框（绝对像素）


class FoodRoiEstimator:
    """基于盘面颜色偏离的食物存在性估计（无状态）。"""

    def __init__(self, cfg: FoodRoiConfig) -> None:
        self._cfg = cfg

    def estimate(self, image_bgr: np.ndarray,
                 plate_bbox: tuple[float, float, float, float]) -> tuple[float, float]:
        """返回 (score, coverage)；score 已映射到 0~1。"""
        result = self.analyze(image_bgr, plate_bbox)
        return result.score, result.coverage

    def analyze(self, image_bgr: np.ndarray,
                plate_bbox: tuple[float, float, float, float]) -> RoiResult:
        """返回完整结果，含颜色异常区域的外接框（供标注 QC 交叉校验）。"""
        empty = RoiResult(score=0.0, coverage=0.0, bbox=None)
        if not self._cfg.enabled:
            return empty

        height, width = image_bgr.shape[:2]
        x1 = int(round(plate_bbox[0] * width))
        y1 = int(round(plate_bbox[1] * height))
        x2 = int(round(plate_bbox[2] * width))
        y2 = int(round(plate_bbox[3] * height))
        x1, x2 = max(0, min(x1, width - 1)), max(0, min(x2, width))
        y1, y2 = max(0, min(y1, height - 1)), max(0, min(y2, height))
        if x2 - x1 < 16 or y2 - y1 < 16:
            return empty

        crop = image_bgr[y1:y2, x1:x2]
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)

        rows, cols = lab.shape[:2]
        ys = (np.arange(rows, dtype=np.float32) - rows / 2.0) / (rows / 2.0)
        xs = (np.arange(cols, dtype=np.float32) - cols / 2.0) / (cols / 2.0)
        radius = np.sqrt(xs[None, :] ** 2 + ys[:, None] ** 2) / max(
            1e-6, 1.0 - self._cfg.ellipse_margin
        )

        ring = (radius >= self._cfg.ring_inner) & (radius <= self._cfg.ring_outer)
        inner = radius <= self._cfg.ring_inner
        if ring.sum() < 32 or inner.sum() < 32:
            return empty

        # 盘面本色用外环中位数估计：食物通常在内圈，不会污染背景估计
        plate_color = np.median(lab[ring], axis=0)
        distance = np.linalg.norm(lab - plate_color[None, None, :], axis=2)
        anomalous = (distance > self._cfg.color_distance) & inner
        coverage = float(anomalous.sum() / max(1, inner.sum()))

        span = self._cfg.coverage_full - self._cfg.coverage_low
        score = clamp((coverage - self._cfg.coverage_low) / span)

        bbox: tuple[int, int, int, int] | None = None
        if anomalous.any():
            ys_idx, xs_idx = np.nonzero(anomalous)
            bbox = (x1 + int(xs_idx.min()), y1 + int(ys_idx.min()),
                    x1 + int(xs_idx.max()) + 1, y1 + int(ys_idx.max()) + 1)
        return RoiResult(score=float(score), coverage=coverage, bbox=bbox)
