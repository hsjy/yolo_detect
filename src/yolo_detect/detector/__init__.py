"""模型后端的构造入口。"""

from __future__ import annotations

from yolo_detect.config import DetectorConfig
from yolo_detect.detector.base import Detector, DetectorError
from yolo_detect.detector.ultralytics_backend import UltralyticsDetector
from yolo_detect.detector.yoloworld import YoloWorldDetector


def build_detector(cfg: DetectorConfig) -> Detector:
    if cfg.backend == "yoloworld":
        return YoloWorldDetector(cfg)
    if cfg.backend == "ultralytics":
        return UltralyticsDetector(cfg)
    raise DetectorError(f"未知的 detector 后端: {cfg.backend!r}")


__all__ = ["Detector", "DetectorError", "build_detector",
           "UltralyticsDetector", "YoloWorldDetector"]
