"""通用 Ultralytics YOLO 后端：加载自训的固定类别权重。

与 YOLO-World 的区别
--------------------
YOLO-World 用文本提示动态构造类别；自训模型类别在训练时固定（plate / food_on_plate），
因此这里用配置里的 `class_map` 把模型类别名映射回语义组 plate / food，
下游 semantics / state_machine / 服务 / ROS 桥接完全不用改。
"""
from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence

import numpy as np

from yolo_detect.config import DetectorConfig
from yolo_detect.detector.base import DetectorError
from yolo_detect.types import LABEL_FOOD, LABEL_PLATE, Detection

logger = logging.getLogger(__name__)


def build_group_map(names: Mapping[int, str],
                    class_map: Mapping[str, Sequence[str]]) -> dict[int, str]:
    """模型类别名 → 语义组（plate/food）。同一组内先出现的映射优先。"""
    plate_names = set(class_map.get(LABEL_PLATE, ()))
    food_names = set(class_map.get(LABEL_FOOD, ()))
    mapping: dict[int, str] = {}
    for class_id, name in names.items():
        if name in plate_names:
            mapping[int(class_id)] = LABEL_PLATE
        elif name in food_names:
            mapping[int(class_id)] = LABEL_FOOD
    return mapping


class UltralyticsDetector:
    """固定类别 YOLO 检测器（自训权重）。"""

    name = "ultralytics"

    def __init__(self, cfg: DetectorConfig) -> None:
        self._cfg = cfg
        self._model = None
        self._group_by_class: dict[int, str] = {}
        self._weights_path = cfg.weights

    def _ensure_model(self):
        if self._model is not None:
            return self._model

        if not self._weights_path.is_file():
            raise DetectorError(
                f"权重文件不存在: {self._weights_path}\n"
                "请先按 README 里的微调流程训练，或把 best.pt 放到该路径。"
            )
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover
            raise DetectorError("未安装 ultralytics，请执行 pip install '.[model]'") from exc

        model = YOLO(str(self._weights_path))
        mapping = build_group_map(model.names, self._cfg.class_map)
        if not mapping:
            raise DetectorError(
                f"权重类别 {list(model.names.values())} 与 class_map {dict(self._cfg.class_map)} "
                "没有任何交集，请检查配置"
            )
        self._group_by_class = mapping
        logger.info("ultralytics detector loaded: weights=%s classes=%s",
                    self._weights_path, list(model.names.values()))
        self._model = model
        return model

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        model = self._ensure_model()
        height, width = image_bgr.shape[:2]
        if height <= 0 or width <= 0:
            raise DetectorError(f"非法图像尺寸: {image_bgr.shape}")

        results = model.predict(
            source=image_bgr,
            conf=float(self._cfg.candidate_conf),
            imgsz=int(self._cfg.imgsz),
            device=self._cfg.device,
            max_det=int(self._cfg.max_det),
            verbose=False,
        )
        detections: list[Detection] = []
        if not results:
            return detections
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

        for box in boxes:
            group = self._group_by_class.get(int(box.cls.item()))
            if group is None:
                continue
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
            detections.append(Detection(
                label=group,
                bbox=(x1 / width, y1 / height, x2 / width, y2 / height),
                confidence=float(box.conf.item()),
            ))
        return detections

    def warmup(self) -> None:
        self.detect(np.zeros((480, 640, 3), dtype=np.uint8))
        logger.info("ultralytics detector warmup done")
