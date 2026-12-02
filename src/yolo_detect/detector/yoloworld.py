"""YOLO-World 开放词表后端。

为什么用 YOLO-World 而不是 COCO 的 YOLOv8：COCO 没有 plate 类，用 bowl /
dining table 代理会直接把"盘子"判成"碗"，与需求（判断有没有盘）冲突。
YOLO-World 可以直接用文本提示 "plate" / "food" 得到真正的框。

性能取舍：开放词表模型比同等规模的固定类别 YOLO 慢一些，但当前是 5Hz 的
状态监测，不是逐帧实时控制，这个开销可以接受；将来有标注数据后换固定
类别权重即可，接口不变。
"""
from __future__ import annotations

import logging

import numpy as np

from yolo_detect.config import DetectorConfig
from yolo_detect.detector.base import Detector, DetectorError
from yolo_detect.types import LABEL_FOOD, LABEL_PLATE, Detection

logger = logging.getLogger(__name__)

DOWNLOAD_HINT = (
    "可通过以下方式获取权重：\n"
    "  cd <项目根>/weights && python -c "
    "\"from ultralytics import YOLO; YOLO('yolov8s-worldv2.pt')\"\n"
    "或直接下载 ultralytics assets 中的 yolov8s-worldv2.pt 放到该路径。"
)


class YoloWorldDetector:
    """YOLO-World 检测器：多提示词 → 统一映射为 plate / food 两个语义组。"""

    name = "yoloworld"

    def __init__(self, cfg: DetectorConfig) -> None:
        self._cfg = cfg
        self._model = None
        # ultralytics 的类别 id → 语义组（plate / food）
        self._group_by_class: dict[int, str] = {}
        self._weights_path = cfg.weights

    # ------------------------------------------------------------------ 模型
    def _ensure_model(self):
        if self._model is not None:
            return self._model

        if not self._weights_path.is_file():
            raise DetectorError(
                f"权重文件不存在: {self._weights_path}\n{DOWNLOAD_HINT}"
            )

        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - 环境问题
            raise DetectorError(
                "未安装 ultralytics，请在 yolo_detect 环境中执行："
                "pip install '.[model]'"
            ) from exc

        model = YOLO(str(self._weights_path))

        plate_prompts = list(self._cfg.prompts.plate)
        food_prompts = list(self._cfg.prompts.food)
        all_prompts = plate_prompts + food_prompts
        try:
            model.set_classes(all_prompts)
        except AttributeError as exc:  # pragma: no cover - 权重类型不对
            raise DetectorError(
                f"权重 {self._weights_path.name} 不支持开放词表 set_classes，"
                "请使用 yolov8s-worldv2.pt 一类的 YOLO-World 权重"
            ) from exc

        # 不用假设 id 顺序：直接从模型 names 反查每个提示词属于哪个组。
        # 同一提示词同时出现在两组时以 plate 优先（盘子判定更关键）。
        plate_set = set(plate_prompts)
        self._group_by_class = {}
        for class_id, prompt in model.names.items():
            if prompt in plate_set:
                self._group_by_class[int(class_id)] = LABEL_PLATE
            elif prompt in set(food_prompts):
                self._group_by_class[int(class_id)] = LABEL_FOOD

        logger.info(
            "YOLO-World loaded: weights=%s device=%s classes=%s",
            self._weights_path,
            self._cfg.device,
            [model.names[i] for i in sorted(model.names)],
        )
        self._model = model
        return model

    # ------------------------------------------------------------------ 推理
    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        model = self._ensure_model()
        height, width = image_bgr.shape[:2]
        if height <= 0 or width <= 0:
            raise DetectorError(f"非法图像尺寸: {image_bgr.shape}")

        # 用较低的候选阈值（两个 exit 阈值中的小者），把候选都交给语义层做双阈值迟滞，
        # 否则食物在 food_exit_conf~exit_conf 区间的候选会被提前过滤，迟滞无从谈起。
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
            class_id = int(box.cls.item())
            group = self._group_by_class.get(class_id)
            if group is None:
                continue
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
            detections.append(
                Detection(
                    label=group,
                    bbox=(x1 / width, y1 / height, x2 / width, y2 / height),
                    confidence=float(box.conf.item()),
                )
            )
        return detections

    def warmup(self) -> None:
        """用一张空白图跑一次前向，把权重加载与显存分配提前到启动阶段。"""
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        self.detect(blank)
        logger.info("YOLO-World warmup done")
