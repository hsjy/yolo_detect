"""Detector 抽象：所有模型后端对下游只暴露 detect(image_bgr) -> list[Detection]。

为什么要有这一层：当前基线是 YOLO-World（开放词表），将来换成自训的 YOLO
权重时，只需要新增一个后端实现并改配置，语义层、状态机、服务、ROS2 桥接
全部不用动。
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

from yolo_detect.types import Detection


class DetectorError(RuntimeError):
    """模型不可用（权重缺失、依赖缺失、显存不足等）。"""


class Detector(Protocol):
    """模型后端协议。"""

    name: str

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        """对一张 BGR 图像做推理，返回归一化坐标的检测框。"""
        ...

    def warmup(self) -> None:
        """预热一次（加载权重、分配显存），用于把首帧延迟提前到服务启动阶段。"""
        ...
