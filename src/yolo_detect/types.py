"""meal-state/v1 JSON 契约的唯一定义（纯标准库，任何脚本可安全导入）。

为什么单独一层
--------------
服务端（cuda_hs，带 torch）与 ROS2 桥接节点（ros2_hs，无 torch）分属两个
容器、两套 Python，无法共享 import，只能共享 JSON。本模块定义的字段名、
取值与序列化方式，就是两侧必须一致的东西。桥接侧
（scripts/meal_bridge_protocol.py）镜像同一份契约，两侧一致性由
tests/test_bridge_contract.py 守住 —— 避免"服务端改了字段、桥接没改"。

坐标约定
--------
bbox 为归一化 xyxy（0~1，相对图像宽高），与 lerobot 的 Detection 约定一致：
用列表而非像素值，下游换分辨率不需要改契约。confidence 是本项目额外加的字段。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

SCHEMA = "meal-state/v2"

# 状态只有三种：没有盘、有盘但空、有盘且有食物。
# 不再推导 can_schedule —— 上层如果要"能不能喂"，直接用 plate_present 与
# food_remaining 两个布尔量自行组合即可，本项目不替它做决定。
STATE_NO_PLATE = "no_plate"
STATE_PLATE_EMPTY = "plate_empty"
STATE_PLATE_WITH_FOOD = "plate_with_food"
STATES: tuple[str, ...] = (STATE_NO_PLATE, STATE_PLATE_EMPTY, STATE_PLATE_WITH_FOOD)

# 对外只有两个事件名，与需求一致
EVENT_PLATE_PRESENT = "plate_present"
EVENT_FOOD_REMAINING = "food_remaining"
EVENTS: tuple[str, ...] = (EVENT_PLATE_PRESENT, EVENT_FOOD_REMAINING)

# 语义组：模型输出统一映射到这两个标签，不区分盘子/食物的具体类别
LABEL_PLATE = "plate"
LABEL_FOOD = "food"


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return low if value < low else high if value > high else value


@dataclass(frozen=True)
class Detection:
    """一个检测框：语义标签 + 归一化 xyxy + 置信度。"""

    label: str
    bbox: tuple[float, float, float, float]
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        x1, y1, x2, y2 = self.bbox
        return {
            "label": self.label,
            "bbox": [
                round(clamp(x1), 6),
                round(clamp(y1), 6),
                round(clamp(x2), 6),
                round(clamp(y2), 6),
            ],
            "confidence": round(float(self.confidence), 6),
        }


@dataclass(frozen=True)
class Observation:
    """逐帧的原始判定（未经防抖）。"""

    plate_present: bool
    food_remaining: bool
    plate_score: float = 0.0
    food_score: float = 0.0
    plate_bbox: tuple[float, float, float, float] | None = None
    # 盘内颜色兜底给出的食物分（0 表示未启用/无盘/盘内无异常）
    food_roi_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "plate_present": self.plate_present,
            "food_remaining": self.food_remaining,
            "plate_score": round(float(self.plate_score), 6),
            "food_score": round(float(self.food_score), 6),
            "plate_bbox": list(self.plate_bbox) if self.plate_bbox else None,
            "food_roi_score": round(float(self.food_roi_score), 6),
        }


@dataclass(frozen=True)
class MealState:
    """防抖之后的稳定状态：只包含"有没有盘 / 盘上有没有食物"。"""

    state: str
    plate_present: bool
    food_remaining: bool
    since: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "plate_present": self.plate_present,
            "food_remaining": self.food_remaining,
            "since": round(float(self.since), 6),
        }


@dataclass(frozen=True)
class MealEvent:
    """只在状态真正变化的那一帧产生。"""

    name: str
    value: bool

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "value": self.value}


@dataclass(frozen=True)
class StateUpdate:
    state: MealState
    events: list[MealEvent] = field(default_factory=list)
    changed: bool = False


def state_payload(state: MealState, stamp: float, frame_index: int,
                  changed: bool, served_at: float | None = None) -> dict[str, Any]:
    """服务端 /infer 与 /state 共用的状态片段。

    ``served_at`` 由服务端自己在返回时打点，和调用方传入的 ``stamp`` 分开：
    消费方（例如 ACT 门控）判断状态新鲜度时应使用 served_at，避免依赖生产者时钟。
    """
    return {
        "schema": SCHEMA,
        "stamp": round(float(stamp), 6),
        "served_at": round(float(time.time() if served_at is None else served_at), 6),
        "frame_index": int(frame_index),
        **state.to_dict(),
        "changed": bool(changed),
    }


def event_payload(event: MealEvent, state: MealState, stamp: float) -> dict[str, Any]:
    """ROS2 桥接发布的事件体（std_msgs/String 的 JSON 内容）。"""
    return {
        "schema": SCHEMA,
        "stamp": round(float(stamp), 6),
        "event": event.name,
        "value": bool(event.value),
        "state": state.state,
    }
