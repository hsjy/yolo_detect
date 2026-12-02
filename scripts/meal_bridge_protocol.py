#!/usr/bin/env python3
"""ROS2 桥接侧的 meal-state/v1 契约镜像（纯标准库）。

为什么单独一份
--------------
桥接节点跑在 ros2_hs（系统 Python 3.10 + rclpy），服务端跑在 cuda_hs
（conda + torch）。两侧不能共享 import，只能共享 JSON。本文件是服务端
`yolo_detect/types.py` 契约的**镜像**：字段名、状态取值、事件名必须一致。

漂移防线：tests/test_bridge_contract.py 同时导入本文件与服务端 types，
逐字段比对；改了任何一侧而没同步另一侧，测试会失败。

本文件不得 import numpy / cv2 / rclpy —— 它要能在最朴素的环境里被导入。
"""
from __future__ import annotations

from typing import Any

SCHEMA = "meal-state/v2"

STATES = ("no_plate", "plate_empty", "plate_with_food")
EVENTS = ("plate_present", "food_remaining")


def _flatten(response: dict[str, Any]) -> dict[str, Any]:
    """兼容两种输入：/infer 的嵌套 state，或 /state 的扁平结构。"""
    state = response.get("state")
    if isinstance(state, dict):
        return {
            "state": state.get("state"),
            "plate_present": state.get("plate_present"),
            "food_remaining": state.get("food_remaining"),
        }
    return {
        "state": response.get("state"),
        "plate_present": response.get("plate_present"),
        "food_remaining": response.get("food_remaining"),
    }


def state_message(response: dict[str, Any], stamp: float | None = None) -> dict[str, Any]:
    """构建发往 /meal_state 的 JSON。

    changed 保留服务端语义：只有状态真正变化时才为 true，桥接侧据此决定
    是否发布（TRANSIENT_LOCAL depth=1 保证晚启动的订阅者能拿到最近一次）。
    """
    flat = _flatten(response)
    message = {
        "schema": SCHEMA,
        "stamp": float(stamp if stamp is not None else response.get("stamp", 0.0)),
        "state": flat["state"],
        "plate_present": bool(flat["plate_present"]),
        "food_remaining": bool(flat["food_remaining"]),
        "changed": bool(response.get("changed", False)),
    }
    validate_state_message(message)
    return message


def event_messages(response: dict[str, Any], stamp: float | None = None) -> list[dict[str, Any]]:
    """把服务端 events 列表转成发往 /meal_event 的 JSON 列表。"""
    flat = _flatten(response)
    resolved_stamp = float(stamp if stamp is not None else response.get("stamp", 0.0))
    messages: list[dict[str, Any]] = []
    for event in response.get("events") or []:
        name = event.get("name")
        if name not in EVENTS:
            raise ValueError(f"未知事件名: {name!r}")
        messages.append({
            "schema": SCHEMA,
            "stamp": resolved_stamp,
            "event": name,
            "value": bool(event.get("value")),
            "state": flat["state"],
        })
    return messages


def validate_state_message(message: dict[str, Any]) -> None:
    """校验必填字段与取值，避免把坏 JSON 发上 topic。"""
    required = ("schema", "stamp", "state", "plate_present",
                "food_remaining", "changed")
    missing = [key for key in required if key not in message]
    if missing:
        raise ValueError(f"状态消息缺少字段: {missing}")
    if message["schema"] != SCHEMA:
        raise ValueError(f"schema 不匹配: {message['schema']!r} != {SCHEMA!r}")
    if message["state"] not in STATES:
        raise ValueError(f"非法状态: {message['state']!r}，可选 {STATES}")
