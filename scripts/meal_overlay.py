#!/usr/bin/env python3
"""把检测框与状态画到画面上（只依赖 cv2/numpy）。

为什么放在 scripts/ 而不是包里
-------------------------------
ROS2 桥接节点刻意不 import 本项目包（ros2_hs 没装 torch），但它与本文件
在同一目录，直接 `import meal_overlay` 即可；离线工具复用同一份绘制逻辑，
避免"桥接画的"和"离线画的"两套实现漂移。

输入就是服务端 /infer 返回的 JSON 片段，因此本模块与 meal-state 契约解耦：
只读 detections（归一化 bbox）与 state（state / plate_present / food_remaining）。
"""
from __future__ import annotations

import cv2
import numpy as np

PLATE_COLOR = (0, 200, 0)        # BGR 绿
FOOD_COLOR = (0, 140, 255)       # BGR 橙
BOXFONT = cv2.FONT_HERSHEY_SIMPLEX
TEXT_COLOR = (255, 255, 255)

STATE_TEXT = {
    "no_plate": "NO PLATE",
    "plate_empty": "PLATE EMPTY",
    "plate_with_food": "PLATE WITH FOOD",
}

# 横幅底色按状态区分：无盘灰、有盘无食橙、有盘有食绿；文字统一白色保证对比度
BANNER_COLOR = {
    "no_plate": (70, 70, 70),
    "plate_empty": (0, 110, 190),
    "plate_with_food": (0, 120, 0),
}


def _draw_box(canvas: np.ndarray, label: str, bbox: list[float], confidence: float) -> None:
    height, width = canvas.shape[:2]
    x1 = max(0, min(int(bbox[0] * width), width - 1))
    y1 = max(0, min(int(bbox[1] * height), height - 1))
    x2 = max(0, min(int(bbox[2] * width), width - 1))
    y2 = max(0, min(int(bbox[3] * height), height - 1))
    color = PLATE_COLOR if label == "plate" else FOOD_COLOR

    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
    text = f"{label} {confidence:.2f}"
    (tw, th), _ = cv2.getTextSize(text, BOXFONT, 0.5, 1)
    top = max(0, y1 - th - 6)
    cv2.rectangle(canvas, (x1, top), (x1 + tw + 6, y1), color, -1)
    cv2.putText(canvas, text, (x1 + 3, y1 - 4), BOXFONT, 0.5, (0, 0, 0),
                1, cv2.LINE_AA)


def _draw_banner(canvas: np.ndarray, state: dict, changed: bool, fps: float | None) -> None:
    raw_state = str(state.get("state", ""))
    status = STATE_TEXT.get(raw_state, raw_state or "?")
    plate = "YES" if state.get("plate_present") else "NO"
    food = "YES" if state.get("food_remaining") else "NO"
    lines = [status, f"plate={plate}  food={food}"]
    if changed:
        lines.append("CHANGED")
    if fps:
        lines.append(f"{fps:.1f} fps")

    pad = 8
    line_height = 22
    width = max(cv2.getTextSize(line, BOXFONT, 0.6, 2)[0][0] for line in lines) + pad * 2
    height = line_height * len(lines) + pad * 2
    background = BANNER_COLOR.get(raw_state, (60, 60, 60))

    overlay = canvas.copy()
    cv2.rectangle(overlay, (pad, pad), (pad + width, pad + height), background, -1)
    cv2.addWeighted(overlay, 0.8, canvas, 0.2, 0, canvas)

    for index, line in enumerate(lines):
        cv2.putText(canvas, line, (pad * 2, pad + line_height * (index + 1) - 6),
                    BOXFONT, 0.6, TEXT_COLOR, 2 if index == 0 else 1, cv2.LINE_AA)


def draw_overlay(frame: np.ndarray, detections: list[dict], state: dict,
                 changed: bool = False, fps: float | None = None) -> np.ndarray:
    """在帧上画检测框与状态横幅，返回新图（不修改入参）。"""
    canvas = frame.copy()
    for detection in detections or []:
        bbox = detection.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        _draw_box(canvas, str(detection.get("label", "?")),
                  bbox, float(detection.get("confidence", 0.0)))
    _draw_banner(canvas, state or {}, changed, fps)
    return canvas
