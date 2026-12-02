"""时序状态机：把逐帧抖动的观测变成稳定状态与边缘事件。

为什么需要它
------------
模型是逐帧判定的，单帧会误检/漏检。如果调度方直接吃逐帧结果，会在
"有食物/没食物"之间疯狂来回切。状态机做三件事：

1. 防抖：某个信号必须连续 N 帧与当前稳定值不同，才允许改变。
2. 最小驻留：两次状态变化之间至少间隔 min_dwell_s，抑制来回跳。
3. 边缘事件：只在状态真正变化的那一帧产生事件，稳态帧不发事件。

状态与含义
----------
    no_plate           没有餐盘
    plate_empty        有盘、盘上没食物
    plate_with_food    有盘、盘上还有食物

盘子消失时食物状态必然不存在，因此会级联发出 food_remaining=false。
本模块只输出这两个布尔量与派生状态，不做"是否可以喂食"之类的上层决策。
"""
from __future__ import annotations

import logging

from yolo_detect.types import (
    EVENT_FOOD_REMAINING,
    EVENT_PLATE_PRESENT,
    STATE_NO_PLATE,
    STATE_PLATE_EMPTY,
    STATE_PLATE_WITH_FOOD,
    MealEvent,
    MealState,
    Observation,
    StateUpdate,
)

logger = logging.getLogger(__name__)


def derive_state(plate_present: bool, food_remaining: bool) -> str:
    if not plate_present:
        return STATE_NO_PLATE
    if food_remaining:
        return STATE_PLATE_WITH_FOOD
    return STATE_PLATE_EMPTY


class MealStateMachine:
    """三状态 + 双信号防抖 + 最小驻留。纯 Python，不依赖 torch / ROS。"""

    def __init__(self, min_consecutive: int = 5, min_dwell_s: float = 1.0) -> None:
        if min_consecutive < 1:
            raise ValueError("min_consecutive 必须 >= 1")
        if min_dwell_s < 0:
            raise ValueError("min_dwell_s 不能为负")
        self._min_consecutive = int(min_consecutive)
        self._min_dwell_s = float(min_dwell_s)

        self._stable_plate = False
        self._stable_food = False
        self._count_plate = 0
        self._count_food = 0

        self._state = STATE_NO_PLATE
        self._since: float | None = None
        self._last_change: float | None = None
        self._last_stamp: float | None = None

    # ------------------------------------------------------------------ 对外
    @property
    def state(self) -> str:
        return self._state

    def reset(self) -> None:
        self.__init__(self._min_consecutive, self._min_dwell_s)

    def update(self, observation: Observation, stamp: float) -> StateUpdate:
        stamp = float(stamp)
        # 时间戳倒退（多线程/时钟调整）时不破坏驻留判断
        if self._last_stamp is not None and stamp < self._last_stamp:
            stamp = self._last_stamp
        self._last_stamp = stamp
        if self._since is None:
            self._since = stamp

        plate_candidate = bool(observation.plate_present)
        # 盘子不在时食物必然不存在，先做与运算，避免出现"无盘但有食物"的非法组合
        food_candidate = bool(observation.food_remaining and plate_candidate)

        self._count_plate = self._tick(plate_candidate, self._stable_plate, self._count_plate)
        self._count_food = self._tick(food_candidate, self._stable_food, self._count_food)

        plate_flip = self._count_plate >= self._min_consecutive
        food_flip = self._count_food >= self._min_consecutive

        events: list[MealEvent] = []
        if plate_flip or food_flip:
            if self._dwell_ok(stamp):
                events.extend(self._commit(plate_flip, plate_candidate,
                                           food_flip, food_candidate, stamp))

        new_state = derive_state(self._stable_plate, self._stable_food)
        changed = new_state != self._state
        if changed:
            self._state = new_state
            self._since = stamp

        state = MealState(
            state=self._state,
            plate_present=self._stable_plate,
            food_remaining=self._stable_food,
            since=float(self._since or 0.0),
        )
        return StateUpdate(state=state, events=events, changed=changed)

    # ------------------------------------------------------------------ 内部
    @staticmethod
    def _tick(candidate: bool, stable: bool, count: int) -> int:
        return 0 if candidate == stable else count + 1

    def _dwell_ok(self, stamp: float) -> bool:
        if self._last_change is None:
            return True
        return (stamp - self._last_change) >= self._min_dwell_s

    def _commit(self, plate_flip: bool, plate_candidate: bool,
                food_flip: bool, food_candidate: bool,
                stamp: float) -> list[MealEvent]:
        events: list[MealEvent] = []

        if plate_flip:
            previous_food = self._stable_food
            self._stable_plate = plate_candidate
            self._count_plate = 0
            events.append(MealEvent(EVENT_PLATE_PRESENT, self._stable_plate))

            # 盘子消失 → 食物级联为 false，不必再等自己的计数
            if not self._stable_plate and previous_food:
                self._stable_food = False
                self._count_food = 0
                events.append(MealEvent(EVENT_FOOD_REMAINING, False))
                food_flip = False

        if food_flip:
            self._stable_food = food_candidate
            self._count_food = 0
            events.append(MealEvent(EVENT_FOOD_REMAINING, self._stable_food))

        self._last_change = stamp
        logger.debug("state committed: plate=%s food=%s events=%s",
                     self._stable_plate, self._stable_food,
                     [(e.name, e.value) for e in events])
        return events
