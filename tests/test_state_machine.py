"""状态机测试：防抖、驻留、级联、事件只在变化帧产生。"""
from __future__ import annotations

from yolo_detect.state_machine import MealStateMachine, derive_state
from yolo_detect.types import (
    EVENT_FOOD_REMAINING,
    EVENT_PLATE_PRESENT,
    STATE_NO_PLATE,
    STATE_PLATE_EMPTY,
    STATE_PLATE_WITH_FOOD,
    Observation,
)


def obs(plate: bool, food: bool) -> Observation:
    return Observation(plate_present=plate, food_remaining=food)


def names(update) -> list[tuple[str, bool]]:
    return [(event.name, event.value) for event in update.events]


def test_needs_consecutive_frames_before_flip():
    machine = MealStateMachine(min_consecutive=3, min_dwell_s=0.0)
    first = machine.update(obs(True, False), stamp=0.0)
    second = machine.update(obs(True, False), stamp=1.0)
    assert first.events == [] and second.events == []
    assert first.state.state == STATE_NO_PLATE

    third = machine.update(obs(True, False), stamp=2.0)
    assert names(third) == [(EVENT_PLATE_PRESENT, True)]
    assert third.state.state == STATE_PLATE_EMPTY
    assert third.changed is True
    assert third.state.plate_present is True
    assert third.state.food_remaining is False


def test_steady_state_emits_nothing():
    machine = MealStateMachine(min_consecutive=2, min_dwell_s=0.0)
    machine.update(obs(True, True), 0.0)
    flip = machine.update(obs(True, True), 1.0)  # 第 2 帧满足连续帧数，提交翻转
    assert flip.state.state == STATE_PLATE_WITH_FOOD
    assert flip.events  # 翻转帧本身有事件
    # 之后保持稳态：不再产生任何事件
    for stamp in range(2, 6):
        follow = machine.update(obs(True, True), float(stamp))
        assert follow.events == []
        assert follow.changed is False
        assert follow.state.food_remaining is True


def test_food_event_moves_to_ready():
    machine = MealStateMachine(min_consecutive=2, min_dwell_s=0.0)
    machine.update(obs(True, False), 0.0)
    machine.update(obs(True, False), 1.0)
    machine.update(obs(True, True), 2.0)
    update = machine.update(obs(True, True), 3.0)
    assert names(update) == [(EVENT_FOOD_REMAINING, True)]
    assert update.state.state == STATE_PLATE_WITH_FOOD
    assert update.state.food_remaining is True


def test_flicker_never_emits_event():
    machine = MealStateMachine(min_consecutive=3, min_dwell_s=0.0)
    for index in range(20):
        update = machine.update(obs(index % 2 == 0, False), float(index))
        assert update.events == []
    assert machine.state == STATE_NO_PLATE


def test_plate_disappearing_cascades_food_false():
    machine = MealStateMachine(min_consecutive=2, min_dwell_s=0.0)
    machine.update(obs(True, True), 0.0)
    machine.update(obs(True, True), 1.0)
    machine.update(obs(False, False), 2.0)
    update = machine.update(obs(False, False), 3.0)
    assert names(update) == [
        (EVENT_PLATE_PRESENT, False),
        (EVENT_FOOD_REMAINING, False),
    ]
    assert update.state.state == STATE_NO_PLATE
    assert update.state.plate_present is False
    assert update.state.food_remaining is False


def test_min_dwell_delays_second_change():
    machine = MealStateMachine(min_consecutive=1, min_dwell_s=10.0)
    first = machine.update(obs(True, False), stamp=0.0)
    assert names(first) == [(EVENT_PLATE_PRESENT, True)]
    # 驻留期内：即使满足连续帧数，也不允许变化
    blocked = machine.update(obs(True, True), stamp=1.0)
    assert blocked.events == []
    assert blocked.state.state == STATE_PLATE_EMPTY
    # 出了驻留期才提交
    allowed = machine.update(obs(True, True), stamp=10.0)
    assert names(allowed) == [(EVENT_FOOD_REMAINING, True)]
    assert allowed.state.state == STATE_PLATE_WITH_FOOD


def test_food_true_without_plate_is_not_counted():
    machine = MealStateMachine(min_consecutive=1, min_dwell_s=0.0)
    update = machine.update(obs(False, True), stamp=0.0)
    assert update.events == []
    assert update.state.state == STATE_NO_PLATE


def test_derive_state_matrix():
    assert derive_state(False, False) == STATE_NO_PLATE
    assert derive_state(False, True) == STATE_NO_PLATE
    assert derive_state(True, False) == STATE_PLATE_EMPTY
    assert derive_state(True, True) == STATE_PLATE_WITH_FOOD


def test_reset_clears_state():
    machine = MealStateMachine(min_consecutive=1, min_dwell_s=0.0)
    machine.update(obs(True, True), 0.0)
    assert machine.state == STATE_PLATE_WITH_FOOD
    machine.reset()
    assert machine.state == STATE_NO_PLATE
    update = machine.update(obs(False, False), 1.0)
    assert update.events == []
