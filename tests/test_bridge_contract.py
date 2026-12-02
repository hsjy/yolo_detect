"""服务端契约与 ROS2 桥接契约的一致性测试。

两个容器不能共享 import，只能各自维护 JSON 契约；本测试是防漂移的唯一
防线：常量、字段名、取值任何一侧改动而另一侧没跟上，这里就会失败。
"""
from __future__ import annotations

import pytest

import meal_bridge_protocol as bridge
from yolo_detect import types


def test_schema_and_vocabulary_match():
    assert bridge.SCHEMA == types.SCHEMA
    assert tuple(bridge.STATES) == tuple(types.STATES)
    assert tuple(bridge.EVENTS) == tuple(types.EVENTS)


def test_state_message_from_nested_infer_response():
    response = {
        "schema": types.SCHEMA,
        "stamp": 123.5,
        "frame_index": 7,
        "state": {
            "state": types.STATE_PLATE_WITH_FOOD,
            "plate_present": True,
            "food_remaining": True,
            "since": 120.0,
        },
        "events": [{"name": types.EVENT_FOOD_REMAINING, "value": True}],
        "changed": True,
    }
    message = bridge.state_message(response)
    assert set(message) == {
        "schema", "stamp", "state", "plate_present",
        "food_remaining", "changed",
    }
    assert message["schema"] == types.SCHEMA
    assert message["stamp"] == 123.5
    assert message["state"] == types.STATE_PLATE_WITH_FOOD
    assert message["changed"] is True


def test_state_message_from_flat_state_response():
    response = {
        "schema": types.SCHEMA,
        "stamp": 9.0,
        "frame_index": 3,
        "state": types.STATE_PLATE_EMPTY,
        "plate_present": True,
        "food_remaining": False,
        "since": 5.0,
        "changed": False,
    }
    message = bridge.state_message(response)
    assert message["state"] == types.STATE_PLATE_EMPTY
    assert message["food_remaining"] is False


def test_event_messages_carry_state():
    response = {
        "stamp": 42.0,
        "state": {"state": types.STATE_NO_PLATE, "plate_present": False,
                  "food_remaining": False},
        "events": [
            {"name": types.EVENT_PLATE_PRESENT, "value": False},
            {"name": types.EVENT_FOOD_REMAINING, "value": False},
        ],
    }
    messages = bridge.event_messages(response)
    assert [m["event"] for m in messages] == [
        types.EVENT_PLATE_PRESENT, types.EVENT_FOOD_REMAINING
    ]
    assert all(m["state"] == types.STATE_NO_PLATE for m in messages)
    assert all(m["schema"] == types.SCHEMA for m in messages)
    assert all(m["value"] is False for m in messages)


def test_validate_rejects_unknown_state():
    with pytest.raises(ValueError):
        bridge.validate_state_message({
            "schema": types.SCHEMA,
            "stamp": 1.0,
            "state": "eating",
            "plate_present": True,
            "food_remaining": True,
            "changed": True,
        })


def test_validate_rejects_missing_field():
    with pytest.raises(ValueError):
        bridge.validate_state_message({
            "schema": types.SCHEMA,
            "stamp": 1.0,
            "state": types.STATE_PLATE_WITH_FOOD,
        })
