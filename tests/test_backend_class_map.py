"""自训 YOLO 后端的类别映射测试（纯逻辑，不加载模型）。"""
from __future__ import annotations

from yolo_detect.detector.ultralytics_backend import build_group_map


def test_maps_known_names_to_groups():
    names = {0: "plate", 1: "food_on_plate", 2: "background"}
    mapping = build_group_map(names, {"plate": ["plate"], "food": ["food_on_plate"]})
    assert mapping == {0: "plate", 1: "food"}


def test_ignores_unknown_classes():
    names = {0: "plate", 1: "arm", 2: "person"}
    mapping = build_group_map(names, {"plate": ["plate"], "food": ["food_on_plate"]})
    assert mapping == {0: "plate"}


def test_multiple_names_per_group():
    names = {0: "dinner_plate", 1: "dish", 2: "food"}
    mapping = build_group_map(names, {
        "plate": ["plate", "dinner_plate", "dish"],
        "food": ["food", "food_on_plate"],
    })
    assert mapping == {0: "plate", 1: "plate", 2: "food"}


def test_empty_class_map_yields_empty_mapping():
    assert build_group_map({0: "plate"}, {}) == {}
