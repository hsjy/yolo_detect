"""标注工具纯逻辑测试：YOLO 行格式、按 episode 划分、labelme 解析、IoU。"""
from __future__ import annotations

import json

import pytest

from export_yolo import merge_food_boxes, split_groups, to_yolo_line
from merge_review import parse_labelme
from qc_labels import iou


def test_to_yolo_line_normalizes_center():
    line = to_yolo_line([100, 50, 300, 250], width=400, height=500, class_id=1)
    fields = line.split()
    assert fields[0] == "1"
    cx, cy, w, h = (float(v) for v in fields[1:])
    assert cx == pytest.approx(0.5)
    assert cy == pytest.approx(0.3)
    assert w == pytest.approx(0.5)
    assert h == pytest.approx(0.4)


def test_iou_basic():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(50 / 150)


def test_merge_food_boxes_single_unchanged():
    assert merge_food_boxes([[10, 10, 20, 20]], [0, 0, 100, 100]) == [[10, 10, 20, 20]]


def test_merge_food_boxes_union():
    merged = merge_food_boxes([[10, 10, 20, 20], [30, 30, 40, 40]], [0, 0, 100, 100])
    assert merged == [[10, 10, 40, 40]]


def test_merge_food_boxes_clipped_to_plate():
    merged = merge_food_boxes([[10, 10, 20, 20], [90, 90, 200, 200]], [0, 0, 100, 100])
    assert merged == [[10, 10, 100, 100]]


def test_merge_food_boxes_outside_plate_dropped():
    merged = merge_food_boxes([[120, 120, 150, 150], [160, 160, 180, 180]], [0, 0, 100, 100])
    assert merged == []


def test_split_groups_never_leaks_episodes():
    rows = []
    for source, episodes in (("a", 5), ("b", 4), ("c", 3)):
        for episode in range(episodes):
            for _ in range(10):
                rows.append({"source": source, "episode_index": episode})
    assignment = split_groups(rows, (0.7, 0.15, 0.15), seed=42)

    keys = {(row["source"], str(row["episode_index"])) for row in rows}
    assert set(assignment) == keys  # 每个 episode 都有归属
    assert set(assignment.values()) <= {"train", "val", "test"}
    # 同一 episode 只有一个 split（结构上保证，这里做回归保护）
    seen = {}
    for key, split in assignment.items():
        seen.setdefault(key, set()).add(split)
    assert all(len(splits) == 1 for splits in seen.values())


def test_split_groups_assigns_all_three_splits():
    rows = [{"source": "a", "episode_index": episode} for episode in range(10)]
    assignment = split_groups(rows, (0.7, 0.15, 0.15), seed=1)
    assert set(assignment.values()) == {"train", "val", "test"}


def test_parse_labelme_roundtrip(tmp_path):
    payload = {
        "shapes": [
            {"label": "plate", "points": [[10, 20], [110, 120]]},
            {"label": "food", "points": [[40, 50], [60, 70]]},
            {"label": "food_on_plate", "points": [[70, 50], [90, 70]]},
        ]
    }
    path = tmp_path / "x.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    plate, food = parse_labelme(path)
    assert plate == [10, 20, 110, 120]
    assert food == [[40, 50, 60, 70], [70, 50, 90, 70]]


def test_parse_labelme_rejects_unknown_label(tmp_path):
    payload = {"shapes": [{"label": "bowl", "points": [[0, 0], [10, 10]]}]}
    path = tmp_path / "y.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        parse_labelme(path)


def test_parse_labelme_empty_is_negative_sample(tmp_path):
    path = tmp_path / "z.json"
    path.write_text(json.dumps({"shapes": []}), encoding="utf-8")
    plate, food = parse_labelme(path)
    assert plate is None and food == []
