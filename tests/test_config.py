"""配置加载测试：默认配置可读、非法配置在启动期就报错。"""
from __future__ import annotations

from pathlib import Path

import pytest

from yolo_detect.config import ConfigError, load_config

ROOT = Path(__file__).resolve().parents[1]

TEMPLATE = """\
detector:
  backend: {backend}
  weights: weights/yolov8s-worldv2.pt
  device: cpu
  imgsz: 640
  max_det: 50
  enter_conf: {enter}
  exit_conf: {exit_}
  food_enter_conf: {food_enter}
  food_exit_conf: {food_exit}
  plate_min_area: 0.01
  prompts:
    plate: ["plate"]
    food: {food}
  class_map: {class_map}
state_machine:
  min_consecutive: 5
  min_dwell_s: 1.0
server:
  host: 127.0.0.1
  port: 8010
  max_width: 960
  jpeg_quality: 85
"""


def write_config(tmp_path: Path, **overrides) -> Path:
    values = {
        "backend": "yoloworld",
        "enter": "0.40",
        "exit_": "0.20",
        "food_enter": "0.40",
        "food_exit": "0.20",
        "food": '["food"]',
        "class_map": "{}",
    }
    values.update(overrides)
    path = tmp_path / "configs" / "meal_state.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(TEMPLATE.format(**values), encoding="utf-8")
    return path


def test_default_config_loads_and_resolves_paths():
    cfg = load_config(ROOT / "configs" / "meal_state.yaml")
    assert cfg.detector.backend == "yoloworld"
    assert cfg.detector.weights.is_absolute()
    assert cfg.detector.weights.name == "yolov8s-worldv2.pt"
    assert cfg.detector.prompts.plate
    assert cfg.detector.prompts.food
    assert cfg.state_machine.min_consecutive == 5
    assert cfg.server.port == 8010
    assert cfg.root == ROOT


def test_exit_greater_than_enter_is_rejected(tmp_path):
    path = write_config(tmp_path, enter="0.2", exit_="0.4")
    with pytest.raises(ConfigError):
        load_config(path)


def test_food_exit_greater_than_food_enter_is_rejected(tmp_path):
    path = write_config(tmp_path, food_enter="0.15", food_exit="0.30")
    with pytest.raises(ConfigError):
        load_config(path)


def test_candidate_conf_takes_lower_exit_threshold(tmp_path):
    # 食物 exit 低于餐盘 exit 时，候选阈值必须跟着食物走，否则食物候选被提前过滤
    path = write_config(tmp_path, enter="0.40", exit_="0.20",
                        food_enter="0.15", food_exit="0.08")
    cfg = load_config(path)
    assert cfg.detector.candidate_conf == 0.08


def test_food_roi_defaults_from_project_config():
    cfg = load_config(ROOT / "configs" / "meal_state.yaml")
    assert cfg.food_roi.enabled is True
    assert cfg.food_roi.coverage_low == 0.05
    assert cfg.food_roi.coverage_full == 0.20


def test_food_roi_can_be_overridden(tmp_path):
    path = write_config(tmp_path)
    path.write_text(path.read_text(encoding="utf-8")
                    + "\nfood_roi:\n  enabled: false\n  color_distance: 50\n",
                    encoding="utf-8")
    cfg = load_config(path)
    assert cfg.food_roi.enabled is False
    assert cfg.food_roi.color_distance == 50.0


def test_food_roi_invalid_ring_is_rejected(tmp_path):
    path = write_config(tmp_path)
    path.write_text(path.read_text(encoding="utf-8")
                    + "\nfood_roi:\n  ring_inner: 0.9\n  ring_outer: 0.5\n",
                    encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


def test_ultralytics_backend_requires_class_map(tmp_path):
    path = write_config(tmp_path, backend="ultralytics")
    with pytest.raises(ConfigError):
        load_config(path)


def test_ultralytics_class_map_is_parsed(tmp_path):
    path = write_config(
        tmp_path, backend="ultralytics",
        class_map="{plate: [plate], food: [food_on_plate]}",
    )
    cfg = load_config(path)
    assert cfg.detector.backend == "ultralytics"
    assert cfg.detector.class_map["plate"] == ("plate",)
    assert cfg.detector.class_map["food"] == ("food_on_plate",)


def test_unknown_backend_is_rejected(tmp_path):
    path = write_config(tmp_path, backend="mmdet")
    with pytest.raises(ConfigError):
        load_config(path)


def test_empty_prompts_is_rejected(tmp_path):
    path = write_config(tmp_path, food="[]")
    with pytest.raises(ConfigError):
        load_config(path)


def test_missing_file_is_rejected(tmp_path):
    with pytest.raises(ConfigError):
        load_config(tmp_path / "nope.yaml")
