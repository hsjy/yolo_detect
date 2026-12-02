"""HTTP 契约测试：/health /state /infer /reset 的字段与行为。

用 FakeDetector 注入，不需要 GPU、不需要 ultralytics —— 测的是接口和
状态机串联，而不是模型精度。
"""
from __future__ import annotations

import base64
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest

from yolo_detect.config import load_config
from yolo_detect.server import MealStateService
from yolo_detect.types import LABEL_FOOD, LABEL_PLATE, SCHEMA, Detection

ROOT = Path(__file__).resolve().parents[1]


class FakeDetector:
    name = "fake"

    def __init__(self, detections: list[Detection]) -> None:
        self._detections = detections
        self.calls = 0

    def detect(self, image):  # noqa: ANN001 - 与 Detector 协议一致
        self.calls += 1
        return list(self._detections)

    def warmup(self) -> None:
        pass


def encode_image(width: int = 64, height: int = 48) -> str:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", image)
    assert ok
    return base64.b64encode(buffer.tobytes()).decode("ascii")


def post(url: str, payload: dict) -> tuple[int, dict]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        return response.status, json.loads(response.read().decode("utf-8"))


def get(url: str) -> tuple[int, dict]:
    with urllib.request.urlopen(url, timeout=5) as response:
        return response.status, json.loads(response.read().decode("utf-8"))


@pytest.fixture()
def base_url():
    cfg = load_config(ROOT / "configs" / "meal_state.yaml")
    detector = FakeDetector([
        Detection(LABEL_PLATE, (0.2, 0.2, 0.8, 0.8), 0.90),
        Detection(LABEL_FOOD, (0.4, 0.4, 0.6, 0.6), 0.85),
    ])
    service = MealStateService(cfg, detector=detector)
    httpd = service.build_server("127.0.0.1", 0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def test_health(base_url):
    status, body = get(f"{base_url}/health")
    assert status == 200
    assert body["ok"] is True
    assert body["schema"] == SCHEMA
    assert body["model"] == "fake"


def test_infer_contract_and_state_progression(base_url):
    image_b64 = encode_image()
    results = [post(f"{base_url}/infer", {"image_b64": image_b64, "stamp": float(i)})[1]
               for i in range(5)]

    first = results[0]
    assert set(first) == {
        "schema", "stamp", "frame_index", "detections",
        "observation", "state", "events", "changed",
    }
    assert first["schema"] == SCHEMA
    assert first["frame_index"] == 1

    # 检测框必须是归一化 xyxy，且落在 0~1
    for detection in first["detections"]:
        assert detection["label"] in (LABEL_PLATE, LABEL_FOOD)
        assert len(detection["bbox"]) == 4
        assert all(0.0 <= value <= 1.0 for value in detection["bbox"])

    # 前 4 帧处于防抖确认期，第 5 帧才允许状态变化（配置 min_consecutive=5）
    assert all(not result["changed"] for result in results[:4])
    last = results[-1]
    assert last["changed"] is True
    assert last["state"]["state"] == "plate_with_food"
    assert last["state"]["plate_present"] is True
    assert last["state"]["food_remaining"] is True
    assert "can_schedule" not in last["state"]
    assert last["observation"]["plate_present"] is True
    assert last["observation"]["food_remaining"] is True
    assert {(event["name"], event["value"]) for event in last["events"]} == {
        ("plate_present", True),
        ("food_remaining", True),
    }


def test_state_endpoint_is_flat_and_matches_last_frame(base_url):
    post(f"{base_url}/infer", {"image_b64": encode_image()})
    status, body = get(f"{base_url}/state")
    assert status == 200
    assert set(body) == {
        "schema", "stamp", "served_at", "frame_index", "state", "plate_present",
        "food_remaining", "since", "changed",
    }
    assert body["frame_index"] == 1
    assert body["state"] == "no_plate"  # 单帧还没过防抖


def test_reset_clears_state(base_url):
    for index in range(5):
        post(f"{base_url}/infer", {"image_b64": encode_image(), "stamp": float(index)})
    assert get(f"{base_url}/state")[1]["state"] == "plate_with_food"

    status, body = post(f"{base_url}/reset", {})
    assert status == 200 and body["ok"] is True
    assert body["state"]["state"] == "no_plate"
    assert body["state"]["frame_index"] == 0


def test_bad_base64_returns_400(base_url):
    with pytest.raises(urllib.error.HTTPError) as excinfo:
        post(f"{base_url}/infer", {"image_b64": "!!!not-base64!!!"})
    assert excinfo.value.code == 400


def test_missing_image_returns_400(base_url):
    with pytest.raises(urllib.error.HTTPError) as excinfo:
        post(f"{base_url}/infer", {"stamp": 1.0})
    assert excinfo.value.code == 400


def test_unknown_path_returns_404(base_url):
    with pytest.raises(urllib.error.HTTPError) as excinfo:
        get(f"{base_url}/nope")
    assert excinfo.value.code == 404
