"""HTTP 推理服务（在 cuda_hs 内运行）。

职责
----
* 接收 ROS2 桥接节点送来的 JPEG(base64) 帧；
* 调 detector → semantics → state_machine；
* 返回统一 JSON 契约（meal-state/v1）与状态片段。

设计取舍
--------
* 用标准库 http.server 而不是 FastAPI：与现有 qwen/serve.py 一致，零额外依赖，
  且这是单机、单调用方、5Hz 低并发场景。
* 状态机放在服务端（GPU 容器）而不是 ROS 节点：ROS 侧只做瘦桥接，逻辑可离线
  单测，也方便晚启动的消费方用 GET /state 补状态。
* 单飞（一次只跑一个推理）：GPU 显存有限，且调用方本来就是限频的；用锁保证
  语义层/状态机的跨帧状态不被并发打乱。
"""
from __future__ import annotations

import base64
import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import cv2
import numpy as np

from yolo_detect.config import AppConfig
from yolo_detect.detector import Detector, build_detector
from yolo_detect.food_roi import FoodRoiEstimator
from yolo_detect.semantics import SemanticAdapter, SemanticConfig
from yolo_detect.state_machine import MealStateMachine
from yolo_detect.types import SCHEMA, STATE_NO_PLATE, MealState, state_payload

logger = logging.getLogger(__name__)

MAX_BODY_BYTES = 32 * 1024 * 1024  # 单帧 base64 上限，防止异常请求撑爆内存


class RequestError(ValueError):
    """请求内容不合法（返回 400）。"""


def decode_image(image_b64: str) -> np.ndarray:
    try:
        raw = base64.b64decode(image_b64, validate=True)
    except (ValueError, TypeError) as exc:
        raise RequestError("image_b64 不是合法的 base64") from exc
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RequestError("图像解码失败，请确认是 JPEG/PNG 编码")
    return image


def resize_to_width(image: np.ndarray, max_width: int) -> np.ndarray:
    height, width = image.shape[:2]
    if width <= max_width:
        return image
    scale = max_width / float(width)
    return cv2.resize(image, (max_width, int(round(height * scale))), interpolation=cv2.INTER_AREA)


class MealStateService:
    """把检测、语义、状态机串成一次推理，并持有跨帧状态。"""

    def __init__(self, cfg: AppConfig, detector: Detector | None = None) -> None:
        self._cfg = cfg
        self._detector = detector if detector is not None else build_detector(cfg.detector)
        self._semantics = SemanticAdapter(
            SemanticConfig(
                enter_conf=cfg.detector.enter_conf,
                exit_conf=cfg.detector.exit_conf,
                plate_min_area=cfg.detector.plate_min_area,
                food_enter_conf=cfg.detector.food_enter_conf,
                food_exit_conf=cfg.detector.food_exit_conf,
            ),
            roi_estimator=FoodRoiEstimator(cfg.food_roi) if cfg.food_roi.enabled else None,
        )
        self._machine = MealStateMachine(
            min_consecutive=cfg.state_machine.min_consecutive,
            min_dwell_s=cfg.state_machine.min_dwell_s,
        )
        self._lock = threading.Lock()
        self._frame_index = 0
        self._last_stamp = 0.0
        self._last_state = self._initial_state()

    # ------------------------------------------------------------------ 生命周期
    def warmup(self) -> None:
        self._detector.warmup()

    def reset(self) -> None:
        with self._lock:
            self._semantics.reset()
            self._machine.reset()
            self._frame_index = 0
            self._last_stamp = 0.0
            self._last_state = self._initial_state()

    def _initial_state(self) -> dict[str, Any]:
        state = MealState(
            state=STATE_NO_PLATE,
            plate_present=False,
            food_remaining=False,
            since=0.0,
        )
        return state_payload(state, 0.0, 0, False)

    # ------------------------------------------------------------------ 推理
    def infer(self, image_bgr: np.ndarray, stamp: float | None = None) -> dict[str, Any]:
        stamp = time.time() if stamp is None else float(stamp)
        image = resize_to_width(image_bgr, self._cfg.server.max_width)

        with self._lock:
            detections = self._detector.detect(image)
            observation = self._semantics.update(detections, image)
            update = self._machine.update(observation, stamp)

            self._frame_index += 1
            payload = {
                "schema": SCHEMA,
                "stamp": round(stamp, 6),
                "frame_index": self._frame_index,
                "detections": [d.to_dict() for d in detections],
                "observation": observation.to_dict(),
                "state": update.state.to_dict(),
                "events": [e.to_dict() for e in update.events],
                "changed": update.changed,
            }
            self._last_stamp = stamp
            self._last_state = state_payload(
                update.state, stamp, self._frame_index, update.changed
            )
            return payload

    def state(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._last_state)

    @property
    def model_name(self) -> str:
        return getattr(self._detector, "name", "unknown")

    # ------------------------------------------------------------------ 服务
    def build_server(self, host: str | None = None, port: int | None = None) -> ThreadingHTTPServer:
        host = host or self._cfg.server.host
        port = self._cfg.server.port if port is None else port
        httpd = ThreadingHTTPServer((host, port), _make_handler(self))
        httpd.daemon_threads = True
        return httpd


def _make_handler(service: MealStateService) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # 避免刷屏
            logger.debug("%s - %s", self.address_string(), fmt % args)

        # -- helpers ------------------------------------------------------
        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError as exc:
                raise RequestError("Content-Length 不合法") from exc
            if length <= 0:
                raise RequestError("请求体为空")
            if length > MAX_BODY_BYTES:
                raise RequestError(f"请求体过大（> {MAX_BODY_BYTES} 字节）")
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise RequestError("请求体不是合法 JSON") from exc
            if not isinstance(data, dict):
                raise RequestError("请求体必须是 JSON 对象")
            return data

        def _drain_body(self) -> None:
            """不解析请求体时也要读掉，否则 keep-alive 连接里残留字节会污染下一个请求。"""
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if length > 0:
                self.rfile.read(min(length, MAX_BODY_BYTES))

        # -- routes -------------------------------------------------------
        def do_GET(self) -> None:  # noqa: N802 (http.server 约定)
            if self.path.startswith("/health"):
                self._send_json(200, {
                    "ok": True,
                    "schema": SCHEMA,
                    "model": service.model_name,
                })
            elif self.path.startswith("/state"):
                self._send_json(200, service.state())
            else:
                self._send_json(404, {"error": f"未知路径: {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                if self.path.startswith("/infer"):
                    data = self._read_json()
                    image_b64 = data.get("image_b64")
                    if not isinstance(image_b64, str) or not image_b64:
                        raise RequestError("缺少 image_b64")
                    image = decode_image(image_b64)
                    stamp = data.get("stamp")
                    result = service.infer(image, None if stamp is None else float(stamp))
                    self._send_json(200, result)
                elif self.path.startswith("/reset"):
                    self._drain_body()
                    service.reset()
                    self._send_json(200, {"ok": True, "state": service.state()})
                else:
                    self._send_json(404, {"error": f"未知路径: {self.path}"})
            except RequestError as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001 - 服务不能因单帧异常退出
                logger.exception("infer failed")
                self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

    return Handler


def serve(cfg: AppConfig, host: str | None = None, port: int | None = None,
          warmup: bool = True) -> None:
    service = MealStateService(cfg)
    if warmup:
        service.warmup()
    httpd = service.build_server(host, port)
    actual_host, actual_port = httpd.server_address[:2]
    logger.info("meal-state service listening on http://%s:%s", actual_host, actual_port)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        logger.info("stop by KeyboardInterrupt")
    finally:
        httpd.server_close()
