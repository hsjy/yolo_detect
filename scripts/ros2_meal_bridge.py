#!/usr/bin/env python3
"""ros2_meal_bridge.py —— 前置相机 → 检测服务 → /meal_state + /meal_event。

运行位置：**ros2_hs 容器**（ROS2 Humble，有相机话题，无 GPU、无 torch）。
本节点不做推理，只负责：取图 → 限频 → JPEG base64 → POST 服务端 → 发布结果。
推理与状态机在 cuda_hs 的 yolo_detect 服务里（与本仓库 act/vlm 链路的拆分一致）。

数据流：
    /front/camera/color/image_raw
        │  5Hz 限频，长边缩到 max_width
        ▼
    POST http://127.0.0.1:8010/infer  {"image_b64", "stamp"}
        │
        ▼
    /meal_state  (std_msgs/String, JSON, TRANSIENT_LOCAL depth=1, 仅在 changed 时发)
    /meal_event  (std_msgs/String, JSON, 每次事件都发)

用法（ros2_hs 内，项目在此容器的路径是 /data/yolo_detect）：
    source /opt/ros/humble/setup.bash
    python3 /data/yolo_detect/scripts/ros2_meal_bridge.py \
        --server http://127.0.0.1:8010 \
        --image-topic /front/camera/color/image_raw

注意：
  * 两个容器都是 --net=host，所以 127.0.0.1:8010 可直达。
  * 服务端异常不退出节点：只记录告警并继续，等下一帧重试。
  * 本脚本只 import 标准库 + rclpy/cv_bridge/cv2，**不 import yolo_detect 包**，
    因此 ros2_hs 不需要安装 torch。
"""
from __future__ import annotations

import argparse
import base64
import json
import logging
import sys
import time
import urllib.error
import urllib.request

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String

from meal_bridge_protocol import event_messages, state_message
from meal_overlay import draw_overlay

logger = logging.getLogger("meal_bridge")


def post_json(url: str, payload: dict, timeout: float) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def encode_frame(frame, max_width: int, jpeg_quality: int) -> str | None:
    height, width = frame.shape[:2]
    if width > max_width:
        scale = max_width / float(width)
        frame = cv2.resize(frame, (max_width, int(round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    if not ok:
        return None
    return base64.b64encode(buffer.tobytes()).decode("ascii")


class MealBridge(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("meal_bridge")
        self._args = args
        self._bridge = CvBridge()
        self._interval = 1.0 / float(args.rate)
        self._last_call = 0.0
        self._last_state: dict | None = None
        self._failures = 0
        self._last_logged_failure = 0.0

        # 状态是"持续量"，用 TRANSIENT_LOCAL 让晚启动的调度方能补到最近状态
        state_qos = QoSProfile(
            depth=1,
            history=HistoryPolicy.KEEP_LAST,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self._state_pub = self.create_publisher(String, args.state_topic, state_qos)
        self._event_pub = self.create_publisher(String, args.event_topic, 10)
        # 可视化：把带框与状态的画面发到独立话题，便于 rviz/rqt 直接查看
        self._annotated_pub = None
        if not args.no_annotated:
            self._annotated_pub = self.create_publisher(Image, args.annotated_topic, 1)
        self.create_subscription(Image, args.image_topic, self._on_image, qos_profile_sensor_data)
        self.get_logger().info(
            f"bridge ready: {args.image_topic} -> {args.server}/infer "
            f"@ {args.rate}Hz, state={args.state_topic}, event={args.event_topic}, "
            f"annotated={args.annotated_topic if not args.no_annotated else 'off'}"
        )

    # ------------------------------------------------------------------ 回调
    def _on_image(self, msg: Image) -> None:
        now = time.monotonic()
        if now - self._last_call < self._interval:
            return
        self._last_call = now

        try:
            frame = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as exc:  # noqa: BLE001 - 单帧转换失败不应中断订阅
            self.get_logger().warn(f"cv_bridge 转换失败: {exc}")
            return

        image_b64 = encode_frame(frame, self._args.max_width, self._args.jpeg_quality)
        if image_b64 is None:
            self.get_logger().warn("JPEG 编码失败，跳过该帧")
            return

        try:
            response = post_json(f"{self._args.server}/infer",
                                 {"image_b64": image_b64, "stamp": time.time()},
                                 timeout=self._args.timeout)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            self._failures += 1
            # 失败日志限频，避免服务端离线时刷爆日志
            if now - self._last_logged_failure > 5.0:
                self._last_logged_failure = now
                self.get_logger().warn(
                    f"调用推理服务失败（累计 {self._failures} 次）: {exc}"
                )
            return

        self._publish_annotated(frame, response)
        self._publish_response(response)

    def _publish_annotated(self, frame, response: dict) -> None:
        """把检测框与状态画到原图上，发到 /meal_annotated 供 rviz/rqt 查看。"""
        if self._annotated_pub is None:
            return
        try:
            annotated = draw_overlay(
                frame,
                response.get("detections") or [],
                response.get("state") or {},
                bool(response.get("changed")),
            )
            message = self._bridge.cv2_to_imgmsg(annotated, encoding="bgr8")
            message.header.stamp = self.get_clock().now().to_msg()
            self._annotated_pub.publish(message)
        except Exception as exc:  # noqa: BLE001 - 可视化失败不能影响主链路
            self.get_logger().warn(f"发布标注图失败: {exc}")

    def _publish_response(self, response: dict) -> None:
        try:
            state = state_message(response)
            events = event_messages(response)
        except ValueError as exc:
            # 服务端契约异常时不能中断订阅，记录后等下一帧
            self.get_logger().error(f"服务端返回不符合 meal-state/v1 契约: {exc}")
            return

        # 只在状态变化时发布；TRANSIENT_LOCAL 保证订阅方仍能拿到最近一次状态
        if state["changed"] or self._last_state is None:
            self._state_pub.publish(String(data=json.dumps(state, ensure_ascii=False)))
            self._last_state = state
            self.get_logger().info(
                f"state={state['state']} plate={state['plate_present']} "
                f"food={state['food_remaining']}"
            )

        for event in events:
            self._event_pub.publish(String(data=json.dumps(event, ensure_ascii=False)))
            self.get_logger().info(
                f"event {event['event']}={event['value']} state={event['state']}"
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="餐盘/餐食状态 ROS2 桥接节点")
    parser.add_argument("--server", default="http://127.0.0.1:8010",
                        help="推理服务地址（默认 http://127.0.0.1:8010）")
    parser.add_argument("--image-topic", default="/front/camera/color/image_raw",
                        help="前置相机图像话题")
    parser.add_argument("--state-topic", default="/meal_state", help="状态话题")
    parser.add_argument("--event-topic", default="/meal_event", help="事件话题")
    parser.add_argument("--annotated-topic", default="/meal_annotated",
                        help="带检测框与状态的图像话题（用于 rviz/rqt 实时查看）")
    parser.add_argument("--no-annotated", action="store_true", help="关闭标注图发布")
    parser.add_argument("--rate", type=float, default=5.0, help="推理频率 Hz")
    parser.add_argument("--max-width", type=int, default=960, help="送服务前的图像长边")
    parser.add_argument("--jpeg-quality", type=int, default=85, help="JPEG 质量")
    parser.add_argument("--timeout", type=float, default=10.0, help="HTTP 超时秒数")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    rclpy.init()
    node = MealBridge(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
