#!/usr/bin/env python3
"""离线推理：图片 / 图片目录 / 视频 → 逐帧 JSONL。

用途：在没有 ROS 相机的情况下验证整条检测链路，以及用喂食数据集的
前置相机视频做冒烟测试。

用法（cuda_hs 内）：
    python3 scripts/offline_infer.py \
        --source /data/openpi/datasets/lerobot_clean \
        --out runs/offline.jsonl

    python3 scripts/offline_infer.py --source sample.mp4 --stride 15 --max-frames 100
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Iterator

import cv2

from yolo_detect.config import load_config
from yolo_detect.server import MealStateService

sys.path.insert(0, str(Path(__file__).resolve().parent))
from meal_overlay import draw_overlay  # noqa: E402

logger = logging.getLogger("offline_infer")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def iter_frames(source: str, stride: int, max_frames: int) -> Iterator[tuple[str, object]]:
    path = Path(source)
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if not files:
            raise SystemExit(f"目录中没有图片: {path}")
        for count, file in enumerate(files):
            if max_frames and count >= max_frames:
                break
            image = cv2.imread(str(file))
            if image is None:
                logger.warning("读取失败，跳过: %s", file)
                continue
            yield str(file), image
        return

    if not path.is_file():
        raise SystemExit(f"输入不存在: {path}")

    if path.suffix.lower() in IMAGE_EXTS:
        image = cv2.imread(str(path))
        if image is None:
            raise SystemExit(f"读取失败: {path}")
        yield str(path), image
        return

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise SystemExit(f"无法打开视频: {path}")
    index = 0
    yielded = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % stride == 0:
                yield f"{path.name}#{index}", frame
                yielded += 1
                if max_frames and yielded >= max_frames:
                    break
            index += 1
    finally:
        capture.release()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="离线跑 meal-state 检测并写 JSONL")
    parser.add_argument("--source", required=True, help="图片 / 图片目录 / 视频路径")
    parser.add_argument("--config", default="configs/meal_state.yaml")
    parser.add_argument("--out", default=None, help="输出 JSONL 路径（默认 runs/offline_<ts>.jsonl）")
    parser.add_argument("--stride", type=int, default=1, help="视频抽帧间隔（每 N 帧取 1 帧）")
    parser.add_argument("--max-frames", type=int, default=0, help="最多处理帧数，0 表示不限")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--save-video", default=None,
                        help="把带检测框与状态的画面写成 mp4（不填则不写视频）")
    parser.add_argument("--video-fps", type=float, default=5.0, help="输出视频帧率")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = load_config(args.config)
    service = MealStateService(cfg)
    if not args.no_warmup:
        service.warmup()

    if args.out:
        out_path = Path(args.out).expanduser().resolve()
    else:
        out_path = cfg.root / "runs" / f"offline_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    started = time.time()
    frames = 0
    changes = 0
    event_counts: dict[str, int] = {}
    writer = None
    video_path = Path(args.save_video).expanduser().resolve() if args.save_video else None
    if video_path is not None:
        video_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with out_path.open("w", encoding="utf-8") as handle:
            for name, frame in iter_frames(args.source, max(1, args.stride), args.max_frames):
                result = service.infer(frame, stamp=time.time())
                result["source"] = name
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                frames += 1
                if result["changed"]:
                    changes += 1
                for event in result["events"]:
                    event_counts[event["name"]] = event_counts.get(event["name"], 0) + 1

                if video_path is not None:
                    annotated = draw_overlay(frame, result["detections"], result["state"],
                                             result["changed"])
                    if writer is None:
                        height, width = annotated.shape[:2]
                        writer = cv2.VideoWriter(
                            str(video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                            float(args.video_fps), (width, height),
                        )
                        if not writer.isOpened():
                            raise SystemExit(f"无法创建输出视频: {video_path}")
                    writer.write(annotated)
    finally:
        if writer is not None:
            writer.release()

    elapsed = time.time() - started
    logger.info("frames=%d changes=%d elapsed=%.1fs (%.2f fps)",
                frames, changes, elapsed, frames / elapsed if elapsed > 0 else 0.0)
    logger.info("events=%s", event_counts or "{}")
    logger.info("output=%s", out_path)
    if video_path is not None:
        logger.info("annotated_video=%s", video_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
