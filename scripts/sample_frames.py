#!/usr/bin/env python3
"""从视频按比例抽帧，作为集成测试素材。

喂食数据集（LeRobot）里每个 episode 都是 mp4，用本脚本可以抽
开头（盘中有食）、中段、结尾（盘中已空）三类画面。

用法：
    python3 scripts/sample_frames.py \
        --video /data/openpi/datasets/lerobot_clean/videos/chunk-000/observation.images.front/episode_000000.mp4 \
        --out-dir runs/samples \
        --fractions 0.0,0.5,0.95
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2

logger = logging.getLogger("sample_frames")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="按帧比例从视频抽帧")
    parser.add_argument("--video", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--fractions", default="0.0,0.5,0.95",
                        help="逗号分隔的 0~1 比例，按帧数换算")
    parser.add_argument("--prefix", default=None, help="文件名前缀，默认用视频名")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    capture = cv2.VideoCapture(args.video)
    if not capture.isOpened():
        raise SystemExit(f"无法打开视频: {args.video}")
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        raise SystemExit(f"无法获取帧数: {args.video}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix or Path(args.video).stem

    for raw in args.fractions.split(","):
        fraction = float(raw.strip())
        if not 0.0 <= fraction <= 1.0:
            raise SystemExit(f"fraction 必须在 [0,1]: {fraction}")
        index = min(total - 1, int(round(fraction * (total - 1))))
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if not ok:
            logger.warning("抽帧失败: %s @ %d", args.video, index)
            continue
        out_path = out_dir / f"{prefix}_f{index:06d}.jpg"
        cv2.imwrite(str(out_path), frame)
        logger.info("wrote %s (frame %d/%d)", out_path, index, total)

    capture.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
