#!/usr/bin/env python3
"""从 LeRobot 数据集按固定帧率抽帧，并做感知哈希去重。

用法（cuda_hs 内）：
    python scripts/dataset/extract_frames.py \
        --dataset 20261129_feed_to_mouth=/workspace/datasets/20261129/lerobot/part/feed_to_mouth \
        --dataset 20261125_single=/workspace/datasets/20261125/lerobot/single/cherry_dragon_mango \
        --out /workspace/datasets/yolo_plate_food/v1 \
        --fps 1.0 --anchors 3

产物：
    <out>/images/<source>/ep000123_f000045.jpg
    <out>/manifest.csv      每帧一行：来源、episode、任务、帧号、路径、dhash、去重标记
    <out>/extract_summary.json

为什么每段额外抽首/中/尾帧：喂食数据的结尾常有"盘中吃空/撤盘"状态，
均匀 1fps 可能刚好错过，而这正是当前最缺的负样本。
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lerobot_index import Episode, load_episodes  # noqa: E402

logger = logging.getLogger("extract_frames")

MANIFEST_FIELDS = [
    "source", "episode_index", "task", "frame_index", "timestamp_s",
    "image_path", "dhash", "duplicate_of", "anchor",
]


def dhash(image: np.ndarray, size: int = 8) -> int:
    """差值哈希：9x8 灰度比较相邻像素，返回 64 位整数。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = small[:, 1:] > small[:, :-1]
    value = 0
    for bit in bits.flatten():
        value = (value << 1) | int(bit)
    return value


def hamming(a: int, b: int) -> int:
    return int((a ^ b).bit_count())


def target_frames(episode: Episode, fps: float, anchors: int) -> tuple[set[int], dict[int, str]]:
    """返回 (相对帧号集合, 锚点标记)。

    相对帧号是相对 mp4 的绝对帧号（直接用于 seek）。
    """
    length = max(1, episode.end_frame - episode.start_frame)
    step = max(1, int(round(episode.fps / fps)))
    targets = {episode.start_frame + offset for offset in range(0, length, step)}
    labels: dict[int, str] = {}

    if anchors > 0:
        anchor_points = [0, length // 2, length - 1][:anchors]
        for name, offset in zip(["first", "middle", "last"], anchor_points):
            frame = episode.start_frame + offset
            targets.add(frame)
            labels[frame] = name
    return targets, labels


def extract_dataset(dataset_dir: Path, source: str, out_root: Path, fps: float,
                    anchors: int, jpeg_quality: int, dedup_threshold: int,
                    dry_run: bool = False) -> tuple[list[dict], dict]:
    episodes = load_episodes(dataset_dir, source)
    image_dir = out_root / "images" / source
    rows: list[dict] = []
    stats = {"source": source, "episodes": len(episodes), "frames_written": 0,
             "frames_skipped_dup": 0, "episodes_missing_video": 0}

    for episode in episodes:
        if not episode.video_path.is_file():
            logger.warning("episode %s 视频缺失: %s", episode.episode_index, episode.video_path)
            stats["episodes_missing_video"] += 1
            continue

        targets, anchor_labels = target_frames(episode, fps, anchors)
        capture = cv2.VideoCapture(str(episode.video_path))
        if not capture.isOpened():
            logger.warning("打不开视频: %s", episode.video_path)
            stats["episodes_missing_video"] += 1
            continue

        previous_hashes: list[int] = []
        written_here = 0
        # 关键：episode 在拼接 mp4 中从 start_frame 开始，必须先定位
        capture.set(cv2.CAP_PROP_POS_FRAMES, episode.start_frame)
        try:
            for frame_index in range(episode.start_frame, episode.end_frame):
                ok, frame = capture.read()
                if not ok:
                    break
                if frame_index not in targets:
                    continue

                current = dhash(frame)
                duplicate_of = ""
                for kept in previous_hashes:
                    if hamming(current, kept) <= dedup_threshold:
                        duplicate_of = f"{kept:016x}"
                        break
                if duplicate_of:
                    stats["frames_skipped_dup"] += 1
                    continue
                previous_hashes.append(current)

                image_name = f"ep{episode.episode_index:06d}_f{frame_index:06d}.jpg"
                image_path = image_dir / image_name
                if not dry_run:
                    image_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(image_path), frame,
                                [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
                rows.append({
                    "source": source,
                    "episode_index": episode.episode_index,
                    "task": episode.task,
                    "frame_index": frame_index - episode.start_frame,
                    "timestamp_s": round((frame_index - episode.start_frame) / episode.fps, 3),
                    "image_path": str(image_path),
                    "dhash": f"{current:016x}",
                    "duplicate_of": duplicate_of,
                    "anchor": anchor_labels.get(frame_index, ""),
                })
                stats["frames_written"] += 1
                written_here += 1
        finally:
            capture.release()

        logger.info("%s ep%03d: %d 帧保留", source, episode.episode_index, written_here)

    return rows, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LeRobot 抽帧 + 去重")
    parser.add_argument("--dataset", action="append", required=True,
                        help="短名=数据集目录，可重复")
    parser.add_argument("--out", required=True, help="输出根目录")
    parser.add_argument("--fps", type=float, default=1.0, help="目标抽帧率")
    parser.add_argument("--anchors", type=int, default=3, help="每段额外抽首/中/尾帧数（0~3）")
    parser.add_argument("--jpeg-quality", type=int, default=92)
    parser.add_argument("--dedup-threshold", type=int, default=5,
                        help="段内感知哈希汉明距离阈值，越小越严格")
    parser.add_argument("--dry-run", action="store_true", help="只统计不落盘")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(message)s")

    out_root = Path(args.out).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    started = time.time()
    all_rows: list[dict] = []
    all_stats: list[dict] = []
    for spec in args.dataset:
        if "=" not in spec:
            raise SystemExit(f"--dataset 需要 短名=路径 形式，收到: {spec}")
        source, path = spec.split("=", 1)
        rows, stats = extract_dataset(
            Path(path).expanduser().resolve(), source, out_root,
            args.fps, args.anchors, args.jpeg_quality, args.dedup_threshold, args.dry_run,
        )
        all_rows.extend(rows)
        all_stats.append(stats)

    manifest_path = out_root / "manifest.csv"
    if not args.dry_run:
        with manifest_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(all_rows)

    summary = {
        "fps": args.fps,
        "anchors": args.anchors,
        "dedup_threshold": args.dedup_threshold,
        "total_images": len(all_rows),
        "elapsed_s": round(time.time() - started, 1),
        "datasets": all_stats,
    }
    if not args.dry_run:
        (out_root / "extract_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info("total=%d elapsed=%.1fs out=%s", len(all_rows), summary["elapsed_s"], out_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
