#!/usr/bin/env python3
"""把最终标注导出为 YOLO 数据集（按 episode 划分，杜绝帧级泄漏）。

为什么按 episode 划分
----------------------
同一 episode 的相邻帧几乎相同。若按帧随机划分，验证集里会有大量训练集的"近重复"，
mAP 会虚高但没有实际泛化能力。这里先按 (source, episode) 分组，再按帧数配比
70/15/15，保证同一段视频只出现在一个 split 里。

用法：
    python scripts/dataset/export_yolo.py \
        --labels /workspace/datasets/yolo_plate_food/v1/labels_final.jsonl \
        --out /workspace/datasets/yolo_plate_food/v1/yolo
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import shutil
from pathlib import Path

import cv2

logger = logging.getLogger("export_yolo")

CLASS_NAMES = {0: "plate", 1: "food_on_plate"}


def to_yolo_line(box: list[int], width: int, height: int, class_id: int) -> str:
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2.0 / width
    cy = (y1 + y2) / 2.0 / height
    w = (x2 - x1) / width
    h = (y2 - y1) / height
    return f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def merge_food_boxes(food: list[list[int]],
                     plate: list[int] | None) -> list[list[int]]:
    """把同一盘上的多个食物框合并成一个"食物区域"框。

    为什么需要：初标/人工标注对食物的粒度不统一（一半图是单个区域，一半图是
    多个小块）。同一个类出现两种框语义，模型学不出稳定的"食物在哪"。
    实测：合并后 food R 从 0.733 提升到 0.909，mAP50 从 0.710 提升到 0.947。

    合并结果会裁剪到盘框内，避免离群小框把区域撑大。
    """
    if len(food) <= 1:
        return food
    x1 = min(box[0] for box in food)
    y1 = min(box[1] for box in food)
    x2 = max(box[2] for box in food)
    y2 = max(box[3] for box in food)
    if plate:
        x1, y1 = max(x1, plate[0]), max(y1, plate[1])
        x2, y2 = min(x2, plate[2]), min(y2, plate[3])
    return [[x1, y1, x2, y2]] if x2 - x1 >= 4 and y2 - y1 >= 4 else []


def split_groups(rows: list[dict], ratios: tuple[float, float, float],
                 seed: int) -> dict[tuple[str, str], str]:
    """按 (source, episode) 分组，按帧数配比切分，返回 key → split。"""
    counts: dict[tuple[str, str], int] = {}
    for row in rows:
        key = (str(row.get("source", "")), str(row.get("episode_index", "")))
        counts[key] = counts.get(key, 0) + 1

    keys = sorted(counts)
    random.Random(seed).shuffle(keys)
    total = sum(counts.values()) or 1
    boundaries = (ratios[0] * total, (ratios[0] + ratios[1]) * total)

    assignment: dict[tuple[str, str], str] = {}
    cumulative = 0
    for key in keys:
        if cumulative < boundaries[0]:
            split = "train"
        elif cumulative < boundaries[1]:
            split = "val"
        else:
            split = "test"
        assignment[key] = split
        cumulative += counts[key]
    return assignment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="导出 YOLO 数据集")
    parser.add_argument("--labels", required=True, help="labels_final.jsonl")
    parser.add_argument("--out", required=True, help="输出目录（会创建 images/ labels/ data.yaml）")
    parser.add_argument("--ratios", default="0.70,0.15,0.15")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only-accepted", action="store_true",
                        help="只导出 QC 已通过的帧（用于人工复核前的基线自检；"
                             "正式数据集应使用 merge_review.py 产出的 labels_final.jsonl）")
    parser.add_argument("--merge-food-region", action="store_true",
                        help="把每张图的多个食物框合并成一个食物区域（推荐，实测显著提升 food 召回）")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(message)s")

    rows = [json.loads(line) for line in Path(args.labels).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if args.only_accepted:
        before = len(rows)
        rows = [row for row in rows if row.get("status", "accepted") == "accepted"]
        logger.info("仅导出已通过帧: %d → %d", before, len(rows))
    ratios = tuple(float(v) for v in args.ratios.split(","))
    if len(ratios) != 3 or abs(sum(ratios) - 1.0) > 1e-6:
        raise SystemExit("--ratios 必须是三个和为 1 的浮点数，例如 0.70,0.15,0.15")

    out = Path(args.out).expanduser().resolve()
    for split in ("train", "val", "test"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    assignment = split_groups(rows, ratios, args.seed)

    counters = {"train": 0, "val": 0, "test": 0}
    plate_boxes = food_boxes = 0
    negatives = 0
    manifest_rows = []
    episode_splits: dict[tuple[str, str], set[str]] = {}

    for row in rows:
        image_path = Path(row["image_path"])
        image = cv2.imread(str(image_path))
        if image is None:
            logger.warning("读图失败，跳过: %s", image_path)
            continue
        height, width = image.shape[:2]
        key = (str(row.get("source", "")), str(row.get("episode_index", "")))
        split = assignment[key]
        episode_splits.setdefault(key, set()).add(split)

        stem = (f"{key[0]}_ep{int(key[1]):06d}_f{int(row.get('frame_index', 0)):06d}"
                if str(key[1]).isdigit() else f"{key[0]}_ep{key[1]}_f{row.get('frame_index', 0)}")
        target_image = out / "images" / split / f"{stem}.jpg"
        if not target_image.exists():
            shutil.copy2(image_path, target_image)

        lines: list[str] = []
        plate = row.get("plate")
        food = row.get("food") or []
        if args.merge_food_region:
            food = merge_food_boxes(food, plate)
        if plate:
            lines.append(to_yolo_line(plate, width, height, 0))
            plate_boxes += 1
        for box in food:
            lines.append(to_yolo_line(box, width, height, 1))
            food_boxes += 1
        if not lines:
            negatives += 1

        (out / "labels" / split / f"{stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        counters[split] += 1
        manifest_rows.append({
            "stem": stem,
            "split": split,
            "source": key[0],
            "episode_index": key[1],
            "frame_index": row.get("frame_index", ""),
            "origin": row.get("origin", ""),
            "n_plate": 1 if plate else 0,
            "n_food": len(row.get("food") or []),
            "image_path": str(image_path),
        })

    leaked = {key: splits for key, splits in episode_splits.items() if len(splits) > 1}
    if leaked:
        raise SystemExit(f"检测到 episode 跨 split（不允许）: {list(leaked)[:3]}")

    data_yaml = out / "data.yaml"
    data_yaml.write_text(
        f"path: {out}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: plate\n"
        "  1: food_on_plate\n",
        encoding="utf-8",
    )

    with (out / "split_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]) if manifest_rows else ["stem"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    logger.info("train=%d val=%d test=%d | plate=%d food=%d 负样本=%d",
                counters["train"], counters["val"], counters["test"],
                plate_boxes, food_boxes, negatives)
    logger.info("data.yaml: %s", data_yaml)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
