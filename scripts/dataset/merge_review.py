#!/usr/bin/env python3
"""合并人工复核结果，产出最终标注 labels_final.jsonl。

输入：
  * labels_qc.jsonl      —— QC 结果（accepted 直接用）
  * annotations/         —— 人工改过的 labelme JSON（文件名 = source__ep__frame）
  * mapping.csv          —— stem → 原图路径等

策略：
  * accepted 且未被人工改过 → 保留 VLM 标注；
  * 复核队列里的帧，**必须有**同名 labelme JSON 才纳入（人工审过）；
    没有的记为缺失并丢弃，绝不把未经复核的 flagged 标签混进训练集；
  * labelme 里的 `food` 自动改名 `food_on_plate`；非这两类的标签报错。
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path

logger = logging.getLogger("merge_review")

LABEL_ALIASES = {"plate": "plate", "food": "food_on_plate", "food_on_plate": "food_on_plate"}


def parse_labelme(path: Path) -> tuple[list[int] | None, list[list[int]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    plate: list[int] | None = None
    food: list[list[int]] = []
    for shape in payload.get("shapes", []):
        label = str(shape.get("label", "")).strip()
        if label not in LABEL_ALIASES:
            raise ValueError(f"{path.name}: 未知标签 {label!r}，只允许 plate / food_on_plate")
        points = shape.get("points") or []
        if len(points) < 2:
            continue
        # 兼容矩形（两个角点）与多边形（labelme 里用 polygon 画的框）：统一取所有点的外接框
        xs = [float(p[0]) for p in points]
        ys = [float(p[1]) for p in points]
        box = [int(round(min(xs))), int(round(min(ys))),
               int(round(max(xs))), int(round(max(ys)))]
        if box[2] - box[0] < 4 or box[3] - box[1] < 4:
            continue
        if LABEL_ALIASES[label] == "plate":
            plate = box
        else:
            food.append(box)
    return plate, food


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="合并人工复核结果")
    parser.add_argument("--labels-qc", required=True)
    parser.add_argument("--review-dir", required=True, help="labelme 工程根目录（含 annotations/mapping.csv）")
    parser.add_argument("--out", required=True)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(message)s")

    review_dir = Path(args.review_dir)
    mapping_path = review_dir / "mapping.csv"
    mapping = {}
    if mapping_path.is_file():
        with mapping_path.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                mapping[row["stem"]] = row

    annotations_dir = review_dir / "annotations"
    reviewed = {}
    if annotations_dir.is_dir():
        for path in sorted(annotations_dir.glob("*.json")):
            stem = path.stem
            plate, food = parse_labelme(path)
            reviewed[stem] = (plate, food, mapping.get(stem, {}))

    kept, dropped, flagged_without_review = 0, 0, 0
    out_rows = []
    with open(args.labels_qc, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("status") == "flagged" or record.get("audit"):
                source = record.get("source", "unknown")
                stem = f"{source}__ep{int(record['episode_index']):06d}__f{int(record['frame_index']):06d}"
                if stem not in reviewed:
                    flagged_without_review += 1
                    dropped += 1
                    continue
                plate, food, _ = reviewed[stem]
                out_rows.append({
                    "image_path": record["image_path"],
                    "source": source,
                    "episode_index": record["episode_index"],
                    "frame_index": record["frame_index"],
                    "width": record["width"],
                    "height": record["height"],
                    "plate": plate,
                    "food": food,
                    "origin": "human",
                })
            else:
                out_rows.append({
                    "image_path": record["image_path"],
                    "source": record.get("source", ""),
                    "episode_index": record.get("episode_index", ""),
                    "frame_index": record.get("frame_index", ""),
                    "width": record["width"],
                    "height": record["height"],
                    "plate": record.get("plate"),
                    "food": record.get("food") or [],
                    "origin": "vlm_accepted",
                })
            kept += 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as sink:
        for row in out_rows:
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")

    logger.info("最终标注 %d 条（human=%d, vlm_accepted=%d）",
                len(out_rows),
                sum(1 for row in out_rows if row["origin"] == "human"),
                sum(1 for row in out_rows if row["origin"] == "vlm_accepted"))
    if flagged_without_review:
        logger.warning("%d 条 flagged 帧没有人工复核结果，已丢弃（不会进入训练集）",
                       flagged_without_review)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
