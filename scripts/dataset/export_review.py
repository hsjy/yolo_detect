#!/usr/bin/env python3
"""把 QC 复核队列导出成 labelme 工程，供人工快速修正。

产物结构：
    <out>/images/<stem>.jpg
    <out>/annotations/<stem>.json     # labelme 矩形标注，初始框来自 VLM
    <out>/mapping.csv                 # stem → 原始 image_path / 来源 / episode / 帧号
    <out>/README.md                   # 标注约定与操作说明

人工只需：打开 labelme → 改错的框 / 删多余框 / 补漏框 → 保存。
标签名必须是 `plate` 与 `food_on_plate`（`food` 也接受，合并时自动改名）。
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import shutil
from pathlib import Path

logger = logging.getLogger("export_review")

README = """# 餐盘/餐食标注复核

## 类别
- `plate`：整只餐盘（含盘沿）
- `food_on_plate`：**只标盘上的食物**；手里的、嘴边的、背景里的食物不要标
- 一个盘上多堆食物 → 多个框
- 盘上没食物 → `food_on_plate` 一个框都不要
- 画面里没有盘 → 两个类别都不要画（QC 会当作负样本）

## 操作
1. 打开 labelme，选择本目录的 `images/` 目录；
2. 复核每个 JSON 里已有的框：改位置/大小、删掉标错的、补上漏掉的；
3. 保存（labelme 会写回 `annotations/` 同名 JSON）；
4. 全部完成后运行 `merge_review.py` 合并。

## 注意
- 不要改 JSON 文件名，合并脚本按文件名对应原图；
- 框贴着物体边界即可，不必像素级精确；
- 若整张图都不该有标注（例如画面里没有盘），保持空标注并保存。
"""


def labelme_payload(image_name: str, width: int, height: int,
                    plate: list[int] | None, food: list[list[int]]) -> dict:
    shapes = []
    if plate:
        shapes.append({"label": "plate",
                       "points": [[plate[0], plate[1]], [plate[2], plate[3]]],
                       "group_id": None, "shape_type": "rectangle", "flags": {}})
    for box in food:
        shapes.append({"label": "food_on_plate",
                       "points": [[box[0], box[1]], [box[2], box[3]]],
                       "group_id": None, "shape_type": "rectangle", "flags": {}})
    return {
        "version": "5.0.0",
        "flags": {},
        "shapes": shapes,
        "imagePath": image_name,
        "imageData": None,
        "imageHeight": height,
        "imageWidth": width,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="复核队列 → labelme 工程")
    parser.add_argument("--queue", required=True, help="review_queue.jsonl")
    parser.add_argument("--out", required=True)
    parser.add_argument("--copy", action="store_true", help="复制图片（默认硬链接，跨设备自动回退复制）")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(message)s")

    out = Path(args.out).expanduser().resolve()
    images_dir = out / "images"
    annotations_dir = out / "annotations"
    images_dir.mkdir(parents=True, exist_ok=True)
    annotations_dir.mkdir(parents=True, exist_ok=True)
    (out / "README.md").write_text(README, encoding="utf-8")

    records = [json.loads(line) for line in Path(args.queue).read_text(encoding="utf-8").splitlines()
               if line.strip()]
    mapping_rows = []
    for record in records:
        source = record.get("source", "unknown")
        stem = f"{source}__ep{int(record['episode_index']):06d}__f{int(record['frame_index']):06d}"
        target = images_dir / f"{stem}.jpg"
        if not target.exists():
            if args.copy:
                shutil.copy2(record["image_path"], target)
            else:
                try:
                    target.hardlink_to(record["image_path"])
                except OSError:
                    shutil.copy2(record["image_path"], target)
        payload = labelme_payload(
            f"../images/{stem}.jpg",
            int(record["width"]), int(record["height"]),
            record.get("plate"), record.get("food") or [],
        )
        (annotations_dir / f"{stem}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        mapping_rows.append({
            "stem": stem,
            "image_path": record["image_path"],
            "source": source,
            "episode_index": record["episode_index"],
            "frame_index": record["frame_index"],
            "status": record.get("status", ""),
            "reasons": ";".join(record.get("reasons") or []),
        })

    with (out / "mapping.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(mapping_rows[0]) if mapping_rows else ["stem"])
        writer.writeheader()
        writer.writerows(mapping_rows)

    logger.info("导出 %d 张到 %s", len(mapping_rows), out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
