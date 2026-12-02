#!/usr/bin/env python3
"""用本地 Qwen2.5-VL 对抽帧图片做检测标注（plate / food_on_plate）。

运行位置：**qwen_hs 容器**（有 transformers + GPU + 本地 7B 权重）。
本脚本不 import 项目包，只依赖 transformers / pillow。

用法：
    python scripts/dataset/vlm_label.py \
        --manifest /workspace/datasets/yolo_plate_food/v1/manifest.csv \
        --out /workspace/datasets/yolo_plate_food/v1/labels_vlm.jsonl \
        --limit 50

特点：
* **可恢复**：启动时读已有 jsonl，按 image_path 跳过已标注的帧；
* 每条写完立即 flush，进程被杀不丢进度；
* 解析失败自动重试一次（换更严格的指令），仍失败记为 invalid 交给人工；
* 只输出**绝对像素**框，QC 阶段再换算归一化坐标。
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

logger = logging.getLogger("vlm_label")

MODEL = "/workspace/qwen/models/Qwen2.5-VL-7B-Instruct"

PROMPT = (
    "You are labeling a dining scene for object detection. Output ONLY compact JSON, no prose:\n"
    '{"plate": [x1,y1,x2,y2] or null, "food": [[x1,y1,x2,y2], ...]}\n'
    "Coordinates are absolute pixels of this image. plate = the dining plate/saucer. "
    "food = ONLY food lying on the plate; exclude food in hand or mouth, arms, utensils, background. "
    "If there is no plate, use null and empty list. If the plate has no food, food = []."
)
RETRY_PROMPT = (
    "Answer again with ONLY raw JSON (no code fence, no explanation), same schema: "
    '{"plate": [x1,y1,x2,y2] or null, "food": [[x1,y1,x2,y2], ...]}'
)


def _strip_fence(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_label(text: str, width: int, height: int) -> tuple[dict | None, str]:
    """解析模型输出，返回 ({plate, food}, 错误信息)。"""
    body = _strip_fence(text)
    match = re.search(r"\{.*\}", body, re.S)
    if not match:
        return None, "no-json"
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        return None, f"json-error:{exc}"

    def norm_box(box) -> list[int]:
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ValueError(f"box 不是 4 元组: {box}")
        x1, y1, x2, y2 = (int(round(float(v))) for v in box)
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(0, min(x2, width))
        y2 = max(0, min(y2, height))
        if x2 - x1 < 4 or y2 - y1 < 4:
            raise ValueError(f"框过小: {(x1, y1, x2, y2)}")
        return [x1, y1, x2, y2]

    try:
        plate_raw = obj.get("plate")
        plate = norm_box(plate_raw) if plate_raw else None
        food_raw = obj.get("food") or []
        if isinstance(food_raw, dict):
            food_raw = [food_raw]
        food = [norm_box(box) for box in food_raw if box]
    except (ValueError, TypeError) as exc:
        return None, f"bad-box:{exc}"
    return {"plate": plate, "food": food}, ""


def generate(model, processor, image: Image.Image, prompt: str, max_new_tokens: int) -> str:
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": prompt},
    ]}]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    ).to("cuda")
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens)
    return processor.batch_decode(output[:, inputs.input_ids.shape[1]:],
                                  skip_special_tokens=True)[0]


def load_done(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.is_file():
        return done
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["image_path"])
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Qwen2.5-VL 批量标注")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--limit", type=int, default=0, help="最多处理多少张（0=全部）")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(message)s")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out_path)
    if done:
        logger.info("已完成 %d 张，断点续跑", len(done))

    with open(args.manifest, newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["image_path"] not in done]
    if args.limit:
        rows = rows[:args.limit]
    logger.info("待标注 %d 张", len(rows))

    logger.info("加载模型 %s ...", args.model)
    started = time.time()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, dtype="auto", device_map="cuda:0")
    processor = AutoProcessor.from_pretrained(args.model)
    logger.info("模型就绪，耗时 %.1fs", time.time() - started)

    written = 0
    invalid = 0
    latencies: list[float] = []
    with out_path.open("a", encoding="utf-8") as sink:
        for index, row in enumerate(rows, start=1):
            image = Image.open(row["image_path"]).convert("RGB")
            width, height = image.size
            frame_started = time.time()
            text = generate(model, processor, image, PROMPT, args.max_new_tokens)
            label, error = parse_label(text, width, height)
            if label is None:
                text = generate(model, processor, image, RETRY_PROMPT, args.max_new_tokens)
                label, error = parse_label(text, width, height)
            latency = time.time() - frame_started
            latencies.append(latency)
            if label is None:
                invalid += 1

            record = {
                "image_path": row["image_path"],
                "source": row.get("source", ""),
                "episode_index": row.get("episode_index", ""),
                "frame_index": row.get("frame_index", ""),
                "width": width,
                "height": height,
                "plate": label["plate"] if label else None,
                "food": label["food"] if label else [],
                "valid": label is not None,
                "error": error,
                "raw": text[:500],
                "latency_s": round(latency, 2),
                "model": Path(args.model).name,
            }
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            sink.flush()
            written += 1

            if written % args.log_every == 0:
                avg = sum(latencies[-args.log_every:]) / len(latencies[-args.log_every:])
                logger.info("进度 %d/%d  invalid=%d  平均 %.2fs/张",
                            written, len(rows), invalid, avg)

    logger.info("完成: %d 张, invalid=%d, 总耗时 %.0fs", written, invalid, time.time() - started)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
