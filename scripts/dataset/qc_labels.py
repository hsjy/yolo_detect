#!/usr/bin/env python3
"""VLM 初标的自动交叉校验（QC），产出"可直接用"与"必须人工复核"两拨数据。

为什么必须做
------------
实测 VLM 的盘框很准，但食物框会标到机械爪/空处（抽查 2 张就有 1 张如此）。
直接拿初标训练等于把这类错误固化进模型，所以用两个独立信号交叉验证：

* 盘：现有 YOLO-World（提示词 plate）的框；
* 食物：盘内颜色偏离 mask 的外接框与覆盖率（同 food_roi 模块）。

判定规则（阈值均可调）：
  plate 为空但 YOLO 有盘           → vlm_missing_plate
  盘框与 YOLO 的 IoU < 0.5         → plate_iou_low
  VLM 有食物但既不在颜色 mask 附近、覆盖率也低 → food_unsupported
  VLM 无食物但颜色覆盖率很高        → food_missed_by_vlm
  解析失败                          → invalid
另外按 image_path 哈希确定性地抽 audit_percent% 的"已通过"帧做人工抽检。

用法（cuda_hs 内）：
    python scripts/dataset/qc_labels.py \
        --vlm-labels /workspace/datasets/yolo_plate_food/v1/labels_vlm.jsonl \
        --out /workspace/datasets/yolo_plate_food/v1/labels_qc.jsonl \
        --review-out /workspace/datasets/yolo_plate_food/v1/review_queue.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import cv2
from ultralytics import YOLO

from yolo_detect.config import load_config
from yolo_detect.food_roi import FoodRoiEstimator

logger = logging.getLogger("qc_labels")


def iou(a: list[int] | tuple[int, ...], b: list[int] | tuple[int, ...]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def best_food_iou(food: list[list[int]], roi_bbox: tuple[int, int, int, int] | None) -> float:
    if not food or roi_bbox is None:
        return 0.0
    return max(iou(box, roi_bbox) for box in food)


def to_norm(box: list[int] | tuple[int, ...], width: int, height: int) -> tuple[float, float, float, float]:
    return (box[0] / width, box[1] / height, box[2] / width, box[3] / height)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VLM 初标交叉校验")
    parser.add_argument("--config", default="configs/meal_state.yaml")
    parser.add_argument("--vlm-labels", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--review-out", default=None, help="复核队列（flagged + 抽检），默认 <out>.review.jsonl")
    parser.add_argument("--device", default=None, help="覆盖 detector.device")
    parser.add_argument("--plate-iou", type=float, default=0.5)
    parser.add_argument("--food-iou", type=float, default=0.3)
    parser.add_argument("--roi-present", type=float, default=0.05,
                        help="颜色覆盖率低于此值视为盘面基本无异常")
    parser.add_argument("--roi-missing", type=float, default=0.20,
                        help="VLM 说无食物但覆盖率高于此值 → 疑似漏标")
    parser.add_argument("--min-plate-conf", type=float, default=0.40,
                        help="YOLO 盘框低于此置信度时不作为对照（避免误报盘支配 QC）")
    parser.add_argument("--yolo-conf", type=float, default=0.05,
                        help="QC 阶段 YOLO 的预测阈值。取低值是为了尽量提供对照："
                             "实测 YOLO-World 在 0.2 下会漏掉约一半盘，0.05 可补回 84%")
    parser.add_argument("--audit-percent", type=float, default=5.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_config(args.config)
    device = args.device or cfg.detector.device

    # QC 只需要盘的框，因此只加载 plate 提示词，减少无关类别
    model = YOLO(str(cfg.detector.weights))
    model.set_classes(list(cfg.detector.prompts.plate))
    roi = FoodRoiEstimator(cfg.food_roi)

    vlm_rows = []
    with open(args.vlm_labels, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                vlm_rows.append(json.loads(line))
    if args.limit:
        vlm_rows = vlm_rows[:args.limit]
    logger.info("待校验 %d 条", len(vlm_rows))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    review_path = Path(args.review_out) if args.review_out else out_path.with_suffix(".review.jsonl")

    counts = {"accepted": 0, "flagged": 0, "audit": 0}
    reason_counts: dict[str, int] = {}
    with out_path.open("w", encoding="utf-8") as out_sink, \
            review_path.open("w", encoding="utf-8") as review_sink:
        for index, record in enumerate(vlm_rows, start=1):
            image = cv2.imread(record["image_path"])
            if image is None:
                logger.warning("读图失败，跳过: %s", record["image_path"])
                continue
            height, width = image.shape[:2]

            result = model.predict(image, conf=args.yolo_conf, imgsz=cfg.detector.imgsz,
                                   device=device, max_det=20, verbose=False)[0]
            yolo_plate = None
            yolo_conf = 0.0
            for box in result.boxes:
                conf = float(box.conf)
                if conf > yolo_conf:
                    yolo_conf = conf
                    yolo_plate = [int(round(v)) for v in box.xyxy[0].tolist()]

            vlm_plate = record.get("plate")
            vlm_food = record.get("food") or []

            # 用盘框（优先 VLM，其次 YOLO）限定 ROI
            roi_source = vlm_plate or yolo_plate
            roi_result = (roi.analyze(image, to_norm(roi_source, width, height))
                          if roi_source else None)
            roi_coverage = roi_result.coverage if roi_result else 0.0
            roi_bbox = roi_result.bbox if roi_result else None

            reasons: list[str] = []
            if not record.get("valid", False):
                reasons.append("invalid")
            if vlm_plate is None:
                if yolo_plate is not None and yolo_conf >= args.min_plate_conf:
                    reasons.append("vlm_missing_plate")
            else:
                plate_iou = iou(vlm_plate, yolo_plate) if yolo_plate else 0.0
                if plate_iou < args.plate_iou:
                    reasons.append("plate_iou_low")
                if vlm_food:
                    food_iou = best_food_iou(vlm_food, roi_bbox)
                    if food_iou < args.food_iou and roi_coverage < args.roi_present:
                        reasons.append("food_unsupported")
                elif roi_coverage >= args.roi_missing:
                    reasons.append("food_missed_by_vlm")

            status = "flagged" if reasons else "accepted"
            digest = int(hashlib.md5(record["image_path"].encode("utf-8")).hexdigest(), 16)
            audit = status == "accepted" and (digest % 100) < args.audit_percent

            enriched = {
                **record,
                "status": status,
                "reasons": reasons,
                "audit": audit,
                "yolo_plate": yolo_plate,
                "yolo_plate_conf": round(yolo_conf, 4),
                "plate_iou": round(iou(vlm_plate, yolo_plate), 4) if vlm_plate and yolo_plate else 0.0,
                "roi_coverage": round(roi_coverage, 4),
                "roi_bbox": list(roi_bbox) if roi_bbox else None,
            }
            out_sink.write(json.dumps(enriched, ensure_ascii=False) + "\n")
            if status == "flagged" or audit:
                review_sink.write(json.dumps(enriched, ensure_ascii=False) + "\n")

            counts[status] += 1
            counts["audit"] += int(audit)
            for reason in reasons:
                reason_counts[reason] = reason_counts.get(reason, 0) + 1

            if index % 200 == 0:
                logger.info("进度 %d/%d accepted=%d flagged=%d",
                            index, len(vlm_rows), counts["accepted"], counts["flagged"])

    total = counts["accepted"] + counts["flagged"]
    logger.info("完成: 总 %d, accepted %d (%.1f%%), flagged %d (%.1f%%), 抽检 %d",
                total, counts["accepted"], 100.0 * counts["accepted"] / max(1, total),
                counts["flagged"], 100.0 * counts["flagged"] / max(1, total), counts["audit"])
    logger.info("原因分布: %s", reason_counts)
    logger.info("复核队列: %s", review_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
