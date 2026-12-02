#!/usr/bin/env python3
"""固定类别 YOLO 微调入口（读取 configs/train_plate_food.yaml）。

用法（cuda_hs 内）：
    /root/venvs/yolo_detect/bin/python scripts/dataset/train_yolo.py \
        --config configs/train_plate_food.yaml

训练前请确认 GPU 空闲：VLM 打标 / 推理服务会占用显存。
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml

logger = logging.getLogger("train_yolo")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="YOLO 微调")
    parser.add_argument("--config", default="configs/train_plate_food.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="覆盖配置里的 epochs")
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--name", default=None)
    parser.add_argument("--data", default=None, help="覆盖配置里的 data.yaml")
    parser.add_argument("--resume", action="store_true", help="从 last.pt 续训")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(message)s")

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    model_name = cfg.pop("model", "yolov8s.pt")
    for key, value in (("epochs", args.epochs), ("batch", args.batch),
                       ("device", args.device), ("name", args.name),
                       ("data", args.data)):
        if value is not None:
            cfg[key] = value

    data_path = Path(str(cfg.get("data", "")))
    if not data_path.is_file():
        raise SystemExit(f"data.yaml 不存在: {data_path}\n请先运行 scripts/dataset/export_yolo.py")

    # ultralytics 会把相对 project 再拼一层 runs 目录（实测出现 runs/detect/runs/detect），
    # 统一转成绝对路径，保证产物落在 <repo>/runs/detect/<name>
    if cfg.get("project"):
        cfg["project"] = str(Path(str(cfg["project"])).expanduser().resolve())

    from ultralytics import YOLO  # 延迟导入，--help 不需要 ultralytics

    model = YOLO(model_name)
    if args.resume:
        model = YOLO(str(Path(cfg.get("project", "runs/detect")) / cfg.get("name", "plate_food_v1") / "weights" / "last.pt"))
        cfg["resume"] = True

    logger.info("开始训练: model=%s data=%s epochs=%s",
                model_name, cfg.get("data"), cfg.get("epochs"))
    results = model.train(**cfg)

    save_dir = Path(getattr(results, "save_dir", ""))
    logger.info("训练完成，产物目录: %s", save_dir)
    metrics = getattr(results, "results_dict", {}) or {}
    for key, value in sorted(metrics.items()):
        if isinstance(value, (int, float)):
            logger.info("%s = %.4f", key, value)
    logger.info("最佳权重: %s", save_dir / "weights" / "best.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
