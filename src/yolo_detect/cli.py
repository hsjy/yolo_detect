"""命令行入口：yolo-detect-server / python -m yolo_detect.cli。"""
from __future__ import annotations

import argparse
import dataclasses
import logging

from yolo_detect.config import AppConfig, load_config
from yolo_detect.server import serve


def _override(cfg: AppConfig, args: argparse.Namespace) -> AppConfig:
    detector = cfg.detector
    server = cfg.server
    if args.device:
        detector = dataclasses.replace(detector, device=args.device)
    if args.weights:
        detector = dataclasses.replace(detector, weights=args.weights)
    if args.host:
        server = dataclasses.replace(server, host=args.host)
    if args.port:
        server = dataclasses.replace(server, port=args.port)
    return dataclasses.replace(cfg, detector=detector, server=server)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="餐盘/餐食状态检测服务")
    parser.add_argument("--config", default="configs/meal_state.yaml",
                        help="配置文件路径（默认 configs/meal_state.yaml）")
    parser.add_argument("--host", default=None, help="覆盖 server.host")
    parser.add_argument("--port", type=int, default=None, help="覆盖 server.port")
    parser.add_argument("--device", default=None, help="覆盖 detector.device，如 cuda:0 / cpu")
    parser.add_argument("--weights", default=None, help="覆盖 detector.weights")
    parser.add_argument("--no-warmup", action="store_true", help="跳过启动预热")
    parser.add_argument("--log-level", default="INFO", help="日志级别")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = _override(load_config(args.config), args)
    serve(cfg, warmup=not args.no_warmup)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
