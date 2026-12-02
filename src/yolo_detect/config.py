"""配置加载：YAML → 冻结 dataclass，附带字段校验。

为什么要校验：配置错（例如 exit_conf > enter_conf）会让迟滞逻辑静默失效，
跑起来不报错但行为不对。这里在启动阶段就把错误暴露出来。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """配置不合法。"""


@dataclass(frozen=True)
class PromptsConfig:
    plate: tuple[str, ...]
    food: tuple[str, ...]


@dataclass(frozen=True)
class DetectorConfig:
    backend: str
    weights: Path
    device: str
    imgsz: int
    max_det: int
    enter_conf: float
    exit_conf: float
    food_enter_conf: float
    food_exit_conf: float
    plate_min_area: float
    prompts: PromptsConfig
    # 自训模型（backend=ultralytics）的类别映射：语义组 → 模型类别名列表
    class_map: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def candidate_conf(self) -> float:
        """交给模型的候选阈值。

        必须取餐盘/食物两者退出阈值中的较低值：若用餐盘的 exit_conf（0.20）做
        predict 过滤，食物在 0.08~0.20 区间的候选会在语义层看到之前就被丢掉，
        食物侧的迟滞阈值形同虚设。
        """
        return min(self.exit_conf, self.food_exit_conf)


@dataclass(frozen=True)
class StateMachineConfig:
    min_consecutive: int
    min_dwell_s: float


@dataclass(frozen=True)
class FoodRoiConfig:
    """盘内颜色偏离兜底的参数（见 food_roi.py）。"""

    enabled: bool = True
    ellipse_margin: float = 0.08
    ring_inner: float = 0.75
    ring_outer: float = 0.95
    color_distance: float = 35.0
    coverage_low: float = 0.05
    coverage_full: float = 0.20

    def __post_init__(self) -> None:
        if not 0.0 <= self.ellipse_margin < 0.5:
            raise ConfigError("food_roi.ellipse_margin 必须在 [0, 0.5) 内")
        if not 0.0 < self.ring_inner < self.ring_outer <= 1.0:
            raise ConfigError("food_roi 必须满足 0 < ring_inner < ring_outer <= 1")
        if self.color_distance <= 0:
            raise ConfigError("food_roi.color_distance 必须大于 0")
        if not 0.0 <= self.coverage_low < self.coverage_full <= 1.0:
            raise ConfigError("food_roi 必须满足 0 <= coverage_low < coverage_full <= 1")


@dataclass(frozen=True)
class ServerConfig:
    host: str
    port: int
    max_width: int
    jpeg_quality: int


@dataclass(frozen=True)
class AppConfig:
    detector: DetectorConfig
    state_machine: StateMachineConfig
    server: ServerConfig
    food_roi: FoodRoiConfig
    root: Path


SUPPORTED_BACKENDS = ("yoloworld", "ultralytics")


def _require(section: dict[str, Any], key: str, where: str) -> Any:
    if key not in section:
        raise ConfigError(f"缺少配置项: {where}.{key}")
    return section[key]


def _section(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = _require(data, key, "config")
    if not isinstance(value, dict):
        raise ConfigError(f"配置项 config.{key} 必须是映射")
    return value


def _positive(value: Any, where: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ConfigError(f"{where} 必须是数字")
    if value <= 0:
        raise ConfigError(f"{where} 必须大于 0，当前 {value}")
    return float(value)


def _non_negative(value: Any, where: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ConfigError(f"{where} 必须是数字")
    if value < 0:
        raise ConfigError(f"{where} 不能为负，当前 {value}")
    return float(value)


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise ConfigError(f"配置文件不存在: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ConfigError(f"配置文件顶层必须是映射: {config_path}")

    # 权重等相对路径按项目根目录解析，与运行时 CWD 无关
    root = config_path.parent.parent

    raw_det = _section(data, "detector")
    backend = str(_require(raw_det, "backend", "detector"))
    if backend not in SUPPORTED_BACKENDS:
        raise ConfigError(
            f"不支持的 detector.backend={backend!r}，可选: {SUPPORTED_BACKENDS}"
        )

    weights = Path(str(_require(raw_det, "weights", "detector"))).expanduser()
    if not weights.is_absolute():
        weights = (root / weights).resolve()

    prompts_raw = _require(raw_det, "prompts", "detector")
    if not isinstance(prompts_raw, dict):
        raise ConfigError("detector.prompts 必须是映射")
    plate_prompts = tuple(str(v) for v in _require(prompts_raw, "plate", "detector.prompts"))
    food_prompts = tuple(str(v) for v in _require(prompts_raw, "food", "detector.prompts"))
    if not plate_prompts or not food_prompts:
        raise ConfigError("detector.prompts.plate / food 不能为空")

    # 自训模型用固定类别名；class_map 把类别名映射回 plate / food 两个语义组
    raw_class_map = raw_det.get("class_map") or {}
    if not isinstance(raw_class_map, dict):
        raise ConfigError("detector.class_map 必须是映射，例如 {plate: [plate], food: [food_on_plate]}")
    class_map = {str(key): tuple(str(v) for v in values) for key, values in raw_class_map.items()}
    if backend == "ultralytics":
        for group in ("plate", "food"):
            if not class_map.get(group):
                raise ConfigError(
                    f"backend=ultralytics 时 detector.class_map.{group} 必填（模型类别名列表）"
                )

    enter_conf = _positive(_require(raw_det, "enter_conf", "detector"), "detector.enter_conf")
    exit_conf = _positive(_require(raw_det, "exit_conf", "detector"), "detector.exit_conf")
    if enter_conf > 1.0 or exit_conf > 1.0:
        raise ConfigError("detector.enter_conf / exit_conf 必须在 (0, 1] 内")
    if exit_conf > enter_conf:
        raise ConfigError("detector.exit_conf 不能大于 enter_conf（迟滞会失效）")

    # 食物与餐盘的置信度分布差异很大（开放词表对散装食材的响应明显更低），
    # 因此允许食物单独设阈值；未配置时沿用全局阈值。
    food_enter_conf = float(raw_det.get("food_enter_conf", enter_conf))
    food_exit_conf = float(raw_det.get("food_exit_conf", exit_conf))
    if not 0 < food_enter_conf <= 1 or not 0 < food_exit_conf <= 1:
        raise ConfigError("detector.food_enter_conf / food_exit_conf 必须在 (0, 1] 内")
    if food_exit_conf > food_enter_conf:
        raise ConfigError("detector.food_exit_conf 不能大于 food_enter_conf（迟滞会失效）")

    detector_cfg = DetectorConfig(
        backend=backend,
        weights=weights,
        device=str(_require(raw_det, "device", "detector")),
        imgsz=int(_positive(_require(raw_det, "imgsz", "detector"), "detector.imgsz")),
        max_det=int(_positive(_require(raw_det, "max_det", "detector"), "detector.max_det")),
        enter_conf=enter_conf,
        exit_conf=exit_conf,
        food_enter_conf=food_enter_conf,
        food_exit_conf=food_exit_conf,
        plate_min_area=float(
            _non_negative(_require(raw_det, "plate_min_area", "detector"), "detector.plate_min_area")
        ),
        prompts=PromptsConfig(plate=plate_prompts, food=food_prompts),
        class_map=class_map,
    )

    raw_sm = _section(data, "state_machine")
    sm_cfg = StateMachineConfig(
        min_consecutive=int(
            _positive(_require(raw_sm, "min_consecutive", "state_machine"), "state_machine.min_consecutive")
        ),
        min_dwell_s=float(
            _non_negative(_require(raw_sm, "min_dwell_s", "state_machine"), "state_machine.min_dwell_s")
        ),
    )

    raw_server = _section(data, "server")
    server_cfg = ServerConfig(
        host=str(_require(raw_server, "host", "server")),
        port=int(_positive(_require(raw_server, "port", "server"), "server.port")),
        max_width=int(_positive(_require(raw_server, "max_width", "server"), "server.max_width")),
        jpeg_quality=int(
            _positive(_require(raw_server, "jpeg_quality", "server"), "server.jpeg_quality")
        ),
    )
    if server_cfg.jpeg_quality > 100:
        raise ConfigError("server.jpeg_quality 必须在 (0, 100] 内")

    # 盘内颜色兜底：可选配置段，缺省即启用默认参数
    raw_roi = data.get("food_roi") or {}
    if not isinstance(raw_roi, dict):
        raise ConfigError("food_roi 必须是映射")
    roi_cfg = FoodRoiConfig(
        enabled=bool(raw_roi.get("enabled", True)),
        ellipse_margin=float(raw_roi.get("ellipse_margin", 0.08)),
        ring_inner=float(raw_roi.get("ring_inner", 0.75)),
        ring_outer=float(raw_roi.get("ring_outer", 0.95)),
        color_distance=float(raw_roi.get("color_distance", 35.0)),
        coverage_low=float(raw_roi.get("coverage_low", 0.05)),
        coverage_full=float(raw_roi.get("coverage_full", 0.20)),
    )

    return AppConfig(
        detector=detector_cfg,
        state_machine=sm_cfg,
        server=server_cfg,
        food_roi=roi_cfg,
        root=root,
    )
