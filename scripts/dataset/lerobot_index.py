"""LeRobot v3.0 数据集索引：把 episode 映射到具体视频文件与帧区间。

为什么单独一层
--------------
LeRobot v3.0 把多个 episode 拼进同一个 mp4（`videos/<camera>/chunk-xxx/file-xxx.mp4`），
episode 与视频帧的对应关系只在 `meta/episodes/**.parquet` 里。抽帧必须先读出
`dataset_from_index/to_index` 与 `from_timestamp/to_timestamp`，否则会把相邻
episode 的帧混进来，切分训练/验证时造成泄漏。

本模块只做只读解析，不做解码。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DEFAULT_CAMERA = "observation.images.front"


@dataclass(frozen=True)
class Episode:
    source: str          # 数据集短名，例如 20261129_feed_to_mouth
    episode_index: int
    task: str
    length: int          # episode 帧数
    video_path: Path
    start_frame: int     # 在该 mp4 内的起始帧
    end_frame: int       # 不含
    fps: float


def _episodes_parquet(dataset_dir: Path) -> Path:
    files = sorted((dataset_dir / "meta" / "episodes").glob("chunk-*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"找不到 meta/episodes/*.parquet: {dataset_dir}")
    if len(files) > 1:
        raise NotImplementedError(f"暂只支持单文件 episodes，实际有 {len(files)} 个: {dataset_dir}")
    return files[0]


def load_episodes(dataset_dir: str | Path, source: str,
                  camera: str = DEFAULT_CAMERA) -> list[Episode]:
    dataset_dir = Path(dataset_dir)
    info = json.loads((dataset_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    fps = float(info["fps"])

    table = pd.read_parquet(_episodes_parquet(dataset_dir))
    prefix = f"videos/{camera}"
    required = ["episode_index", f"{prefix}/chunk_index", f"{prefix}/file_index",
                f"{prefix}/from_timestamp", f"{prefix}/to_timestamp", "length"]
    missing = [col for col in required if col not in table.columns]
    if missing:
        raise KeyError(f"{dataset_dir} 缺少列: {missing}")

    episodes: list[Episode] = []
    # 用 to_dict 而不是 itertuples：列名里带 / 和 . 时 itertuples 会把属性名
    # 改成 _1/_2 这类位置名，无法按名字取值。
    for record in table.to_dict("records"):
        chunk = int(record[f"{prefix}/chunk_index"])
        file_index = int(record[f"{prefix}/file_index"])
        from_ts = float(record[f"{prefix}/from_timestamp"])
        to_ts = float(record[f"{prefix}/to_timestamp"])
        video_path = (dataset_dir / "videos" / camera
                      / f"chunk-{chunk:03d}" / f"file-{file_index:03d}.mp4")
        start = int(round(from_ts * fps))
        end = int(round(to_ts * fps))
        if end <= start:
            end = start + int(record["length"])
        episodes.append(Episode(
            source=source,
            episode_index=int(record["episode_index"]),
            task=str(record.get("tasks", "")),
            length=int(record["length"]),
            video_path=video_path,
            start_frame=start,
            end_frame=end,
            fps=fps,
        ))
    return episodes
