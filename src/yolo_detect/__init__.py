"""yolo_detect —— 餐盘 / 餐食状态检测与事件输出。

分层（从下往上，每层可独立测试）：

    types           JSON 契约 meal-state/v1
    config          YAML → dataclass
    detector/*      模型后端（YOLO-World）
    semantics       检测框 → 二元观测（双阈值迟滞）
    state_machine   观测 → 稳定状态 + 边缘事件
    server           HTTP 服务（cuda_hs 内运行）
"""

from yolo_detect.types import SCHEMA

__version__ = "0.1.0"

__all__ = ["SCHEMA", "__version__"]
