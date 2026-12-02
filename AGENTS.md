# AGENTS.md — 项目长期开发规范

> 本文件是本项目的长期开发约定。任何 Agent（或人类协作者）在修改本项目代码前，**必须先阅读本文件并遵守**。
> 最后更新：2026-12-01

---

## 0. 当前项目状态（务必先读）

以下为 2026-12-01 核查得到的**事实**，不是推测：

- 仓库已 `git init`，当前分支 `master`；**首个功能（餐盘/餐食事件检测）已实现并验证，但尚未提交**（见 `DEVELOPMENT_LOG.md`）。
- 没有配置远程仓库（`git remote -v` 为空）。
- **本项目运行在 Docker 容器 `cuda_hs` 内**，项目路径为容器内 `/workspace/yolo_detect`（宿主 `/mnt/sda/users/hs/yolo_detect`，同一目录），详见 2.1 节。
- 目录属主已于 2026-12-01 统一为 `1000:1000`（宿主 `dell`），宿主与容器内均可读写；
  但容器内以 root 运行时新建的 `weights/`、`runs/` 会是 root 属主，宿主侧修改需再次 chown。
- 已确认的选型（2026-12-01）：
  - 检测框架：**Ultralytics YOLO-World 开放词表基线**（`yolov8s-worldv2.pt`），接口已抽象为 `Detector`，后续可换自训权重
  - 运行形态：**GPU 服务 + ROS2 瘦桥接**（沿用仓库内 ACT/VLM 的拆分）
  - 输入源：**前置相机** `/front/camera/color/image_raw`
  - 任务范围：只判**有无**（`plate_present` / `food_remaining` 二值），不区分盘子/食物类别
- **仍未具备**：自有 bbox 标注数据与精度指标；训练/微调尚未开始。

---

## 1. 项目简介与总体架构

### 1.1 项目简介

本项目为辅助进食机器人提供**餐盘 / 餐食状态检测**：从机器人前置相机画面中判断两件事——
`plate_present`（画面里有没有餐盘）与 `food_remaining`（餐盘上还有没有餐食，二值），
并把逐帧噪声检测经防抖状态机转成**稳定状态与边缘事件**。是否据此调度由上层决定，
本项目**不再推导** `can_schedule` 之类的结论。

当前为**已微调**阶段：自训 YOLO（plate / food_on_plate），test split 上
plate mAP50=1.000、food mAP50=0.947 / R=0.909。`Detector` 协议同时支持
YOLO-World 基线（无自有数据时）与 ultralytics 自训后端。

### 1.2 实际目录结构（2026-12-01 首次落地）

```text
yolo_detect/
├── AGENTS.md / README.md / TODO.md / DEVELOPMENT_LOG.md
├── pyproject.toml            # src 布局，[project.scripts] = yolo-detect-server
├── configs/
│   └── meal_state.yaml       # 唯一配置源：模型/提示词/阈值/防抖/端口
├── src/yolo_detect/
│   ├── types.py              # JSON 契约 meal-state/v1
│   ├── config.py             # YAML → 冻结 dataclass + 校验
│   ├── detector/
│   │   ├── base.py           # Detector 协议
│   │   ├── yoloworld.py      # YOLO-World 后端（开放词表）
│   │   └── ultralytics_backend.py  # 自训固定类别后端
│   ├── semantics.py          # 检测框 → 二元观测（双阈值迟滞）
│   ├── food_roi.py           # 盘内颜色偏离兜底（模型漏检食物时）
│   ├── state_machine.py      # 观测 → 稳定状态 + 边缘事件
│   ├── server.py             # HTTP 服务（cuda_hs）
│   └── cli.py                # 命令行入口
├── scripts/
│   ├── ros2_meal_bridge.py   # ROS2 桥接节点（ros2_hs，无 torch）
│   ├── meal_bridge_protocol.py # 桥接侧契约镜像（纯标准库）
│   ├── meal_overlay.py       # 检测框+状态叠加（ROS 与离线共用）
│   ├── offline_infer.py      # 图片/目录/视频 → JSONL
│   ├── sample_frames.py      # 从视频按比例抽帧做测试素材
│   └── dataset/              # 标注 + 微调数据流水线（见 §2.5）
├── configs/
│   ├── meal_state.yaml       # YOLO-World 基线配置
│   ├── meal_state_finetuned.yaml # 自训模型配置
│   └── train_plate_food.yaml # 微调训练超参
├── tests/                    # pytest：语义/状态机/HTTP 契约/桥接契约/配置/数据工具
├── weights/                  # 模型权重（不入 Git）
└── runs/                     # 离线推理输出（不入 Git）
```

### 1.3 数据流与模块关系

```text
cuda_hs（GPU，无 ROS2）                        ros2_hs（ROS2，无 GPU）
┌──────────────────────────────┐              ┌──────────────────────────────┐
│ cli → server(HTTP :8010)     │              │ ros2_meal_bridge.py           │
│   帧 → detector（YOLO-World）│◄── POST /infer ──┤  订阅 /front/camera/...     │
│      → semantics（迟滞）      │              │  5Hz 限频、JPEG base64        │
│      → state_machine（防抖）  │── JSON ────────►│  发布 /meal_state(仅变化)    │
│      → 事件 / 状态            │              │       /meal_event            │
└──────────────────────────────┘              └──────────────────────────────┘
```

调用链：`load_config → MealStateService.infer → detector.detect → semantics.update
（含 food_roi 兜底）→ state_machine.update → JSON（meal-state/v1）`。两个容器只通过
JSON 交换数据，不共享 Python 代码。

---

## 2. 开发环境与运行方式

### 2.1 运行环境：`cuda_hs` 容器（已核查事实）

本项目**在 Docker 容器 `cuda_hs` 内开发与运行**，不在宿主机直接跑。

| 项目 | 现状 |
| --- | --- |
| 容器 | `cuda_hs`，镜像 `docker.1ms.run/nvidia/cuda:13.4.3-cudnn-devel-ubuntu22.04`，容器内默认用户 `root` |
| 路径映射 | 宿主 `/mnt/sda/users/hs` → 容器 `/workspace`；项目路径 = 容器内 `/workspace/yolo_detect`（等价于宿主 `/mnt/sda/users/hs/yolo_detect`） |
| 其它挂载 | 宿主 `/mnt/data/users/hs` → 容器 `/data`；`/dev`、`/tmp/.X11-unix` 已透传（GUI 可用） |
| 宿主机 | Linux 6.8.0-138-generic x64 |
| GPU | NVIDIA GeForce RTX 4090，24564 MiB，驱动 580.178.04 |
| CUDA Toolkit | 13.4（`nvcc` V13.4.92） |
| conda | `/root/miniconda3`；base 为 Python 3.14.9，**未安装 torch / ultralytics / cv2** |
| env `aloha` | Python 3.8.10，torch 2.4.1+cu121（GPU 可用），无 ultralytics（属其他项目） |
| env `lerobot` | Python 3.12.16，torch 2.15.0+cu132（GPU 可用），无 ultralytics（属其他项目） |

重要细节：

- conda 仅在 `/root/.bashrc` 初始化；`docker exec ... bash -lc` 属于非交互登录 shell，**不会**自动加载 conda。执行命令需显式 `export PATH=/root/miniconda3/bin:$PATH` 或 `conda activate <env>`。
- 项目目录属主已统一为 `1000:1000`（宿主 `dell`），容器内 root 与宿主用户均可写入。
- 宿主机上的 `graspnet` / `livetalking` / `piper_sdk` 等 conda 环境**与本项目无关**，不是本项目的运行环境。

### 2.2 环境与安装方式（2026-12-01 实测）

项目专用环境为容器内的 **venv**：`/root/venvs/yolo_detect`（Python 3.12.16）。
不使用 `conda create`：实测其在本机镜像源下会长时间卡住（网络 0 字节），
故改用容器内已有 Python 3.12 建独立 venv，不污染 `aloha` / `lerobot`。

```bash
docker exec -it cuda_hs bash
/root/miniconda3/envs/lerobot/bin/python3.12 -m venv /root/venvs/yolo_detect
/root/venvs/yolo_detect/bin/pip install -U pip "setuptools<81"   # clip 需要 pkg_resources
cd /workspace/yolo_detect
/root/venvs/yolo_detect/bin/pip install -e ".[model]"
```

依赖版本（实测）：torch 2.15.0+cu132（CUDA 可用）、ultralytics 8.4.224、opencv-python 5.1.0、
numpy 2.5.5、clip-anytorch 2.6.0、pytest 9.2.0。

**YOLO-World 的文本编码器有两个坑，重装环境时必看：**

1. ultralytics 会自动尝试 `pip install git+https://github.com/ultralytics/CLIP.git`，
   本机克隆 GitHub 会卡死；替代方案是 `pip install clip-anytorch`（提供同名 `clip` 模块）。
2. `clip-anytorch` 依赖 `pkg_resources`，而 setuptools>=81 已移除它，因此必须 `setuptools<81`。

权重（均不入 Git，放在 `weights/`）：

```bash
cd /workspace/yolo_detect/weights
python -c "from ultralytics import YOLO; YOLO('yolov8s-worldv2.pt')"   # 约 25MB
# 首次 set_classes 会自动下载 CLIP ViT-B/32 到 weights/clip/ViT-B-32.pt（约 338MB）
```

### 2.3 运行方式

所有命令在容器 `cuda_hs` 内执行，工作目录 `/workspace/yolo_detect`。

```bash
# 推理服务（:8010）
/root/venvs/yolo_detect/bin/yolo-detect-server --config configs/meal_state.yaml

# 离线验证：图片 / 目录 / 视频 → JSONL
/root/venvs/yolo_detect/bin/python scripts/offline_infer.py \
    --source <图片或视频> --out runs/offline.jsonl [--stride 10] [--max-frames 60]

# 从视频按比例抽帧（做测试素材）
/root/venvs/yolo_detect/bin/python scripts/sample_frames.py \
    --video <mp4> --out-dir runs/samples --fractions 0.0,0.5,0.95

# 测试（不需要 GPU）
/root/venvs/yolo_detect/bin/python -m pytest
```

ROS2 桥接在 `ros2_hs` 内运行（项目路径 `/data/yolo_detect`）：

```bash
source /opt/ros/humble/setup.bash
python3 /data/yolo_detect/scripts/ros2_meal_bridge.py \
    --server http://127.0.0.1:8010 \
    --image-topic /front/camera/color/image_raw
```

无真相机时，可用 `ros_humble/act_scripts/test_publish_video.py` 把离线视频发布成
`/front/camera/color/image_raw` 做联调（已验证可用）。

### 2.4 环境硬约束

- 项目依赖只装在容器 `cuda_hs` 内，不污染宿主环境。
- 修改容器镜像相关配置（Dockerfile / compose）需单独说明并记录。
- 不修改 conda base 环境；不在其他项目的 env 中安装本项目的依赖。
- 模型权重、数据集、训练产物一律不进入 Git。
- 代码中不得出现个人环境绝对路径（如 `/home/dell/...`、`/root/miniconda3/...`），路径必须来自配置或 `pathlib` 推导。

### 2.5 数据与微调流水线

数据集统一放在 `/mnt/sda/users/hs/datasets/yolo_plate_food/`（宿主；容器内 `/workspace/datasets/...`），**不入 Git**。

```text
v1/
├── images/<source>/epXXXXXX_fXXXXXX.jpg   # 抽帧（1fps + 首中尾锚点，段内去重）
├── manifest.csv                           # 来源/episode/帧号/时间戳/路径/dhash
├── labels_vlm.jsonl                       # VLM 初标（Qwen2.5-VL-7B）
├── labels_qc.jsonl                        # 交叉校验结果
├── review_queue.jsonl                     # 需人工复核（flagged + 5% 抽检）
├── review/                                # labelme 工程（人工改这里）
├── labels_final.jsonl                     # 合并后的最终标注
└── yolo/                                  # YOLO 格式数据集 + data.yaml
```

逐步命令（均在 `cuda_hs` 内，除 VLM 打标在 `qwen_hs`）：

```bash
# 1) 抽帧（LeRobot v3.0，1fps + 锚点 + 段内 dHash 去重）
python scripts/dataset/extract_frames.py \
  --dataset 1129_feed_to_mouth=/workspace/datasets/20261129/lerobot/part/feed_to_mouth \
  --out /workspace/datasets/yolo_plate_food/v1 --fps 1 --anchors 3

# 2) VLM 初标（qwen_hs 内，可断点续跑；约 1.2s/帧）
python scripts/dataset/vlm_label.py --manifest .../manifest.csv --out .../labels_vlm.jsonl

# 3) 交叉校验（YOLO-World 盘框 + 盘内颜色 mask）
python scripts/dataset/qc_labels.py --vlm-labels .../labels_vlm.jsonl \
  --out .../labels_qc.jsonl --review-out .../review_queue.jsonl

# 4) 导出复核工程 → 人工 labelme 修正
python scripts/dataset/export_review.py --queue .../review_queue.jsonl --out .../review/
#   ……人工改完……
python scripts/dataset/merge_review.py --labels-qc .../labels_qc.jsonl \
  --review-dir .../review/ --out .../labels_final.jsonl

# 5) 导出 YOLO（按 episode 70/15/15；食物框合并为"每盘一个区域"）与训练
python scripts/dataset/export_yolo.py --labels .../labels_final.jsonl --out .../yolo --merge-food-region
python scripts/dataset/train_yolo.py --config configs/train_plate_food.yaml
```

硬性约定：

- **flagged 帧未经人工复核不得进入训练集**（`merge_review.py` 会直接丢弃并告警）。
- 训练/验证/测试**按 episode 划分**，禁止按帧随机划分。
- 类别固定两类：`plate`、`food_on_plate`。食物统一合并为**每盘一个区域框**：
  实测同一类出现"单框/多块小框"两种粒度时 food mAP50 只有 0.71，合并后升到 0.95。
  标注时可多框，但导出必须带 `--merge-food-region`。
- 训练与 VLM 打标**不要同时跑**（24GB 显存不够）。

---

## 3. 核心模块及作用

| 模块 | 路径 | 职责 | 主要依赖 | 状态 |
| --- | --- | --- | --- | --- |
| types | `src/yolo_detect/types.py` | `meal-state/v1` 契约：Detection / Observation / MealState / MealEvent | 无（纯标准库） | 已实现 |
| config | `src/yolo_detect/config.py` | YAML → 冻结 dataclass，启动期校验（阈值关系、后端名、路径） | pyyaml | 已实现 |
| detector | `src/yolo_detect/detector/` | `Detector` 协议 + YOLO-World 后端 + 自训 ultralytics 后端 | ultralytics（lazy import） | 已实现 |
| dataset tools | `scripts/dataset/` | 抽帧/去重、VLM 初标、QC、复核导出与合并、YOLO 导出、训练入口 | pandas/pyarrow/opencv/transformers(qwen_hs) | 已实现 |
| semantics | `src/yolo_detect/semantics.py` | 检测框 → 二元观测；双阈值迟滞；食物必须落在盘框内；小盘过滤；融合盘内颜色兜底 | 无 | 已实现 |
| food_roi | `src/yolo_detect/food_roi.py` | 盘内切椭圆，外环估计盘面本色，内圈 Lab 色差覆盖率 → 食物分 | opencv/numpy | 已实现 |
| state_machine | `src/yolo_detect/state_machine.py` | 连续 N 帧防抖 + 最小驻留 + 三状态 + 边缘事件 | 无 | 已实现 |
| server | `src/yolo_detect/server.py` | HTTP 服务：`/health` `/state` `/infer` `/reset`；状态机在服务端 | opencv/numpy | 已实现 |
| cli | `src/yolo_detect/cli.py` | 启动服务，支持覆盖 host/port/device/weights | argparse | 已实现 |
| ros2 bridge | `scripts/ros2_meal_bridge.py` | ros2_hs 内瘦节点：取图、限频、HTTP、发 topic | rclpy/cv_bridge | 已实现，在线链路待相机联调 |
| bridge protocol | `scripts/meal_bridge_protocol.py` | 桥接侧契约镜像（纯标准库），与服务端 types 由测试对齐 | 无 | 已实现 |
| overlay | `scripts/meal_overlay.py` | 在画面上画检测框 + 状态横幅；ROS 桥接与离线工具共用 | opencv/numpy | 已实现 |
| offline tools | `scripts/offline_infer.py`、`sample_frames.py` | 离线推理 JSONL、从视频抽帧 | opencv | 已实现 |

## 4. 重要接口 / Topic / Service / 配置文件

### 4.1 Python 内部接口

```python
Detector.detect(image_bgr: np.ndarray) -> list[Detection]
SemanticAdapter.update(detections: list[Detection]) -> Observation
MealStateMachine.update(observation: Observation, stamp: float) -> StateUpdate
MealStateService.infer(image_bgr, stamp=None) -> dict   # meal-state/v1 响应
```

`Detection.bbox` 为**归一化 xyxy**（0~1，相对图像宽高），与 lerobot 的 Detection 约定一致。

### 4.2 HTTP 接口（cuda_hs，默认 `127.0.0.1:8010`）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | `{"ok", "schema", "model"}` |
| GET | `/state` | 最近一次状态的扁平结构（晚启动方可补状态）。含 `served_at`：服务端返回时打点，消费方判断"状态是否新鲜"应使用它，而不是调用方传入的 `stamp` |
| POST | `/infer` | 请求 `{"image_b64": str, "stamp": float?}`；返回逐帧结果 |
| POST | `/reset` | 清空语义迟滞与状态机，帧号归零 |

`POST /infer` 响应（逐帧）：

```json
{
  "schema": "meal-state/v2",
  "stamp": 1764550000.12,
  "frame_index": 42,
  "detections": [{"label": "plate", "bbox": [0.2, 0.3, 0.8, 0.9], "confidence": 0.71}],
  "observation": {"plate_present": true, "food_remaining": true,
                  "plate_score": 0.71, "food_score": 0.55, "plate_bbox": [0.2, 0.3, 0.8, 0.9],
                  "food_roi_score": 0.0},
  "state": {"state": "plate_with_food", "plate_present": true, "food_remaining": true,
            "since": 1764549998.0},
  "events": [{"name": "food_remaining", "value": true}],
  "changed": true
}
```

### 4.3 ROS2 Topic（ros2_hs）

| Topic | 类型 | QoS | 说明 |
| --- | --- | --- | --- |
| `/front/camera/color/image_raw` | `sensor_msgs/Image` | sensor_data | **订阅**：前置相机（输入） |
| `/meal_state` | `std_msgs/String`（JSON） | TRANSIENT_LOCAL, depth=1 | **发布**：仅在 `changed` 时发 |
| `/meal_event` | `std_msgs/String`（JSON） | 默认 depth=10 | **发布**：每次事件都发 |
| `/meal_annotated` | `sensor_msgs/Image`（bgr8） | 默认 depth=1 | **发布**：带检测框与状态横幅的可视化画面，供 rqt/rviz 查看；`--no-annotated` 关闭 |

`/meal_state` JSON：`{"schema","stamp","state","plate_present","food_remaining","changed"}`
`/meal_event` JSON：`{"schema","stamp","event","value","state"}`

### 4.4 配置文件

唯一配置源：`configs/meal_state.yaml`（YOLO-World 基线）或
`configs/meal_state_finetuned.yaml`（自训模型）。字段含义见文件内注释；关键约束：
`exit_conf <= enter_conf`、`food_exit_conf <= food_enter_conf`（否则迟滞失效，启动期直接报错）；
权重路径相对项目根解析。`food_roi` 段可整体省略，缺省即启用默认参数。

### 4.5 状态取值

| state | 含义 | plate_present | food_remaining |
| --- | --- | --- | --- |
| `no_plate` | 画面无餐盘 | false | false |
| `plate_empty` | 有盘、盘上无食物 | true | false |
| `plate_with_food` | 有盘且有食物 | true | true |

---

## 5. 代码修改规范

1. **最小改动优先**：只改完成任务所必需的部分；不为"顺手"而重构无关代码。
2. **不擅自重构**：任何目录调整、模块拆分、接口改名，需先说明理由并取得用户同意。
3. **匹配现有风格**：命名、缩进、注释密度、日志风格与周边代码保持一致；格式化/lint 工具在选型确认后统一。
4. **禁止提交调试残留**：不提交 `print` 调试、被注释掉的旧代码、临时脚本、个人绝对路径、密钥/token。
5. **禁止硬编码**：超参、路径、类别名、阈值一律走配置。
6. **可复现性**：训练与评测必须支持固定随机种子，且种子可配置。
7. **依赖管理**：新增依赖必须写入依赖清单，并在 `DEVELOPMENT_LOG.md` 说明用途。
8. **删除他人代码**：除任务明确要求外不得删除；确需删除时必须在日志中说明原因与影响范围。
9. **异常处理**：不吞异常；不使用裸 `except:`；错误信息需可定位。
10. **注释**：只解释"为什么"，不复述"做什么"；与周边代码的注释密度一致。

---

## 6. 测试与验证要求

每次修改至少要提供**一种可执行验证**，按适用性选择：

- 单元测试（`pytest`）：纯逻辑、后处理、坐标变换、配置解析
- 冒烟测试：小样本跑通数据加载 → 前向 → 输出
- 端到端：极小数据集 1–2 个 epoch 或少量图片推理
- 指标对比：修改前后在同一评测集上的 mAP / 延迟对比

强制规则：

- **无法执行测试时，必须明确写出"未测试"及具体原因**（缺数据、缺权重、缺环境、依赖未装等）。
- **禁止**把未验证的代码描述为"测试通过"。
- 汇报测试结果必须附**命令 + 关键输出摘要**，不能只写结论。
- 若因客观条件暂时无法验证，需在 `TODO.md` 建立对应待验证项并标注阻塞原因。

---

## 7. Git 版本管理规范

### 7.1 基本规则

- 每次开始任务前先执行 `git status`，确认工作区状态。
- **不覆盖、不丢弃**用户已有的未提交修改；发现冲突式改动必须先询问。
- 完成一个**独立功能或缺陷修复且验证通过**后，**建议**提交一次；日常调试不必每次提交。
- **不自动 commit、不自动 push**：提交前必须征得用户同意。
- 严禁破坏性操作：`git reset --hard`、强制推送、删除分支、覆盖未提交内容 —— 除非获得用户明确授权。
- 实验性功能使用独立分支（`feature/xxx`、`exp/xxx`），不直接改动主干。
- 当前默认分支为 `master`；是否改名为 `main` 待用户确认，Agent 不得自行改名。

### 7.2 Commit Message 规范

使用 Conventional Commits，英文、祈使句、首字母小写正文：

```text
feat: add YOLO inference entry point
fix: correct bbox coordinate clipping
refactor: extract dataset builder
docs: update development log
test: add postprocess unit tests
chore: pin ultralytics version
```

要求：标题不超过 72 字符；必要时用空行分隔正文说明动机与影响；一次提交只做一件事。

---

## 8. Agent 修改代码时必须遵守的注意事项

- [ ] 已阅读本文件，并确认当前状态章节与实际情况一致
- [ ] 已执行 `git status`，未触碰用户未提交的改动
- [ ] 未在选型未确认时引入框架性依赖
- [ ] 未创建与任务无关的文件；未删除无关文件
- [ ] 改动范围可解释，diff 中无无关格式化/重排
- [ ] 已执行可用的测试/验证，并在汇报中给出命令与结果
- [ ] 测试无法执行时，已如实说明原因，未谎报通过
- [ ] 已更新 `DEVELOPMENT_LOG.md` 与 `TODO.md`
- [ ] 未自动 commit/push，已给出提交建议

---

## 9. 标准工作流程（每次任务）

1. 读取 `AGENTS.md`
2. 阅读 `TODO.md` 与 `DEVELOPMENT_LOG.md` 最近条目
3. 检查 Git 当前分支与工作区状态
4. 分析相关代码及其调用关系
5. 制定修改计划，列出预计修改的文件
6. 执行代码修改
7. 运行必要的测试或验证
8. 检查 diff，确认没有无关改动
9. 更新 `DEVELOPMENT_LOG.md`
10. 更新 `TODO.md`
11. 汇报：修改结果、测试结果、遗留问题
12. 对已验证的独立任务提出 commit 建议（未经同意不提交）

---

## 10. 文档维护契约

- `DEVELOPMENT_LOG.md`：**只追加**，不修改历史条目；每次完成任务必须新增一条。
- `TODO.md`：保持状态最新，完成的项移入"已完成"或标记 `DONE`，不静默删除。
- `README.md`：对外说明，行为/命令变更时同步更新。
- 文档本身的修改也属于项目变更，需在日志中记录。
