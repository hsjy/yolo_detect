# YOLO Detect — 餐盘 / 餐食状态检测

从辅助进食机器人的前置相机画面中判断两件事，并输出稳定事件：

- **`plate_present`**：画面里有没有餐盘
- **`food_remaining`**：餐盘上还有没有餐食（二值）

事件汇聚成状态机，输出**餐盘有无**与**餐食有无**两个稳定状态；是否调度由上层自行决定，
本项目不再推导 `can_schedule` 之类的结论。

> **当前状态：已微调。** 使用自训 YOLO（plate / food_on_plate），
> test split 上 plate mAP50=1.000、food mAP50=0.947 / R=0.909。

---

## 事件与状态

逐帧检测会抖动（这一帧有、下一帧没有），因此由状态机做防抖后再对外输出：

```text
NO_PLATE ──盘子出现──► PLATE_EMPTY ──有食物──► PLATE_WITH_FOOD
   ▲                        │  ▲                    │
   └────盘子消失────────────┘  └────食物消失────────┘
```

| state | 含义 | plate_present | food_remaining |
| --- | --- | --- | --- |
| `no_plate` | 画面无餐盘 | false | false |
| `plate_empty` | 有盘、盘上无食物 | true | false |
| `plate_with_food` | 有盘且有食物 | true | true |

- 事件只在状态**真正变化**的那一帧发出，稳态帧不发。
- 防抖参数（连续帧数、最小驻留、双阈值）全部在配置里，不用改代码。

## 食物检测的两条路径

`food_remaining` 由两路信号取较大值后进入迟滞判定：

1. **YOLO-World 检测**：开放词表提示词（food / rice / pea / mango…）。实测对
   小尺寸或非常见形态的食物召回很低（白盘装橙色食物，conf=0.01 下最高仅 0.026），
   加大模型也没有改善（s 0.026 / m 0.017 / l 0.012）。
2. **盘内颜色兜底**（`food_roi`，默认开启）：盘子已稳定检出时，在盘框内切椭圆中
   用外环估计"盘面本色"，统计内圈与其 Lab 色差超过阈值的像素占比。实测：

   | 场景 | coverage | 兜底分数 |
   | --- | --- | --- |
   | 白盘 + 橙色食物 | 0.27–0.37 | 1.0 |
   | 白盘 + 豌豆 | 0.64–0.75 | 1.0 |
   | 合成空盘（盘面填平） | 0.00 | 0.0 |
   | 狗图 / 空白图（无盘） | — | 不参与（无盘） |

兜底只回答"盘上有没有非盘面颜色的东西"，不区分食材，也不适用于白盘白米饭这类
同色场景。它是**启发式兜底**，不能替代标注数据后的微调（见 T-004）。

## 架构

```text
cuda_hs（GPU，无 ROS2）                        ros2_hs（ROS2，无 GPU）
┌──────────────────────────────┐              ┌──────────────────────────────┐
│ yolo-detect-server :8010     │              │ ros2_meal_bridge.py           │
│  YOLO-World → 语义迟滞        │◄──POST /infer──┤  订阅 /front/camera/...     │
│  → 状态机 → 事件             │───JSON─────────►│  5Hz、JPEG base64            │
└──────────────────────────────┘              │  发布 /meal_state /meal_event │
                                              └──────────────────────────────┘
```

拆分的理由：`cuda_hs` 没有 ROS2 和系统 Python，`ros2_hs` 没有 GPU。与仓库内现有
ACT / VLM 链路（模型服务在 GPU 容器、ROS 薄节点在 ros2_hs）保持一致。

## 环境要求

| 项目 | 要求 |
| --- | --- |
| 运行容器 | `cuda_hs`（镜像 `nvidia/cuda:13.4.3-cudnn-devel-ubuntu22.04`） |
| 项目路径 | 容器内 `/workspace/yolo_detect`（宿主 `/mnt/sda/users/hs/yolo_detect`，同一目录） |
| GPU | RTX 4090 24GB，驱动 580.178.04 |
| Python | 独立 venv，基于容器内 Python 3.12（见下） |
| ROS2 桥接 | `ros2_hs` 容器，ROS2 Humble，项目路径为 `/data/yolo_detect` |

注意：`conda create` 在本机镜像源下会长时间卡住（实测网络 0 字节）。本项目改用
`venv` 创建隔离环境，避免污染 `aloha` / `lerobot` 等其他项目的 conda 环境。

## 安装

```bash
docker exec -it cuda_hs bash

# 1) 创建独立 venv（不继承 lerobot 环境的第三方包）
/root/miniconda3/envs/lerobot/bin/python3.12 -m venv /root/venvs/yolo_detect
/root/venvs/yolo_detect/bin/pip install -U pip

# 2) 安装本项目（含 ultralytics / torch）
cd /workspace/yolo_detect
/root/venvs/yolo_detect/bin/pip install -e ".[model]"

# 2.1) YOLO-World 的文本编码器：ultralytics 会自动去 GitHub 拉 CLIP（本机会卡死），
#      改用 PyPI 的 clip-anytorch；它依赖已被 setuptools>=81 移除的 pkg_resources，故需降级
/root/venvs/yolo_detect/bin/pip install clip-anytorch "setuptools<81"

# 3) 下载权重到 weights/（已 gitignore）
mkdir -p weights && cd weights
/root/venvs/yolo_detect/bin/python -c "from ultralytics import YOLO; YOLO('yolov8s-worldv2.pt')"
# 首次 set_classes 会再下载 CLIP ViT-B/32 到 weights/clip/ViT-B-32.pt（约 338MB）
```

## 运行

### 1) 启动推理服务（cuda_hs）

```bash
cd /workspace/yolo_detect
/root/venvs/yolo_detect/bin/yolo-detect-server --config configs/meal_state.yaml
# 或：/root/venvs/yolo_detect/bin/python -m yolo_detect.cli
```

服务监听 `127.0.0.1:8010`，接口见 [`AGENTS.md` §4.2](AGENTS.md)。

### 2) 启动 ROS2 桥接（ros2_hs）

```bash
docker exec -it ros2_hs bash
source /opt/ros/humble/setup.bash
python3 /data/yolo_detect/scripts/ros2_meal_bridge.py \
    --server http://127.0.0.1:8010 \
    --image-topic /front/camera/color/image_raw
```

两个容器都是 host 网络，`127.0.0.1:8010` 互通。桥接节点**不依赖 torch**，
只 import 标准库 + `rclpy` / `cv_bridge`。

### 3) 离线验证（无需相机）

```bash
# 单张图片 / 图片目录
/root/venvs/yolo_detect/bin/python scripts/offline_infer.py \
    --source /path/to/frames --out runs/offline.jsonl

# 视频（每 15 帧取 1 帧）
/root/venvs/yolo_detect/bin/python scripts/offline_infer.py \
    --source /data/openpi/datasets/lerobot_clean/.../episode_000000.mp4 \
    --stride 15 --max-frames 60
```

## 输出契约

服务端与桥接共享 `meal-state/v1` JSON（完整字段见 [`AGENTS.md` §4](AGENTS.md)）：

```json
{"schema": "meal-state/v2", "stamp": 1764550000.12, "state": "plate_with_food",
 "plate_present": true, "food_remaining": true, "changed": true}
```

## 实时画面叠加

桥接节点默认把"检测框 + 状态"画到原图上，发布到 `/meal_annotated`（`sensor_msgs/Image`，
5Hz）。查看方式：

```bash
# rqt
ros2 run rqt_image_view rqt_image_view /meal_annotated

# 或 rviz2：Add → Image → Topic 选 /meal_annotated
```

画面内容：绿色框 = 餐盘、橙色框 = 盘上食物、左上角横幅显示状态与两个布尔值
（无盘灰 / 有盘无食橙 / 有盘有食绿），状态变化时额外显示 `CHANGED`。
关闭该功能：`--no-annotated`；改话题名：`--annotated-topic /your_topic`。

离线也能看：`offline_infer.py --save-video runs/demo.mp4` 会把同样的叠加写成 mp4。

## 配置

唯一配置源 `configs/meal_state.yaml`：

| 字段 | 说明 |
| --- | --- |
| `detector.weights` | 权重路径（相对项目根） |
| `detector.backend` | `yoloworld`（开放词表基线）或 `ultralytics`（自训固定类别） |
| `detector.class_map` | 自训模型的类别名 → plate/food 语义组（`backend: ultralytics` 时必填） |
| `detector.prompts.plate/food` | 开放词表提示词，按实际画面可增删 |
| `detector.enter_conf / exit_conf` | 双阈值迟滞；`exit_conf <= enter_conf` |
| `detector.plate_min_area` | 小于该面积比的盘框忽略 |
| `state_machine.min_consecutive` | 连续 N 帧一致才改状态 |
| `state_machine.min_dwell_s` | 两次状态变化的最小间隔 |
| `food_roi.*` | 盘内颜色兜底：开关、椭圆收缩、背景环、Lab 色差阈值、覆盖率映射 |
| `server.*` | 监听地址、端口、缩放尺寸、JPEG 质量 |

## 目录结构

```text
yolo_detect/
├── configs/meal_state.yaml   # 唯一配置源
├── src/yolo_detect/          # 契约/配置/检测/语义/状态机/服务
├── scripts/                  # ROS2 桥接、契约镜像、离线工具
├── tests/                    # pytest
├── weights/                  # 权重（不入 Git）
└── runs/                     # 离线输出（不入 Git）
```

## 测试

```bash
docker exec cuda_hs bash -lc 'cd /workspace/yolo_detect && /root/venvs/yolo_detect/bin/python -m pytest'
```

单元测试覆盖语义迟滞、状态机防抖/驻留/级联、HTTP 契约、桥接契约一致性、配置校验；
**不需要 GPU**。集成测试（真实模型）用离线帧冒烟，不给精度指标（无标注）。

## 标注与微调（根治路径）

基线方案的食物判定依赖盘内颜色兜底，泛化能力有限。要真正换场景/换菜品都可用，
需要自建数据集微调固定类别 YOLO。

**数据来源**（已核实规模）：`20261129/lerobot/part`（213 eps）+ `20261125/lerobot`
（180 eps），约 13.8 万帧；按 1fps 抽帧去重后得到 **2,604 张**。hdf5 是这些 LeRobot
数据的上游，不重复使用。

**五步流水线**（详细命令见 [AGENTS.md §2.5](AGENTS.md)）：

```text
抽帧去重 → Qwen2.5-VL 初标 → 规则交叉校验 → 人工复核(labelme) → YOLO 导出与训练
```

**当前进度（2026-12-02）**

| 阶段 | 状态 |
| --- | --- |
| 抽帧去重（8 个 split，1fps + 锚点） | ✅ 2,604 张 |
| Qwen2.5-VL 初标 | ✅ 2,604 张，27 张解析失败 |
| 交叉校验 QC | ✅ 通过 2,219（85.2%），复核队列 482 帧 |
| labelme 人工复核 | ✅ 482 帧全部完成 |
| 正式数据集（按 episode 划分） | ✅ 1,824 / 406 / 374；食物框按"每盘一个区域"合并 |
| 最终训练 | ✅ yolov8s 100 epochs（早停 82） |

**最终模型指标**（按 episode 留出的 test split）：

| 类别 | P | R | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| plate | 0.999 | 1.000 | **1.000** | 0.901 |
| food_on_plate | 0.938 | **0.909** | **0.947** | 0.697 |

对比基线 YOLO-World（同帧）：plate 0.69 / food 0.03 → 微调后 plate 0.92 / food 0.87。

**一个关键经验：食物标签要合并成"每盘一个区域"。** 初标/人工标注对食物粒度不一致
（一半图单框、一半图多块小框），模型学不出稳定目标，food mAP50 只有 0.71；
导出时用 `--merge-food-region` 合并后，food R 从 0.73 提升到 **0.91**、mAP50 到 **0.95**。
该步骤已固化进 `export_yolo.py`，正式数据集必须带这个参数。

**复核方式**（已完成的记录，供下次复用）：labelme 打开 `review/annotations`，类别
`plate` / `food_on_plate`，目录内 README 有约定。

**域泛化**：微调模型在 openpi 旧豌豆场景上 plate 检出 24/30（此前 0/60），
但仍未覆盖全部画面；换机位/换盘子前需补数据重训（B-013）。

## 已知限制

- **指标口径**：微调模型指标是在按 episode 留出的 test split 上得到的，对照对象是
  人工复核后的标签，接近真值但不等于真值；服务层阈值（`food_enter_conf=0.25`）下
  逐帧命中 33/40，与 mAP 的 0.909 有差距，阈值需按现场标定。
- **域泛化有限（B-013）**：训练集只覆盖 1125/1129 固定机位；openpi 旧场景出片
  24/30，换机位/换盘子需要补数据重训。
- **YOLO-World 基线仍偏弱**：若切回 `meal_state.yaml`，食物仍主要依赖盘内颜色兜底，
  同色食物（白盘白米饭）会漏判。
- **空盘场景未用真实数据验证**：只用"盘面填平"的合成图验证过不会误报。
- 尚未完成真机相机长期运行验证。

## 文档

| 文档 | 用途 |
| --- | --- |
| [AGENTS.md](AGENTS.md) | 开发规范、架构、接口契约、测试与 Git 要求 |
| [TODO.md](TODO.md) | 任务与已知问题 |
| [DEVELOPMENT_LOG.md](DEVELOPMENT_LOG.md) | 改动记录、方案与验证结果 |
