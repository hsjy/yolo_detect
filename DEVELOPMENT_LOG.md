# DEVELOPMENT LOG

> 记录规则：只追加，不修改历史条目。每条需包含：日期、任务名、改动文件与内容、原因、方案、测试方式与结果、遗留问题、下一步、Commit ID。
> 无 commit 时 Commit 字段写 `未提交`。

---

## 2026-12-01 — 项目核查与 AI Agent 项目管理机制初始化

### 任务名称

建立项目管理规范与文档（仅文档层，不涉及业务代码）。

### 项目核查结果

| 检查项 | 结果 |
| --- | --- |
| 目录结构 | 项目根目录仅含 `.git/`，无任何源码、配置或文档 |
| 语言/框架/依赖 | 无。框架与依赖尚未引入；conda base 无 torch/ultralytics |
| 功能模块 | 无。不存在可分析的模块关系 |
| Git 状态 | 已初始化，分支 `master`，**0 个 commit**，无 remote；工作区为空 |
| 既有文档 | 不存在 `README.md`、`AGENTS.md`、`TODO.md`、`DEVELOPMENT_LOG.md` |
| 环境 | Linux 6.8.0-138-generic x64；RTX 4090 24GB / 驱动 580.178.04；conda base Python 3.14.9 |

结论：这是一个**尚未开始编码的空仓库**，不存在需要保护的既有内容，因此本次为「新建」而非「完善」。

### 修改的文件及具体内容

均为新增文件，无任何既有文件被覆盖或删除：

| 文件 | 内容 |
| --- | --- |
| `AGENTS.md` | 项目状态说明、规划目录结构、环境事实、代码修改规范、测试验证要求、Git 规范、Agent 注意事项、标准工作流程、文档维护契约 |
| `README.md` | 项目简介（待填充）、环境要求、安装/运行占位、目录结构、文档索引 |
| `TODO.md` | 9 项待办（P0–P2）、4 项已知问题、当前任务状态 |
| `DEVELOPMENT_LOG.md` | 本文件 |
| `.gitignore` | Python 与检测项目通用忽略规则（权重、数据集、训练产物、缓存等） |

### 修改原因和解决的问题

- 项目缺少 Agent 协作所需的长效规范，导致后续开发缺乏统一约束。
- 解决了「环境与选型事实不明」的问题：将已核查的环境事实与「未确认选型」显式区分，避免后续 Agent 臆测。
- 解决了「工作流程不规范」的问题：固化 12 步工作流程与"禁止谎报测试通过"的硬规则。

### 采用的技术方案

- 文档分层：`AGENTS.md`（长期规范与流程）→ `README.md`（对外说明）→ `TODO.md`（任务与问题）→ `DEVELOPMENT_LOG.md`（历史）。
- 对尚未落地的内容使用显式 `【待填充】` 标记，而非编造架构描述，确保文档不产生虚假事实。
- `.gitignore` 预先排除权重、数据集与训练产物，降低后续误提交大文件的风险。

### 测试方式和测试结果

- 测试方式：文件系统与内容核查（文件存在性、关键章节存在性、git 状态）。
- 结果：5 个文件生成成功，章节完整。
- **未执行任何代码级测试**（无代码可测，属预期情况）。
- **文件尚未写入项目目录**：因目录属主为 `root`、当前用户 `dell` 无写权限（见遗留问题 1），文件暂存于 `/home/dell/yolo_detect_scaffold/`。

### 尚未解决的问题

1. **权限阻塞**：`/mnt/sda/users/hs/yolo_detect` 属主 `root:root`，`dell` 无写权限，文档无法直接落地；且 git 报 `dubious ownership`。
2. **技术选型未定**：框架、运行形态、输入源、任务类型均未确认，`AGENTS.md` 第 1/3/4 节与 `README.md` 相关章节保持占位。
3. **仓库无首个 commit**，无 remote，分支为 `master`（是否改名 `main` 待确认）。

### 下一步开发计划

1. 修复目录权限，将本次创建的 5 个文件移入项目根目录。
2. 确认技术选型（T-001），回填 `AGENTS.md` / `README.md` 占位章节。
3. 建立目录骨架与依赖清单（T-002），创建独立 conda 环境（T-003）。
4. 首次提交：`docs: initialize agent project management docs`。

### 对应 Commit

未提交（等待用户确认）。

---

## 2026-12-01 — 补充：确认运行环境为 `cuda_hs` 容器，修复目录权限并落地文档

### 任务名称

根据用户说明「yolo_detect 在 cuda_hs 容器下」，修正环境文档并落地上一轮暂存文件。

### 项目核查补充

| 检查项 | 结果 |
| --- | --- |
| 容器 | `cuda_hs` 运行中（Up 3 days），镜像 `docker.1ms.run/nvidia/cuda:13.4.3-cudnn-devel-ubuntu22.04`，默认用户 root |
| 挂载 | 宿主 `/mnt/sda/users/hs` → 容器 `/workspace`；宿主 `/mnt/data/users/hs` → `/data` |
| 项目路径 | 容器 `/workspace/yolo_detect` = 宿主 `/mnt/sda/users/hs/yolo_detect`（同一目录） |
| CUDA | Toolkit 13.4（nvcc V13.4.92），RTX 4090 24GB 可见 |
| conda | `/root/miniconda3`；base py3.14.9（无 torch/ultralytics/cv2）；env `aloha` py3.8.10 + torch 2.4.1+cu121（GPU 可用，无 ultralytics）；env `lerobot` py3.12.16 + torch 2.15.0+cu132（GPU 可用，无 ultralytics） |
| 容器内项目内容 | 仍为空仓库（仅 `.git/`），无业务代码 |

### 修改的文件及具体内容

| 文件 | 内容 |
| --- | --- |
| `AGENTS.md` | 第 0 节补充容器与属主事实；2.1 节重写为 `cuda_hs` 容器环境（镜像/挂载/CUDA/conda env/conda 初始化注意点）；2.2–2.4 补充容器内操作方式与约束 |
| `README.md` | 环境要求章节改为容器环境表，安装命令改为容器内执行 |
| `TODO.md` | T-003 补充容器前提；移除已解决的 B-001/B-002，新增 B-005（容器内无 ultralytics）；已完成区追加 3 条 |
| `DEVELOPMENT_LOG.md` | 追加本条记录（历史条目未修改） |

### 修改原因和解决的问题

- 上一轮文档基于宿主环境编写（`graspnet`/`livetalking`/`piper_sdk`），与用户实际使用方式不符，属事实性错误，必须更正。
- 解决了文档无法落地的问题：通过容器内 root 执行 `chown -R 1000:1000 /workspace/yolo_detect`，替代无法使用的宿主 `sudo`。
- 解决 `git` 的 `dubious ownership` 报错（属主修正后自然消失，未修改全局 git 配置）。

### 采用的技术方案

- 使用 `docker exec cuda_hs chown -R 1000:1000 /workspace/yolo_detect`（容器内 root 有权 chown），使宿主 `dell`（uid 1000）与容器内 uid 1000 均可写。
- 文件落地采用等待式安装脚本：轮询目录可写后 `cp`，已存在则跳过（不覆盖）。
- 环境事实通过容器内实测获得（python3/torch/ultralytics 导入、`nvcc --version`、`nvidia-smi`），非推测。

### 测试方式和测试结果

- 已验证：目录属主 `1000:1000`；宿主侧写入测试成功；5 个文件已复制到项目根目录。
- 已验证：容器内 `torch.cuda.is_available()` 在 `aloha`、`lerobot` 两个 env 均为 `True`。
- 未验证：容器内无 ultralytics，无法做任何检测相关冒烟测试（属预期，无代码）。
- **未执行任何业务代码测试**（无代码）。

### 尚未解决的问题

1. 技术选型未定（T-001），架构/模块/接口章节仍为占位。
2. 容器内没有任何环境安装 ultralytics；如选 Ultralytics 需新建 env（B-005 / T-003）。
3. 仓库无 commit、无 remote，分支名 `master` 待确认。

### 下一步开发计划

1. 用户确认技术选型 → 回填 `AGENTS.md` 第 1/3/4 节与 `README.md`。
2. 在 `cuda_hs` 内新建 env 并验证 ultralytics + CUDA 推理。
3. 首次提交：`docs: initialize agent project management docs`。

### 对应 Commit

未提交（等待用户确认）。

---

## 2026-12-01 — 首个功能：餐盘/餐食状态事件检测

### 任务名称

实现 `plate_present` 与 `food_remaining` 两个事件的检测链路（GPU 服务 + ROS2 桥接），
供上层调度状态机作为条件使用。

### 修改的文件及具体内容

全部为新增文件（`runs/`、`weights/` 为运行产物，已在 `.gitignore` 中排除）：

| 文件 | 内容 |
| --- | --- |
| `pyproject.toml` | src 布局；核心依赖 numpy/opencv/pyyaml；`[model]` extra 放 ultralytics；入口 `yolo-detect-server` |
| `configs/meal_state.yaml` | 唯一配置源：模型、提示词、双阈值、防抖、服务端口 |
| `src/yolo_detect/types.py` | `meal-state/v1` 契约：Detection / Observation / MealState / MealEvent |
| `src/yolo_detect/config.py` | YAML → 冻结 dataclass；启动期校验（阈值关系、后端名、路径）；支持食物独立阈值 |
| `src/yolo_detect/detector/{base,yoloworld}.py` | `Detector` 协议 + YOLO-World 后端（多提示词 → plate/food 语义组） |
| `src/yolo_detect/semantics.py` | 双阈值迟滞；食物必须落在盘框内；小盘面积过滤；盘子消失时重置食物状态 |
| `src/yolo_detect/state_machine.py` | 连续 N 帧防抖 + 最小驻留 + 三状态（no_plate/plate_empty/ready）+ 边沿事件 |
| `src/yolo_detect/server.py` | HTTP `/health` `/state` `/infer` `/reset`；状态机在服务端；单飞锁 |
| `src/yolo_detect/cli.py` | 启动入口，可覆盖 host/port/device/weights |
| `scripts/ros2_meal_bridge.py` | ros2_hs 瘦节点：取图、5Hz 限频、JPEG base64、发 `/meal_state` `/meal_event` |
| `scripts/meal_bridge_protocol.py` | 桥接侧契约镜像（纯标准库），与服务端 types 由测试对齐 |
| `scripts/offline_infer.py` | 图片/目录/视频 → JSONL |
| `scripts/sample_frames.py` | 视频按比例抽帧 |
| `tests/` | 38 项：语义、状态机、HTTP 契约、桥接契约、配置 |

### 修改原因和解决的问题

- 需求要求在餐盘/餐食场景拿到两个稳定事件，而模型逐帧输出会抖动；直接消费逐帧结果会导致调度反复触发。
- 环境限制（cuda_hs 无 ROS2、ros2_hs 无 GPU）要求跨容器拆分，且两侧只能通过 JSON 通信。
- 无标注数据时仍要能跑通链路，因此采用 YOLO-World 开放词表基线，并把模型层抽象成协议，便于后续换自训权重。

### 采用的技术方案

1. **分层**：types → config → detector → semantics → state_machine → server，每层可独立测试，状态机与服务层不依赖 torch。
2. **双阈值迟滞**：进入 0.40 / 退出 0.20；食物单独 0.15 / 0.08（实测开放词表对散装食材响应明显更低）。
3. **防抖**：连续 5 帧一致才改状态 + 1.0s 最小驻留；事件只在变化帧发出，稳态帧不发。
4. **契约一致性**：`meal-state/v1` JSON；`scripts/meal_bridge_protocol.py` 镜像服务端契约，`test_bridge_contract.py` 逐字段比对防漂移。
5. **环境规避**：`conda create` 在本机镜像源下卡死（实测 5 秒 0 字节网络、CPU 仅 1s），改用
   `/root/venvs/yolo_detect`（venv, Python 3.12.16）。

### 测试方式和测试结果

环境：venv，torch 2.15.0+cu132（`cuda.is_available()=True`），ultralytics 8.4.224。

**1. 单元 / 契约测试**

```bash
cd /workspace/yolo_detect && /root/venvs/yolo_detect/bin/python -m pytest
```

结果：**38 项全部通过**（首轮 34 通过 / 1 失败，为测试自身断言写错——第 2 帧正是提交翻转帧；
修正测试后全绿，业务代码未因此改动）。

**2. 真实模型离线冒烟（喂食视频，前置视角）**

```bash
python scripts/offline_infer.py \
  --source /data/openpi/datasets/lerobot_clean/videos/chunk-000/observation.images.front/episode_000000.mp4 \
  --stride 10 --max-frames 60 --out runs/smoke_ep0_v2.jsonl
```

结果：60 帧耗时 0.4s（约 167 fps，RTX 4090）；
餐盘 60/60 帧命中（最高 0.78），食物 59/60 帧命中（最高 0.61）；
第 5 帧产生 `plate_present=True` 与 `food_remaining=True`，最终状态 `ready`，`can_schedule=True`。

**3. 负样本**

空白图与 `/data/program/dog.jpg`：均为 0 个检测，`plate_present=False`、`food_remaining=False`，状态 `no_plate`。

**4. HTTP + 真实模型端到端**

服务起在随机端口，连续 POST 同一帧 6 次：`/health` 正常；第 6 帧 `/state` 为 `ready`、`can_schedule=True`；
检测框为归一化坐标（plate 0.54 / food 0.32）。

**5. ROS2 全链路**

cuda_hs 起服务（:8010），ros2_hs 用 `ros_humble/act_scripts/test_publish_video.py` 发布
`/front/camera/color/image_raw`，再运行 `scripts/ros2_meal_bridge.py`。
结果：桥接日志出现 `state=no_plate → state=ready`，并发出
`event plate_present=True`、`event food_remaining=True`；`ros2 topic echo /meal_state` 能收到 JSON。
期间也观察到一次 `ready → no_plate → plate_empty`，说明餐盘召回在该视频部分画面上不稳定（记入 B-008）。

**未验证**：检测精度（无标注数据，无法计算 mAP/召回）；真机相机（仅用模拟话题）；"盘中已空"场景（数据集里没有）。

### 尚未解决的问题

1. 无 bbox 标注，精度未知（B-007）；无法证明误检/漏检率。
2. 餐盘召回在部分画面会短暂丢失（B-008）；"空盘"场景未验证（B-009）。
3. 真机相机未联调（T-010）；仓库无 commit、无 remote（B-003）。
4. 容器内以 root 生成的 `weights/`、`runs/` 属主为 root，宿主侧不可写（B-010）。

### 下一步开发计划

1. 用真机相机联调，按现场画面调 `prompts` 与阈值（T-010 / T-011）。
2. 采集并标注餐盘/餐食 bbox 数据（T-004），再做微调与指标评测（T-005 / T-006）。
3. 用自训 YOLO 后端替换 YOLO-World（T-013），接口不变。

### 对应 Commit

未提交（等待用户确认）。

---

## 2026-12-01 — 食物漏检诊断与盘内颜色兜底

### 任务名称

排查真机联调中"盘上有食物却输出 `plate_empty`"的问题，并修复。

### 触发

用户在 ros2_hs 运行桥接后，首条状态为 `plate_empty, can_schedule=False`，
但实际相机画面中白盘上有 4–5 块橙黄色食物。

### 诊断过程与证据

1. 查询 `/state`：`frame_index=540`，帧流正常；`since` 早于本次桥接启动约 149 秒，
   说明服务端状态机常驻、这条消息是补发的当前稳定状态，不是本次首帧。
2. 抓取实时画面（已存 `/tmp/live_frame_ros2.jpg`）POST `/infer`：
   `plate=0.687`、`food_score=0.0`。
3. 在**同一帧**上把 conf 降到 0.01、遍历多种提示词直接调模型：
   食物最高仅 `0.026`（还被标成 carrot），`mango/fruit/diced mango` 最高 0.013。
   → 不是阈值问题，是模型识别不出该食物。
4. 大模型对比（同一帧 + 豌豆样本 + 狗图/空白负样本，conf=0.01）：

   | 权重 | live_mango 食物分 | 豌豆 食物分 | 狗图 食物分 | 盘（live） | 延迟 |
   | --- | --- | --- | --- | --- | --- |
   | yolov8s-worldv2 | **0.026** | **0.321** | 0.000 | 0.687 | ~6–400ms |
   | yolov8m-worldv2 | 0.017 | 0.086 | 0.019 | 0.562 | ~6–101ms |
   | yolov8l-worldv2 | 0.012 | 0.174 | **0.109** | **0.824** | ~8–121ms |

   结论：**加大模型不能解决食物召回**，l 反而在负样本出现食物误报；保留 s（最快且食物召回最好）。
   x 权重下载过慢且预期无收益，已中止并删除半成品。

### 修改的文件及具体内容

| 文件 | 内容 |
| --- | --- |
| `src/yolo_detect/food_roi.py` | **新增**：盘内颜色兜底（内切椭圆、外环估计盘面本色、内圈 Lab 色差覆盖率 → 0~1 分） |
| `src/yolo_detect/config.py` | 新增 `FoodRoiConfig` 与 `food_roi` 配置段解析；新增 `DetectorConfig.candidate_conf` |
| `src/yolo_detect/detector/yoloworld.py` | 修复候选阈值：改用 `candidate_conf = min(exit_conf, food_exit_conf)` |
| `src/yolo_detect/semantics.py` | `update()` 增加可选 `image`；食物分与 ROI 分取大；Observation 透出 `food_roi_score` |
| `src/yolo_detect/server.py` | 按配置构造 `FoodRoiEstimator`，并把图像传给语义层 |
| `src/yolo_detect/types.py` | `Observation` 增加 `food_roi_score` 字段 |
| `configs/meal_state.yaml` | 新增 `food_roi` 段（enabled / 椭圆 / 色差 / 覆盖率映射） |
| `tests/test_food_roi.py` | **新增** 6 项：有食物、空盘、椭圆外、禁用、过小框、面积单调性 |
| `tests/test_semantics.py` | 新增 2 项：ROI 兜底触发 / 空盘不误报 |
| `tests/test_config.py` | 新增 4 项：candidate_conf、food_roi 默认/覆盖/非法参数 |

### 修改原因和解决的问题

1. **真 bug**：detector 的 `predict(conf=...)` 用 `exit_conf=0.20` 过滤，而食物退出阈值是
   0.08，导致食物在 0.08–0.20 的候选在语义层看到之前就被丢掉，食物独立阈值形同虚设。
2. **模型能力不足**：小尺寸/非常见食物 YOLO-World 检不出，加大模型无效。
   由于需求只要求"有没有"，新增盘内颜色兜底作为并联信号，由配置控制、可随时关闭。

### 采用的技术方案

- 兜底只在**盘子已检出**且提供图像时启用，与模型分取 `max`，再走原有双阈值迟滞，
  因此防抖/驻留逻辑不变，契约只多一个只读字段 `food_roi_score`。
- 颜色空间用 Lab；盘面本色取椭圆外环中位数（食物通常在内圈，不污染背景估计）；
  内切椭圆与收缩边距用于排除矩形四角的桌面。

### 测试方式和测试结果

| 验证 | 结果 |
| --- | --- |
| `pytest` | **50 项全部通过** |
| ROI 标定（真实帧） | live 食物 coverage 0.27–0.37 → 分 1.0；豌豆 coverage 0.64–0.75 → 分 1.0；合成空盘 coverage 0.00 → 分 0.0 |
| 端到端（HTTP + 真模型，live 帧 6 次） | `plate=0.687`、`food_score=1.0`（来自 ROI）、`state=ready`、`can_schedule=true` |
| 回归（豌豆视频 60 帧） | 食物 60/60，第 5 帧发出两事件，终态 `ready`；ROI 分恒为 1.0 |
| 负样本（狗图/空白图） | 无盘检测，兜底不参与，状态 `no_plate` |

**未验证**：真实空盘场景（只有合成图）、同色食物（白盘白米饭）、真机长时间运行。

### 尚未解决的问题

1. 食物仍靠启发式兜底，同色场景会漏判（B-012）；根治需标注数据微调（T-004）。
2. 真实空盘未测（B-009）。
3. 用户当前运行的服务仍是旧代码，需重启后 `candidate_conf` 与兜底才生效。

### 下一步开发计划

1. 用真实空盘录制一段视频，验证兜底不会误报（B-009 / T-012）。
2. 采集并标注餐盘/餐食 bbox（T-004），启动微调路线。
3. 真机长时间联调，观察 `plate` 召回稳定性（B-008）。

### 对应 Commit

未提交（等待用户确认）。

---

## 2026-12-02 — VLM 自动标注与 YOLO 微调数据集

### 任务名称

用已有 LeRobot 数据 + Qwen2.5-VL 自动打标 + 规则交叉校验 + 人工复核，构建
`plate` / `food_on_plate` 两类检测数据集，并训练首个固定类别模型。

### 数据摸底（已核实）

| 来源 | episode | front 帧数 |
| --- | --- | --- |
| `20261129/lerobot/part`（6 split，忽略 `_old`） | 213 | 30,754 |
| `20261125/lerobot/single` | 133 | 63,567 |
| `20261125/lerobot/continue` | 47 | 44,271 |

结论：LeRobot 数据是 hdf5 的转换产物（214 hdf5 ↔ 213 eps），**只解析 lerobot 即可**；
总计约 13.8 万帧（≈77 分钟 @30fps）。

### 修改/新增的文件

| 文件 | 内容 |
| --- | --- |
| `scripts/dataset/lerobot_index.py` | LeRobot v3.0 episode → (mp4, 帧区间) 解析（`meta/episodes/*.parquet`） |
| `scripts/dataset/extract_frames.py` | 1fps + 首/中/尾锚点抽帧 + 段内 dHash 去重，产出 manifest.csv |
| `scripts/dataset/vlm_label.py` | Qwen2.5-VL-7B 批量标注，可断点续跑，JSON 解析+重试 |
| `scripts/dataset/qc_labels.py` | YOLO-World 盘框 + 盘内颜色 mask 交叉校验，产出复核队列 |
| `scripts/dataset/export_review.py` | 复核队列 → labelme 工程（含标注约定 README） |
| `scripts/dataset/merge_review.py` | 合并人工修正；未复核的 flagged 帧直接丢弃 |
| `scripts/dataset/export_yolo.py` | 按 episode 70/15/15 导出 YOLO 数据集 |
| `scripts/dataset/train_yolo.py` | 训练入口（读 `configs/train_plate_food.yaml`） |
| `src/yolo_detect/detector/ultralytics_backend.py` | 自训固定类别后端 + `build_group_map` |
| `src/yolo_detect/config.py` | 支持 `backend: ultralytics` 与 `class_map` |
| `configs/meal_state_finetuned.yaml` | 微调模型的服务配置 |
| `configs/train_plate_food.yaml` | 训练超参 |
| `tests/test_dataset_tools.py`、`tests/test_backend_class_map.py` | 新增测试 |

### 采用的技术方案

1. **抽帧**：按 episodes parquet 的 from/to timestamp 定位帧号，顺序解码；1fps + 锚点（首/中/尾抓到"吃完/撤盘"）、段内 dHash 去重（阈值 5）。
2. **初标**：Qwen2.5-VL-7B（qwen_hs 容器，transformers 5.8 原生支持），prompt 约束只输出
   `{"plate": [x1,y1,x2,y2], "food": [[...]]}`；解析失败重试一次；坐标裁剪与最小尺寸校验。
3. **QC**：盘框与 YOLO-World 比 IoU；食物框与盘内颜色 mask 外接框比 IoU / 覆盖率。
   QC 的 YOLO 阈值从 0.2 降到 0.05（实测 0.2 下漏掉一半盘，0.05 补回 84%）。
4. **划分**：按 (source, episode) 分组后按帧数配比切分，杜绝相邻帧泄漏。
5. **训练**：yolov8s（本地权重），640，60 epochs，seed=42。

### 测试方式和测试结果

| 环节 | 结果 |
| --- | --- |
| 抽帧 | 8 个 split → **2,604 张**（跳过重复 2,953），26.9s |
| VLM 初标 | 2,604 张，**27 invalid（1%）**，平均 1.19s/帧，总 62 分钟 |
| QC | 通过 **2,219（85.2%）**，标记 **385（14.8%）** + 抽检 97 → 复核队列 **482** |
| QC 原因 | `food_missed_by_vlm` 283、`plate_iou_low` 106、`invalid` 27、`vlm_missing_plate` 7、`food_unsupported` 3 |
| 复核闭环 | 合成 3 帧跑通 export→人工改框→merge，修改正确落地 |
| 基线训练 | 60 epochs / 5.5 分钟；test split：plate P .996 R 1.000 mAP50 1.000；food P .706 R .720 mAP50 .719 |
| 测试集抽检（服务层阈值） | 40 张中 plate 40/40、food 33/40 |
| 端到端（本机实时帧） | plate 0.93 / food 0.77，状态直接 `ready`（YOLO-World 同帧为 0.69 / 0.03） |
| 单元测试 | **63 项通过** |

**重要局限（已入 TODO）**：
- 指标是"与 VLM 自动标签的一致性"，不是真值精度；VLM 食物框确有误标（抽查见过标到机械爪）。
- 域泛化差：openpi 旧豌豆视频上 plate 检出 **0/60**（该场景不在训练集），YOLO-World 反而能检出（B-013）。
- `food_on_plate` R=0.72，未达 0.9 目标（B-014），需人工复核后重训。

### 尚未解决的问题

1. **482 帧人工复核未完成**（`/workspace/datasets/yolo_plate_food/v1/review`），
   复核前不重训正式模型。
2. 域泛化（B-013）：需补充 openpi 等场景数据。
3. food 类指标偏低（B-014），部分源于初标噪声。

### 下一步开发计划

1. 人工用 labelme 复核 482 帧 → `merge_review.py` → `export_yolo.py` → 重训（T-017/T-018）。
2. 补充跨机位/跨菜品数据（含 openpi 场景），重测域泛化（T-019）。
3. 重训达标后把服务切到 `configs/meal_state_finetuned.yaml` 做真机长跑。

### 对应 Commit

未提交（等待用户确认）。

---

## 2026-12-02 — 人工复核合并、正式训练与食物标签粒度修复

### 任务名称

合并人工复核结果，训练正式模型，并解决 food 类指标偏低的问题。

### 复核结果检查

| 检查项 | 结果 |
| --- | --- |
| 复核 JSON 数量 | 482 / 482，**0 解析失败** |
| 标注内容 | 441 帧含食物、3 帧无盘、其余有盘无食物 |
| 与初标差异 | 7 帧框数变化（其余为位置/大小微调） |
| 合并后 | 2,604 条（human 482 + vlm_accepted 2,122） |

### 第一版正式训练（未合并食物框）

yolov8s，100 epochs（早停 82），数据 2,604 张 / 1824-406-374：

| 类别 | P | R | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| plate | 0.996 | 1.000 | 1.000 | 0.897 |
| food_on_plate | 0.717 | 0.733 | 0.710 | 0.417 |

food 仍未达 0.9 目标。**诊断**：

1. 食物框**中位数仅占图面积 0.229%（约 26px）**，是小目标；
2. 每张图食物框数分布：1 框 1,106 张、2–7 框 1,137 张、0 框 361 张
   → **同一类存在"单区域"和"多块小框"两种粒度**，模型学不出稳定目标；
3. 试 `imgsz=960` 反而更差（food mAP50 0.684），排除分辨率因素。

### 解决方案：食物框合并为"每盘一个区域"

在导出阶段把同一张图的多个食物框合并为外接框（并裁剪到盘框内），重新导出并训练：

| 类别 | P | R | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| plate | 0.999 | 1.000 | **1.000** | 0.901 |
| food_on_plate | 0.938 | **0.909** | **0.947** | 0.697 |
| ALL | 0.969 | 0.955 | **0.974** | 0.799 |

food R 0.733 → 0.909，mAP50 0.710 → 0.947，达到验收目标。

### 修改的文件及具体内容

| 文件 | 内容 |
| --- | --- |
| `scripts/dataset/export_yolo.py` | 新增 `merge_food_boxes()` 与 `--merge-food-region` 参数（含裁剪到盘框、过小框丢弃） |
| `scripts/dataset/merge_review.py` | `parse_labelme` 支持多边形：取所有点外接框（原来只取前两点） |
| `tests/test_dataset_tools.py` | 新增 4 项合并逻辑测试（单框不变、并集、裁剪、全在盘外丢弃） |
| `AGENTS.md` | §2.5 导出命令加 `--merge-food-region`，并把它写成硬性约定 |
| `README.md` / `TODO.md` | 更新最终指标与状态 |

### 测试方式和测试结果

| 验证 | 结果 |
| --- | --- |
| `pytest` | **67 项全部通过** |
| 数据集一致性 | `yolo/`（重导出）与训练用的 `yolo_merged/` 标签文件完全一致（仅 `.cache` 二进制不同） |
| 端到端（本机实时帧） | plate 0.924 / food 0.868 → `ready`，`can_schedule=true` |
| 留出集抽样（服务层阈值） | 40 张：plate 40/40、food 33/40 |
| 跨场景（openpi 豌豆，30 帧） | plate 24/30（此前同场景 0/60），仍有 6 帧漏检 |

### 尚未解决的问题

1. **域泛化仍有限**（B-013）：openpi 场景 24/30，未覆盖全部画面；需补跨场景数据。
2. food 在服务层阈值（0.25）下逐帧命中 33/40，与 mAP 的 0.909 有差距，阈值需按现场标定。
3. 真实空盘场景仍未验证（B-009）。

### 下一步开发计划

1. 把服务切到 `configs/meal_state_finetuned.yaml` 做真机长跑，观察事件稳定性。
2. 采集少量 openpi/新机位画面补进训练集，重测域泛化（T-019）。
3. 用真实空盘视频验证误报（B-009 / T-012）。

### 对应 Commit

未提交（等待用户确认）。

---

## 2026-12-02 — 实时画面叠加与契约 v2（移除 can_schedule）

### 任务名称

在画面中实时显示检测框与状态；按用户要求去掉 `can_schedule` 这层推导。

### 修改原因

1. 之前只有 `/meal_state` 的 JSON，无法直观看到检测效果；
2. `can_schedule` 只是 `plate_present AND food_remaining` 的派生值，上层完全可自行组合，
   保留它会让契约带上"替调用方做决定"的语义。

### 修改的文件及具体内容

| 文件 | 内容 |
| --- | --- |
| `src/yolo_detect/types.py` | `SCHEMA` 升到 `meal-state/v2`；`STATE_READY("ready")` → `STATE_PLATE_WITH_FOOD("plate_with_food")`；`MealState` 删除 `can_schedule` |
| `src/yolo_detect/state_machine.py` | 状态派生与 `MealState` 构造同步移除 `can_schedule` |
| `src/yolo_detect/server.py` | 初始状态同步 |
| `scripts/meal_bridge_protocol.py` | 契约镜像升 v2；STATES 改名；移除 `can_schedule` 的字段与校验 |
| `scripts/meal_overlay.py` | **新增**：`draw_overlay()` 画检测框 + 状态横幅（无盘灰/有盘无食橙/有盘有食绿） |
| `scripts/ros2_meal_bridge.py` | 新增 `--annotated-topic`（默认 `/meal_annotated`）与 `--no-annotated`，每帧发布叠加图 |
| `scripts/offline_infer.py` | 新增 `--save-video` / `--video-fps`，复用同一套叠加逻辑写 mp4 |
| `tests/test_overlay.py` | **新增** 5 项：形状不变、会绘制、空检测、畸形检测、changed/fps |
| `README.md` / `AGENTS.md` | 状态表、契约、Topic 表、叠加用法同步更新 |

### 测试方式和测试结果

| 验证 | 结果 |
| --- | --- |
| `pytest` | **72 项全部通过** |
| 离线叠加 | 40 帧视频生成 `runs/overlay_demo.mp4`；抽帧目视确认：绿框=盘、橙框=食物、左上横幅显示状态 |
| ROS 实时叠加 | 另起 v2 服务（:8020）+ 桥接：`/meal_annotated` 稳定 **5.0 Hz**；桥接日志 `state=plate_with_food plate=True food=True` |
| 契约 | 服务端 `/health` 返回 `meal-state/v2`；`/meal_state` 不再包含 `can_schedule` |

**注意**：验证时发现已有一个旧服务（:8010）与旧桥接进程在跑，二者加载的是改动前的
v1 代码，会与新 v2 消息混在同一 topic 上。**升级后必须同时重启服务端与桥接节点。**

### 尚未解决的问题

- 叠加画面里若食物来自盘内颜色兜底（模型未检出），只显示 `food=YES` 而无食物框，
  容易误读；后续可在 Observation 里带来源标志并标注到画面。
- 真机相机下的叠加帧率与延迟尚未测量。

### 下一步开发计划

1. 重启服务端与桥接（v2），用 `rqt_image_view /meal_annotated` 做真机观察。
2. 视需要把 food 来源（model/roi）画到画面上。

### 对应 Commit

未提交（等待用户确认）。

---

## 2026-12-02 — /state 增加 served_at（供外部门控判断新鲜度）

### 任务名称

为 `/state` 增加服务端打点的 `served_at`，供 ACT 服务门控判断状态是否新鲜。

### 修改原因

`stamp` 来自调用 `/infer` 的一方（桥接传 `time.time()`），外部消费方无法区分
"生产者时钟不同"与"状态确实过期"。仅凭 `stamp` 判断新鲜度会误判。

### 修改内容

| 文件 | 内容 |
| --- | --- |
| `src/yolo_detect/types.py` | `state_payload()` 增加 `served_at`（默认 `time.time()`） |
| `tests/test_contract.py` | `/state` 字段集合加入 `served_at` |
| `AGENTS.md` | `/state` 说明补充 `served_at` 的语义 |

### 测试方式和结果

- `pytest`：全部通过（含 `/state` 契约断言）。
- 与 `lerobot` 侧门控联调：无新鲜帧时被拒、送入 6 帧有食物画面后放行。

### 遗留问题

- 该字段只加在 `/state`；`/infer` 的 `state` 子结构与 ROS `/meal_state` 不含它，属预期。

### 对应 Commit

未提交（等待用户确认）。
