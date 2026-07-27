# GR00T N1.7 服务器复现与 ARX-R5 后续计划

这份文档同时区分原 5090 参考机的历史结果和当前训练服务器的真实状态。仓库只保存脚本、配置和结果说明；官方源码、数据集、模型权重、虚拟环境和运行输出都不会提交到 GitHub。

## 0. 状态边界

当前服务器已完成：6×96 GB Blackwell GPU 与大盘路径确认、官方 N1.7 GA 源码固定、Python 3.12/Torch 2.9 环境与固定 flash-attn wheel、CUDA/Blackwell capability 12.0/DROID AV1 runtime 校验、5 组官方 demo/54 个 LFS 对象完整性校验、无权重 ReplayPolicy server/client smoke、base/Cosmos 固定 cache 的完整哈希和纯离线模型/processor/CPU 权重加载验证，以及 ARX 6+1 双相机的转换/验证/统计/微调入口。

当前服务器尚未完成：GPU 上的 DROID open-loop 和两步微调 smoke、ARX 示教数据、`NEW_EMBODIMENT` 微调 checkpoint、ARX ROS adapter、Isaac Sim 闭环和真实机试验。2026-07-24 复核时所有 GPU 都有其他用户的活跃任务，因此未抢卡运行前两项。

## 1. 已验证参考结果（5090，2026-07-21）

本节来自原 5090 环境，仅用于判断迁移后的结果是否合理；不能据此声称当前服务器已经跑过模型。

### N1.7 官方基线

- NVIDIA `Isaac-GR00T` 固定在 N1.7 GA 提交：`9c7e746b2cd37a810070a98ef41d290a07e806c2`。
- 官方 Python 3.12、PyTorch 2.9.0 + CUDA 12.8、flash-attn、torchcodec 环境在 5090 上通过 CUDA/AV1 视频解码检查。
- `nvidia/GR00T-N1.7-3B` 和受限的 `nvidia/Cosmos-Reason2-2B` 曾在 5090 上成功下载并使用。
- 官方 DROID 开环推理已经跑通：
  - `make open-loop`
  - 生成 `$GR00T_OUTPUT_DIR/droid-base/traj_1.jpeg`、`traj_2.jpeg`
  - 5090 参考结果：平均 MSE `0.020047`、MAE `0.076498`，稳态约 `0.25 s/次`。
- `make replay-smoke` 已验证 GR00T 的 PolicyServer/Client 消息链路，后端是无权重的 `ReplayPolicy`。

这里的“开环”很重要：脚本读取 DROID 录制的视频和状态，让模型预测动作，再和数据集中原本的 action 画曲线比较；它不会连接 ARX，也不会移动任何机器人。

### Isaac Lab Mimic

- 已下载并回放 Isaac Lab 官方 Franka cube-stack 的 10 条示教。
- `make isaaclab-mimic-smoke` 是独立的 Isaac Lab 教程，用来理解示教数据和数据扩增；它不是运行 N1.7 的必需步骤。
- Mimic 的作用是从少量可用示教生成更多轨迹变体，不能自动把 Franka 的动作接口变成 ARX 的接口。

### ARX-R5 设计已确定的接口

已有的外部工程仍在本机原目录中，不在本仓库内：

- MoveIt/cuMotion：`/home/lbz/workspace/isaac_ros_source/isaac_ros_manipulation/arx-r5-moveit`
- Isaac Sim：`/home/lbz/workspace/isaac_ros_source/arx-r5-isaac-sim`

这些路径仅是本机示例；服务器不会从本仓库获得 ARX 工程，需要从你自己的远程/备份单独准备，并在环境变量和脚本中改成服务器实际路径。

第一版建议使用关节空间 `NEW_EMBODIMENT`：

| 内容 | 约定 |
|---|---|
| 手臂 state/action | `joint1..joint6`，单位 rad |
| 主动夹爪 state/action | `joint7`，单位 m，约 `[0, 0.044]` |
| mimic 关节 | `joint8`，不进入数据和模型输入 |
| 相机 | `front` + `wrist` |
| action horizon | 16 点 |
| 语言 | 每个 episode 的任务描述 |

`configs/arx_r5/` 中已有 modality 和统计配置模板。数据文件保存绝对 state/action；使用官方微调流程时，relative action 由 processor 负责转换和还原。DROID 的 `XDOF` 双臂/三视角契约不能直接发给单臂 ARX。

## 2. 服务器需要准备什么

建议把下面四类目录放在同一个有余量的大盘上：

- GR00T 官方源码：约数 GB
- uv 虚拟环境和缓存：约 15 GB
- Hugging Face 权重缓存：首次约 12 GB（N1.7 base + Cosmos）
- demo/输出/临时文件：至少再留 5–10 GB

第一次安装建议至少预留 30–50 GB；如果要安装 LIBERO、SimplerEnv 或做微调，需要更多空间。推理建议 GPU 至少 16 GB 显存；官方完整微调建议 40 GB 以上显存。当前服务器的 6 张 RTX PRO 6000 Blackwell 每张约 96 GB，显存满足要求；所有大型工件必须放到尚余约 1.1 TiB 的 `/data2`，不要写入只剩约 25 GB 的系统盘。

主机还需要：

- NVIDIA 驱动和可用的 `nvidia-smi`
- `git`、`git-lfs`、`ffmpeg`（4–7）
- `uv`
- Hugging Face CLI（命令名 `hf`）

服务器不需要先安装 Isaac Sim/Isaac Lab 就能跑 N1.7 DROID 开环推理。只有做 ARX 仿真、Isaac Lab Mimic 或 SimplerEnv 时才需要相应仿真环境。

## 3. 服务器复现与收尾

### 3.1 获取本仓库并设置大盘路径

```bash
git clone https://github.com/wee733/Arx_GROOT.git /home/buaalibozhao/Arx_GROOT
cd /home/buaalibozhao/Arx_GROOT
git lfs install
cp .env.example .env
```

当前服务器工作区已经存在；上面命令只适用于新 clone。编辑 `.env`，把以下变量统一放到 `/data2`：

```bash
GR00T_ARTIFACT_ROOT=/data2/buaalibozhao/gr00t-n1.7
GR00T_DIR=${GR00T_ARTIFACT_ROOT}/Isaac-GR00T
HF_HOME=${GR00T_ARTIFACT_ROOT}/huggingface
UV_CACHE_DIR=${GR00T_ARTIFACT_ROOT}/uv-cache
UV_PROJECT_ENVIRONMENT=${GR00T_ARTIFACT_ROOT}/venv
UV_PYTHON_INSTALL_DIR=${GR00T_ARTIFACT_ROOT}/uv-python
UV_TOOL_DIR=${GR00T_ARTIFACT_ROOT}/tools/uv-tools
UV_TOOL_BIN_DIR=${GR00T_ARTIFACT_ROOT}/tools/bin
GR00T_WHEELHOUSE=${GR00T_ARTIFACT_ROOT}/wheelhouse
GR00T_FFMPEG_ROOT=${GR00T_ARTIFACT_ROOT}/tools/ffmpeg-env
GR00T_OUTPUT_DIR=${GR00T_ARTIFACT_ROOT}/outputs
ARX_DATA_ROOT=${GR00T_ARTIFACT_ROOT}/datasets
ARX_CHECKPOINT_ROOT=${GR00T_ARTIFACT_ROOT}/checkpoints
```

不要把 `.env` 提交到 GitHub；其中可能包含个人路径或 Hugging Face 配置。

### 3.2 安装主机工具

以 Ubuntu 为例（如果服务器已有这些工具可跳过）：

```bash
sudo apt update
sudo apt install -y git git-lfs ffmpeg
git lfs install
curl -LsSf https://astral.sh/uv/install.sh | sh
uv tool install huggingface_hub
```

安装后重新打开终端，确认 `uv`、`hf` 在 `PATH` 中。

### 3.3 准备 Hugging Face 模型

当前服务器不能稳定访问 `huggingface.co`，优先在 5090 接受模型条款并下载固定 revisions，再按 [无代理服务器的离线工件传输](offline_artifact_transfer.md) rsync 两份完整 cache。复制后执行：

```bash
cd /home/buaalibozhao/Arx_GROOT
make verify-model-cache
```

校验通过后再在 `.env` 设置 `GR00T_OFFLINE=1`。当前服务器已经完成两份 cache 搬运、严格离线解析和完整 CPU 权重加载验证；本段保留为新服务器重建步骤。

如果以后服务器能稳定联网，也可以使用在线分支：

先在浏览器打开并接受受限模型条款：

<https://huggingface.co/nvidia/Cosmos-Reason2-2B>

接受条款后在服务器执行：

```bash
make hf-login
```

交互式输入 Hugging Face token。脚本最后会自动检查 gated access；如果出现“login 成功但 gated access 未激活”，说明网页条款还没有接受，或 token 没有访问权限。token 只保存在服务器的 HF 缓存中，不能写入仓库、命令行历史或传输包。

### 3.4 检查、安装和运行

按以下顺序执行：

```bash
make preflight
make setup
make verify-runtime
make verify-data
make verify-model-cache
make replay-smoke
make open-loop
```

各步骤含义：

1. `preflight`：检查 GPU、磁盘、工具、HF 权限和缓存状态。
2. `setup`：克隆/固定官方 GA commit、拉取必要 demo LFS，并创建锁定的 Python 3.12 环境；重复执行是幂等的。
3. `verify-runtime`：检查核心 imports、CUDA 可见性、flash-attn 和官方 AV1 解码。
4. `verify-data`：检查官方 demo 的 LFS、Parquet 和视频完整性。
5. `verify-model-cache`：校验固定 base/Cosmos snapshots 和主要权重 SHA-256。
6. `replay-smoke`：不加载模型权重，只验证 server/client 协议。
7. `open-loop`：加载 N1.7 base 和 Cosmos，运行官方 DROID 开环评测。

模型 cache 未传入前，`preflight` 会报告 HF 失败，`verify-model-cache` 和 `open-loop` 也会失败；应先完成离线传输，而不是反复等待网络超时。当前服务器已完成该步骤。

成功后主要看：

```text
$GR00T_OUTPUT_DIR/droid-base/traj_1.jpeg
$GR00T_OUTPUT_DIR/droid-base/traj_2.jpeg
```

不同 GPU、驱动和缓存状态下耗时与误差会变化；不要把本机的 MSE/MAE 当成必须完全一致的单元测试。只要没有 OOM/解码错误并生成曲线，就说明官方基线跑通了。

### 3.5 可选：单独运行 PolicyServer

需要观察服务接口时开两个终端：

```bash
# 终端 1
make server

# 终端 2
make client
```

默认监听 `127.0.0.1:5555`。这是未做认证的开发接口，不要直接暴露到公网；跨机器访问时要在防火墙、SSH 隧道或内网隔离后再修改 `GR00T_HOST`。

### 3.6 可选：Isaac Lab Mimic 回放

这一步不是 N1.7 DROID 基线的前置条件。服务器需要另行准备 Isaac Sim/Isaac Lab、可用的 GUI `DISPLAY` 和 conda 环境，然后设置：

```bash
export ISAACLAB_DIR=/path/to/IsaacLab
export ISAACLAB_CONDA_ENV=isaaclab
export CONDA_SH=/path/to/miniforge3/etc/profile.d/conda.sh
make isaaclab-mimic-smoke
```

脚本现在不再固定使用本机的 `/home/lbz` conda 路径；如果 `conda` 已在 `PATH` 中，也可以省略 `CONDA_SH`。

## 4. 服务器上暂时不要做的事情

- 不要把 `Isaac-GR00T/`、`datasets/`、`outputs/`、`checkpoints/`、`.venv/` 或 Hugging Face 缓存 `git add` 到本仓库。
- 不要在磁盘余量不足时连续执行 `make setup-libero`、`make setup-simplerenv`；它们会创建额外环境和下载 checkpoint。
- 不要把 DROID/XDOF 预测 action 直接发送给 ARX 控制器。它的输入输出契约不是 ARX 的 6+1 单臂契约。
- 不要在没有 watchdog、限位、速度/加速度检查和急停的情况下连接真实机械臂。

## 5. ARX-R5 后续开发路线

建议在服务器上按下面顺序推进，而不是一开始就接真实机：

### 阶段 A：准备 ARX 仿真任务

在现有 `arx-r5-isaac-sim` 中补齐：

1. `front` 和 `wrist` 两路 RGB 相机，并固定训练时的分辨率、外参、裁剪和 RGB/BGR 转换。
2. 桌面、目标物体、初始 reset 和成功判定。
3. 能按 episode 导出图像、`joint1..joint7` state、命令目标 action 和语言指令。

现有 cuMotion/MoveIt 可以继续用于复位、IK、碰撞检查和脚本示教；它们不会自动成为 GR00T 的在线安全层。

### 阶段 B：生成和检查数据

不一定要手工拿示教器采集。第一版可以让 cuMotion 或 scripted planner 在 Isaac Sim 中完成任务并录制轨迹，再按需要用 Mimic 做扩增。

数据必须明确：

- state 按 `/joint_states` 的 joint name 取值，不能依赖数组顺序。
- action 记录“命令目标”，不能把反馈 state 复制成 action。
- 手臂用 rad，主动夹爪用 m；`joint8` 不进入 state/action。
- front/wrist、state、action 使用统一时间基准；语言映射到 task/episode。

转换为 LeRobot-v2 数据后运行：

```bash
make arx-stats DATASET=/path/to/arx_lerobot_dataset
make validate-arx DATASET=/path/to/arx_lerobot_dataset
```

### 阶段 C：微调 `NEW_EMBODIMENT`

使用 `configs/arx_r5/` 模板注册 6 轴手臂 + 1 维夹爪、两路相机、16 步 action horizon，然后参考官方 `finetune_new_embodiment.md` 在有足够显存的服务器上微调。推荐至少 40 GB 显存并单独监控磁盘、RAM 和 VRAM；24 GB 卡只作为推理/数据检查设备。

服务器工作区已提供封装入口。单卡示例：

```bash
CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1 \
  MAX_STEPS=10000 GLOBAL_BATCH_SIZE=32 \
  make finetune-arx DATASET=/path/to/arx_lerobot_dataset
```

多卡时 `CUDA_VISIBLE_DEVICES` 中的设备数必须等于 `NUM_GPUS`，且
`GLOBAL_BATCH_SIZE` 必须能被 `NUM_GPUS` 整除。默认 checkpoint 写入
`$ARX_CHECKPOINT_ROOT/arx-r5`；用 `OUTPUT_DIR` 为不同实验指定独立目录。
脚本默认关闭 W&B，设置 `USE_WANDB=1` 后启用。已有目录不会被覆盖；从最近的
`checkpoint-*` 恢复时设置 `RESUME=1 OUTPUT_DIR=/path/to/run`。

微调完成后，先确认 checkpoint 内的 `processor_config.json` 和 statistics 真的是 ARX 的两路相机、6+1 state/action、16 步配置，再启动 server。修改本仓库的模板不会自动改变已经训练好的 checkpoint。

### 阶段 D：仿真闭环，再到真实机

1. 只读 adapter：先组装 observation，记录 policy 输出但不执行。
2. ReplayPolicy：验证 ROS/图像/state 到 ZMQ 的字段和形状。
3. ARX Isaac Sim 小幅关节空间闭环，加入限位、增量、速度、加速度和 freshness watchdog。
4. 验证 reset、成功率和失败恢复。
5. 真机 dry-run，确认硬件 controller 没有被误使能。
6. 低速、小工作空间、急停在手边的受控试验。

watchdog 触发时必须主动 cancel 已提交的 trajectory goal，而不只是停止发送新目标；真实机还需要夹爪行程、超时、接触力/电流和人工 re-arm 机制。

## 6. 本仓库文件说明

```text
README.md                         总览和入口
docs/server_reproduction.md      本文：服务器复现与 ARX 路线
docs/arx_n1_7_data_handoff.md    5090 采集、raw-v1 交付、服务器转换与开训命令
docs/offline_artifact_transfer.md 无代理服务器的 wheel/model cache 传输
docs/official_workflows.md       NVIDIA 官方命令和组件说明
docs/n1_7_run_2026-07-21.md      本机 N1.7 基线结果
docs/arx_r5_integration.md       ARX 数据/控制/安全契约
docs/isaaclab_mimic.md           Mimic 可选样例结果
configs/arx_r5/                  ARX modality 配置模板
scripts/                         可重复执行的检查、安装和运行 wrapper
```

如果服务器重跑时遇到问题，先保存以下信息再定位：

```bash
make audit
nvidia-smi
df -h
git -C "$GR00T_DIR" rev-parse HEAD
```

目标是先在服务器稳定复现官方开环基线，再开始 ARX 数据和微调；这两件事是不同阶段，不要把“曲线预测成功”误认为“机器人已经被控制”。
