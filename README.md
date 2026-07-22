# Isaac GR00T N1.7 + ARX-R5 入门工作区

> 服务器迁移入口：请先阅读 [服务器复现与 ARX 后续计划](docs/server_reproduction.md)，按其中的顺序在大盘服务器上重新下载并运行。

这个工作区把 NVIDIA 当前的 GR00T N1.7 GA 教程固定成一套可重复执行的本机流程，并把后续 ARX-R5 接入所需的数据与控制接口单独定义出来。

## 当前状态（2026-07-21）

已完成：

- 官方仓库固定到 N1.7 GA 提交 `9c7e746b2cd37a810070a98ef41d290a07e806c2`。旧的 `n1.7-release` 是 Early Access，没有混用。
- 官方子模块、DROID / LIBERO / SimplerEnv / SO100 demo 数据已下载并通过 LFS、Parquet、视频完整性检查。
- 本机 RTX 5090 D v2 实测为 `24455 MiB` VRAM，满足官方 16 GB 推理门槛；不满足官方建议的 40 GB+ 微调门槛。
- Isaac Sim 5.1.0、Isaac Lab 2.3.2、Isaac ROS 4.5/Jazzy 和现有 ARX cuMotion 工程已审计。
- Isaac Lab 官方 Franka Mimic 10 条示教（3.1 MB）已下载，GUI 模式成功完成第 0 条回放且无异常。
- 官方 Python 3.12 / PyTorch 2.9 cu128 环境已安装，CUDA、flash-attn、torchcodec 与 DROID AV1 实解全部通过。
- `nvidia/GR00T-N1.7-3B` 与受限 Cosmos backbone 均已完整缓存；实际 N1.7 DROID 开环推理已通过，平均 MSE `0.020047`、MAE `0.076498`、稳态约 `0.2580 s/次`。
- 已生成 ARX-R5 `NEW_EMBODIMENT` 的 6 轴手臂 + 1 维夹爪配置模板、数据验证器和安全接入设计。

完整的首次 N1.7 基线已经跑通。环境、base 和 Cosmos 缓存落盘后约余 15 GB，因此暂不继续下载额外的 DROID/LIBERO/SimplerEnv checkpoint，避免再次逼近磁盘上限。完整结果见 [N1.7 运行报告](docs/n1_7_run_2026-07-21.md)。

## 最短运行路径

当前默认目录已有足够空间；如以后继续下载多个 benchmark checkpoint，再考虑把缓存迁到大盘。

```bash
cd /home/lbz/workspace/isaac_ros_Groot
cp .env.example .env  # 可选；当前默认路径可直接使用
```

复现已经通过的基线：

```bash
make preflight
make setup        # 已完成；重复执行是幂等的
make verify-data
make replay-smoke # 已通过
make open-loop
```

这五步分别完成：环境检查、官方 Python 3.12/Torch 2.9 环境、官方 demo 完整性检查、无权重 server/client 检查、N1.7 base + DROID 官方开环推理。

若要看策略服务接口：

```bash
# Terminal 1
make server

# Terminal 2
make client
```

## 应该怎样理解这几个 NVIDIA 组件

```text
Isaac Sim / Isaac Lab       任务环境、示教采集、Mimic 数据扩增
            │
            ▼
GR00T LeRobot-v2 数据       RGB + state + action + language
            │
            ▼
GR00T N1.7                  从视觉/语言预测动作 chunk
            │
            ▼
ARX ROS adapter             关节顺序、单位、限位、watchdog、控制器调用
            │
            ├── Isaac Sim TopicBasedSystem（先验证）
            └── ARX 实机 ros2_control（安全门控后）

cuMotion / MoveIt           独立承担规划、IK、碰撞和约束，不会自动变成 GR00T embodiment
```

GR00T 不是 cuMotion 的替代品，也不会读取 MoveIt/XRDF 后自动理解 ARX。base checkpoint 的 `XDOF` tag 是三视角、双臂/双夹爪数据契约，不能把输出直接发送给单臂 ARX 实机。可靠路线是用 ARX 自己的示教数据微调 `NEW_EMBODIMENT`。

## 推荐的学习顺序

1. `make open-loop`：DROID 数据上的官方 N1.7 base 推理。
2. SimplerEnv-Fractal：Google Robot 的官方 finetuned checkpoint 闭环仿真。
3. `make isaaclab-mimic-smoke`：复用本机 Isaac Lab，理解示教、Mimic 扩增和 BC 数据链路。
4. SO100 `NEW_EMBODIMENT` 教程：理解自定义机械臂格式，暂不在 24 GB 显存上承诺微调。
5. 给现有 ARX Isaac Sim 场景增加 front/wrist RGB、任务物体、reset 和成功判定。
6. 采集 ARX 仿真/实机数据，离线验证后再接 PolicyServer；最后才做受控实机试验。

详细命令见：

- [服务器复现与 ARX 后续计划](docs/server_reproduction.md)
- [官方基线说明](docs/official_workflows.md)
- [本机环境审计](docs/environment_audit.md)
- [ARX-R5 接入设计](docs/arx_r5_integration.md)
- [Isaac Lab Mimic 结果](docs/isaaclab_mimic.md)

## 目录

```text
Isaac-GR00T/                 NVIDIA 官方源码，固定 GA commit，不在其中做 ARX 修改
configs/arx_r5/              ARX NEW_EMBODIMENT 模板
datasets/isaaclab_mimic/     NVIDIA/Isaac Lab 官方小型 Franka 数据
docs/                        教程、审计和接入说明
scripts/                     可重复执行的检查、安装、推理与验证脚本
```

运行 `make help` 可查看所有入口。

手工复制官方仓库里的 `uv run` 命令到新终端时，必须先导出根目录 `.env`；优先使用本工作区的 `make`/`scripts` wrapper，因为 `uv` 本身不会自动读取父目录配置。
