# GR00T N1.7 官方基线

## 固定版本

本工作区使用 NVIDIA Isaac-GR00T 当前 N1.7 GA 主干的固定提交：

- 代码：<https://github.com/NVIDIA/Isaac-GR00T/tree/9c7e746b2cd37a810070a98ef41d290a07e806c2>
- Python：3.12
- PyTorch：2.9.0 + CUDA 12.8 wheel
- torchvision：0.24.0
- transformers：4.57.3
- flash-attn：2.8.3
- torchcodec：0.8.0，要求 FFmpeg 4–7

`n1.7-release@23ace64` 是 Early Access（Python 3.10/Torch 2.7）。当前脚本不使用它，也不使用旧参数 `--action-horizon`；GA 参数名是 `--execution-horizon`。

## 模型与许可

官方 N1.7 集合：<https://huggingface.co/collections/nvidia/gr00t-n17>

| 模型 | 机器人/用途 | 推荐阶段 |
|---|---|---|
| `nvidia/GR00T-N1.7-3B` | base，预训练 embodiment zero-shot 或新机器人微调起点 | 第一个开环测试 |
| `nvidia/GR00T-N1.7-DROID` | Franka/DROID 后训练模型 | 与 base 比较 |
| `nvidia/GR00T-N1.7-LIBERO` | Franka Panda / LIBERO | MuJoCo 闭环 |
| `nvidia/GR00T-N1.7-SimplerEnv-Bridge` | WidowX | SimplerEnv 闭环 |
| `nvidia/GR00T-N1.7-SimplerEnv-Fractal` | Google Robot | 最推荐的第二个闭环测试 |

Base 两片 safetensors 约 6.9 GB。所有 checkpoint 都会加载受限的 `nvidia/Cosmos-Reason2-2B`，其权重约 4.9 GB。因此首次权重缓存约 11.8 GB，未计环境和临时文件。

代码为 Apache-2.0；GR00T/Cosmos 权重使用 [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/)。DROID、LIBERO、SimplerEnv 和各数据集有自己的许可。

## 0. 检查与安装

```bash
cd /home/lbz/workspace/isaac_ros_Groot
make preflight
make setup
```

`make setup` 使用官方 `uv.lock`，不会把依赖装进 Isaac Lab 或 ROS 环境。

## 1. 无模型 ReplayPolicy 冒烟测试

```bash
make replay-smoke
```

它启动官方 ZMQ `PolicyServer`，但后端使用 demo 数据的 `ReplayPolicy`。这个步骤验证数据 loader、消息序列化、server/client 和 action horizon，不下载任何模型。

## 2. 官方 DROID 开环推理

```bash
make open-loop
```

对应官方命令：

```bash
uv run python scripts/deployment/standalone_inference_script.py \
  --model-path nvidia/GR00T-N1.7-3B \
  --dataset-path demo_data/droid_sample \
  --embodiment-tag OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT \
  --traj-ids 1 2 \
  --inference-mode pytorch \
  --execution-horizon 8
```

本机实际 VRAM 是约 24 GB，满足官方 16 GB 推理最低值。运行时不要同时打开高显存 Isaac Sim 场景。

## 3. PolicyServer / Client

```bash
# Terminal 1
make server

# Terminal 2
make client
```

真实机器人或 Isaac Sim adapter 使用同一个 ZMQ 协议。生产部署需要额外做 token/网络隔离、超时、动作门控和控制安全，不能直接暴露默认端口。

## 4. SimplerEnv-Fractal 闭环

先保证另有至少约 15 GB 空间，再安装独立仿真环境：

```bash
sudo apt install libegl1-mesa-dev libglu1-mesa
make setup-simplerenv
```

这个仿真 island 固定创建在 `GR00T_DIR/gr00t/eval/sim/...`，所以仅外置 HF/uv/venv/output 仍不够；`GR00T_DIR` 所在文件系统本身也要有至少约 15 GB 余量。空间不足时应把整个官方 clone 移到大盘并在 `.env` 更新 `GR00T_DIR`。

固定 GA 提交的上游 SimplerEnv setup 漏装了 rollout `PolicyClient` 所需的 `msgpack-numpy`。本工作区 wrapper 会在官方 setup 完成后向独立 island 补装 `msgpack==1.1.0` / `msgpack-numpy==0.4.8` 并做 import smoke，不修改 pinned 官方源码。

Terminal 1（wrapper 会读取根目录 `.env`，不会意外重建默认 `.venv`）：

```bash
make simplerenv-server
```

Terminal 2（首次只跑一个环境、一个 episode）：

```bash
make simplerenv-client
```

这里的 SimplerEnv/ManiSkill 是第三方框架；NVIDIA 提供 N1.7 checkpoint、集成代码与验证流程。

## 5. LIBERO

```bash
sudo apt install libegl1-mesa-dev libglu1-mesa
make setup-libero
```

然后按官方 [LIBERO README](../Isaac-GR00T/examples/LIBERO/README.md) 下载 nested checkpoint，并分别启动 server 与 rollout client。官方 setup 脚本会重建自己的 `libero_uv`，还会更新 `~/.libero`，因此没有在通用 setup 中自动运行。

如果手工复制官方 README 中的 `uv run` 到新终端，先导出根目录配置；`uv` 不会自动读取父目录 `.env`：

```bash
cd /home/lbz/workspace/isaac_ros_Groot
set -a
source .env
set +a
cd Isaac-GR00T
# 再执行官方 uv run / hf download 命令
```

## 6. SO100 自定义机器人教程

官方模板位于：

- [SO100 modality config](../Isaac-GR00T/examples/SO100/so100_config.py)
- [新 embodiment 教程](../Isaac-GR00T/getting_started/finetune_new_embodiment.md)
- [数据准备](../Isaac-GR00T/getting_started/data_preparation.md)

它最接近 ARX 的单臂 + 夹爪结构。当前 24 GB VRAM 适合检查数据 loader、少量 forward/open-loop，不适合把官方完整微调当作本机必过项。

## 7. Isaac ROS 官方 GR00T 参考

Isaac ROS 4.5 已提供 Unitree G1 的 N1.7 端到端参考工作流：

- <https://nvidia-isaac-ros.github.io/reference_workflows/isaac_for_physical_ai/index.html>
- <https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_physical_ai>
- <https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_deploy>
- <https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_data_tools>
- `nvidia/GR00T-N1.7-ApplePnP-V1`

现成实现只针对 G1，不是 ARX 插件。可借鉴的部分是 MCAP→LeRobot、LEAPP/ONNX 导出、ROS graph 部署和模型服务分离。
