# 本机环境审计（2026-07-21）

> 后续状态：用户释放空间后根盘一度有约 44 GB 可用；N1.7 官方环境、base checkpoint 和 Cosmos backbone 已全部缓存并完成实际推理，当前约余 15 GB。下文的 11 GB 是首次审计时的历史快照。

## 可用部分

| 项目 | 结果 |
|---|---|
| OS | Ubuntu 24.04.4，kernel 6.14 |
| GPU | NVIDIA GeForce RTX 5090 D v2，compute capability 12.0 |
| 显存 | `24455 MiB`，不是按型号宣传值推测的 32 GB |
| Driver | 580.95.05 |
| Host CUDA | 13.0 / nvcc 13.0.88 |
| GR00T wheel runtime | 官方 PyTorch 2.9 cu128，独立 uv Python 3.12 |
| FFmpeg | 6.1.1，满足 torchcodec 4–7 要求 |
| Isaac Sim | 5.1.0.0 / Kit 107.3.3 |
| Isaac Lab | 2.3.2，现有 conda Python 3.11 环境 |
| ROS | Jazzy |
| Isaac ROS | 4.5-0 |

Host CUDA 13 不等于必须把 GR00T 改成 cu130。推理优先使用官方锁定的 cu128 wheels 和当前驱动，避免污染 Isaac Lab 环境。若后续编译 DeepSpeed/TensorRT 自定义扩展，再单独处理 host toolkit 一致性。

## 当前阻塞

### 磁盘

根分区约 295 GB，在源码、demo 和 Isaac Lab 回放缓存落盘后只剩约 11 GB。官方 GR00T 源码和 demo 约 1.7 GB。本工作区没有擅自删除以下用户数据：

- Docker 可回收数据约 5.4 GB
- `~/.cache` 约 11 GB，其中 Omniverse cache 约 7.8 GB
- 多个现有 conda/Isaac 环境

磁盘上另有未挂载 ext4/NTFS 分区，但没有在不确认内容的情况下挂载或写入。建议由用户选定一个已知的大容量位置，把 `.env` 中 `HF_HOME`、`UV_CACHE_DIR`、`UV_PROJECT_ENVIRONMENT`、`GR00T_OUTPUT_DIR` 一起迁移过去。

### Hugging Face

当前无 token。必须完成：

1. 登录 Hugging Face。
2. 在 <https://huggingface.co/nvidia/Cosmos-Reason2-2B> 接受访问条款。
3. 在工作区运行 `make hf-login`，让 token 写入 `.env` 指定的 `HF_HOME`。

`make preflight` 会用 dry-run 检查实际 gated access，不只检查 token 是否存在。

### Docker GPU

Docker 29.1.3 可用，但未安装 NVIDIA Container Toolkit，没有 `nvidia` runtime/CDI。裸机 uv 路线不依赖 Docker；Isaac ROS dev container、GR00T Docker 和 G1 官方 workflow 会因此无法使用 GPU。

安装 toolkit 会修改系统包和 Docker daemon，且当前磁盘不足，所以没有在本轮自动执行。

### 内存与 swap

物理内存约 30 GiB，审计时 swap 8 GiB 几乎用满。运行大模型前应关闭不必要的 Isaac Sim/浏览器/训练进程，并观察 RAM、swap 和 VRAM，避免模型加载阶段被系统换页拖死。

## 可重复检查

```bash
cd /home/lbz/workspace/isaac_ros_Groot
make audit
make preflight
```
