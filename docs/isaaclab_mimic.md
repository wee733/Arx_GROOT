# Isaac Lab Mimic 官方样例

为了先跑一条不依赖 GR00T 权重、又与机械臂模仿学习直接相关的 NVIDIA 官方流程，本工作区下载了 Isaac Lab 2.3.2 教程的 Franka cube-stack 数据。

## 数据

- 官方 URL：<https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/IsaacLab/Mimic/franka_stack_datasets/dataset.hdf5>
- 本地文件：`datasets/isaaclab_mimic/franka_stack_10_demos.hdf5`
- 大小：3,128,784 bytes
- SHA-256：`e0954647328801b091b81604915acd4eff2093b2b26ff0b05753c8f85fbb61b3`
- episodes：10

## 已执行结果

使用本机 Isaac Sim 5.1.0 + Isaac Lab 2.3.2，成功加载 `Isaac-Stack-Cube-Franka-IK-Rel-v0`，场景识别出 6D arm action + 1D gripper action，并完成 episode 0 的 GUI 回放后正常关闭，无 Python traceback。

本次回放日志：[replay_episode_0.log](../outputs/isaaclab-mimic/replay_episode_0.log)（包含 `Finished replaying 1 episode.`）。

官方 `replay_demos.py` 在当前版本的 headless experience 中仍会无条件创建 `Se3Keyboard`，导致 `omni.appwindow` 不存在。因此工作区脚本按官方教程默认方式使用可用的 `DISPLAY=:1` GUI 模式，并在日志中额外检查 traceback。

复现：

```bash
cd /home/lbz/workspace/isaac_ros_Groot
make isaaclab-mimic-smoke
```

完整官方教程：<https://isaac-sim.github.io/IsaacLab/v2.3.2/source/overview/imitation-learning/teleop_imitation.html>

下一步可按教程依次执行：自动标注、Mimic 扩增、小规模生成、安装 robomimic、BC 训练和 play。该阶段会显著增加磁盘占用；当前优先完成 N1.7 base 推理，暂未继续扩增与 BC 训练。
