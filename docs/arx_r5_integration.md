# ARX-R5 接入 GR00T N1.7 的设计

## 结论

现有 cuMotion/MoveIt 适配可以保留，用于示教、复位和独立规划，但它不会自动生成 GR00T embodiment，也不会默认检查直接发送给 controller 的 VLA action chunk。若要把它变成在线安全层，必须另做逐目标规划/碰撞查询或工作空间投影。首版应采用 `NEW_EMBODIMENT`，动作空间为 6 个主动手臂关节 + 1 个主动夹爪标量。

不要把 base 模型的 `XDOF` tag 直连实机。当前 base checkpoint 中该 tag 的实际契约是双臂、三视角（每视角取 `t-30` 和 `t`，共 6 张图）、左右 EEF、左右关节和双夹爪；伪造缺失输入会严重分布外。

## 已有仓库

- MoveIt/cuMotion：`/home/lbz/workspace/isaac_ros_source/isaac_ros_manipulation/arx-r5-moveit`
- Isaac Sim：`/home/lbz/workspace/isaac_ros_source/arx-r5-isaac-sim`

两个仓库审计时均为 clean。后者已用 TopicBasedSystem 打通：

```text
Isaac Sim /isaac_joint_states
        → ros2_control
        → /joint_states
        → /manipulator_controller/follow_joint_trajectory
        → /isaac_joint_commands
        → Isaac Sim
```

因此后续 ROS adapter 可以先仿真、再切实机，而 policy 数据契约不变。

## 关节与控制真值

| 项 | 契约 |
|---|---|
| Arm | `joint1..joint6`，严格按名称重排 |
| Gripper active | `joint7`，prismatic，0–0.044 m |
| Gripper mimic | `joint8`，mimic joint7，不进入 state/action |
| Arm action | `/manipulator_controller/follow_joint_trajectory`，6 轴 FJT |
| Gripper action | `/gripper_controller/gripper_cmd`，position 单位 m |
| Real state | `/joint_states`；必须按 name 取 `joint1..joint7`，忽略 mimic `joint8`；底层 `/arm_status` |
| Real vendor command | `/arm_cmd`，首版 adapter 不应绕过 ros2_control 直接发布 |

手臂限位来自当前 URDF：

```text
joint1 [-3.14,  2.60] rad
joint2 [-0.01,  3.00] rad
joint3 [ 0.00,  3.14] rad
joint4 [-1.30,  1.30] rad
joint5 [-1.57,  1.57] rad
joint6 [-2.10,  2.10] rad
joint7 [ 0.00,  0.044] m
```

不要使用仓库根部旧 `R5a.urdf` 作为真值；应使用 robot description 包内的 xacro/cumotion URDF。

## GR00T 数据契约

模板已写入：

- [arx_r5_config.py](../configs/arx_r5/arx_r5_config.py)
- [modality.json](../configs/arx_r5/modality.json)

拼接向量统一为：

```text
observation.state = [joint1, joint2, joint3, joint4, joint5, joint6, gripper]
action            = [joint1, joint2, joint3, joint4, joint5, joint6, gripper]
```

建议第一版直接使用 SI 单位：手臂 rad，夹爪主动单指关节 `joint7` 的位移 m `[0, 0.044]`（0 闭、0.044 开），不是总夹口宽度；真机前仍需实测开闭极性与行程。如果改为开合比例 `[0,1]`，仿真、实机、统计、adapter 和数据集必须全链一致，不能混入厂商的 `[0,5]` 标度。

数据 parquet 中保存绝对 state 和绝对 command target。使用官方 `launch_finetune.py`（会启用 `use_relative_action=True`）生成的 checkpoint 时，手臂 `RELATIVE` 由 processor 内部转换，Policy API 返回给 adapter 时已经解码回绝对关节目标；16 个点都锚定到本次 observation state，adapter 不得二次积分。实际返回是两个 dict entry：`single_arm (B,16,6)` 和 `gripper (B,16,1)` 的 `float32`，adapter 要先核对 batch/horizon，再取 batch 0，不能假设收到一个 7D ndarray。

`arx_r5_config.py` 只在 stats/finetune 阶段注册配置。模型部署会读取 checkpoint 内保存的 `processor_config.json` 与 statistics，`run_gr00t_server.py --modality-config-path` 对 model 分支不生效；修改源码模板不会改变旧 checkpoint。启动 ARX server 时应打印并断言 checkpoint 的两路相机、6+1 state/action、16 步、RELATIVE/ABSOLUTE 以及统计形状，尤其确认 `use_relative_action=True`。

相机与在线输入：

```text
video.front:  (1, 1, H, W, 3), uint8 RGB
video.wrist:  (1, 1, H, W, 3), uint8 RGB
state.single_arm: (1, 1, 6), float32 rad
state.gripper:    (1, 1, 1), float32 m
language.annotation.human.task_description: [[instruction]]
```

ROS Image 必须按 `encoding` 转换：`bgr8`/BGRA 转一次 RGB，`rgb8` 不得再次翻转；送入 policy 前保证 HWC、3 channel、`uint8`、0–255、连续数组，并让每个视角的构图/裁剪方向与训练数据一致。当前 ARX Sim 仓库没有 RGB sensor、任务物体、episode reset 或成功判定，这是仿真接入的首要开发项。

## 数据采集

第一版建议 30 Hz、16 步 horizon，约覆盖 0.53 秒。必须记录“命令目标”，不能把反馈简单复制为 action：

- 仿真：`/isaac_joint_commands` 是事件式输出，按 name 取 `joint1..joint7`，用 hold-last 重采样到统一 30 Hz 数据时钟
- 实机：预先选定且只记录一种 action 真值（policy interface target、controller desired 或 rate-limited vendor command）；不得把三种来源混到同一数据集
- state：按时间戳对齐 `/joint_states`
- video：front + wrist 固定外参、相同采样时钟
- language：每 episode 的任务文本映射到 `task_index`

改变 action horizon 后要重新计算 `stats.json` / `relative_stats.json`。

初次生成数据或修改 horizon 后执行：

```bash
cd /home/lbz/workspace/isaac_ros_Groot
make arx-stats DATASET=/path/to/arx_lerobot_dataset
```

数据生成后运行：

```bash
make validate-arx DATASET=/path/to/arx_lerobot_dataset
```

## 控制与安全边界

真实硬件 plugin/controller active 且收到 fresh `/arm_status` 后，会持续以 mode 5 发布 position command；即使 VLA adapter 是 dry-run，机械臂也会进入位置控制并 hold，而 vendor 构造阶段是否还有使能/回零行为需要实机确认。因此真正“只读 dry-run”必须不启动硬件 command plugin，或让相关 controller 保持 inactive。进入闭环后，GR00T adapter 必须至少具备：

- 默认 dry-run，显式 arm/deadman gate
- 相机和 joint state freshness watchdog
- NaN/Inf、URDF limit、单步增量、速度和加速度检查
- watchdog/fault 主动 cancel 当前 action goal，而不只是停止提交新目标
- 仿真与实机 profile 明确分开
- 先低速、小工作空间、人在急停旁验证

“停止提交”不足以停止 JTC 已接受的多点 trajectory。watchdog fault 必须主动 cancel 当前 arm FJT 和 gripper goal、确认 cancel/abort，再进入明确的安全态（例如 hold 当前实测位置或经验证的保护模式）；故障需 latch 到人工 re-arm，并为 cancel 超时保留硬急停路径。

夹爪还需独立做开合范围、速度、接触电流/力与超时释放策略。当前 position-only controller、`max_effort: 0.0` 和 `allow_stalling` 不能证明具备防夹/夹持力限制。

当前 arm FJT 与 gripper action 是两个控制器，严格 30 Hz 同步并不天然保证。数据的 delta indices 是 0..15；提交给 controller 时，16 个点应使用严格递增且大于零的 `time_from_start`（建议 `(i+1)/30`，即约 0.033…0.533 s），并明确 execution stride、何时 preempt/cancel；不能每 33 ms 新建一个完整 FJT goal 并期待天然连续。首版可以发送短 arm trajectory，并只在夹爪目标明显变化时发 gripper goal。若后续需要严格同步，建议新增互斥启用的 VLA 7-joint trajectory controller，不要与现有控制器同时 claim interface。

当前 YAML/硬件层不能替代 adapter 安全检查：没有已验证的在线碰撞过滤，ground 不在 cuMotion world，arm hardware 侧的 rate/lead 限制也不等于完整 URDF position/acceleration/collision enforcement。

## cuMotion 与 TCP 风险

当前 XRDF tool 是 `link6`，它不是实测抓取 TCP。现有模型审计还发现：

- vendor 与 cuMotion URDF 在 link6 最大约 7.19 mm FK 偏差
- XRDF collision spheres 最坏约 22.64 mm 未覆盖 mesh vertex
- ground 尚未进入 cuMotion world

因此第一版不要把 vendor `end_pos` 或 link6 直接当作 GR00T EEF。未来若切换相对 EEF action，应先建立并标定 `tool0/grasp_frame`，再由 TF/FK 生成 `xyz + rot6d`。

## 分阶段验收

1. 仿真只读 adapter：组装 observation，记录但不执行 policy action。
2. ReplayPolicy：验证 ROS→ZMQ→action contract。
3. 已微调 checkpoint 的 open-loop：比较预测与示教，不驱动机器人。
4. Isaac Sim 小幅 joint-space 闭环，带 watchdog 和限速。
5. 加任务物体、reset、成功判定、相机随机化。
6. 真实机 dry-run，再做极小范围低速试验。
