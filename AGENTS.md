# SuperMimic Project Context & Guidelines

本文件汇集了从本地 ChatGPT 桌面端 `Supermimic` 项目导入的完整项目背景、架构决策、排错沉淀、部署约定与操作红线。完整对话历史归档位于 [`.agents/chatgpt-history/INDEX.md`](./.agents/chatgpt-history/INDEX.md)，需要回溯某项改动或排查细节时可直接查阅对应记录。

---

## 1. 仓库与关联环境

- **当前仓库**：`/home/lkc/supermimic`（远程 `https://github.com/RJW2023/supermimic.git`，上游 `HybridRobotics/supermimic`）。
  - 当前开发分支：`smpl-encoder`（包含本地尚未提交的 PICO 遥操、SONIC MuJoCo 集成、CCI 对齐回放与真机部署代码）；`main` 位于 `c044db8`。
  - 环境管理：`uv` + Python 3.13，Linux 锁文件解析 CUDA 13.0 版 PyTorch。
- **配套同级仓库**：`/home/lkc/mjlab_research`（已验证版本 `dd51a9fcc98791a2f0b018b3c7f71a3eefd5ecdd`）。
- **本机 SONIC 参考与依赖仓库**：`/home/lkc/reprod/SONIC/GR00T-WholeBodyControl`
  - 其 `.venv_teleop` 用于运行 PICO 发布器与 SONIC MuJoCo 仿真进程。
  - Planner Idle 使用其 `decoupled_wbc/sim2mujoco/resources/robots/g1/policy/GR00T-WholeBodyControl-Balance.onnx`。
- **历史早期复现仓库（仅供参考）**：`/home/lkc/supermimic_repro`（`supermimic_vibed` + LAFAN1 40,000 轮社区权重；旧版基于手工 IK 重定向到 G1 motion encoder，与当前原生 SMPL encoder 路线不同）。

---

## 2. 本地权重、数据集与云端集群资源

### 本地 Checkpoints 与测试数据集

- **默认仿真与真机部署双编码器权重（`acp-joint` Dex3 + 840D SMPL / 640D G1 motion）**：
  `checkpoints/acp-joint/logs/SuperMimic-GenCoord-G1/2026-12-08_01-31-42/step_80000`
- **历史单编码器对照权重**：
  - G1 `motion`：`checkpoints/acp-official-g1/logs/SuperMimic-GenCoord-G1/2026-11-20_14-47-20`
  - SMPL `smpl`：`checkpoints/acp-smpl-only/logs/SuperMimic-GenCoord-G1/2026-11-20_14-48-20`
- **本地打包测试数据集**：
  `datasets/bones-seed-cci-smoke`（91 条配对 G1 + SMPL 轨迹、35,823 帧、50 Hz；首条为 `ab_bicycle_002__A361`，常用验证片段为 `body_check_001__A361` 和 `dancing_routine_1_003__A082_M`）。

### SenseCore 集群（CCI / AOSS）

- **SSH 别名**：`sensecore-cci-10058`（见 `~/.ssh/config`，端口 `10058`，通过 `RemoteForward 127.0.0.1:17897 127.0.0.1:7897` 复用本机代理）。
- **集群目录**：
  - 代码与环境：`/mnt/afs/supermimic_ws`（其中 `bin/play_acp_smpl.py` 为本地 `src/supermimic/scripts/play_acp_smpl.py` 的对齐基准）
  - 共享存储：`/mnt/aoss/supermimic/checkpoints`、`/mnt/aoss/supermimic/datasets`
- **AOSS Bucket `260010058`**：`supermimic/checkpoints/{acp-official-g1,acp-smpl-only}`、`supermimic/datasets/bones-seed-cci-smoke`。
- **BONES-SEED 数据核对结论**：论文附录 E 将 142,220 段 G1 动作筛至 129,514 段（未公开逐条 ID）；社区近似清单 129,491 段中，129,484 段可与 NVIDIA 公开的 131,455 个 `bones_seed_smpl` PKL 精确匹配（覆盖率 99.9946%，仅缺 `kneeling_loop_002__A098_M` 及 `neutral_button press_001` 的 `A543/A544/A545` 原版与镜像）。

---

## 3. 核心架构与关键设计约定

### 3.1 编码器输入空间与观测语义

- **SuperMimic 共享控制器架构**：多目标编码器映射至共享潜在空间（32 维），再由共享解码器结合 10 帧机器人本体观测历史输出 29-DOF G1 动作。
  - `motion` encoder（G1）：10 帧 G1 未来运动参考（根位置增量、heading 相对朝向、根线/角速度、29 维关节角与关节速度，73 维/帧）。
  - `smpl` encoder（人体）：10 帧连续 50 Hz 骨盆局部坐标系人体关节点坐标 + 机器人 heading 相对根朝向。**SMPL encoder 直接将人体姿态映射到隐空间，整条 SMPL pipeline 中不会产生 G1 目标关节角**。
- **CCI 对齐回放设置**（`play_acp_smpl.py`、`play.py --pico-endpoint` 与 SONIC Pose 共用）：
  - 物理步长 **5 ms（200 Hz）**，策略控制频率 **50 Hz**，Viser 刷新率 **50 FPS**（`127.0.0.1:8080`）。
  - **关闭**逐帧策略观测扰动，动作噪声默认 **`0`**（可用 `--action-noise` 覆盖）。
  - 世界模型推演窗口为 **32 步（0.64 s）**；驱动 MuJoCo 的 10 帧策略观测历史**跨推演窗口连续保留**（仅在切换片段、Start Here 或回合重置时重建）。
  - 启动时采样一次固定关节编码器偏置，并在关节目标中补偿；每个 5 ms 物理步施加回放力矩限制。

### 3.2 SONIC MuJoCo PICO 遥操作协议与严格约束

1. **三终端拆分结构**（不要合并回双终端，也不要改动已有仿真设置）：
   - 终端 1：SONIC MuJoCo 桌面仿真（`supermimic.utils.sonic_pose_sim`，在 SONIC `.venv_teleop` 中运行；按 `9` 切换悬带）。
   - 终端 2：SuperMimic 控制进程（`supermimic.scripts.deploy_pico`，在 SuperMimic `.venv` 中运行）。
   - 终端 3：PICO 发布与预览进程（`supermimic.scripts.pico_publisher`，在 SONIC `.venv_teleop` 中运行）。
2. **模式与按键状态机（已删除 `VR_3PT`，仅保留 Planner Idle 与 Pose）**：
   - 启动后等待 `Init Done`（3 秒平滑过渡到默认姿态，Dex3 过渡中合拢到中间位置、完成后张开，与 SONIC 一致）。
   - **首次 `A + B + X + Y`**：进入 **Planner Idle**（使用 SONIC `Balance` ONNX 维持腿与腰平衡、双臂自然下垂静止；**禁止**用动作片段首帧替代站姿）。
   - **`A + X`**：在 **Planner Idle** 与 **Pose**（SMPL encoder）间切换。可提前按 `A + X` 请求 Pose，按 `9` 解除悬带后待双脚落稳自动切入；Planner → Pose 采用 **0.25 s** 目标与增益平滑接管。
   - **再次 `A + B + X + Y`**：立即停止策略推理、发送阻尼指令，并**直接退出终端 2 控制进程**（终端 1 和终端 3 继续运行，重跑终端 2 即可开下一轮）。
3. **禁止擅自修改 SONIC 原生重置逻辑**：
   - 严格沿用本地 SONIC `base_sim.py` 的跌倒复位逻辑（骨盆低于 `0.20 m` 复位），**保留悬带开关与长度状态，复位后不要自动挂回悬带**。
4. **Pose 稳定性已修复项（切勿回退）**：
   - 进入 Pose 时切换为 SMPL 训练模型的腰部、躯干与手腕惯性参数，并在关节控制器中补偿 SONIC 场景踝关节等效惯量；切回 Planner 时恢复 SONIC 参数。
   - 每次进入 Pose 重新初始化观测历史，后续记录 SMPL 策略的原始输出。
5. **SMPL 预览窗口规范**：
   - 只可视化 **SMPL 人体骨架 + 脚底地面网格**（首帧足底对齐地面），**不要**在 SMPL 预览窗口中绘制 G1 机器人。
6. **`[G1] OFF` 保护机制（无固定时长上限）**：
   - 触发原因仅三类：`LowState timed out`（>100 ms 未更新）、`Excessive tilt`（倾角超保护阈值）、或 PICO 心跳/Pose 帧中断约 250 ms。

### 3.3 录制、回放与数据集轨迹播放

- 在 SONIC `deploy_pico` 或 Viser `play` 中加 `--record-dir <目录>`，退出时自动保存配对的 SMPL 人类参考与 MuJoCo 实测 G1 轨迹，可用 `play_acp_smpl --viewer native --motion-file <目录>`（SMPL 或加 `--encoder g1`）回放。
- Viser 下拉框切换 **Motion Clip** 后应始终从所选片段首帧播放，播完或重置时重启同一片段（不再跳回 `ab_bicycle_002__A361`）。
- **SONIC MuJoCo 数据集片段回放**：通过 `deploy_pico ... --motion-file ... --clip <name>` 启动，采用两次 Enter 确认流程（第 1 次 Enter 解除悬带并运行 Planner Idle 站稳 ~5 s → 第 2 次 Enter 进入 SMPL 策略回放）。
  - **导入时待跟进项（2026-11-25 19:59）**：用户刚在原 ChatGPT 会话末轮反馈两次按 Enter 后机器人状态存在突变（悬挂直接变站立、朝向从右突变朝前），需确认该修复是否已在工作树落地或继续完善。

### 3.4 Unitree G1 29-DOF 真机部署（双机分离）

- **硬件平台**：完整 29-DOF Unitree G1，机载电脑 Jetson Orin / JetPack 6（主机名 `unitree-g1-nx`，SSH：`unitree@192.168.123.164`）。
- **目录布局（G1 用户主目录 `/home/unitree`）**：
  - `~/supermimic`（含 SMPL checkpoint 与 `deploy/g1`、`deploy/install-g1`）
  - `~/mjlab_research`、`~/GR00T-WholeBodyControl`、`~/cyclonedds/install`
- **网络拓扑**：
  - PICO 头显 Wi-Fi 连接本地工作站 `192.168.5.8`。
  - 本地工作站 (`PICO_HOST=192.168.123.222`) 与 G1 (`G1_HOST=192.168.123.164`) 通过有线直连：端口 `5556` 发送 PICO 命令/姿态，端口 `5557` 回传 G1 状态监控。
- **安全红线**：
  - **严禁在未获用户明确指令时自动启动真机控制进程或向真实 G1 发送任何电机指令**。
  - 调整真机部署代码时，**不得破坏或改动已验证的仿真部署配置**。

---

## 4. 常用命令速查

```bash
# 单元测试
uv run --no-sync pytest -q

# 1) Viser 数据集回放（CCI 对齐设置，支持 Motion Clip 在线切换；默认使用 acp-joint step_80000）
uv run --no-sync -m supermimic.scripts.play_acp_smpl --viewer viser \
  --checkpoint-dir checkpoints/acp-joint/logs/SuperMimic-GenCoord-G1/2026-12-08_01-31-42/step_80000 \
  --motion-file datasets/bones-seed-cci-smoke --port 8080

# 2) SONIC MuJoCo 三终端 PICO 遥操
# 终端 1 (SONIC MuJoCo)
cd "$HOME/reprod/SONIC/GR00T-WholeBodyControl" && \
  PYTHONPATH="$HOME/supermimic/src" .venv_teleop/bin/python -u -m supermimic.utils.sonic_pose_sim
# 终端 2 (SuperMimic 控制器；默认使用 acp-joint step_80000)
uv run --no-sync -m supermimic.scripts.deploy_pico \
  --sonic-root "$HOME/reprod/SONIC/GR00T-WholeBodyControl" \
  --smpl-checkpoint checkpoints/acp-joint/logs/SuperMimic-GenCoord-G1/2026-12-08_01-31-42/step_80000
# 终端 3 (PICO 发布与 SMPL 预览)
PYTHONPATH="$PWD/src" "$HOME/reprod/SONIC/GR00T-WholeBodyControl/.venv_teleop/bin/python" -u \
  -m supermimic.scripts.pico_publisher --sonic-root "$HOME/reprod/SONIC/GR00T-WholeBodyControl"

# 3) SONIC MuJoCo 数据集轨迹播放（配合终端 1）
uv run --no-sync -m supermimic.scripts.deploy_pico \
  --sonic-root "$HOME/reprod/SONIC/GR00T-WholeBodyControl" \
  --smpl-checkpoint checkpoints/acp-joint/logs/SuperMimic-GenCoord-G1/2026-12-08_01-31-42/step_80000 \
  --motion-file datasets/bones-seed-cci-smoke --clip dancing_routine_1_003__A082_M

# 4) 真机双机部署（仅在安全支撑到位且用户明确操作时运行）
# G1 终端:  ~/supermimic/deploy/g1 control        # 带灵巧手加 --dex3
# 本地终端: ~/supermimic/deploy/g1 pico
```

---

## 5. 导入的历史对话索引

完整对话记录已按时间顺序导出至 `.agents/chatgpt-history/`：

1. [INDEX.md](./.agents/chatgpt-history/INDEX.md) — 项目元信息与全量会话总览
2. [01_supermimic_vibed_setup_and_initial_pico.md](./.agents/chatgpt-history/01_supermimic_vibed_setup_and_initial_pico.md) — 早期 `supermimic_vibed` / LAFAN1 / IK 遥操诊断与 SONIC 编码器对比（2026-11-02 ~ 11-05）
3. [02_smpl_encoder_and_bones_seed_research.md](./.agents/chatgpt-history/02_smpl_encoder_and_bones_seed_research.md) — 官方仓库集成、SMPL encoder 调研与 BONES-SEED 数据配对核查（2026-11-13 ~ 11-16）
4. [03_reclone_and_checkpoint_paths.md](./.agents/chatgpt-history/03_reclone_and_checkpoint_paths.md) — 仓库重克隆与 checkpoint 目录确认（2026-11-17）
5. [04_pico_teleop_mujoco_and_real_g1_deploy.md](./.agents/chatgpt-history/04_pico_teleop_mujoco_and_real_g1_deploy.md) — AOSS 权重拉取、SONIC MuJoCo PICO 遥操对齐、真机部署与数据集回放（2026-11-23 ~ 11-25）
6. [05_sensecore_cci_ssh_setup.md](./.agents/chatgpt-history/05_sensecore_cci_ssh_setup.md) — SenseCore CCI SSH 密钥与代理配置（2026-11-24）
