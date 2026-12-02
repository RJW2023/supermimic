# 集成 SMPL 编码器与 PICO 遥操

- **Thread ID**: `01a1d33e-f4c2-77a0-a425-bb9837d83722`
- **归属 Supermimic 项目**: 是
- **工作目录 (CWD)**: `/home/lkc/supermimic`
- **时间范围**: 2026-11-13 12:51:21 +08:00 ~ 2026-11-16 13:05:53 +08:00
- **轮次统计**: 7 条用户消息，7 条助手最终回复
- **概要**: 官方 HybridRobotics/supermimic 仓库安装跑通、SMPL encoder 训练与部署设计调研、社区 40k 权重兼容移植、官方可视化与数据集机制梳理、BONES-SEED 129,514 筛选规则与 NVIDIA 131,455 SMPL PKL 配对核对（99.9946% 覆盖率，缺 7 段）。

---

## Turn 1 · User (2026-11-13 12:51:22 +08:00)

[HybridRobotics/supermimic: Humanoid whole-body motion tracking with one differentiable world model.](https://github.com/HybridRobotics/supermimic) 在当前工作空间下载安装标签页中的supermimic仓库并跑通。完成第一步后参考SONIC在仓库中加入smpl encoder的训练及部署代码和PICO遥操相关代码。

### Assistant (2026-11-13 13:20:27 +08:00)

已在 [当前工作区](/home/lkc/supermimic) 安装并跑通官方 SuperMimic（`abc124c`）。RTX 5090 上完成了原版 G1 短训练和本地检查点回放。我更新了依赖锁文件，并固定了验证通过的 `mjlab_research` 版本。[官方仓库](https://github.com/HybridRobotics/supermimic)

- **SMPL 训练和部署**：加入 SONIC 配对动作转换、SMPL 编码器联合训练、本地回放和 ONNX 推理。GenCoord 和 MaxCoord 都完成了短训练，ONNX 与 PyTorch 的动作输出最大绝对误差小于 `5×10⁻⁷`。[训练与部署说明](/home/lkc/supermimic/docs/smpl_pico.md)
- **PICO 遥操**：用 SONIC 原始打包器验证了 `ZMQ → SMPL ONNX → MuJoCo G1`，并验证了 Viser 的朝向校准、断流暂停和手动恢复。[遥操入口](/home/lkc/supermimic/src/supermimic/scripts/pico_teleop.py) · [验证日志](/home/lkc/supermimic/logs/smpl_smoke/pico_viewer_integration.log)

**220 项测试通过。** 当前权重来自两段 SONIC 样例的短训练，用于验证流程。部署入口运行在 MuJoCo，实体 PICO 和 G1 尚未联调。

## Turn 2 · User (2026-11-13 17:33:35 +08:00)

当前仓库的supermimic有训练好的checkpoint吗

### Assistant (2026-11-13 17:34:20 +08:00)

**当前仓库有能加载运行的 checkpoint，但还没有训到收敛、可用于稳定跟踪或 PICO 遥操的权重。**

- **本地短训权重**：原版 GenCoord 跑了 12 轮，SMPL GenCoord 跑了 18 轮，SMPL MaxCoord 跑了 22 轮。最新的 SMPL 检查点包含 `actor.pt`、`world_model.pt` 和 `policy_smpl.onnx`，用于验证训练、回放和推理链路。[本地检查点目录](/home/lkc/supermimic/logs/SuperMimic-GenCoord-G1/2026-11-13_13-18-51)
- **官方预训练权重**：官方 README 给出了 `--wandb-path` 加载方式，未提供具体的公开运行路径。GitHub Releases 目前也是空的。[官方 README](https://github.com/HybridRobotics/supermimic#usage) · [Releases](https://github.com/HybridRobotics/supermimic/releases)
- **本机另有社区权重**：`supermimic_repro` 里有一份训练了 40,000 轮的 LAFAN1 策略，已通过本机仿真验证。它依赖旧版 `supermimic_vibed` 的配套代码，当前仓库无法直接加载。[社区权重验证报告](/home/lkc/supermimic_repro/COMMUNITY_CHECKPOINT_REPORT.md)

## Turn 3 · User (2026-11-13 17:38:09 +08:00)

[@安装并跑通 supermimic_vibed](thread://01a19ae7-15c6-72f3-b6e9-60e7592b5528?hostId=local) 根据该历史对话将supermimic_repro仓库中的仿真PICO遥操同样加入该仓库，并支持使用现有checkpoint。

### Assistant (2026-11-13 17:50:54 +08:00)

已把 `supermimic_repro` 的 PICO 仿真遥操移入当前仓库，**直接加载现有的 40,000 轮 LAFAN1 `policy.safetensors`，无需重新训练或转换权重**。兼容入口沿用原版 G1 仿真和 IK 重定向，支持原地全身跟随、上身跟随、断流暂停和会话记录。[启动与配置说明](/home/lkc/supermimic/docs/community_pico.md)

在当前仓库开两个终端：

```bash
# 终端 1：启动仿真，默认使用本机已有社区权重
./scripts/play_pico_teleop.sh

# 终端 2：启动 PICO 发布器和 SMPL + G1 IK 合并预览
./scripts/start_pico_stream.sh --preview
```

打开 [Viser 仿真窗口](http://127.0.0.1:8081/)，站直后点击 **Calibrate and reset**，收到姿态后勾选 **Enable teleoperation**。只跟随上身时，两条命令都加 `--scope upper`。

**验证结果**：全身、上身和 G1 动作回放分别完成 **895、938、931 步**，均未跌倒。已在浏览器验证手动校准、启用和断流暂停。当前使用合成数据和动作回放完成验证，实体 PICO 尚未联调。[验证日志](/home/lkc/supermimic/logs/community_pico/verification)

![社区 checkpoint 驱动的 G1 遥操仿真](/home/lkc/supermimic/logs/community_pico/verification/viser-running.jpg)

## Turn 4 · User (2026-11-16 11:10:59 +08:00)

官方仓库中仿真部署时用的什么可视化界面？

### Assistant (2026-11-16 11:11:23 +08:00)

官方 SuperMimic 的仿真回放默认用 **Viser 网页 3D 界面**，在浏览器里查看 G1 的运动。底层仿真由 `mjlab` 基于 MuJoCo 运行。[官方 `play.py`](https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/scripts/play.py)

- `--viewer viser`：默认，使用浏览器界面。
- `--viewer native`：打开 MuJoCo 原生桌面窗口。
- `--viewer auto`：检测到桌面显示环境时用原生窗口，否则用 Viser。

我们移入的 PICO 遥操仿真也用 Viser，可在网页里做校准和启停。[PICO 遥操说明](/home/lkc/supermimic/docs/community_pico.md)

## Turn 5 · User (2026-11-16 11:13:44 +08:00)

官方仓库中包含数据集吗，是如何使用数据集的？

### Assistant (2026-11-16 11:14:53 +08:00)

**官方 SuperMimic 仓库没有随代码附带动作数据集。** 默认训练配置会从 W&B Registry 下载 `lafan_run1_subject5:latest` 的 `motion.npz`，也可以用 `--motion-file` 指定本地数据。我核对了下载逻辑，尚未验证该 W&B 条目能否匿名访问。[官方训练入口](https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/scripts/train.py) · [下载逻辑](https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/scripts/train_utils.py)

**论文主实验用的是 BONES-SEED。** 作者使用已经重定向到 Unitree G1 的公开动作数据，按动作名称和物理可行性筛选后，保留了 **129,514 段、约 264.56 小时**。原始 G1 轨迹可以从数据集发布页获取。[论文附录 E](https://arxiv.org/pdf/2610.28480) · [BONES-SEED 下载页](https://huggingface.co/datasets/bones-studio/seed)

数据在训练和回放中这样使用。

- **训练**时，`mjlab` 读取 G1 根节点的位姿和速度、关节的位置和速度，要求关节名称及顺序与机器人模型一致。动作轨迹给策略提供跟踪目标，也用于计算跟踪奖励。世界模型用策略与 MuJoCo 交互产生的状态转移训练。[动作加载器](https://github.com/HybridRobotics/mjlab_research/blob/main/src/mjlab/tasks/tracking/mdp/commands.py) · [训练循环](https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/runners/supermimic_runner.py)
- **回放**时，官方 `play.py` 默认读取 `--wandb-path` 对应训练记录关联的动作，也可以加 `--motion-file` 换成一段本地动作，观察同一策略如何跟踪。[官方回放入口](https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/scripts/play.py)

当前工作区已有一段转换好的 LAFAN1 G1 动作 `walk1_subject1.npz`，之前已用于跑通训练，可以直接传给 `--motion-file`。[本地动作文件](/home/lkc/supermimic/logs/baseline/walk1_subject1.npz)

## Turn 6 · User (2026-11-16 11:35:33 +08:00)

sonic框架训练smpl encoder需要额外的数据吗，有公开吗。

### Assistant (2026-11-16 11:36:21 +08:00)

**需要额外的 SMPL 人体动作轨迹，而且 NVIDIA 已经公开了 BONES-SEED 对应的数据。** 训练时，同一段动作需要两份时间对齐的数据：人体 SMPL 关节序列作为 encoder 输入，重定向后的 Unitree G1 轨迹作为机器人跟踪目标。两份数据按相同的动作 ID 匹配。手头只有 G1 CSV 的话，还需要补上对应的人体轨迹。[SONIC 数据准备文档](https://nvlabs.github.io/GR00T-WholeBodyControl/user_guide/new_embodiments.html#smpl-data-optional-but-recommended)

- **SMPL 侧**有约 **13.1 万段**预处理好的 `.pkl`，下载包约 **32.3 GB**。在 SONIC 仓库运行 `python download_from_hf.py --training` 会下载训练 checkpoint 和 SMPL 数据，数据解压到 `data/smpl_filtered/`。[SMPL 下载页](https://huggingface.co/nvidia/GEAR-SONIC/tree/main/bones_seed_smpl) · [官方说明](https://nvlabs.github.io/GR00T-WholeBodyControl/getting_started/download_models.html#smpl-motion-data-bones-seed-filtered)
- **G1 侧**从 BONES-SEED 另行下载重定向后的 CSV，再用 SONIC 的脚本转成训练用的 PKL。这两份数据覆盖的是公开的 BONES-SEED 子集。论文报告的约 700 小时自有动捕规模更大。[BONES-SEED 数据页](https://huggingface.co/datasets/bones-studio/seed) · [SONIC 训练指南](https://nvlabs.github.io/GR00T-WholeBodyControl/user_guide/training.html#data-processing) · [SONIC 论文](https://nvlabs.github.io/SONIC/static/pdf/sonic_paper.pdf)

当前 SuperMimic 工作区已经用 SONIC 官方的一段走路样本及其镜像完成了 SMPL encoder 短训验证。这两段配对数据已转成 50 Hz NPZ，可以直接用于验证训练和部署链路。[本地样本](/home/lkc/supermimic/logs/sonic_samples) · [转换与训练说明](/home/lkc/supermimic/docs/smpl_pico.md)

## Turn 7 · User (2026-11-16 12:59:27 +08:00)

能否找到supermimic使用的筛选后的数据有哪些，没公布具体数据的话你能不能根据论文表述做筛选？这些筛选后的数据在BONES-SEED上都有对应的smpl数据吗？

### Assistant (2026-11-16 13:05:53 +08:00)

**没找到官方 129,514 段 BONES-SEED 的逐动作清单。** 论文附录 E 给出了两轮筛选规则。原始的 142,220 段 G1 动作先按名称筛到 129,667 段，再用 MuJoCo 剔除高处支撑、穿地和静止时双脚悬空的轨迹。完整关键词表和部分姿态、速度阈值未公开，因此可以按论文复现筛选流程，无法确认逐条结果与官方一致。[论文附录 E](https://arxiv.org/pdf/2610.28480#page=15) · [官方仓库](https://github.com/HybridRobotics/supermimic)

**社区复现清单里，129,491 段有 129,484 段能找到同名 SMPL 文件，覆盖率 99.9946%。** 我把社区逐段评估结果按其公开的杂技关键词进一步筛选，再与本机 NVIDIA 发布的 131,455 个 SMPL PKL 按动作 ID 核对。缺少的是 `kneeling_loop_002__A098_M`，以及 `neutral_button press_001` 的 `A543`、`A544`、`A545` 三段原版及镜像。这次核对验证了文件是否存在。官方集合的覆盖率和已配对轨迹的逐帧对齐仍未验证。[逐动作 CSV](/home/lkc/supermimic/logs/bones_seed_audit/community_manifest.csv) · [社区复现发布](https://github.com/CuboiLeo/SuperMimic-Reproduced/releases/tag/e8-boneseed-100k) · [NVIDIA SMPL 数据](https://huggingface.co/nvidia/GEAR-SONIC/tree/main/bones_seed_smpl)

**筛选脚本已加入当前仓库。** 我用 SONIC 走路样本及镜像验证了保留结果，用合成轨迹验证了高处支撑、穿地和持续悬空的剔除。全量重跑还需要 BONES-SEED 的原始 G1 归档，匿名下载返回 HTTP 401，需要用接受过数据条款的 Hugging Face 账号获取。[筛选脚本](/home/lkc/supermimic/src/supermimic/scripts/filter_bones_seed.py) · [运行命令与阈值](/home/lkc/supermimic/docs/bones_seed_research.md) · [G1 归档与访问条款](https://huggingface.co/datasets/bones-studio/seed/tree/main)

---

## 子代理记录：Archimedes (01a1e2b9-bb15-7491-9ee8-5c79fda23734)

### Subagent Result (2026-11-16 13:04:22 +08:00)

研究笔记已保存到 [BONES-SEED 筛选与配对](/home/lkc/supermimic/docs/bones_seed_research.md)。官方仓库和论文未提供 129,514 段的动作 ID 清单。论文给出了两轮筛选的主要规则，完整名称词表及骨盆直立、站姿高度和静止判定仍需选择复现参数。

独立核对了社区近似集合的 **129,491 段**动作，其中 **129,484 段**能按 ID 匹配 NVIDIA 发布的 SMPL PKL，缺 **7 段**。官方集合的覆盖率仍待官方清单验证。原始 G1 归档约 23.5 GB，匿名请求返回 HTTP 401。

