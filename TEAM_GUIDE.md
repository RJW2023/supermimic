# SuperMimic-SMPL RL 课程项目团队分工与 Agent 协作指南

> **适用对象**：本组成员（王人杰、武瑞鑫、林家栋、李承坤、王梓鹏）及协助各位完成任务的 ChatGPT / Codex / Cursor / Claude / Antigravity 等 AI Agent。  
> **用法**：受邀加入私有仓库后，按照本文档中**自己对应的分支与下载/测试/提交步骤**操作，并可直接将对应角色的 Prompt 模板复制给你的 AI Agent 执行。

---

## 0. 项目总览、分支管理与统一技术口径（全员 & Agent 必读）

### 0.1 课程硬性要求与截止日期

- **课程项目占比**：总成绩 50%（5 人团队）。
- **核心节点**：
  - **Final Report 截止**：**2026.12.6（Week 12 前）**，须包含：方法、改动/贡献、实验结果、局限性、成员各自贡献，以及代码和支撑材料链接。
  - **Final In-person Presentation**：**Week 13–14**，全员上台参与并回答提问。
- **五大评分维度**：
  1. Clear problem formulation and motivation（问题定义与动机清晰）
  2. Technical correctness and depth（技术正确性与深度）
  3. Rigorous evaluation or theoretical analysis（严谨的实验评估或理论分析）
  4. Quality of the report, presentation, and supporting materials（报告、展示与支撑材料质量）
  5. Individual contribution and understanding（个人贡献与对整体方法的理解）
- **重要提示**：课程评分明确强调**不要求发表级创新，重视清晰的改动动机、严谨的实验分析，以及分析透彻的负面结果（negative findings）**。

### 0.2 项目动机与核心推进主线（Motivation & Storyline，全员 & 报告核心主轴）

> **一句话主线**：**复现 SuperMimic（G1 关节空间跟踪基线）→ 突破原工作“仅支持 G1 关节 encoder、无法直接遥操”的瓶颈 → 新增面向实时遥操作的 SMPL Encoder 并升级为 SONIC 风格多路对齐双编码器联合训练 → 完成 Fig. 3(a) 域内/域外（BONES-SEED + LAFAN1）评测、联合训练 Loss 消融与 Unitree G1 真机 PICO 遥操验证。**

```mermaid
flowchart LR
    M1["1. 主线起点：复现 SuperMimic<br/>可微世界模型 + 32 步 BPTT<br/>G1 motion encoder（离线跟踪高效）"]
    M2["2. 原工作局限（痛点）<br/>仅支持 G1 关节角输入 + 0.9 s 未来前瞻<br/>直接遥操被迫依赖在线 IK（延迟/失真）且非因果"]
    M3["3. 核心改进：引入 SMPL Encoder<br/>直接编码人体 SMPL 骨架（零在线 IK）<br/>10 帧连续 0.18 s 因果窗口 + 3D 根朝向<br/>升级 SonicAuxLoss 三路对齐联合训练"]
    M4["4. 闭环验证<br/>Fig. 3(a) BONES-SEED(ID) & LAFAN1(OOD)<br/>世界模型保真度 + Loss 消融 + G1 真机遥操"]
    M1 --> M2 --> M3 --> M4
```

报告的 Abstract、Introduction 与现场答辩必须紧扣以下四层递进逻辑展开：

1. **主线起点：为什么先复现 SuperMimic？**
   - 传统人形全身动作跟踪多依赖无模型强化学习（如 PPO），在大规模动作库（十万级轨迹）上样本开销大、训练成本高；
   - **SuperMimic** 通过构建**可微世界模型（Differentiable World Model）**并利用 32 步短视界 BPTT Actor-Critic 直接沿动力学回传一阶策略梯度，大幅提升全身运动跟踪的训练效率。因此，本项目以完整复现 SuperMimic（GenCoord 表征 + Unitree G1 29-DOF 跟踪）为基准主线。
2. **核心痛点：原版 SuperMimic 为什么不能直接做实时遥操作？**
   - 原版 SuperMimic **仅支持面向 G1 机器人关节空间的目标编码器（G1 `motion` encoder）**，在真实人形遥操作（如 PICO VR 遥操）场景下存在两道硬壁垒：
     - **跨具身输入壁垒（被迫依赖在线 IK 重定向）**：VR 设备采集的是人体骨架姿态（SMPL），而非 G1 的 29 维关节角。若强行沿用原版 G1 encoder，必须在推理前串接在线人体→G1 逆运动学（IK）重定向，不仅增加系统延迟，还会引入 IK 奇异抖动与跨体型比例失真；
     - **非因果前瞻壁垒（无法在线实时响应）**：原版 G1 `motion` encoder 依赖 `stride=5`、跨度约 **0.9 s 的未来动作前瞻**，适合离线动作库回放，但在实时遥操作中不可能预先获知人类未来 0.9 s 的动作。
3. **核心改进：加入面向实时遥操作的 SMPL Encoder，并构建 SONIC 风格三路对齐双编码器联合框架**
   - **零 IK、因果化的原生 SMPL Encoder**：在 SuperMimic 共享潜在空间与共享解码器架构中新增 **`smpl` encoder**，直接消费 10 帧连续 50 Hz（`stride=1`，**0.18 s** 短时因果窗口）的骨盆局部系 24 关节点人体 SMPL 坐标 + 机器人 3D 相对根朝向，直接映射至 32 维隐空间并由共享解码器输出 29-DOF G1 动作——**整条遥操链路彻底消除在线 IK 重定向**，天然适配 PICO VR 实时流；
   - **SONIC 风格三路对齐联合训练（`SonicAuxLoss`，见 `rl-project-joint-bc` 分支 `1a560bf`）**：在联合训练 `motion`（G1）与 `smpl`（人体）双编码器时，引入独立于部署权重 `actor.pt` 的训练期辅助模块 `SonicAuxLoss`（权重保存于 `sonic_aux.pt`），包含三项核心对齐损失：
     1. **`g1_recon`（`G1ReconLoss`，默认权重 `0.01`）**：训练期运动学解码器 `kin_decoder`（`MLP(32→512→1024→1024→640)`）从 `tanh` 隐向量重建归一化 G1 锚点目标；
     2. **`g1_smpl_latent`（`G1SmplLatentLoss`，默认权重 `1.0`）**：在同状态下对齐 SMPL 与 G1 编码器的 **pre-`tanh` 隐向量** MSE；
     3. **`reencoded_smpl_g1_latent`（`ReencodedSmplG1LatentLoss`，默认权重 `1.0`）**：将 SMPL 槽位重建出的 G1 目标重新送入 G1 编码器再编码，与原始 G1 pre-`tanh` 隐向量做循环一致性约束。
4. **严谨验证与真机闭环**：
   - 遵循 **SuperMimic 论文 Fig. 3(a) 协议**，在**筛选后的全量 BONES-SEED（In-Domain，129,484 条配对轨迹）**与**训练从未见过的筛选 LAFAN1（OOD 零样本）**双基准上对比 `imitate_sonic`（G1 & SMPL）与公开 **GEAR-SONIC**（G1 & SMPL）；
   - 在上述同口径 BONES-SEED（ID）与 LAFAN1（OOD）上评测**世界模型 1–32 步开环保真度与吞吐加速比**；
   - 开展**联合训练 Loss 设计消融实验**（统一在 SenseCore 集群 1 张 H100 上重训 4 组递进变体，兼测精度与训练速度，并按统一 Fig. 3(a) 协议评估），验证三路对齐各项损失的收益与算力开销；
   - 完成 **PICO VR 实时遥操与 Unitree G1 29-DOF 真机 TensorRT 部署验证**。

### 0.3 仓库地址与按成员分配的分支指引（必看！）

- **GitHub 私有仓库**：`https://github.com/RJW2023/supermimic.git`（受邀协作者均可克隆与下载 Release）
- **配套依赖仓库**：`https://github.com/HybridRobotics/mjlab_research.git`（已验证提交：`dd51a9fcc98791a2f0b018b3c7f71a3eefd5ecdd`，与 `supermimic` 放在同一父目录；仅训练与仿真组需要，纯写报告成员可跳过）
- **核心分支隔离规范**：
  - `main`（`5d377af`）与 `smpl-encoder` 为王人杰后续长期研发主干，**课程期间严禁任何人直接向 `main` 或 `smpl-encoder` 推送改动**。
  - **`rl-project`** 为本课程唯一的统一汇总主分支（已合入 `scripts/eval/fig3a/` 评测套件与 `results/fig3a/` 全量 BONES-SEED 汇总）。

#### 五人专属分支对照表

| 成员 | 负责模块 | 专属工作分支 | 最终合入目标 | 协作与防冲突约定 |
| :--- | :--- | :--- | :--- | :--- |
| **王人杰、武瑞鑫** | 联合训练代码与 `imitate_sonic` 主模型（已合入 `rl-project`）+ 真机测试 | **`rl-project-joint-bc`** | `rl-project` | 两人共用该分支：修改代码前先 `git pull --rebase origin rl-project-joint-bc`；侧重主模型 W&B 曲线整理与 G1 真机部署测试 |
| **林家栋** | LAFAN1 筛选配对 + 仿真实验（Exp 1 / Exp 2 + **Exp 3 消融自训与评测**） | **`rl-project-sim-eval`** | `rl-project` | 独立开发 `scripts/eval/`、在 SenseCore 1×H100 跑 Exp 3 消融训练并产出 `results/sim/`，及时 PR 合入 `rl-project` 供报告组拉取 |
| **李承坤、王梓鹏** | 最终报告撰写、自动出图建表与审校 | **`rl-project-report`** | `rl-project` | 两人拆文件防冲突：一人主写 `report/sections/{intro,related,method}.tex`，一人主写 `report/sections/{experiments,limitations,contributions}.tex` 与 `scripts/eval/plot_report_figures.py`；提交前先 `git pull --rebase origin rl-project-report` |

> **同步其他小组最新合并进 `rl-project` 的内容**：
> ```bash
> git fetch origin
> git merge origin/rl-project
> ```

### 0.4 共享数据与权重资产（GitHub Releases）

- **Release v2（当前主评测权重，已发布）**：`https://github.com/RJW2023/supermimic/releases/tag/rl-project-assets-v2`
  - `checkpoint-imitate-sonic-70k.tar.gz`（96.5 MB）：解压至 `checkpoints/imitate_sonic/step_70000/`（含 `actor.pt`、`world_model.pt`、`critic.pt`、`sonic_aux.pt`；同时包含 G1 `motion` 与人体 `smpl` 双编码器，`obs_dim=93, hist=10, latent=32, sim_ctx_dim=36`，完整 3D 根朝向）
  - `SHA256SUMS.txt`：校验码
- **Release v1（历史单编码器参考与本地快速调试包）**：`https://github.com/RJW2023/supermimic/releases/tag/rl-project-assets-v1`
  - 包含历史单编码器权重与 `bones-seed-cci-smoke.tar.gz`（仅可用于本地几秒钟代码冒烟调试，**不再作为报告中 Exp 1 / Exp 2 的正式基准数据集**）。
- **公开 GEAR-SONIC ONNX 权重**：来自 NVIDIA 公开 GEAR-SONIC release（`model_encoder.onnx` + `model_decoder.onnx`，本地路径 `$HOME/reprod/SONIC/GR00T-WholeBodyControl/gear_sonic_deploy/policy/release`，CCI 路径 `/mnt/aoss/supermimic/checkpoints/sonic-release-6733128`）。
- **Exp 3 消融训练代码与数据**：`SonicAuxLoss` 联合训练代码已合并进 `rl-project`（提交 `7ee5397`），林家栋拉取 `origin/rl-project` 后即可直接在 SenseCore 集群 1 张 H100 上自行训练 4 组消融模型。

### 0.5 三大仿真实验 + 真机实验全景口径

| 实验模块 | 评测基准与数据 | 对比对象 | 核心指标与产出 |
| :--- | :--- | :--- | :--- |
| **Exp 1：主实验 / SOTA 横向对比（参考 SuperMimic 论文 Fig. 3(a)，零重训、纯推理）** | **In-Domain**：筛选后的全量 BONES-SEED（129,484 条配对轨迹，已落盘 `results/fig3a/`）<br>**Out-of-Domain**：训练未见的筛选 LAFAN1 配对集（`datasets/lafan1-eval-paired/`，仅需补跑推理） | **满收敛主模型 vs. 外部 SOTA 基线**：<br>① `imitate-sonic-g1`（70k，及 BONES-SEED 20k/40k/70k 演进）<br>② `imitate-sonic-smpl`（70k，及 20k/40k/70k）<br>③ 公开 `sonic-g1`（GEAR-SONIC ONNX）<br>④ 公开 `sonic-smpl`（GEAR-SONIC ONNX） | Fig. 3(a) 统一协议（首帧启动、50 Hz、`foot_friction=1.0`、零噪声/无 DR）：`mean_normalized_return`、`frame_weighted_normalized_return`、`mean_episode_reward`、`failed_clips / total_clips`（LAFAN1 可附按动作类别拆解） |
| **Exp 2：世界模型保真度与吞吐基准** | **In-Domain**：筛选后的 BONES-SEED（抽样评估）<br>**Out-of-Domain**：筛选后的 LAFAN1 | `imitate_sonic` 70k 的 `WorldModel.dynamics`（`sim_ctx_dim=36`）vs. MuJoCo 真实步进 | ① $H=1 \dots 32$ 步开环累积误差（`root_pos_rmse_m`、`root_ori_err_rad`、`joint_pos_rmse_rad`、`joint_vel_rmse_rads`），对比 ID vs. OOD；<br>② 不同 `num_envs`（64–4096）下 World Model vs. MuJoCo 吞吐与加速比 |
| **Exp 3：联合训练 Loss 消融与 1×H100 速度基准（林家栋自训与评测，基于已合入的 `SonicAuxLoss`）** | **统一在 SenseCore 集群 1 张 H100（80GB HBM3）上**按**相同较短步数预算（如 10k–20k 步）**从头重训 4 组，随后在 **筛选后的 BONES-SEED（ID）** 与 **筛选后的 LAFAN1（OOD）** 上按 Fig. 3(a) 协议评测 | 基于已合入 `rl-project` 的 `1a560bf` 代码做 4 组控制变量递进消融（均关闭旧版 `latent_bc_weight=0.0`）：<br>① **Full `SonicAuxLoss`**（`recon=0.01, latent=1.0, cycle=1.0`）<br>② **w/o Cycle**（`recon=0.01, latent=1.0, cycle=0.0`）<br>③ **Latent-Only**（`recon=0.0, latent=1.0, cycle=0.0`）<br>④ **No Alignment**（不加 BC，三项全 `0.0`） | **精度指标**：G1 与 SMPL 入口的 `mean_normalized_return`、`failed_clips`、各辅助损失收敛曲线；<br>**训练速度指标（1×H100 同硬件）**：`iter_per_s`（或 `ms_per_iter`）、`wall_clock_min`（达目标步数总耗时）、相对 ④ 的速度比 `speed_ratio`（及可选 `peak_vram_gib`），揭示精度 vs. 训练吞吐权衡 |
| **Exp 4（真机实验）：Unitree G1 29-DOF 部署与遥测分析** | 真实 29-DOF Unitree G1 + PICO VR | ① Jetson Orin：PyTorch vs. TensorRT + CUDA Graph<br>② 真机数据集回放（`replay` / `replay-g1`）与 PICO 实时遥操（含成功与典型失败日志） | `step_ms` 延迟分布（Mean/P50/P95/P99 vs. 20 ms 红线）、关键关节 `cmd_q` vs. `q`、`upright`、`effort_scale_min` 与失败案例诊断 |

> **Exp 1 与 Exp 3 定位区分（互补、不重复）**：两者虽共享 Fig. 3(a) 评测协议与 BONES-SEED / LAFAN1 数据集，但回答的问题完全不同——**Exp 1** 零重训成本，聚焦**满收敛 70k 主模型 vs. 外部公开 GEAR-SONIC** 的 SOTA 横向对比（含 20k/40k/70k 演进）；**Exp 3** 在单卡 1×H100 上以**统一较短步数预算**重训 4 组变体，聚焦**内部 `SonicAuxLoss` 三项损失的边际精度收益与训练速度开销**。

### 0.6 给所有成员与 AI Agent 的全局红线

1. **分支红线**：只在自己分配的 `rl-project-*` 分支提交，**严禁**直接推送到 `main` 或 `smpl-encoder`。
2. **大文件红线**：**严禁**将 `.pt`、`.onnx`、`.trt`、`.npy`、`.npz`、`.mp4`、`.tar.gz` 或 LaTeX 临时构建文件（`.aux/.log/.out/.fls/.fdb_latexmk`）提交进 Git。大权重与数据集走 GitHub Release，演示视频走外链并在报告中附链接。
3. **核心逻辑保护**：不要擅自改动 `src/supermimic/utils/sonic_pose_sim.py` 的跌倒复位与悬带逻辑、已验证的 PD/惯量补偿与安全看门狗；新增评测与绘图代码统一放在 `scripts/eval/`。
4. **真机安全红线**：**严禁**任何 AI Agent 自动启动真机控制进程或向真实 G1 发送任何电机指令。
5. **数据真实性红线**：严禁估算或捏造任何实验数字；所有图和表必须由 `results/` 下的真实 CSV/JSON 自动生成。

---

## 1. 统一目录与数据交换规范

```text
supermimic/
├── checkpoints/
│   └── imitate_sonic/step_70000/ # 从 Release v2 解压（.gitignore 已忽略，严禁入库）
├── datasets/
│   ├── bones-seed-paired/        # 筛选后的全量 BONES-SEED（CCI /mnt/aoss，129,484 条，严禁入库）
│   └── lafan1-eval-paired/       # 林家栋筛选打包的未见 LAFAN1 OOD 测试集（严禁入库）
├── scripts/
│   └── eval/
│       ├── fig3a/                # 已合入 rl-project：Fig. 3(a) 评测套件（支持 imitate_sonic + 公开 SONIC）
│       └── ...                   # Exp 2、LAFAN1 筛选、Exp 3 汇总、自动出图脚本（纳入 Git）
├── results/
│   ├── fig3a/                    # 已合入 rl-project：全量 129,484 条 BONES-SEED 的 imitate_sonic & 公开 SONIC 汇总
│   ├── training/                 # wandb_curves.csv, runs_meta.json（纳入 Git）
│   ├── sim/                      # lafan_filter_manifest.csv, exp1_lafan*, exp2_*, exp3_loss_ablation*（纳入 Git）
│   ├── real_deploy/              # real_summary.json 与精简后的代表性时序 CSV（纳入 Git）
│   └── media/                    # 小型截图可入库，大型 .mp4 走外链并在 links.md 记录
└── report/                       # LaTeX 源码、矢量图 figures/*.pdf 与终版 final_report.pdf（纳入 Git）
```

---

## 2. 按成员分配的完整操作指引（下载 → 任务 → 测试 → 提交）

---

### 角色 A：王人杰 & 武瑞鑫（联合训练主模型 + 真机测试）

- **专属分支**：`rl-project-joint-bc`（目标合入：`rl-project`；`SonicAuxLoss` 代码 `1a560bf` 已合入 `rl-project` 提交 `7ee5397`）
- **核心源码索引**：`src/supermimic/models.py`（`MultiEncoderAE`、`SonicAuxLoss`）、`src/supermimic/learners/policy_learner.py`、`src/supermimic/runners/supermimic_runner.py`、`src/supermimic/scripts/train.py`、`src/supermimic/tasks/smpl.py`、`src/supermimic/tasks/env_cfgs.py`、`deploy/g1`、`src/supermimic/utils/trt_runtime.py`、`src/supermimic/utils/real_deploy_logger.py`

#### A.1 完整下载与环境准备（本地工作站 / 武瑞鑫机器 / CCI）

```bash
# 1. 创建统一工作区并克隆仓库（确保 supermimic 与 mjlab_research 同级）
mkdir -p ~/supermimic_ws && cd ~/supermimic_ws
git clone https://github.com/RJW2023/supermimic.git
git clone https://github.com/HybridRobotics/mjlab_research.git
(cd mjlab_research && git checkout dd51a9fcc98791a2f0b018b3c7f71a3eefd5ecdd)

# 2. 切到专属开发分支 rl-project-joint-bc 并同步最新 rl-project
cd ~/supermimic_ws/supermimic
git fetch origin
git checkout -b rl-project-joint-bc origin/rl-project-joint-bc
git merge origin/rl-project

# 3. 安装 Python 3.13 环境
uv sync --locked

# 4. 拉取已发布的 imitate_sonic 70k 主权重（Release v2）
gh release download rl-project-assets-v2 -R RJW2023/supermimic -D /tmp/sm-assets-v2
(cd /tmp/sm-assets-v2 && sha256sum -c SHA256SUMS.txt)
tar -xzf /tmp/sm-assets-v2/checkpoint-imitate-sonic-70k.tar.gz
```
*(在 CCI 上复用 `/mnt/afs/supermimic_ws/supermimic` 与 `/mnt/aoss/supermimic/datasets/bones-seed-paired`，直接切至 `rl-project-joint-bc` 即可。)*

#### A.2 核心开发与实验任务

1. **整理 `imitate_sonic` 主模型训练曲线与元信息（联合训练代码已合入 `rl-project`，Exp 3 消融训练已移交林家栋）**：
   - `rl-project-joint-bc` 的 `SonicAuxLoss` 代码（`1a560bf`）已合并至 `rl-project`（`7ee5397`），70k 主权重已发布至 Release `rl-project-assets-v2`。
   - 导出 `imitate_sonic` 主训练 run 的 W&B 离线日志至 `results/training/wandb_curves.csv`（含 `Loss/state`、`Policy/reward`、`Policy/value_function`、`Policy/g1_recon_loss`、`Policy/g1_smpl_latent_loss`、`Policy/reencoded_smpl_g1_latent_loss`、`Policy/sonic_aux_loss`），并把主模型与训练超参数、数据集/硬件配置写入 `results/training/runs_meta.json`。
   - 协助林家栋确认 SenseCore 集群单卡 H100 环境与 `/mnt/aoss/supermimic/datasets/bones-seed-paired` 读取权限，方便其开展 Exp 3 的 4 组消融训练。
2. **Unitree G1 29-DOF 真机定量测试与日志整理**：
   - **安全前提**：必须在悬吊保护架保护下由人工操作启动，等待 `LowState ready` → 人工 Enter 进入 3 秒 `InitControl` → 落地站稳后再进 `Planner Idle` 与 `Pose`。
   - **必测 3 项**：
     1. Jetson Orin 推理延迟对比：`--backend torch` vs. `--backend trt`（先执行 `~/supermimic/deploy/g1 build-trt`），统计 `step_ms` 的 Mean / P50 / P95 / P99 与超时比例（>20 ms）；
     2. 真机数据集回放对比：`deploy/g1 replay <clip>`（`imitate_sonic` SMPL 入口）vs. `deploy/g1 replay-g1 <clip>`（`imitate_sonic` G1 入口）；
     3. 真机 PICO 实时遥操（`deploy/g1 control` + 本地 `deploy/g1 pico`）：录制完整成功动作录像与日志，**并务必保留至少 1 个真实失败或安全保护触发日志**（如 `Excessive tilt`、`effort_scale_min` 饱和）供报告做负结果诊断。
   - 使用离线分析脚本汇总为 `results/real_deploy/real_summary.json` 与精简 Pose 阶段时序 CSV（单文件 < 5 MB）。

#### A.3 完整测试与验收清单（提交前必跑）

```bash
# 1. 全量单元测试通过（含 test_multi_encoder_ae.py 与 test_policy_learner.py 中新增的 SonicAuxLoss 测试）
uv run --no-sync pytest -q

# 2. Fig. 3(a) 联合权重冒烟验证（确认 imitate_sonic 70k 两个入口均可正常加载评测）
uv run --no-sync python -u scripts/eval/fig3a/evaluate.py imitate-sonic-g1 \
  --dataset datasets/bones-seed-cci-smoke \
  --checkpoint checkpoints/imitate_sonic/step_70000 \
  --output /tmp/fig3a-check --num-envs 4 --limit 4
uv run --no-sync python -u scripts/eval/fig3a/evaluate.py imitate-sonic-smpl \
  --dataset datasets/bones-seed-cci-smoke \
  --checkpoint checkpoints/imitate_sonic/step_70000 \
  --output /tmp/fig3a-check --num-envs 4 --limit 4

# 3. 校验导出的训练曲线与真机汇总 JSON/CSV 非空且无 NaN
uv run --no-sync python -c "
import json, pandas as pd
from pathlib import Path
for p in ['results/training/wandb_curves.csv']:
    if Path(p).exists():
        df = pd.read_csv(p); assert len(df) > 0, p; print(p, df.shape)
for p in ['results/training/runs_meta.json', 'results/real_deploy/real_summary.json']:
    if Path(p).exists():
        print(p, list(json.loads(Path(p).read_text()).keys()))
"
```

#### A.4 完整提交与合入 `rl-project` 指引

```bash
# 1. 先检查状态，确保没有误追踪大文件（.pt/.npy/.npz/.mp4/.tar.gz）
git status

# 2. 双人同分支防冲突：先拉取同伴最新提交
git pull --rebase origin rl-project-joint-bc

# 3. 暂存代码、训练曲线、元信息与精简真机汇总结果
git add src/ tests/ scripts/eval/ results/training/ results/real_deploy/
git diff --cached --stat

# 4. 提交并推送至专属分支
git commit -m "feat(joint-bc): export imitate_sonic training curves and real G1 deploy summaries"
git push -u origin rl-project-joint-bc

# 5. 发起 PR 合入 rl-project（不要合入 main 或 smpl-encoder！）
gh pr create --base rl-project --head rl-project-joint-bc \
  --title "Add imitate_sonic W&B training curves and real G1 deploy results" \
  --body "Includes imitate_sonic W&B curves, runs_meta.json, and real G1 telemetry summaries."
```

#### A.5 给 AI Agent 的 Prompt 模板

> **Prompt A1（导出 `imitate_sonic` 主模型 W&B 训练曲线及元信息）**
> ```text
> 请阅读 TEAM_GUIDE.md 第 0 节与角色 A 的要求，核对 src/supermimic/models.py 中的 SonicAuxLoss 与 src/supermimic/runners/supermimic_runner.py 中的配置字段，确认当前处于 rl-project-joint-bc 分支。
> 我已准备好 imitate_sonic 主训练 run 的 W&B 离线日志目录：<填入路径>。
> 请在 scripts/eval/ 下编写 export_training_curves.py：
> 1. 提取随训练步数变化的 Loss/state、Policy/reward、Policy/value_function、Policy/g1_recon_loss、Policy/g1_smpl_latent_loss、Policy/reencoded_smpl_g1_latent_loss、Policy/sonic_aux_loss；
> 2. 导出至 results/training/wandb_curves.csv，并将主模型配置（sonic_g1_recon_weight=0.01、sonic_g1_smpl_latent_weight=1.0、sonic_reencoded_smpl_g1_latent_weight=1.0、总步数、checkpoint 路径、硬件环境）写入 results/training/runs_meta.json；
> 3. 运行脚本验证输出无 NaN，并确保 uv run --no-sync pytest -q 通过。
> ```

> **Prompt A2（离线分析 G1 真机 `RealDeployLogger` 日志）**
> ```text
> 请阅读 TEAM_GUIDE.md 角色 A 和 src/supermimic/utils/real_deploy_logger.py，确认当前处于 rl-project-joint-bc 分支。
> 真机原始日志位于本地 <填入原始目录，不要直接提交原大目录进 Git>，包含：<列出各目录及实验说明，如 trt_replay_smpl / torch_replay_smpl / replay_g1 / pico_teleop_success / pico_teleop_fail>。
> 请在 scripts/eval/ 下编写 analyze_real_deploy.py（严禁调用任何真机控制命令，仅做离线分析）：
> 1. 统计各运行在 init_ramp / planner_idle / pose 阶段的帧数、时长、step_ms 的 Mean/P50/P95/P99、超时比例（>20 ms）、state_age_ms、upright 最小值、effort_scale_min 最小值、max_abs_q_err 峰值，输出 results/real_deploy/real_summary.json；
> 2. 提取代表性 Pose 阶段精简时序 CSV（time_s、关键关节 cmd_q 与 q：hip_pitch/knee/ankle_pitch/shoulder_pitch、upright、effort_scale_min）至 results/real_deploy/，自动标注安全看门狗触发或限幅异常时间点；
> 3. 确认生成文件总大小适合提交 Git（单文件 < 5 MB）。
> ```

---

### 角色 B：林家栋（LAFAN1 筛选 + 三大仿真实验）

- **专属分支**：`rl-project-sim-eval`（目标合入：`rl-project`）
- **核心源码索引**：
  - Fig. 3(a) 官方评测套件（已合入 `rl-project`）：`scripts/eval/fig3a/evaluate.py`、`scripts/eval/fig3a/sonic_policy.py`、`scripts/eval/fig3a/sonic_control.json`、`scripts/eval/fig3a/summarize.py`、`scripts/eval/fig3a/run_fig3a.sh`、`scripts/eval/fig3a/README.md`
  - 已落盘的全量 BONES-SEED Fig. 3(a) 结果：`results/fig3a/imitate_sonic_bones_seed_summary.csv`、`results/fig3a/sonic_public_bones_seed_summary.csv`
  - 数据筛选与世界模型：`src/supermimic/scripts/prepare_bones_seed.py`、`src/supermimic/tasks/smpl.py`、`src/supermimic/models.py`、`src/supermimic/learners/wm_learner.py`、`src/supermimic/scripts/benchmark.py`

#### B.1 完整下载与环境准备（含拉取最新 `rl-project` 与 Release v2）

```bash
# 1. 创建工作区并克隆仓库 + 配套 mjlab_research（必须放在同级目录！）
mkdir -p ~/supermimic_ws && cd ~/supermimic_ws
git clone https://github.com/RJW2023/supermimic.git
git clone https://github.com/HybridRobotics/mjlab_research.git
(cd mjlab_research && git checkout dd51a9fcc98791a2f0b018b3c7f71a3eefd5ecdd)

# 2. 切到林家栋专属分支 rl-project-sim-eval 并合并最新 rl-project（拿到 scripts/eval/fig3a/ 与 results/fig3a/）
cd ~/supermimic_ws/supermimic
git fetch origin
git checkout -b rl-project-sim-eval origin/rl-project-sim-eval
git merge origin/rl-project

# 3. 安装 Python 3.13 锁文件依赖（Linux + CUDA GPU）
uv sync --locked

# 4. 下载并校验 GitHub Release v2 中的 imitate_sonic 70k 主权重
gh auth login   # 若尚未登录 GitHub CLI
gh release download rl-project-assets-v2 -R RJW2023/supermimic -D /tmp/sm-assets-v2
(cd /tmp/sm-assets-v2 && sha256sum -c SHA256SUMS.txt)
tar -xzf /tmp/sm-assets-v2/checkpoint-imitate-sonic-70k.tar.gz

# 5. 确认主权重与 Fig. 3(a) 套件就位
ls -lh checkpoints/imitate_sonic/step_70000 scripts/eval/fig3a results/fig3a
```
*(若需在本机同时评测公开 GEAR-SONIC ONNX，请准备包含 `model_encoder.onnx` 与 `model_decoder.onnx` 的目录并在命令行通过 `--sonic-dir` 指定。)*

#### B.2 核心仿真任务清单（前置 B0 + 三大正式实验 Exp 1 / Exp 2 / Exp 3）

1. **Sim-Exp 0（前置）：训练未见 LAFAN1 数据集的筛选、G1–SMPL 配对与打包**
   - 复用 `prepare_bones_seed.py` 的 `FeasibilityFilter`（`elevated_support`、`ground_penetration`、`floating_feet`）与名称过滤表，剔除依赖障碍物/地形/极端非平地翻滚的片段。
   - 按 clip ID 对齐 LAFAN1 的 G1 重定向轨迹与 SMPL 人体姿态，核验时长误差 ≤ 1 帧并统一重采样到 50 Hz，保存为 `datasets/lafan1-eval-paired/`（含 `smpl_frames.npy` float16 `(T, 76)` 与全部 G1 `.npy`），并导出透明筛选清单 `results/sim/lafan_filter_manifest.csv`。

2. **Sim-Exp 1（主实验 / SOTA 横向对比：零重训、纯推理，参考 SuperMimic 论文 Fig. 3(a)，筛选后的 BONES-SEED (ID) + LAFAN1 (OOD) 双基准）**
   - **定位**：专门用于**满收敛 70k 主模型 vs. 外部公开 GEAR-SONIC** 的横向对比（与 Exp 3 的短预算内部 Loss 消融错开）；**不再使用 91 条 `bones-seed-cci-smoke` 作为正式实验数据集**，统一改用 **SuperMimic 论文 Fig. 3(a) 协议**（直接调用已合入的 `scripts/eval/fig3a/evaluate.py` 与 `scripts/eval/fig3a/summarize.py`）：
     - **In-Domain（筛选后的全量 BONES-SEED，129,484 条配对轨迹）**：CCI 已跑完 `imitate_sonic`（20k/40k/70k 的 G1 与 SMPL 入口）和公开 GEAR-SONIC（`sonic-g1`、`sonic-smpl`），汇总结果已提交在 `results/fig3a/`，可直接并入最终对比表。
     - **Out-of-Domain（筛选后的未见 LAFAN1 配对集，`datasets/lafan1-eval-paired/`）**：使用 `scripts/eval/fig3a/evaluate.py` 运行全部 4 个策略入口：
       1. `imitate-sonic-g1`（`checkpoints/imitate_sonic/step_70000`）
       2. `imitate-sonic-smpl`（`checkpoints/imitate_sonic/step_70000`）
       3. `sonic-g1`（公开 GEAR-SONIC ONNX）
       4. `sonic-smpl`（公开 GEAR-SONIC ONNX）
     - 统一输出：`results/sim/exp1_fig3a_lafan_summary.csv`、`results/sim/exp1_fig3a_lafan_summary.json`、`results/sim/exp1_fig3a_lafan_per_clip.csv`（以及按 LAFAN1 动作大类拆分的 `results/sim/exp1_fig3a_lafan_category.csv`），与 `results/fig3a/` 的 BONES-SEED (ID) 汇总合并生成 `results/sim/exp1_fig3a_id_ood_summary.json`。

3. **Sim-Exp 2（世界模型保真度与吞吐基准：筛选后的 BONES-SEED (ID) vs. 筛选后的 LAFAN1 (OOD)）**
   - **同样去掉 `bones-seed-cci-smoke`，改为在筛选后的 BONES-SEED（ID）与筛选后的 LAFAN1（OOD）上对比评测** `checkpoints/imitate_sonic/step_70000`（`sim_ctx_dim=36`）的 `WorldModel.dynamics`：
     - **开环推演误差曲线（$H=1 \dots 32$ 步）**：分别从筛选后的 BONES-SEED 与筛选后的 LAFAN1 随机采样 256 个起始状态（固定种子 `seed=0`），在相同动作序列下对比 `WorldModel.dynamics` 与 MuJoCo 真实步进的 `root_pos_rmse_m`、`root_ori_err_rad`、`joint_pos_rmse_rad`、`joint_vel_rmse_rads`，输出 `results/sim/exp2_wm_horizon.csv`（含 `domain` 列区分 `bones_seed_id` 与 `lafan1_ood`）；
     - **速度吞吐基准**：在 `num_envs ∈ [64, 128, 256, 512, 1024, 2048, 4096]` 下对比 World Model rollout 与 MuJoCo 步进吞吐量（steps/s）及加速比，输出 `results/sim/exp2_throughput.csv`。
   - *(提示：若本地机器未存放完整的 129k `bones-seed-paired`，可在 CCI 节点跑 BONES-SEED ID 侧的 Exp 2，或在本地由筛选后的 BONES-SEED 评测切片运行并在 `exp2_meta.json` 中注明样本量。)*

4. **Sim-Exp 3（林家栋自训与评测：联合训练 Loss 设计消融与 1×H100 速度基准——基于已合入 `rl-project` 的 `SonicAuxLoss`）**
   - **前提与定位**：联合训练代码 `SonicAuxLoss` 已合并到 `rl-project`（提交 `7ee5397`），先在 `rl-project-sim-eval` 执行 `git fetch origin && git merge origin/rl-project` 即可直接调用全部开关。本实验与 Exp 1（70k 满收敛主模型 vs. 公开 GEAR-SONIC）彻底错开，专注于**控制变量下三路对齐各项损失的边际收益与训练吞吐开销**。
   - **统一训练硬件与变量控制**：**4 组消融实验统一在 SenseCore 集群 1 张 NVIDIA H100（80GB HBM3）上训练**（固定 `--nproc-per-node=1`、相同 `num_envs`、相同 `batch_size`、**相同较短训练步数预算如 10k–20k 步**、相同 `bones-seed-paired` 数据与 DR 配置，且统一关闭旧版 `--runner.latent-bc-weight 0.0`），确保**精度与训练速度完全可比**：
     1. **① Full `SonicAuxLoss`（Ours 完整三路对齐）**：
        `--runner.slot-mix.motion 0.5 --runner.slot-mix.smpl 0.5 --runner.latent-bc-weight 0.0 --runner.sonic-g1-recon-weight 0.01 --runner.sonic-g1-smpl-latent-weight 1.0 --runner.sonic-reencoded-smpl-g1-latent-weight 1.0`
     2. **② w/o Cycle（去再编码循环一致性）**：
        `--runner.slot-mix.motion 0.5 --runner.slot-mix.smpl 0.5 --runner.latent-bc-weight 0.0 --runner.sonic-g1-recon-weight 0.01 --runner.sonic-g1-smpl-latent-weight 1.0 --runner.sonic-reencoded-smpl-g1-latent-weight 0.0`
     3. **③ Latent-Only（去运动学解码器 `kin_decoder`，仅保留隐空间对齐）**：
        `--runner.slot-mix.motion 0.5 --runner.slot-mix.smpl 0.5 --runner.latent-bc-weight 0.0 --runner.sonic-g1-recon-weight 0.0 --runner.sonic-g1-smpl-latent-weight 1.0 --runner.sonic-reencoded-smpl-g1-latent-weight 0.0`
     4. **④ No Alignment（无辅助对齐，不加 BC，三项全为 `0.0`）**：
        `--runner.slot-mix.motion 0.5 --runner.slot-mix.smpl 0.5 --runner.latent-bc-weight 0.0 --runner.sonic-g1-recon-weight 0.0 --runner.sonic-g1-smpl-latent-weight 0.0 --runner.sonic-reencoded-smpl-g1-latent-weight 0.0`
   - **训练速度记录（1×H100）**：记录 4 组变体的稳态 `iter_per_s`、`ms_per_iter`、达目标步数的 `wall_clock_min`、相对 ④ No Alignment 的速度比 `speed_ratio`（及可选 `peak_vram_gib`），输出 `results/sim/exp3_train_speed_1xh100.csv` 及训练曲线 `results/sim/exp3_ablation_curves.csv`。
   - **统一 Fig. 3(a) 评测**：对 4 组产出的消融 checkpoint，统一调用 `scripts/eval/fig3a/evaluate.py` 评测每个变体的 `imitate-sonic-g1` 与 `imitate-sonic-smpl` 入口（覆盖筛选后的 BONES-SEED ID 与筛选后的 LAFAN1 OOD），整合精度与 1×H100 速度输出 `results/sim/exp3_loss_ablation.csv` 与 `results/sim/exp3_loss_ablation.json`。

#### B.3 完整测试与验收清单（提交前必跑）

```bash
# 1. 环境与单元测试验收
uv run --no-sync pytest -q

# 2. Fig. 3(a) 套件冒烟验证（用 LAFAN1 前 4 条快速验证 imitate_sonic + SONIC 四个入口）
MOTION_FILE=datasets/lafan1-eval-paired \
IMITATE_SONIC_CHECKPOINT=checkpoints/imitate_sonic/step_70000 \
SONIC_ONNX_DIR="$HOME/reprod/SONIC/GR00T-WholeBodyControl/gear_sonic_deploy/policy/release" \
NUM_ENVS=4 CLIP_LIMIT=4 \
bash scripts/eval/fig3a/run_fig3a.sh /tmp/fig3a-lafan-smoke

# 3. 校验所有产出的 CSV/JSON 完整、非空且无 NaN
uv run --no-sync python -c "
import json, pandas as pd
from pathlib import Path
for csv_path in sorted(Path('results/sim').glob('*.csv')):
    df = pd.read_csv(csv_path)
    assert len(df) > 0, f'Empty: {csv_path}'
    print(f'[OK] {csv_path}: rows={len(df)}, cols={list(df.columns)[:6]}')
for jp in sorted(Path('results/sim').glob('*.json')):
    print(f'[OK] {jp}: keys={list(json.loads(jp.read_text()).keys())[:6]}')
"
```

#### B.4 完整提交与合入 `rl-project` 指引

```bash
# 1. 检查状态：确认 datasets/、checkpoints/、*.npz、*.mp4 没有被追踪！
git status

# 2. 仅添加脚本与结构化 CSV/JSON 结果
git add scripts/eval/ results/sim/
git diff --cached --stat

# 3. 提交并推送至专属分支 rl-project-sim-eval
git commit -m "feat(sim-eval): update Exp1 Fig3(a) LAFAN1, Exp2 BONES-SEED/LAFAN1 WM, and Exp3 loss ablation"
git push -u origin rl-project-sim-eval

# 4. 发起 PR 合入 rl-project（便于报告组立刻拉取最新 results/sim/！）
gh pr create --base rl-project --head rl-project-sim-eval \
  --title "Update Exp1-3 simulation results (Fig 3a ID/OOD, WM fidelity, loss ablation)" \
  --body "Updates Exp1 to Fig 3(a) protocol on filtered BONES-SEED + LAFAN1, Exp2 to filtered BONES-SEED + LAFAN1, and Exp3 to joint-training SonicAuxLoss ablation."
```

#### B.5 给 AI Agent 的 Prompt 模板

> **Prompt B0（LAFAN1 筛选、G1–SMPL 配对与打包）**
> ```text
> 请阅读 TEAM_GUIDE.md 第 0 节与角色 B 的 Sim-Exp 0，核对 src/supermimic/scripts/prepare_bones_seed.py 和 src/supermimic/tasks/smpl.py，确认当前在 rl-project-sim-eval 分支。
> 原始 LAFAN1 的 G1 数据位于 <填入 G1 路径>，SMPL 数据位于 <填入 SMPL 路径>。
> 请在 scripts/eval/ 下维护 prepare_lafan_eval.py（不要破坏 prepare_bones_seed.py）：
> 1. 按 clip ID 配对 G1 与 SMPL 文件，校验源帧率与时长误差 ≤ 1 帧并重采样到 50 Hz；
> 2. 复用 prepare_bones_seed.py 中的 FeasibilityFilter（elevated_support / ground_penetration / floating_feet）并支持可配置名称过滤表；
> 3. 严格核验 SMPL Z-up、rest pose 去除与骨盆局部关节变换，按 read_packed_smpl_frames 规范输出到 datasets/lafan1-eval-paired/；
> 4. 输出 results/sim/lafan_filter_manifest.csv 并打印筛选统计；打包完成后用 scripts/eval/fig3a/evaluate.py 对前 4 条做冒烟验证。
> ```

> **Prompt B1（Exp 1：按 SuperMimic 论文 Fig. 3(a) 协议评测筛选后的 LAFAN1 并与 BONES-SEED 汇总）**
> ```text
> 请阅读 TEAM_GUIDE.md 角色 B 的 Sim-Exp 1、scripts/eval/fig3a/README.md 与 results/fig3a/ 中已有的全量 129,484 条 BONES-SEED 汇总文件，确认当前在 rl-project-sim-eval 分支且已 merge 最新 origin/rl-project。
> 1. 直接使用 scripts/eval/fig3a/evaluate.py 与 scripts/eval/fig3a/summarize.py（严格保持 Fig. 3(a) 协议，不要改写物理或奖励归一化逻辑），在 datasets/lafan1-eval-paired/ 上评测 4 个入口：
>    - imitate-sonic-g1 & imitate-sonic-smpl（checkpoints/imitate_sonic/step_70000）
>    - sonic-g1 & sonic-smpl（公开 GEAR-SONIC ONNX 目录 <填入路径>）
> 2. 导出 LAFAN1 汇总 results/sim/exp1_fig3a_lafan_summary.csv / .json、逐条明细 results/sim/exp1_fig3a_lafan_per_clip.csv 及按动作类别拆分 results/sim/exp1_fig3a_lafan_category.csv；
> 3. 结合 results/fig3a/imitate_sonic_bones_seed_summary.csv 与 sonic_public_bones_seed_summary.csv，合并生成 ID（筛选后 BONES-SEED）+ OOD（筛选后 LAFAN1）统一总表 results/sim/exp1_fig3a_id_ood_summary.json（不再包含 91 条 smoke 基准）。
> ```

> **Prompt B2（Exp 2：在筛选后的 BONES-SEED (ID) 与 LAFAN1 (OOD) 上评测世界模型 1–32 步开环误差与吞吐）**
> ```text
> 请阅读 TEAM_GUIDE.md 角色 B 的 Sim-Exp 2，以及 models.py、wm_learner.py、representations.py 和 benchmark.py，确认当前在 rl-project-sim-eval 分支。
> 请更新或编写 scripts/eval/eval_wm_horizon.py 与 scripts/eval/eval_throughput.py，使用 checkpoints/imitate_sonic/step_70000（sim_ctx_dim=36）：
> 1. eval_wm_horizon.py：分别在筛选后的 BONES-SEED（<填入路径，如 /mnt/aoss/supermimic/datasets/bones-seed-paired>）与 datasets/lafan1-eval-paired 上随机采样 256 个起始状态（seed=0），在相同策略动作序列下对比 MuJoCo 与 WorldModel.dynamics 推演 H=1..32 步的 root_pos_rmse_m、root_ori_err_rad、joint_pos_rmse_rad、joint_vel_rmse_rads，输出 results/sim/exp2_wm_horizon.csv（domain 列标记 bones_seed_id / lafan1_ood，完全移除 smoke）；
> 2. eval_throughput.py：在 num_envs ∈ [64, 128, 256, 512, 1024, 2048, 4096] 下测 World Model vs. MuJoCo 步进吞吐与加速比，输出 results/sim/exp2_throughput.csv。
> ```

> **Prompt B3（Exp 3：在 SenseCore 1×H100 上自训 4 组 `SonicAuxLoss` 消融、统计速度并按 Fig. 3(a) 评测）**
> ```text
> 请阅读 TEAM_GUIDE.md 角色 B 的 Sim-Exp 3、src/supermimic/models.py（SonicAuxLoss）、src/supermimic/runners/supermimic_runner.py 与 scripts/eval/fig3a/evaluate.py，确认当前处于 rl-project-sim-eval 分支且已 merge 最新 origin/rl-project（包含 SonicAuxLoss）。
> 请在 scripts/eval/ 下编写两套辅助脚本：
> 1. run_exp3_loss_ablation_train.sh（或 Python 启动器）：统一在 SenseCore 集群 1 张 H100（80GB HBM3，--nproc-per-node=1）上，使用相同较短训练步数预算（如 10k–20k 步）、num_envs、batch_size 和 bones-seed-paired 数据集，依次启动 4 组消融训练（全部设 --runner.latent-bc-weight 0.0）：
>    (1) full: recon=0.01, latent=1.0, cycle=1.0
>    (2) wo_cycle: recon=0.01, latent=1.0, cycle=0.0
>    (3) latent_only: recon=0.0, latent=1.0, cycle=0.0
>    (4) no_align: recon=0.0, latent=0.0, cycle=0.0
>    并从训练日志/W&B 提取稳态 iter_per_s、ms_per_iter、wall_clock_min、相对 no_align 的 speed_ratio（及可选 peak_vram_gib），导出 results/sim/exp3_train_speed_1xh100.csv 与 results/sim/exp3_ablation_curves.csv；
> 2. eval_loss_ablation.py：调用 scripts/eval/fig3a/evaluate.py 对 4 组产出的消融 checkpoint（imitate-sonic-g1 与 imitate-sonic-smpl 两个入口）分别在筛选后的 BONES-SEED（ID）与 datasets/lafan1-eval-paired（OOD）上运行统一 Fig. 3(a) 评测，合并 1×H100 训练速度字段，输出 results/sim/exp3_loss_ablation.csv 与 results/sim/exp3_loss_ablation.json（检查全部数值有限无 NaN）。
> ```

---

### 角色 C：李承坤 & 王梓鹏（最终报告与答辩统筹）

- **专属分支**：`rl-project-report`（目标合入：`rl-project`）
- **无需 GPU 或仿真环境**：报告组电脑只需 Git + Python 绘图库（`matplotlib`、`pandas`、`numpy`）+ LaTeX（本地 TeX Live / Overleaf，建议在仓库内同步维护 `report/` 源码）。

#### C.1 完整下载与环境准备（含拉取上游最新实验数据）

```bash
# 1. 克隆私有仓库并切到报告组专属分支 rl-project-report（无需克隆 mjlab_research，也无需下载大权重！）
git clone https://github.com/RJW2023/supermimic.git
cd supermimic
git fetch origin
git checkout -b rl-project-report origin/rl-project-report

# 2. 准备轻量化本地绘图环境（任意 Python 3.10+ 均可，无需 CUDA）
python3 -m venv .venv-report
source .venv-report/bin/activate
pip install matplotlib pandas numpy seaborn

# 3. 每次训练组或仿真组把新数据合入 rl-project 后，拉取最新 results/ 与源码：
git fetch origin
git merge origin/rl-project
```
*(演示视频链接登记在 `results/media/links.md`，不要把 `.mp4` 放进仓库。)*

#### C.2 双人分工与推荐报告结构（防冲突拆分）

- **成员 C1（例如李承坤）负责文件**：`report/main.tex`、`report/sections/intro.tex`、`report/sections/related.tex`、`report/sections/method.tex`、`report/figures/fig1_architecture.*`、`report/figures/fig2_state_machine.*`
  - 覆盖：Abstract、Introduction（**严格按第 0.2 节主线推进：复现 SuperMimic → 原工作仅支持 G1 关节 encoder 与 0.9 s 前瞻导致无法直接遥操 → 新增 0.18 s 因果 SMPL encoder 消除在线 IK + `SonicAuxLoss` 三路对齐双编码器联合训练 → Fig. 3(a) BONES-SEED/LAFAN1 评测、Loss 消融与 G1 真机 PICO 遥操验证**）、Related Work、RL Problem Formulation（93 维观测 / 10 帧历史 / Bryson's Rule 8 步 WM / 32 步 BPTT + 生存掩码 + GAE Critic / ReturnSampler RSI）、Methodology（配对数据 + LAFAN1 筛选协议 + **`SonicAuxLoss` 三路损失公式：`g1_recon` / `g1_smpl_latent` / `reencoded_smpl_g1_latent`** + SONIC DR & 3D 根朝向 + PICO 状态机 & TensorRT）。
- **成员 C2（例如王梓鹏）负责文件**：`scripts/eval/plot_report_figures.py`、`report/sections/experiments.tex`、`report/sections/limitations.tex`、`report/sections/contributions.tex`、`report/tables/*.tex`
  - 覆盖：自动化读取 `results/fig3a/`、`results/training/`、`results/sim/`、`results/real_deploy/` 生成全部论文级矢量图（PDF）与 LaTeX 表格：
    - **Table 1**：原版 G1 `motion` encoder vs. 新增 `smpl` encoder vs. 公开 GEAR-SONIC 输入/视界/架构对比表
    - **Table 2 & Fig. 3（Exp 1 — Fig. 3(a) 主实验）**：`imitate_sonic`（G1 & SMPL）vs. 公开 GEAR-SONIC（G1 & SMPL）在**筛选后全量 BONES-SEED（ID，129,484 条）**与**未见 LAFAN1（OOD）**上的归一化回报与失败数对比 + `imitate_sonic` 20k/40k/70k 演进曲线 + LAFAN1 动作类别拆解图
    - **Fig. 4（Exp 2 — 世界模型分析）**：(a) W&B 训练曲线；(b) 世界模型 $H=1 \dots 32$ 步在筛选后 BONES-SEED（ID）vs. LAFAN1（OOD）上的开环累积误差曲线；(c) World Model vs. MuJoCo 吞吐加速比
    - **Table 3 & Fig. 5（Exp 3 — 联合训练 Loss 设计消融）**：Full `SonicAuxLoss` vs. w/o Cycle vs. Latent-Only vs. No Alignment（不加 BC、三项全 0）的 4 组递进消融表与对比图（**同时呈现 G1/SMPL 跟踪精度与 SenseCore 1×H100 训练速度 `iter/s` / `wall_clock_min` 的精度-吞吐权衡**）
    - **Table 4 & Fig. 6（真机实验）**：Jetson Orin PyTorch vs. TensorRT 延迟分布（对比 20 ms 红线）+ 关键关节 `cmd_q` vs. `q` / `upright` / `effort_scale_min` 波形图与实拍序列帧
    - **Failure Analysis & Negative Findings、Limitations & Future Work、5 人 Individual Contributions 表与支撑材料链接核验**。

#### C.3 完整测试与质量验收清单（提交前必跑）

```bash
# 1. 自动绘图与建表测试（确保所有图表脚本在最新 results/ 上一键零报错跑通）
source .venv-report/bin/activate
python scripts/eval/plot_report_figures.py
ls -lh report/figures/*.pdf report/tables/*.tex

# 2. LaTeX 编译测试（确认无报错、无 Undefined reference / citation、无缺失图片）
cd report
latexmk -pdf -interaction=nonstopmode main.tex
grep -iE "undefined|warning: citation|warning: reference|error" main.log || echo "LaTeX log clean!"
cp main.pdf final_report.pdf
cd ..

# 3. 交叉核验检查清单（人工 + Prompt C3 必核）：
#   [ ] 正文/表格中每一个指标数字与 results/{fig3a,training,sim,real_deploy}/ 中 CSV/JSON 100% 一致
#   [ ] Method 中的 SonicAuxLoss 公式与 rl-project-joint-bc (1a560bf) 真实代码完全一致
#   [ ] 报告中不包含 91 条 smoke 基准或无重训 DR 消融，全部基于筛选后 BONES-SEED + LAFAN1 与重训 Loss 消融
#   [ ] 包含负面结果/失败案例深度分析、Limitations、5 人 Individual Contributions 表
#   [ ] 报告内附带的所有 GitHub / Demo 视频外部链接已实测可正常打开
```

#### C.4 完整提交、双人防冲突与合入 `rl-project` 指引

```bash
# 1. 清理 LaTeX 临时构建产物，防止污染仓库
rm -f report/*.aux report/*.log report/*.out report/*.fls report/*.fdb_latexmk report/*.bbl report/*.blg report/*.synctex.gz report/*.toc

# 2. 检查状态
git status

# 3. 双人防冲突：提交推送前务必先拉取同伴最新提交！
git add report/ scripts/eval/plot_report_figures.py
git commit -m "docs(report): update method, Fig 3(a) ID/OOD results, and loss ablation figures"
git pull --rebase origin rl-project-report
git push -u origin rl-project-report

# 4. 终稿完成后发起 PR 合入 rl-project
gh pr create --base rl-project --head rl-project-report \
  --title "Finalize RL course project report and figures" \
  --body "Includes verified LaTeX source, vector figures, auto-generated tables, and final_report.pdf."
```

#### C.5 给 AI Agent 的 Prompt 模板

> **Prompt C1（按 Motivation 主线与合并源码起草 Introduction & Method LaTeX）**
> ```text
> 请阅读 TEAM_GUIDE.md 全文（重点严格遵循第 0.2 节的 Motivation 推进主线），确认当前处于 rl-project-report 分支（且已 merge 最新 origin/rl-project），核对以下真实源码：
> models.py（含 MultiEncoderAE 与 SonicAuxLoss）, wm_learner.py, policy_learner.py, supermimic_runner.py, tracking_reward.py, smpl.py, representations.py, env_cfgs.py, sim_context.py, g1_teleop_policy.py, trt_runtime.py，以及 results/training/runs_meta.json。
> 请在 report/sections/ 下分别起草 intro.tex 与 method.tex（英文学术会议风格）：
> 1. intro.tex 必须按“主线：复现 SuperMimic（可微世界模型高效全身跟踪）→ 原工作痛点（仅支持 G1 关节 encoder，强依赖在线 IK 重定向且需 0.9 s 非因果前瞻，无法直接做实时遥操）→ 核心改进（新增面向实时 PICO 遥操的 0.18 s 因果 SMPL encoder + SonicAuxLoss 三路对齐双编码器联合训练）→ 验证闭环（Fig. 3(a) BONES-SEED/LAFAN1 评测 + 世界模型分析 + Loss 消融 + G1 真机部署）”四段递进展开；
> 2. method.tex 包含：(a) Problem Formulation & Differentiable World Model MBRL（93 维观测、10 帧历史、8 步 Bryson's Rule WM 损失、32 步 BPTT + 生存掩码 + GAE Critic）；(b) Unified Dual-Encoder Architecture with SonicAuxLoss（对比原版 G1 motion 0.9s stride=5 与新增 SMPL 0.18s stride=1 + 完整 3D 根朝向，严格写出 g1_recon、g1_smpl_latent、reencoded_smpl_g1_latent 三项损失公式）；(c) SONIC DR, Real-Time PICO Teleoperation & Sim-to-Real Alignment。
> ```

> **Prompt C2（一键读取 `results/` 生成论文级矢量图与 LaTeX 表格）**
> ```text
> 请阅读 TEAM_GUIDE.md 角色 C 的图表清单，检查 results/fig3a/、results/training/、results/sim/ 和 results/real_deploy/ 下现有的全部 CSV/JSON。
> 请在 scripts/eval/plot_report_figures.py 编写可重复执行的 Matplotlib 绘图与建表脚本：
> 1. 使用色盲友好学术配色与统一字号，导出 300 DPI PNG 与矢量 PDF 到 report/figures/，导出 LaTeX 表格到 report/tables/；
> 2. 自动生成：
>    - table2_fig3a_main.tex & fig3_fig3a_id_ood.pdf（基于 results/fig3a/ 全量 BONES-SEED 与 results/sim/exp1_fig3a_lafan*，对比 imitate_sonic G1/SMPL 与公开 SONIC G1/SMPL，附 20k/40k/70k 曲线及 LAFAN1 动作类别拆解）
>    - fig4_wm_and_training.pdf（W&B 训练曲线 + 筛选后 BONES-SEED(ID) vs. LAFAN1(OOD) 世界模型 1–32 步开环误差 + 吞吐加速比）
>    - table3_loss_ablation.tex & fig5_loss_ablation.pdf（基于 results/sim/exp3_loss_ablation.csv 与 results/sim/exp3_train_speed_1xh100.csv，展示 Full / w/o Cycle / Latent-Only / No Alignment 4 组的 ID/OOD 跟踪精度与 SenseCore 1×H100 训练速度对比）
>    - table4_trt_latency.tex & fig6_real_deploy.pdf（基于 results/real_deploy/ 的真机 TRT 延迟与关键关节波形）
>    若某项 CSV 暂未就绪则打印明确提示并跳过，待数据合入后重跑自动补齐；严禁硬编码或捏造数字。
> ```

> **Prompt C3（提交前对照课程 Rubric 审稿质检 + 答辩题库）**
> ```text
> 请扮演严格的 RL 课程教授，对照 5 项评分标准（Problem formulation / Technical depth / Rigorous evaluation / Report & supporting materials / Individual understanding）通读 report/ 全文，并交叉核对 results/ 下所有原始 CSV/JSON：
> 1. 列出所有公式符号前后不一致、正文数字与 CSV 不匹配、LAFAN1 筛选说明遗漏或结论缺少数据支撑的问题；
> 2. 确认文中已彻底移除 91 条 smoke 基准与无重训 DR 消融，全部采用筛选后 BONES-SEED + LAFAN1 与真实重训的 Loss 消融；
> 3. 检查是否包含负面结果与局限性分析、5 人贡献表与可访问的代码/视频链接；输出按优先级排序的修改清单，并针对 Week 13–14 现场答辩列出 10 个深度 RL 问题及要点。
> ```

---

## 3. 12.4 – 12.6 最后冲刺排期与 Week 13–14 答辩防坑

| 日期 | 王人杰 & 武瑞鑫（`rl-project-joint-bc`） | 林家栋（`rl-project-sim-eval`） | 李承坤 & 王梓鹏（`rl-project-report`） |
| :--- | :--- | :--- | :--- |
| **12.4（今天）** | 已发布 `imitate_sonic` 70k Release `v2`、已合入 `scripts/eval/fig3a/` + `results/fig3a/` + `SonicAuxLoss`（`rl-project-joint-bc`）；导出主模型 W&B 曲线并整理真机日志与录像 | 同步最新 `rl-project` + 下载 Release `v2`；按 Fig. 3(a) 跑完 **Exp 1（筛选后 LAFAN1 OOD）**、更新 **Exp 2（筛选后 BONES-SEED + LAFAN1）**，并在 SenseCore 1×H100 启动 **Exp 3（4 组 Loss 消融自训）** | 同步 `rl-project`，基于已合入的 `SonicAuxLoss` 源码完成 Method 公式与 Intro 定稿；更新 `plot_report_figures.py` 对接 Fig. 3(a) 与新 Exp 1–3 |
| **12.5** | 完成真机延迟/波形汇总与失败案例 PR 合入；剪辑上传 Demo 视频 | 完成 Exp 3 4 组消融训练、1×H100 速度统计与 Fig. 3(a) 评测并 PR 合入 `rl-project`；核对 Section 4 数值 | 拉取全部终版 CSV 一键重绘终版矢量图，完成全篇初稿、运行 Prompt C3 审稿质检与 LaTeX 终编 |
| **12.6（DDL）** | 合并全部 PR，在 `rl-project` 打交付 Tag `rl-project-final` | 最终复核 | **提交 `report/final_report.pdf` 与所有外部链接** |

### Week 13–14 现场答辩全员必答 5 题（对应评分标准 5）
1. SuperMimic 为什么能用可微世界模型一阶梯度（BPTT）训练，与无模型 PPO 的核心区别是什么？
2. 为什么世界模型只推演 32 步（0.64 s），末端为何需要 Critic 自举与软终止生存掩码？它在筛选后的 BONES-SEED（ID）与未见 LAFAN1（OOD）上开环误差表现如何？
3. 我们的 SMPL encoder 与原版 SuperMimic G1 `motion` encoder 在输入（含 3D 根朝向）、时间窗口（`stride=1` 0.18 s vs. `stride=5` 0.9 s）和因果性上有何本质区别？为什么这能消除在线 IK？
4. 联合训练中 `SonicAuxLoss` 的三项损失（`g1_recon`、`g1_smpl_latent`、`reencoded_smpl_g1_latent`）各自起什么作用？Exp 3 4 组消融（从全 0 到逐步叠加）在精度与 1×H100 训练速度上说明了什么？
5. 在 Fig. 3(a) 全量评测、未见 LAFAN1 泛化与 Unitree G1 真机部署中，你观察到的主要失败模式或性能差距是什么，背后的物理/算法原因是什么？
