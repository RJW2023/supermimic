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

> **一句话主线**：**复现 SuperMimic（G1 关节空间跟踪基线）→ 突破原工作“仅支持 G1 关节 encoder、无法直接遥操”的瓶颈 → 新增面向实时遥操作的 SMPL Encoder 并升级为双编码器联合训练 → 完成未见 LAFAN1 泛化评测与 Unitree G1 真机 PICO 遥操验证。**

```mermaid
flowchart LR
    M1["1. 主线起点：复现 SuperMimic<br/>可微世界模型 + 32 步 BPTT<br/>G1 motion encoder（离线跟踪高效）"]
    M2["2. 原工作局限（痛点）<br/>仅支持 G1 关节角输入 + 0.9 s 未来前瞻<br/>直接遥操被迫依赖在线 IK（延迟/失真）且非因果"]
    M3["3. 核心改进：引入 SMPL Encoder<br/>直接编码人体 SMPL 骨架（零在线 IK）<br/>10 帧连续 0.18 s 因果窗口 + 3D 根朝向<br/>升级 SONIC 多路 BC 双编码器联合训练"]
    M4["4. 闭环验证<br/>未见 LAFAN1 零样本泛化（OOD）<br/>SONIC MuJoCo 消融 + G1 真机 PICO 遥操"]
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
3. **核心改进：加入面向实时遥操作的 SMPL Encoder，并构建双编码器联合训练框架**
   - **零 IK、因果化的原生 SMPL Encoder**：在 SuperMimic 的共享潜在空间与共享解码器架构中新增 **`smpl` encoder**，直接消费 10 帧连续 50 Hz（`stride=1`，**0.18 s** 短时因果窗口）的骨盆局部系 24 关节点人体 SMPL 坐标 + 机器人 3D 相对根朝向，直接映射至 32 维隐空间并由共享解码器输出 29-DOF G1 动作——**整条遥操链路完全消除在线 IK 重定向**，天然适配 PICO VR 实时流；
   - **从单编码器消融演进至双编码器联合统一框架**：在保留复现基线 **`g1-only`**（同构上界）与消融基线 **`smpl-only`** 的前提下，采用 **SONIC 风格的多路 BC 对齐方式**将 `motion` 与 `smpl` 双编码器联合训练到同一共享潜在空间与共享解码器，使单个模型同时具备离线 G1 参考跟踪与实时人体遥操作能力，并借跨模态对齐增强跨具身泛化。
4. **实验闭环与真机验证**：
   - 在训练从未见过的 **LAFAN1** 数据集上检验跨具身与世界模型的**零样本 OOD 泛化**，并与 BONES-SEED 域内（ID）结果对照；
   - 通过 SONIC DR、跨仿真动力学对齐（PD 增益、惯量补偿、0.25 s 平滑接管）与 Jetson Orin TensorRT + CUDA Graph 50 Hz 部署，完成从仿真复现到 **PICO 实时遥操 Unitree G1 真机**的端到端闭环验证。

### 0.3 仓库地址与按成员分配的分支指引（必看！）

- **GitHub 私有仓库**：`https://github.com/RJW2023/supermimic.git`（受邀协作者均可克隆与下载 Release）
- **配套依赖仓库**：`https://github.com/HybridRobotics/mjlab_research.git`（已验证提交：`dd51a9fcc98791a2f0b018b3c7f71a3eefd5ecdd`，与 `supermimic` 放在同一父目录；仅训练与仿真组需要，纯写报告成员可按需跳过）
- **核心分支隔离规范**：
  - `main`（`5d377af`）与 `smpl-encoder`（`a60cfd2`）为王人杰后续长期研发主干，**课程期间严禁任何人直接向 `main` 或 `smpl-encoder` 推送改动**。
  - **`rl-project`** 为本课程唯一的统一汇总主分支（切自已合并的 `smpl-encoder` `a60cfd2`），内部用**同一套代码 + 配置参数**统一承载三类模型（G1 `motion` encoder、SMPL-only encoder、以及即将合入的 SONIC 多路 BC 联合模型），避免队友在多个割裂代码分支间反复切换。

#### 五人专属分支对照表

| 成员 | 负责模块 | 专属工作分支 | 最终合入目标 | 协作与防冲突约定 |
| :--- | :--- | :--- | :--- | :--- |
| **王人杰、武瑞鑫** | 训练（含 SONIC 多路 BC 第三分支）+ 真机测试 | **`rl-project-joint-bc`** | `rl-project` | 两人共用该分支：修改代码前先 `git pull --rebase origin rl-project-joint-bc`；训练配置与真机日志分析按不同目录分工 |
| **林家栋** | LAFAN1 筛选配对 + 全套仿真实验（Exp 0–4） | **`rl-project-sim-eval`** | `rl-project` | 独立开发 `scripts/eval/` 与 `results/sim/`，阶段性产出及时 PR 合入 `rl-project` 供报告组拉取 |
| **李承坤、王梓鹏** | 最终报告撰写、自动出图建表与审校 | **`rl-project-report`** | `rl-project` | 两人拆文件防冲突：一人主写 `report/sections/{intro,related,method}.tex`，一人主写 `report/sections/{experiments,limitations,contributions}.tex` 与 `scripts/eval/plot_report_figures.py`；每次提交前先 `git pull --rebase origin rl-project-report` |

> **如何同步其他小组最新合并进 `rl-project` 的内容**：  
> 每当有小组把成果 PR 合并到 `rl-project` 后，其他人在自己的工作分支执行：
> ```bash
> git fetch origin
> git merge origin/rl-project
> ```
> 即可无痛拿到最新的代码或 `results/` 数据，无需切换离开自己的专属分支。

### 0.4 共享数据与权重资产（GitHub Release）

- **已发布 Release v1**：`https://github.com/RJW2023/supermimic/releases/tag/rl-project-assets-v1`
  - `bones-seed-cci-smoke.tar.gz`（13.5 MB）：91 条配对 G1 + SMPL 烟雾与域内（ID）参考测试集
  - `checkpoints-acp-official-g1.tar.gz`（153.0 MB）：官方 G1 `motion` encoder（`2026-11-20_14-47-20`、`2026-11-27_19-49-36/step_60000`）
  - `checkpoints-acp-smpl-only.tar.gz`（202.2 MB）：SMPL-only encoder（`2026-11-20_14-48-20`、`2026-11-27_19-49-34/step_60000`、`2026-12-01_00-20-27/step_60000`）
  - `checkpoint-joint-2026-11-16.tar.gz`（92.7 MB）：早期联合权重快照（供林家栋提前跑通多入口评测代码）
  - `SHA256SUMS.txt`：完整性校验码
- **后续 Release v2（待发布）**：王人杰与武瑞鑫完成 SONIC 多路 BC 联合训练后发布 `rl-project-assets-v2`，林家栋拉取后一键重跑脚本即可刷新全部最终表格与图。

> **⚠️ 合并后代码与历史权重兼容性提醒（仿真与真机均需注意）**：  
> `rl-project` 基线提交 `a60cfd2` 引入了 CCI 侧的 **SONIC DR（`body_mass` 随机化，使 `SimContext` 从 33 维变为 36 维）** 与 **完整 3D 根朝向（`build_smpl_goal` 使用 `quat_inv(robot_quat)` 替代 `yaw_quat`）**。  
> 而 `rl-project-assets-v1` 中的历史权重 `world_model.pt` 均为 **33 维** `SimContext`。评测脚本加载 `world_model.pt` 时必须**自动检查 `sim_context["mean"]` 维度**：为 33 维时在构造环境前 `env_cfg.events.pop("body_mass", None)`，为 36 维（新版权重）时保留 `body_mass`；同时支持 `--smpl-ori-mode {3d,yaw}` 兼容不同训练期权重并在 `runs_meta.json` 中如实登记。

### 0.5 最终技术路线与实验对照口径

1. **SuperMimic 复现与配对数据构建**：在 BONES-SEED 数据集上复现 GenCoord 可微世界模型与 G1 `motion` encoder，构建 50 Hz 配对 G1–SMPL 数据流水线（`prepare_bones_seed.py`，99.9946% 精确 ID/镜像匹配）。
2. **基于 SONIC 多路 BC 对齐的双编码器联合训练框架（最终主方法）**：
   - `rl-project-joint-bc` 分支将双编码器联合训练升级为 **SONIC 风格的多路 BC / 跨模态隐空间对齐方式**（参考 SONIC `universal_token_modules.py`、`token_losses.py` 与 `g1_recon_and_all_latent.yaml`），替代原先简单的单向 stop-grad anchor BC；
   - **完整三组对照体系**：
     - **Baseline 1（同构上界 / 复现基线）**：`g1-only`（仅 `motion` encoder，10 帧 `stride=5`，0.9 s 前瞻）；
     - **Baseline 2（单编码器消融）**：`smpl-only`（仅 `smpl` encoder，10 帧连续 50 Hz `stride=1`，0.18 s 因果窗口，零在线 IK）；
     - **Ours（最终统一框架）**：`joint-sonic-bc`（SONIC 多路 BC 对齐联合训练的 `motion + smpl` 双编码器模型，推理时分别评测 `joint-motion` 与 `joint-smpl` 两个入口）。
   - *(最终采用的具体多路 BC 损失项与系数统一记录于 `results/training/runs_meta.json`，报告撰写严格以最终代码与该文件为准。)*
3. **未见 LAFAN1 零样本泛化评测（OOD）+ BONES-SEED（ID）双基准**：
   - 全程仅在 BONES-SEED 上训练，Exp 1 与 Exp 2 主打**训练从未见过的筛选配对 LAFAN1 数据集（OOD 零样本泛化）**，同时与 `bones-seed-cci-smoke`（91 条，ID）对比。
4. **SONIC DR / 3D 朝向、实时 PICO 遥操作与 Unitree G1 29-DOF 真机部署**：
   - 包含躯干/手腕质量惯量缩放 DR、完整 3D 根朝向、SONIC Balance Idle ↔ SMPL Pose 0.25 s 平滑接管、三类硬安全看门狗、以及 Jetson Orin 上的 TensorRT FP32 + CUDA Graph 50 Hz 推理与 `RealDeployLogger` 遥测。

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
├── checkpoints/                  # 从 GitHub Release 解压（.gitignore 已忽略，严禁入库）
├── datasets/
│   ├── bones-seed-cci-smoke/     # 从 Release v1 解压（91 条 ID 集，严禁入库）
│   └── lafan1-eval-paired/       # 林家栋筛选打包的 OOD 测试集（严禁入库，打包发 Release/网盘）
├── scripts/
│   └── eval/                     # 筛选、评测与自动出图脚本（纳入 Git）
├── results/
│   ├── training/                 # wandb_curves.csv, runs_meta.json（纳入 Git）
│   ├── sim/                      # lafan_filter_manifest.csv, exp1/2/3 CSV & JSON（纳入 Git）
│   ├── real_deploy/              # real_summary.json 与精简后的代表性时序 CSV（纳入 Git，原始大日志勿整包入库）
│   └── media/                    # 小型截图可入库，大型 .mp4 走外链并在 links.md 记录
└── report/                       # LaTeX 源码、矢量图 figures/*.pdf 与终版 final_report.pdf（纳入 Git）
```

---

## 2. 按成员分配的完整操作指引（下载 → 任务 → 测试 → 提交）

---

### 角色 A：王人杰 & 武瑞鑫（训练 + 真机测试）

- **专属分支**：`rl-project-joint-bc`（目标合入：`rl-project`）
- **核心源码索引**：`src/supermimic/scripts/train.py`、`src/supermimic/runners/supermimic_runner.py`、`src/supermimic/models.py`、`src/supermimic/tasks/smpl.py`、`src/supermimic/tasks/env_cfgs.py`、`src/supermimic/sim_context.py`、`deploy/g1`、`src/supermimic/utils/trt_runtime.py`、`src/supermimic/utils/real_deploy_logger.py`
- **SONIC 多路 BC 参考源码**：`/home/lkc/reprod/SONIC/GR00T-WholeBodyControl/gear_sonic/trl/modules/universal_token_modules.py`、`gear_sonic/trl/losses/token_losses.py`

#### A.1 完整下载与环境准备（本地工作站 / 武瑞鑫机器 / CCI）

```bash
# 1. 创建统一工作区并克隆仓库（确保 supermimic 与 mjlab_research 同级）
mkdir -p ~/supermimic_ws && cd ~/supermimic_ws
git clone https://github.com/RJW2023/supermimic.git
git clone https://github.com/HybridRobotics/mjlab_research.git
(cd mjlab_research && git checkout dd51a9fcc98791a2f0b018b3c7f71a3eefd5ecdd)

# 2. 切到专属开发分支 rl-project-joint-bc
cd ~/supermimic_ws/supermimic
git fetch origin
git checkout -b rl-project-joint-bc origin/rl-project-joint-bc

# 3. 安装 Python 3.13 环境
uv sync --locked

# 4. 如需在本地拉取已有权重与 smoke 数据集（CCI 上可直接用 /mnt/aoss）
gh release download rl-project-assets-v1 -R RJW2023/supermimic -D /tmp/sm-assets
(cd /tmp/sm-assets && sha256sum -c SHA256SUMS.txt)
for f in /tmp/sm-assets/*.tar.gz; do tar -xzf "$f"; done
```
*(若在 CCI 集群已有 `/mnt/afs/supermimic_ws/supermimic`，直接 `git fetch origin && git checkout -b rl-project-joint-bc origin/rl-project-joint-bc` 即可，勿覆盖本地 `main`/`smpl-encoder`。)*

#### A.2 核心开发与实验任务

1. **开发并训练 SONIC 风格多路 BC 对齐的联合模型（第三分支核心）**：
   - 在 `rl-project-joint-bc` 上以**配置开关**方式实现 SONIC 多路 BC 对齐，**务必保持向后兼容**（不破坏原有 `g1-only` 与 `smpl-only` 的训练入口及推理权重加载，辅助重建/循环一致性头仅训练期生效，不影响推理导出的 `actor.pt` 接口）。
   - 收敛后在 CCI 或本机导出 W&B 离线日志至 `results/training/wandb_curves.csv`，并在 `results/training/runs_meta.json` 完整记录 `g1-only`、`smpl-only`、`joint-sonic-bc` 的 commit、配置、`sim_ctx_dim`（33/36）、朝向方式（3D/yaw）与多路 BC 损失权重。
   - 将新版联合权重打包并上传为 GitHub Release `rl-project-assets-v2`（通知林家栋拉取刷新 Exp 1/2/3）：
     ```bash
     tar --mode='u+rwX,go+rX,go-w' -czf checkpoint-joint-sonic-bc.tar.gz checkpoints/<your_joint_dir>
     sha256sum checkpoint-joint-sonic-bc.tar.gz > SHA256SUMS_v2.txt
     gh release create rl-project-assets-v2 -R RJW2023/supermimic \
       --target rl-project \
       --title "RL Project Assets v2 (SONIC Multi-Way BC Joint Checkpoint)" \
       checkpoint-joint-sonic-bc.tar.gz SHA256SUMS_v2.txt
     ```
2. **Unitree G1 29-DOF 真机定量测试与日志整理**：
   - **安全前提**：必须在悬吊保护架保护下由人工操作启动，等待 `LowState ready` → 人工 Enter 进入 3 秒 `InitControl` → 落地站稳后再进 `Planner Idle` 与 `Pose`。
   - **必测 3 项**：
     1. Jetson Orin 推理延迟对比：`--backend torch` vs. `--backend trt`（先执行 `~/supermimic/deploy/g1 build-trt`），统计 `step_ms` 的 Mean / P50 / P95 / P99 与超时比例（>20 ms）；
     2. 真机数据集回放对比：`deploy/g1 replay <clip>`（SMPL 入口）vs. `deploy/g1 replay-g1 <clip>`（G1 入口），至少覆盖 `dancing_routine_1_003__A082_M` 与 1 条步态/动作片段；
     3. 真机 PICO 实时遥操（`deploy/g1 control` + 本地 `deploy/g1 pico`）：录制完整成功动作录像与日志，**并务必保留至少 1 个真实失败或安全保护触发日志**（如 `Excessive tilt`、`effort_scale_min` 饱和）供报告做负结果诊断。
   - 使用离线分析脚本汇总为 `results/real_deploy/real_summary.json` 与精简 Pose 阶段时序 CSV（仅保留关键关节与诊断列，控制体积在几 MB 内以便入库）。

#### A.3 完整测试与验收清单（提交前必跑）

```bash
# 1. 全量单元测试通过
uv run --no-sync pytest -q

# 2. 多路 BC 联合训练快速冒烟（在带 GPU 机器跑极少步数，确认前向/反向/日志无 NaN 或维度报错）
# （具体 CLI 开关以你们在 rl-project-joint-bc 上实现的为准）

# 3. 向后兼容推理测试：确认 g1-only / smpl-only / 新版 joint 都能正常无头加载运行
uv run --no-sync -m supermimic.scripts.play SuperMimic-GenCoord-G1 \
  --checkpoint-dir checkpoints/acp-smpl-only/logs/SuperMimic-GenCoord-G1/2026-11-27_19-49-34/step_60000 \
  --motion-file datasets/bones-seed-cci-smoke --initial-task smpl --viewer headless --num-steps 100

# 4. 校验导出文件非空且无 NaN（训练曲线 + 真机统计）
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
# 1. 先检查状态，确保没有误追踪大文件（.pt/.npy/.mp4/.tar.gz）
git status

# 2. 双人同分支防冲突：先拉取同伴最新提交
git pull --rebase origin rl-project-joint-bc

# 3. 暂存代码、训练曲线、元信息与精简真机汇总结果
git add src/ tests/ scripts/eval/ results/training/ results/real_deploy/
git diff --cached --stat   # 再次肉眼确认无大文件！

# 4. 提交并推送至专属分支
git commit -m "feat(joint-bc): add SONIC multi-way BC alignment and real deploy summaries"
git push -u origin rl-project-joint-bc

# 5. 发起 PR 合入 rl-project（不要合入 main 或 smpl-encoder！）
gh pr create --base rl-project --head rl-project-joint-bc \
  --title "Merge SONIC multi-way BC joint training and real G1 results" \
  --body "Includes backward-compatible joint training code, W&B curves, runs_meta.json, and real G1 summary logs."
```

#### A.5 给 AI Agent 的 Prompt 模板

> **Prompt A1（导出 W&B 训练曲线与多路 BC 元信息）**
> ```text
> 请阅读 TEAM_GUIDE.md 第 0 节与角色 A 的要求，确认当前处于 rl-project-joint-bc 分支。
> 我已准备好 g1-only、smpl-only 和 SONIC 多路 BC 联合训练三个 run 的 W&B 离线日志目录：<填入路径>。
> 请在 scripts/eval/ 下编写 export_training_curves.py：
> 1. 提取每个 run 随训练步数变化的 Loss/state、Policy/reward、Policy/value_function 及多路 BC / 隐空间对齐损失项与评估指标；
> 2. 导出至 results/training/wandb_curves.csv，并将各权重的路径、commit、sim_ctx_dim（33 或 36）、根朝向方式（3D 或 yaw）、SONIC DR 配置、多路 BC 损失项与系数写入 results/training/runs_meta.json；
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

### 角色 B：林家栋（LAFAN1 筛选 + 仿真实验）

- **专属分支**：`rl-project-sim-eval`（目标合入：`rl-project`）
- **核心源码索引**：`src/supermimic/scripts/prepare_bones_seed.py`（`FeasibilityFilter` / `resample_g1` / `read_smpl`）、`src/supermimic/tasks/smpl.py`、`src/supermimic/scripts/play_acp_smpl.py`、`src/supermimic/scripts/cci_replay.py`、`src/supermimic/utils/tracking_reward.py`、`src/supermimic/scripts/benchmark.py`、`src/supermimic/utils/sonic_pose_sim.py`、`src/supermimic/utils/g1_teleop_policy.py`

#### B.1 完整下载与环境准备（从零一步到位）

```bash
# 1. 创建工作区并克隆仓库 + 配套 mjlab_research（必须放在同级目录！）
mkdir -p ~/supermimic_ws && cd ~/supermimic_ws
git clone https://github.com/RJW2023/supermimic.git
git clone https://github.com/HybridRobotics/mjlab_research.git
(cd mjlab_research && git checkout dd51a9fcc98791a2f0b018b3c7f71a3eefd5ecdd)

# 2. 切到林家栋专属分支 rl-project-sim-eval
cd ~/supermimic_ws/supermimic
git fetch origin
git checkout -b rl-project-sim-eval origin/rl-project-sim-eval

# 3. 安装 Python 3.13 锁文件依赖（Linux + CUDA GPU）
uv sync --locked

# 4. 下载并校验 GitHub Release v1 中的现有权重与 91 条 smoke 测试集
gh auth login   # 若尚未登录 GitHub CLI
gh release download rl-project-assets-v1 -R RJW2023/supermimic -D /tmp/sm-assets
(cd /tmp/sm-assets && sha256sum -c SHA256SUMS.txt)
for f in /tmp/sm-assets/*.tar.gz; do tar -xzf "$f"; done

# 5. 确认解压结果（应看到 datasets/bones-seed-cci-smoke 和 checkpoints/）
ls -lh datasets/bones-seed-cci-smoke checkpoints/
```
*(后续王人杰发布 `rl-project-assets-v2` 并合入 `rl-project` 后，执行 `git fetch origin && git merge origin/rl-project` + `gh release download rl-project-assets-v2 -R RJW2023/supermimic -D /tmp/sm-assets-v2` 解压，即可一键重跑脚本刷新联合模型结果。)*

#### B.2 五大仿真任务清单（B0 前置 + B1–B4 核心产出）

1. **Sim-Exp 0（前置）：训练未见 LAFAN1 数据集的筛选、G1–SMPL 配对与打包**
   - 复用 `prepare_bones_seed.py` 的 `FeasibilityFilter`（`elevated_support`、`ground_penetration`、`floating_feet`）与名称过滤表（剔除依赖障碍物/地形/极端非平地翻滚片段）。
   - 按 clip ID 对齐 LAFAN1 的 G1 重定向轨迹与 SMPL 人体姿态，核验时长误差 ≤ 1 帧并统一重采样到 50 Hz，转换至 Z-up + 去除 SMPL rest pose 旋转，保存为 `datasets/lafan1-eval-paired/`（含 `smpl_frames.npy` float16 `(T, 76)` 与全部 G1 `.npy`）。
   - 导出透明筛选清单 `results/sim/lafan_filter_manifest.csv`（原始总条数、保留/拒绝原因、最终帧数、动作大类）。
2. **Sim-Exp 1（主实验）：未见 LAFAN1（OOD 零样本）+ BONES-SEED Smoke（ID 对照）跨模型评测**
   - 严格采用 CCI 对齐设置（5 ms 物理步、50 Hz 控制、无逐帧观测扰动、`action_noise=0`、10 帧连续历史、固定编码器偏置补偿、回放力矩限幅），**自动兼容 33 维与 36 维 `SimContext` 权重**。
   - 评测 4 组入口：`g1-only`、`smpl-only`、`joint-motion`、`joint-smpl`。
   - 输出 `results/sim/exp1_lafan_per_clip.csv`、`results/sim/exp1_smoke_per_clip.csv`、`results/sim/exp1_summary.json`、`results/sim/exp1_category_breakdown.csv`（指标：`completion_rate`、`mean_norm_length`、`global_mpbpe_mm`、`local_mpbpe_mm`、`body_ori_err_rad`、`mpjae_rad`、`mean_tracking_reward`）。
3. **Sim-Exp 2（世界模型保真度与吞吐基准）**
   - 在 **未见 LAFAN1（OOD）** 与 **`bones-seed-cci-smoke`（ID）** 上采样 256 个起始状态，评测 `WorldModel.dynamics` 相对 MuJoCo 在 $H=1 \dots 32$ 步的开环累积误差，输出 `results/sim/exp2_wm_horizon.csv`；
   - 改造 `benchmark.py` 支持本地 `--checkpoint-dir` 与 `--motion-file`，测 `num_envs ∈ [64..4096]` 下 World Model vs. MuJoCo 吞吐与加速比，输出 `results/sim/exp2_throughput.csv`。
4. **Sim-Exp 3（SONIC MuJoCo Sim-to-Sim 动力学对齐消融）**
   - 在 10 条代表性片段（含 `dancing_routine_1_003__A082_M`、`body_check_001__A361` 及 LAFAN1 步行/转身片段）对比完整方案 vs. 逐项关闭 PD 对齐 / 惯量与踝补偿 / 0.25 s 渐变 / 零动作噪声。
   - 输出 `results/sim/exp3_sim2sim_ablation.csv`、`results/sim/exp3_timeseries_dancing.csv`，以及完整配置下的仿真关节轨迹 `results/sim/sim_replay_dancing.csv`（供报告组做 Sim-vs-Real 波形叠加）。
   - *(若本机未装 SONIC `.venv_teleop` 与 `GR00T-WholeBodyControl-Balance.onnx`，先完成 Exp 0/1/2 并 PR 合入 `rl-project`，再与王人杰协同补跑 Exp 3。)*
5. **Sim-Exp 4（可视化对比视频）**
   - 录制 2–3 条未见 LAFAN1 与 BONES-SEED 片段的对比视频（左 `g1-only` / 中 `smpl-only` / 右 `joint-smpl`），上传外链并将链接登记在 `results/media/links.md`。

#### B.3 完整测试与验收清单（提交前必跑）

```bash
# 1. 环境与单元测试验收
uv run --no-sync pytest -q

# 2. 权重与测试集冒烟加载验证（验证代码能正常跑通无头仿真）
uv run --no-sync -m supermimic.scripts.play SuperMimic-GenCoord-G1 \
  --checkpoint-dir checkpoints/acp-smpl-only/logs/SuperMimic-GenCoord-G1/2026-11-27_19-49-34/step_60000 \
  --motion-file datasets/bones-seed-cci-smoke \
  --initial-task smpl --viewer headless --num-steps 200

# 3. LAFAN1 打包质量抽检（打包完必做！在 Viser 目视核对至少 2 条片段的 G1 与 SMPL 朝向/左右/高度一致）
uv run --no-sync -m supermimic.scripts.play_acp_smpl --viewer viser \
  --checkpoint-dir checkpoints/acp-smpl-only/logs/SuperMimic-GenCoord-G1/2026-11-27_19-49-34/step_60000 \
  --motion-file datasets/lafan1-eval-paired --port 8080

# 4. 校验所有产出的 CSV/JSON 完整、非空且无 NaN
uv run --no-sync python -c "
import json, pandas as pd
from pathlib import Path
for csv_path in sorted(Path('results/sim').glob('*.csv')):
    df = pd.read_csv(csv_path)
    assert len(df) > 0, f'Empty: {csv_path}'
    print(f'[OK] {csv_path}: rows={len(df)}, cols={list(df.columns)[:6]}')
summary = Path('results/sim/exp1_summary.json')
if summary.exists():
    print('[OK] exp1_summary.json keys:', list(json.loads(summary.read_text()).keys()))
"
```

#### B.4 完整提交与合入 `rl-project` 指引

```bash
# 1. 检查状态：确认 datasets/、checkpoints/、*.mp4 没有被追踪！
git status

# 2. 仅添加脚本与结构化 CSV/JSON 结果
git add scripts/eval/ results/sim/ results/media/links.md
git diff --cached --stat   # 确认没有超大文件

# 3. 提交并推送至专属分支 rl-project-sim-eval
git commit -m "feat(sim-eval): add LAFAN1 filter and Exp1-3 simulation evaluation results"
git push -u origin rl-project-sim-eval

# 4. 发起 PR 合入 rl-project（便于报告组立刻拉取最新 results/sim/！）
gh pr create --base rl-project --head rl-project-sim-eval \
  --title "Add LAFAN1 OOD filtering and Exp1-3 simulation evaluation results" \
  --body "Adds reproducible evaluation scripts in scripts/eval/ and verified CSV/JSON outputs in results/sim/."
```
*(若希望把筛选好的 `datasets/lafan1-eval-paired/` 共享给队友复现，请打包为 `lafan1-eval-paired.tar.gz` 发给王人杰上传到 GitHub Release，切勿直接 `git add` 进仓库。)*

#### B.5 给 AI Agent 的 Prompt 模板

> **Prompt B0（LAFAN1 筛选、G1–SMPL 配对与打包）**
> ```text
> 请阅读 TEAM_GUIDE.md 第 0 节与角色 B 的 Sim-Exp 0，核对 src/supermimic/scripts/prepare_bones_seed.py 和 src/supermimic/tasks/smpl.py，确认当前在 rl-project-sim-eval 分支。
> 原始 LAFAN1 的 G1 数据位于 <填入 G1 路径>，SMPL 数据位于 <填入 SMPL 路径>。
> 请在 scripts/eval/ 下新建 prepare_lafan_eval.py（不要破坏 prepare_bones_seed.py）：
> 1. 按 clip ID 配对 G1 与 SMPL 文件，校验源帧率与时长误差 ≤ 1 帧并重采样到 50 Hz；
> 2. 复用 prepare_bones_seed.py 中的 FeasibilityFilter（elevated_support / ground_penetration / floating_feet）并支持可配置名称过滤表（过滤非平地障碍物/极端翻滚片段）；
> 3. 严格核验 SMPL Z-up、rest pose 去除与骨盆局部关节变换，按 read_packed_smpl_frames 规范输出到 datasets/lafan1-eval-paired/（smpl_frames.npy float16 (T,76) + G1 各 .npy + motion_ends.npy + motion_names.json + joint_names.json）；
> 4. 输出 results/sim/lafan_filter_manifest.csv 并打印筛选统计；最后用 play_acp_smpl 对前 2 条保留片段做冒烟加载验证。
> ```

> **Prompt B1（Exp 1：未见 LAFAN1 + Smoke 91 跨模型批量评测）**
> ```text
> 请阅读 TEAM_GUIDE.md 第 0 节、角色 B 的 Sim-Exp 1，以及 play_acp_smpl.py、cci_replay.py 和 tracking_reward.py，确认当前在 rl-project-sim-eval 分支。
> 请在 scripts/eval/ 下新建 eval_motion_tracking.py（不修改核心源码）：
> 1. 支持 --checkpoint-dir、--encoder {motion,smpl}、--label、--dataset-tag {lafan,smoke}、--motion-file、--smpl-ori-mode {3d,yaw}；
> 2. 自动检测 world_model.pt 的 sim_ctx_dim（33 维时在创建环境前移除 body_mass 事件，36 维保留）；
> 3. 严格复用 CCI 对齐回放设置（5 ms 物理步、50 Hz 控制、无逐帧观测噪声、action_noise=0、连续 10 帧历史、固定编码器偏置补偿、回放力矩限幅），无头跑完全部片段；
> 4. 统计 completion、survived_steps、total_steps、norm_length、global_mpbpe_mm、local_mpbpe_mm、body_ori_err_rad、mpjae_rad、mean_tracking_reward 及动作类别分组，输出 results/sim/exp1_<dataset_tag>_per_clip.csv、results/sim/exp1_summary.json 和 results/sim/exp1_category_breakdown.csv。
> 先用 3 条片段冒烟测试，再跑全量并执行 B.3 校验脚本。
> ```

> **Prompt B2（Exp 2：未见 LAFAN1 世界模型 1–32 步开环误差 & 吞吐基准）**
> ```text
> 请阅读 TEAM_GUIDE.md 角色 B 的 Sim-Exp 2，以及 models.py、wm_learner.py、representations.py 和 benchmark.py，确认当前在 rl-project-sim-eval 分支。
> 请在 scripts/eval/ 下新建两个自动兼容 33/36 维 sim_ctx_dim 的脚本：
> 1. eval_wm_horizon.py：加载本地 --checkpoint-dir 与 --motion-file（分别跑 datasets/lafan1-eval-paired 与 datasets/bones-seed-cci-smoke 对比 OOD vs. ID），随机采样 256 个起始状态，对比 MuJoCo 与 WorldModel.dynamics 推演 H=1..32 步的 root_pos_rmse_m、root_ori_err_rad、joint_pos_rmse_rad、joint_vel_rmse_rads，输出 results/sim/exp2_wm_horizon.csv；
> 2. eval_throughput.py：参考 benchmark.py 改为加载本地 --checkpoint-dir 和 --motion-file（免 W&B 联网），测 num_envs ∈ [64, 128, 256, 512, 1024, 2048, 4096] 的 World Model vs. MuJoCo 吞吐与加速比，输出 results/sim/exp2_throughput.csv。
> ```

> **Prompt B3（Exp 3：SONIC MuJoCo Sim-to-Sim 动力学对齐消融）**
> ```text
> 请阅读 TEAM_GUIDE.md 角色 B 的 Sim-Exp 3，以及 sonic_pose_sim.py、g1_teleop_policy.py 和 deploy_pico.py，确认当前在 rl-project-sim-eval 分支。
> 在不破坏原代码默认行为的前提下，在 scripts/eval/ 下编写无头消融脚本 eval_sim2sim_ablation.py：
> 1. 选取 10 条代表性片段（含 dancing_routine_1_003__A082_M、body_check_001__A361 及 LAFAN1 步行/转身片段）；
> 2. 对比 Full aligned、w/o inertia & ankle comp、w/o 0.25s handoff ramp、action_noise=0.05（及未对齐 hip_pitch PD 权重，如有）；
> 3. 输出 results/sim/exp3_sim2sim_ablation.csv、results/sim/exp3_timeseries_dancing.csv 与完整配置下的 29 关节轨迹 results/sim/sim_replay_dancing.csv。
> ```

---

### 角色 C：李承坤 & 王梓鹏（最终报告与答辩统筹）

- **专属分支**：`rl-project-report`（目标合入：`rl-project`）
- **无需 GPU 或仿真环境**：报告组电脑只需 Git + Python 绘图库（`matplotlib`、`pandas`、`numpy`）+ LaTeX（本地 TeX Live / Overleaf，建议在仓库内同步维护 `report/` 源码）。

#### C.1 完整下载与环境准备（含拉取上游最新实验数据）

```bash
# 1. 克隆私有仓库并切到报告组专属分支 rl-project-report（无需克隆 mjlab_research，也无需下载 440 MB 权重！）
git clone https://github.com/RJW2023/supermimic.git
cd supermimic
git fetch origin
git checkout -b rl-project-report origin/rl-project-report

# 2. 准备轻量化本地绘图环境（任意 Python 3.10+ 均可，无需 CUDA）
python3 -m venv .venv-report
source .venv-report/bin/activate
pip install matplotlib pandas numpy seaborn

# 3. 每次训练组或仿真组把新数据合入 rl-project 后，用以下两行拉取最新 results/ 与最新方法源码：
git fetch origin
git merge origin/rl-project
```
*(若需要查看仿真/真机对比视频以截取论文关键帧，从 `results/media/links.md` 获取链接下载即可，不要把 `.mp4` 放进仓库。)*

#### C.2 双人分工与推荐报告结构（防冲突拆分）

- **成员 C1（例如李承坤）负责文件**：`report/main.tex`、`report/sections/intro.tex`、`report/sections/related.tex`、`report/sections/method.tex`、`report/figures/fig1_architecture.*`、`report/figures/fig2_state_machine.*`
  - 覆盖：Abstract、Introduction（**严格按第 0.2 节主线推进：复现 SuperMimic → 原工作仅支持 G1 关节 encoder 与 0.9 s 前瞻导致无法直接遥操 → 新增 0.18 s 因果 SMPL encoder 消除在线 IK + SONIC 多路 BC 双编码器联合训练 → 未见 LAFAN1 泛化与真机 PICO 遥操验证**）、Related Work、RL Problem Formulation（93 维观测 / 10 帧历史 / Bryson's Rule 8 步 WM / 32 步 BPTT + 生存掩码 + GAE Critic / ReturnSampler RSI）、Methodology（配对数据 + LAFAN1 OOD 筛选协议 + **SONIC 多路 BC 双编码器联合框架** + SONIC DR & 3D 根朝向 + PICO 状态机 & TensorRT）。
- **成员 C2（例如王梓鹏）负责文件**：`scripts/eval/plot_report_figures.py`、`report/sections/experiments.tex`、`report/sections/limitations.tex`、`report/sections/contributions.tex`、`report/tables/*.tex`
  - 覆盖：自动化读取 `results/` 生成全部论文级矢量图（PDF）与 LaTeX 表格（Table 2 主表 OOD LAFAN1 + ID Smoke、Fig. 3 动作类别柱状图、Fig. 4 训练曲线 + ID/OOD 世界模型开环误差 + 吞吐加速比、Table 3 & Fig. 5 Sim-to-Sim 消融、Table 4 & Fig. 6 真机 TRT 延迟与 Sim-vs-Real 波形）、Failure Cases & Negative Findings 深度剖析、Limitations & Future Work、5 人贡献表与支撑材料链接核验。

*(两人可根据习惯互换，只需坚持“不同时改同一个 `.tex` 文件”原则，并在贡献表中如实写明即可。)*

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
#   [ ] 正文/表格中每一个指标数字与 results/{training,sim,real_deploy}/ 中 CSV/JSON 100% 一致
#   [ ] Method 中的多路 BC 公式与 rl-project 最终合并代码及 results/training/runs_meta.json 完全一致
#   [ ] LAFAN1 筛选前后条数与 results/sim/lafan_filter_manifest.csv 一致
#   [ ] 包含负面结果/失败案例深度分析、Limitations、5 人 Individual Contributions 表
#   [ ] 报告内附带的所有 GitHub / Demo 视频外部链接在无痕浏览器中已实测可正常打开
```

#### C.4 完整提交、双人防冲突与合入 `rl-project` 指引

```bash
# 1. 清理 LaTeX 临时构建产物，防止污染仓库
rm -f report/*.aux report/*.log report/*.out report/*.fls report/*.fdb_latexmk report/*.bbl report/*.blg report/*.synctex.gz report/*.toc

# 2. 检查状态（仅应包含 .tex / .bib / figures/*.pdf / tables/*.tex / final_report.pdf / plot_report_figures.py）
git status

# 3. 双人防冲突：提交推送前务必先拉取同伴最新提交！
git add report/ scripts/eval/plot_report_figures.py
git commit -m "docs(report): update method section and auto-generated Exp1-5 figures"
git pull --rebase origin rl-project-report
git push -u origin rl-project-report

# 4. 终稿完成后发起 PR 合入 rl-project（12.6 前合并并打最终交付 Tag）
gh pr create --base rl-project --head rl-project-report \
  --title "Finalize RL course project report and figures" \
  --body "Includes verified LaTeX source, vector figures, auto-generated tables, and final_report.pdf."
```

#### C.5 给 AI Agent 的 Prompt 模板

> **Prompt C1（按 Motivation 主线与合并源码起草 Introduction & Method LaTeX）**
> ```text
> 请阅读 TEAM_GUIDE.md 全文（重点严格遵循第 0.2 节的 Motivation 推进主线），确认当前处于 rl-project-report 分支（且已 merge 最新 origin/rl-project），核对以下真实源码：
> models.py, wm_learner.py, policy_learner.py, tracking_reward.py, smpl.py, representations.py, env_cfgs.py, sim_context.py, g1_teleop_policy.py, trt_runtime.py，以及 results/training/runs_meta.json（若已存在）。
> 请在 report/sections/ 下分别起草 intro.tex 与 method.tex（英文学术会议风格）：
> 1. intro.tex 必须按“主线：复现 SuperMimic（可微世界模型高效全身跟踪）→ 原工作痛点（仅支持 G1 关节 encoder，强依赖在线 IK 重定向且需 0.9 s 非因果前瞻，无法直接做实时遥操）→ 核心改进（新增面向实时 PICO 遥操的 0.18 s 因果 SMPL encoder + SONIC 多路 BC 双编码器联合训练）→ 验证闭环（未见 LAFAN1 零样本泛化 + SONIC MuJoCo 消融 + G1 真机部署）”四段递进展开，并给出清晰贡献点列表；
> 2. method.tex 包含：(a) Problem Formulation & Differentiable World Model MBRL（严格写出 93 维本体观测、10 帧历史、8 步 Bryson's Rule WM 损失、32 步 BPTT + 生存掩码 + GAE Critic 公式）；(b) Unified Dual-Encoder Architecture with SONIC Multi-Way BC Alignment（对比原版 G1 motion 0.9s stride=5 与新增 SMPL 0.18s stride=1 + 完整 3D 根朝向，严格依据最终合并代码与 runs_meta.json 写出多路 BC 损失；若联合代码尚未合入则标出 TODO，严禁臆造公式）；(c) SONIC DR, Real-Time PICO Teleoperation & Sim-to-Real Alignment。
> ```

> **Prompt C2（一键读取 `results/` 生成论文级矢量图与 LaTeX 表格）**
> ```text
> 请阅读 TEAM_GUIDE.md 角色 C 的图表清单，检查 results/training/、results/sim/ 和 results/real_deploy/ 下现有的全部 CSV/JSON。
> 请在 scripts/eval/plot_report_figures.py 编写可重复执行的 Matplotlib 绘图与建表脚本：
> 1. 使用色盲友好学术配色与统一字号，同时导出 300 DPI PNG 与矢量 PDF 到 report/figures/，导出 LaTeX 表格到 report/tables/；
> 2. 自动生成：table2_main_results.tex（未见 LAFAN1 OOD + Smoke ID 双基准）、fig3_lafan_category_breakdown.pdf、fig4_wm_and_training.pdf、table3_sim2sim_ablation.tex、fig5_sim2sim_upright.pdf、table4_trt_latency.tex、fig6_sim_vs_real.pdf；若某项 CSV 暂未就绪则打印清晰提示并跳过，待数据合入后重跑自动补齐；
> 3. 严禁硬编码或捏造任何数字，全部从 CSV/JSON 读取并运行测试确认零报错。
> ```

> **Prompt C3（提交前对照课程 Rubric 审稿质检 + 答辩题库）**
> ```text
> 请扮演严格的 RL 课程教授，对照 5 项评分标准（Problem formulation / Technical depth / Rigorous evaluation / Report & supporting materials / Individual understanding）通读 report/ 全文，并交叉核对 results/ 下所有原始 CSV/JSON：
> 1. 列出所有公式符号前后不一致、正文数字与 CSV 不匹配、LAFAN1 筛选说明遗漏或结论缺少数据支撑的问题；
> 2. 检查是否包含负面结果与局限性分析、5 人贡献表与可访问的代码/视频链接；
> 3. 输出按优先级排序的修改清单，并针对 Week 13–14 现场答辩列出 10 个教授最可能向 5 位成员提出的深度 RL 问题及要点。
> ```

---

## 3. 12.2 – 12.6 冲刺排期与 Week 13–14 答辩防坑

| 日期 | 王人杰 & 武瑞鑫（`rl-project-joint-bc`） | 林家栋（`rl-project-sim-eval`） | 李承坤 & 王梓鹏（`rl-project-report`） |
| :--- | :--- | :--- | :--- |
| **12.2（今天）** | 邀请全员进私有仓；推进 SONIC 多路 BC 联合训练 | 完成下载与环境测试；完成 **Sim-Exp 0（LAFAN1 筛选配对）** 并 Viser 抽查对齐 | 克隆切分支 + 配绘图环境；确定模板，起草 Fig. 1/2 与 Section 1–2 |
| **12.3** | 推进联合训练；开展真机 TRT 延迟与数据集回放并收集日志录像 | 用 Release `v1` 权重跑通 LAFAN1 + Smoke 的 Exp 1/2/3 并提首次 PR 合入 `rl-project` | 同步 `rl-project` 拿首批 CSV，跑通 `plot_report_figures.py` 自动出图 |
| **12.4** | 发布 Release **`v2`** 联合权重；导出 W&B 曲线、真机日志分析与失败案例，PR 合入 `rl-project` | 同步 `rl-project` + 下载 `v2` 权重，**重跑 Exp 1/2/3 刷新终版 CSV** 并 PR 合入 | 同步终版数据一键重绘全部图表，完成 Section 3–6 完整初稿 |
| **12.5** | 核验 `rl-project` 整洁度；剪辑并上传 2–3 分钟 Demo 视频 | 核对 LAFAN1 筛选清单与 Section 4 数值 | 全文审校、运行 Prompt C3 质检、LaTeX 编译检查并 PR 合入 `rl-project` |
| **12.6（DDL）** | 合并全部 PR，在 `rl-project` 打交付 Tag `rl-project-final` | 最终复核 | **提交 `report/final_report.pdf` 与所有外部链接** |

### Week 13–14 现场答辩全员必答 5 题（对应评分标准 5）
1. SuperMimic 为什么能用可微世界模型一阶梯度（BPTT）训练，与无模型 PPO 的核心区别是什么？
2. 为什么世界模型只推演 32 步（0.64 s），末端为何需要 Critic 自举与软终止生存掩码？在未见 LAFAN1 上误差如何随步长累积？
3. SMPL encoder 与官方 G1 `motion` encoder 在输入（含 3D 根朝向）、时间窗口（`stride=1` 0.18 s vs. `stride=5` 0.9 s）和因果性上有何本质区别？
4. 为什么双编码器联合训练采用 SONIC 风格的多路 BC 对齐，而不是分开训练或简单单向蒸馏？它如何提升未见 LAFAN1 的跨具身泛化？
5. 在 Sim-to-Sim 和 Unitree G1 真机部署中，你观察到的最大动力学鸿沟或失败案例是什么，背后的物理/控制原因是什么？
