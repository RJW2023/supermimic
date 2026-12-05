# SuperMimic-SMPL 报告撰写技术细节参考手册

> **适用对象**：最终报告撰写与绘图成员（李承坤、王梓鹏）及答辩准备全员。  
> **基准代码与数据版本**：`rl-project` 分支最新主干（已合入 `SonicAuxLoss` 双编码器联合训练代码 `7ee5397`、Fig. 3(a) 评测套件 `1d9964a` 及 PR #2 完整仿真实验结果 `a055f84`）；主模型权重为 GitHub Release `rl-project-assets-v2` 中的 `checkpoints/imitate_sonic/step_70000`。  
> **数据真实性约定**：本文档中**所有架构维度、超参数、损失公式、控制增益与仿真实验数值均直接核验自仓库源码、70k checkpoint 张量与 `results/` 下已落盘的 CSV/JSON**；真机定量遥测指标（延迟分布、关节波形、失败案例日志）须以真机实测导出的 `RealDeployLogger` / SONIC `StateLogger` 日志为准，切勿凭空估算。

---

## 目录

1. [双编码器联合训练技术细节（`rl-project` 源码与 `imitate_sonic` 70k）](#1-双编码器联合训练技术细节rl-project-源码与-imitate_sonic-70k)
2. [mjlab 仿真环境与数据集回放实验技术细节及实测结果](#2-mjlab-仿真环境与数据集回放实验技术细节及实测结果)
3. [Unitree G1 29-DOF 真机部署技术细节（SuperMimic 70k / GEAR-SONIC 遥操与 SuperMimic 回放）](#3-unitree-g1-29-dof-真机部署技术细节supermimic-70k--gear-sonic-遥操与-supermimic-回放)
4. [报告章节、源码文件与数据文件映射速查表](#4-报告章节源码文件与数据文件映射速查表)

---

## 1. 双编码器联合训练技术细节（`rl-project` 源码与 `imitate_sonic` 70k）

### 1.1 问题定义、状态表征与观测空间（Unitree G1 29-DOF）

本系统基于 `mjlab`（MuJoCo Warp GPU 物理仿真）构建 Unitree G1 29-DOF 平地全身运动跟踪任务 `SuperMimic-GenCoord-G1`（详见 `src/supermimic/tasks/env_cfgs.py`、`src/supermimic/representations.py`、`src/supermimic/utils/gencoord_helpers.py`）：

- **仿真与控制频率**：物理步长 $\Delta t_{\text{sim}} = 0.005\text{ s}$（200 Hz，MuJoCo `iterations=10, ls_iterations=20`），控制抽帧 `decimation = 4`，策略控制步长 $\Delta t = 0.02\text{ s}$（**50 Hz**）。
- **动作空间（29 维）**：策略输出原始动作 $a_t \in \mathbb{R}^{29}$，在仿真与世界模型内映射为目标关节位置：
  $$q^{\text{cmd}}_t = a_t \odot s_{\text{act}} + q_{\text{default}}$$
  其中 $q_{\text{default}}$ 为 `KNEES_BENT_KEYFRAME` 站立参考角，$s_{\text{act}}$ 为各关节动作缩放因子（详见 [§2.1 执行器参数表](#21-mjlab-mujoco-warp-仿真环境配置与执行器参数)）。
- **广义坐标状态表征（`GenCoordRepresentation`）**：
  - 完整状态 `full_state`（71 维）：$[p_{\text{root}}(3),\; q_{\text{root}}(4),\; q_j(29),\; v_{\text{root}}^w(3),\; \omega_{\text{root}}^w(3),\; \dot{q}_j(29)]$。
  - 辅助世界位姿 `aux_state`（7 维）：$[p_{\text{root}}(3),\; q_{\text{root}}(4)]$（标量在前 $w, x, y, z$）。
  - 局部紧凑表征 `rep_state`（**68 维**）：$[z(1),\; g_b(3),\; v_b(3),\; \omega_b(3),\; q_j(29),\; \dot{q}_j(29)]$，其中 $g_b = R(q_{\text{root}})^\top [0,0,-1]^\top$ 为机体系重力方向，$v_b, \omega_b$ 为机体系线/角速度（避免航向奇异点）。
  - **动力学预测与半隐式子步积分（`apply_prediction`）**：世界模型 MLP 输出加速度级增量 $\hat{\delta} = [\Delta v_b(3),\; \Delta \omega_b(3),\; \Delta \dot{q}_j(29)] \in \mathbb{R}^{35}$，引入半隐式子步系数 $c = \frac{\text{decimation}+1}{2\cdot\text{decimation}} = \frac{5}{8} = 0.625$ 解析积分出下一帧状态：
    $$\dot{q}_{j,t+1} = \dot{q}_{j,t} + \Delta \dot{q}_j, \qquad q_{j,t+1} = q_{j,t} + (\dot{q}_{j,t} + c\,\Delta \dot{q}_j)\Delta t$$
    $$p_{t+1} = p_t + R(q_t)(v_b + c\,\Delta v_b)\Delta t, \qquad q_{t+1} = \text{QuatIntegrate}\!\big(q_t,\; R(q_t)(\omega_b + c\,\Delta \omega_b),\; \Delta t\big)$$
    再将新速度旋转至新机体系并导出 $z_{t+1}, g_{b,t+1}$，确保世界模型推演的每一步均满足运动学自洽。

- **部署可观测本体状态（`actor_obs="proprio"`，单帧 93 维 × 10 帧历史 = 930 维）**：

| 本体通道 | 维度 | 含义 | 训练期均匀噪声半宽（`PROPRIO_NOISE_HALF_WIDTHS`） |
| :--- | :---: | :--- | :---: |
| `projected_gravity` | 3 | 骨盆机体系单位重力投影 $g_b$ | $\pm 0.05$ |
| `base_ang_vel` | 3 | IMU 机体系角速度 $\omega_b$（rad/s） | $\pm 0.20$ |
| `joint_pos` | 29 | 相对默认角的带偏置关节角 $(q_j + b_{\text{enc}}) - q_{\text{default}}$（rad） | $\pm 0.01$ |
| `joint_vel` | 29 | 关节角速度 $\dot{q}_j$（rad/s） | $\pm 0.50$ |
| `actions` | 29 | 上一拍原始策略动作 $a_{t-1}$ | $0.0$ |
| **合计（单帧 / 10 帧）** | **93 / 930** | 10 帧滑窗（0.20 s，按时间最旧到最新排列） | 真实仿真与世界模型想象共享同一噪声规范 |

- **领域随机化与世界模型上下文（`SimContext`，36 维，详见 `src/supermimic/sim_context.py` 与 `env_cfgs.py`）**：
  世界模型与 Critic 显式以归一化环境物理参数 $c_{\text{sim}} \in [-1, 1]^{36}$ 为条件（部署 Actor **不可见**）：

| 随机化事件 | `sim_ctx` 维度 | 作用对象 | 训练随机化范围 | 备注 |
| :--- | :---: | :--- | :--- | :--- |
| `foot_friction` | 1 | 左右脚 14 个碰撞体（共享采样） | $[0.3,\; 1.2]$ | `shared_random=True`，回放评测固定 `1.0` |
| `base_com` | 3 | `torso_link` 质心偏移（m） | $x\in[-0.04, 0.06]$，$y,z\in[-0.05, 0.05]$ | $x$ 轴前移对齐 G1 实机躯干质心分布 |
| `encoder_bias` | 29 | 全部 29 关节编码器零偏（rad） | $[-0.01,\; 0.01]$ | 启动采样一次，每回合内恒定 |
| `body_mass` | 3 | `torso_link`、左右 `wrist_yaw_link` | 缩放系数 $[0.8,\; 2.5]\times$ | 对齐 SONIC `level0_4`，等比例缩放质量与惯量且不改 `body_ipos` |
| `push_robot` | —（瞬态） | 机器人根节点速度推扰 | 间隔 $4.0\text{–}6.0\text{ s}$ | 线速度 $x,y\in[-0.5,0.5], z\in[-0.2,0.2]$ m/s；角速度 $r,p\in[-0.52,0.52], y\in[-0.78,0.78]$ rad/s |

---

### 1.2 双目标编码器与共享解码器架构（`MultiEncoderAE`）

核心模型定义于 `src/supermimic/models.py`，实测维度已从 `checkpoints/imitate_sonic/step_70000/{actor,world_model,critic,sonic_aux}.pt` 逐层核验：

```mermaid
flowchart LR
    subgraph Encoders["双目标编码器 (MultiEncoderAE)"]
        G1In["G1 Motion 目标<br/>640D: 10帧 stride=5 (0.9s)<br/>29 q_ref + 29 dq_ref + 6 rot6d"] --> G1Norm["GoalNorm (640)"] --> G1Enc["G1 Encoder MLP<br/>640→2048→1024→512→256→32"]
        SMPLIn["人体 SMPL 目标<br/>780D: 10帧 stride=1 (0.18s)<br/>24×3 骨盆局部关节点 + 6 3D rot6d"] --> SMPLNorm["GoalNorm (780)"] --> SMPLEnc["SMPL Encoder MLP<br/>780→2048→1024→512→256→32"]
    end

    G1Enc -->|"pre-tanh h_g1 (32)"| Tanh["tanh 瓶颈<br/>z ∈ (-1, 1)^32"]
    SMPLEnc -->|"pre-tanh h_smpl (32)"| Tanh

    subgraph SharedDec["共享动作解码器 (部署时保留)"]
        Hist["10 帧本体历史<br/>10×93 = 930D"] --> ObsNorm["ObsNorm (93)"] --> Cat["拼接 [z, hist_norm]<br/>32 + 930 = 962D"]
        Tanh --> Cat
        Cat --> Dec["Shared Decoder MLP<br/>962→2048→1024→512→256→29"] --> Act["29-DOF 动作 a_t"]
    end

    subgraph TrainOnly["仅训练期模块 (不进入 actor.pt)"]
        Tanh -->|"z_all (32)"| KinDec["SonicAuxLoss.kin_decoder<br/>32→512→1024→1024→640"]
        KinDec -->|"重建 G1 目标 g_hat"| ReconL["L_g1_recon (w=0.01)"]
        KinDec -->|"仅非锚点槽位再编码"| ReEnc["重入 G1 Encoder → h_reenc"]
        ReEnc --> CycL["L_cycle (w=1.0)"]
        G1Enc -.->|"h_g1 vs h_smpl"| LatL["L_latent (w=1.0)"]
        SMPLEnc -.-> LatL
    end
```

#### 双编码器及公开 GEAR-SONIC 目标空间对比

| 维度 | SuperMimic G1 `motion` 编码器（锚点） | SuperMimic `smpl` 编码器（Ours 遥操入口） | 公开 GEAR-SONIC `smpl` 编码器（对照基线） |
| :--- | :--- | :--- | :--- |
| **输入模态** | G1 29 关节参考角 + 关节速度 + 相对根朝向 | **纯人体 SMPL 24 骨盆局部关节点 + 相对 3D 根朝向** | 人体 SMPL 24 关节点 + 相对 3D 根朝向 + **6 维 G1 腕部关节角目标** |
| **时间窗口** | 10 帧，`stride=5`（间隔 0.1 s，前瞻 **0.90 s**） | 10 帧连续，`stride=1`（间隔 0.02 s，窗口 **0.18 s**） | 10 帧连续，`stride=1`（窗口 **0.18 s**） |
| **单帧 / 总维度** | $(29 + 29 + 6) \times 10 = \mathbf{640}$ | $(24 \times 3 + 6) \times 10 = \mathbf{780}$ | $(24 \times 3 + 6 + 6) \times 10 = \mathbf{840}$（打包于 1762D 统一输入） |
| **根朝向表示** | 3D 相对旋转矩阵前两列（`rot6d`） | 全 3D 相对旋转 $q_{\text{robot}}^{-1} \otimes q_{\text{smpl}}$ 的 `rot6d`（含 pitch/roll 倾斜感知） | 全 3D 相对旋转 `rot6d`（`smpl_anchor_orientation_10frame_step1`） |
| **隐空间瓶颈** | 32 维连续 `tanh` | 32 维连续 `tanh`（与 G1 共享同一隐空间） | 64 维离散 FSQ 量化 token（`2×32` 逐维取整归一化） |
| **训练期目标噪声** | 无 | 均匀噪声 $\mathcal{U}(-0.05, 0.05)$（对齐 SONIC） | 均匀噪声 $\mathcal{U}(-0.05, 0.05)$ |
| **是否需要在线 IK** | 需要（遥操时须将人体重定向为 G1 29 关节） | **零在线 IK**（直接消费 SMPL 骨架流） | 需映射腕部 6 自由度目标角 |

#### 全网络精确结构表（均采用 `Linear → LayerNorm → GELU` 隐藏块，末端线性输出）

| 模块 | 保存文件 | 输入维度 | 隐藏层宽度 | 输出维度 | 归一化机制 |
| :--- | :--- | :---: | :--- | :---: | :--- |
| `encoders.motion` | `actor.pt` | 640 | `(2048, 1024, 512, 256)` | 32 (`tanh`) | `_CudaGraphNormalization(640)` |
| `encoders.smpl` | `actor.pt` | 780 | `(2048, 1024, 512, 256)` | 32 (`tanh`) | `_CudaGraphNormalization(780)` |
| `encoders.velocity` | `actor.pt` | 3 | `(2048, 1024, 512, 256)` | 32 (`tanh`) | 联合训练中 `slot_mix=0.0`（保留槽位结构） |
| `decoder` | `actor.pt` | $32 + 10\times 93 = 962$ | `(2048, 1024, 512, 256)` | 29 | 共享 `obs_normalizer(93)` |
| `Dynamics.mlp` | `world_model.pt` | $68 + 29 + 36 = 133$ | `(2048, 2048, 2048)` | 35 | `state_normalizer(68)` + `action_normalizer(29)` + `sim_context(36)` |
| `Critic` | `critic.pt` | $68 + 670 + 36 = 774$ | `(256, 128)` | 1 | 特权输入（`rep_state` + 含 `rel_pos_b` 的 670D `wm_goal` + `sim_ctx`） |
| `SonicAuxLoss.kin_decoder` | `sonic_aux.pt` | 32 | `(512, 1024, 1024)` | 640 | 仅训练期存在，不污染部署权重 `actor.pt` |

> **工程细节**：`_CudaGraphNormalization` 继承自 `rsl_rl.modules.EmpiricalNormalization`，改用 `std_buf.copy_(self._std)` 原地刷新标准差缓冲区，避免重建张量导致 CUDA Graph 捕获的数据指针失效。

---

### 1.3 可微世界模型、32 步 BPTT Actor-Critic 与 `SonicAuxLoss` 三路对齐

#### (1) 世界模型监督训练（`WorldModelLearner`，`src/supermimic/learners/wm_learner.py`）

从回放缓冲区采样长度为 $H_{\text{wm}} = 8$ 步的真实仿真轨迹片段（每更新周期 `num_batches=10`, `batch_size=2048`），以初始状态 $s_0$ 与固定 $c_{\text{sim}}$ 自回归推演 7 次动作转移（预测 $t=1,\dots,7$），采用 **Bryson's Rule** 对各物理量通道按标称误差平方倒数 $w_k = 1/\sigma_k^2$ 加权并按通道宽度加权平均：

$$\mathcal{L}_{\text{wm}} = \frac{\sum_{k \in \mathcal{G}} d_k \, w_k \, \text{MSE}(\hat{x}_k, x_k)}{\sum_{k \in \mathcal{G}} d_k}, \qquad w_k = \frac{1}{\sigma_k^2}$$

其中通道组 $\mathcal{G}$ 为：
- `root_pos`（$d=3$）：$\sigma = 0.01\text{ m}$（$w=10^4$）；
- `root_ori`（$d=9$）：旋转矩阵展平后乘 $\sqrt{1/2}$，使通道平方差等于 $\frac{1}{2}\|\Delta R\|_F^2 = 2(1-\cos\theta) = \theta^2 + O(\theta^4)$，标称误差 $\sigma = 0.02\text{ rad}$（$w=2500$）；
- `joint_pos`（$d=29$）：$\sigma = 0.10\text{ rad}$（$w=100$）；
- `joint_vel`（$d=29$）：$\sigma = 3.14\text{ rad/s}$（$w\approx 0.101$）。

#### (2) 跟踪奖励、软终止与 32 步 BPTT Actor-Critic（`tracking_reward.py`、`world_model_env.py`、`policy_learner.py`）

- **跟踪奖励函数**（在 14 个关键刚体上计算，其中局部体位姿按预测根部 `xy + yaw` 重锚定 `_reanchor_targets`）：
  $$r_t = \Delta t \left(\sum_{m=1}^{6} \alpha_m \exp\!\left(-\frac{e_m^2}{\sigma_m^2}\right) - 0.1\,\|a_t - a_{t-1}\|_2^2 - 2.0\,\sum_{j=1}^{29}\big[\max(q_j^{\text{lo}} - q_j, 0) + \max(q_j - q_j^{\text{hi}}, 0)\big]\right)$$
  6 项高斯跟踪核参数为：全局根位置 $(\alpha=0.5, \sigma=0.3\text{ m})$、全局根朝向 $(\alpha=0.5, \sigma=0.4\text{ rad})$、相对 14 体位置均值 $(\alpha=1.0, \sigma=0.3\text{ m})$、相对 14 体朝向均值 $(\alpha=1.0, \sigma=0.4\text{ rad})$、全局 14 体线速度均值 $(\alpha=1.0, \sigma=1.0\text{ m/s})$、全局 14 体角速度均值 $(\alpha=1.0, \sigma=3.14\text{ rad/s})$。正奖励权重总和为 $W_{\max}=5.0$，单步奖励上界 $r_{\max} = 5.0 \times 0.02 = 0.10$。软关节限位系数为 `soft_joint_pos_limit_factor = 0.9`。
- **可微软终止概率与生存掩码**（`termination_softness` $\tau = 0.05$）：
  $$p_t = \sigma\!\left(\frac{\max\!\big(|z_{\text{ref}} - z_t|/0.25,\; |g_{z,\text{ref}} - g_{z,t}|/0.80\big) - 1}{\tau}\right), \qquad S_t = \prod_{k=0}^{t-1}(1 - p_k)$$
- **32 步短视界 BPTT 与末端 Critic 自举**（$H = 32$ 步 = $0.64\text{ s}$，$\gamma = 0.99$，$V_{\max} = r_{\max}/(1-\gamma) = 10.0$）：
  冻结世界模型与表征参数，在 batch 大小 `policy.batch_size = 4096` 上沿可微动力学回传一阶策略梯度：
  $$R_{\text{imag}} = \sum_{t=0}^{H-1} \gamma^t S_t r_t + \gamma^H S_H \min\!\big(V_\phi(s_H^{\text{critic}}),\; V_{\max}\big)$$
- **特权 Critic 更新**：对 32 步想象轨迹用软终止折扣 GAE（$\gamma=0.99,\ \lambda=0.95$）计算目标回报（限幅至 $V_{\max}$），在展平后的 $32B$ 个样本上执行 **5 个 epoch × 4 个随机 minibatch** 的 MSE 拟合，梯度范数裁剪 `max_norm = 1.0`。

#### (3) SONIC 风格三路辅助对齐损失（`SonicAuxLoss`，`src/supermimic/models.py`）

在双编码器联合训练中，每个 batch 按 `slot_mix = {"motion": 0.5, "smpl": 0.5}` 划分为前半段锚点槽位 $\mathcal{B}_{\text{g1}}$ 与后半段非锚点槽位 $\mathcal{B}_{\text{smpl}}$，两条路径共享同一运动跟踪奖励，同时在想象视界的每一步 $t \in \{0,\dots,H-1\}$ 施加三项跨模态对齐约束（记归一化目标 $\tilde{g}_{\text{g1}} = \text{sg}(\text{Norm}_{\text{g1}}(g_{\text{g1}}))$、$\tilde{g}_{\text{smpl}} = \text{sg}(\text{Norm}_{\text{smpl}}(g_{\text{smpl}}))$，各编码器 **pre-`tanh`** 隐向量 $h = E(\tilde{g})$，post-`tanh` 隐向量 $z = \tanh(h)$）：

1. **G1 运动学重建损失（`g1_recon`，默认权重 $\lambda_{\text{recon}} = 0.01$）**：
   训练期辅助解码器 $D_{\text{kin}}: \mathbb{R}^{32}\to\mathbb{R}^{640}$ 对**所有活跃槽位**（G1 与 SMPL 拼接后的 $z_{\text{all}}$）重建归一化 G1 目标，强制共享隐空间保留完整全身运动学信息：
   $$\mathcal{L}_{\text{recon}}^{(t)} = \text{MSE}\!\big(D_{\text{kin}}(z_{\text{all}}^{(t)}),\; \tilde{g}_{\text{g1}}^{(t)}\big)$$
2. **跨模态 Pre-`tanh` 隐空间对齐损失（`g1_smpl_latent`，默认权重 $\lambda_{\text{lat}} = 1.0$）**：
   在非锚点（SMPL）槽位上，将 SMPL 编码器的 pre-`tanh` 隐向量直接对齐至同一状态对应的 G1 锚点编码器 pre-`tanh` 隐向量（避开 `tanh` 饱和区梯度消失）：
   $$\mathcal{L}_{\text{lat}}^{(t)} = \text{MSE}\!\big(h_{\text{smpl}}^{(t)}[\mathcal{B}_{\text{smpl}}],\; h_{\text{g1}}^{(t)}[\mathcal{B}_{\text{smpl}}]\big)$$
3. **循环一致性再编码损失（`reencoded_smpl_g1_latent`，默认权重 $\lambda_{\text{cyc}} = 1.0$）**：
   将 SMPL 槽位经 $D_{\text{kin}}$ 重建出的 G1 目标 $\hat{g}_{\text{g1}}^{\text{smpl}} = D_{\text{kin}}(z_{\text{smpl}}^{(t)})$ 重新送入 G1 编码器 $E_{\text{g1}}$ 再编码，约束其 pre-`tanh` 隐向量与原始 G1 锚点隐向量一致：
   $$\mathcal{L}_{\text{cyc}}^{(t)} = \text{MSE}\!\big(E_{\text{g1}}(\hat{g}_{\text{g1}}^{\text{smpl}}),\; h_{\text{g1}}^{(t)}[\mathcal{B}_{\text{smpl}}]\big)$$

总 Actor 优化目标（关闭旧版 post-`tanh` 单向停梯度 BC，即 `latent_bc_weight = 0.0`；默认 `sonic_detach_anchor = False` 双向对齐，与 SONIC 发布一致）：

$$\mathcal{L}_{\text{actor}} = \mathbb{E}\!\left[-R_{\text{imag}}\right] + \frac{1}{H}\sum_{t=0}^{H-1}\Big(\lambda_{\text{recon}}\mathcal{L}_{\text{recon}}^{(t)} + \lambda_{\text{lat}}\mathcal{L}_{\text{lat}}^{(t)} + \lambda_{\text{cyc}}\mathcal{L}_{\text{cyc}}^{(t)}\Big)$$

#### (4) 关键训练工程与超参数汇总

| 项目 | 源码默认/主训练配置 | 实现机制与作用 |
| :--- | :--- | :--- |
| **优化器组合** | `Muon`（隐藏矩阵）+ Fused Capturable `Adam`（其余参数） | `lr = 2e-4`；Policy Adam $\beta_2=0.95$ 加速梯度尖峰后 EMA 恢复；Muon 启用 `adjust_lr_fn="match_rms_adamw"`；2 卡 NCCL 支持 `_ShardedMuonStep` 梯度分片更新 |
| **梯度裁剪** | WM / Critic: `max_norm=1.0`；Policy: `max_norm=1.0` + `clip_value=0.1` | 抑制 32 步 BPTT 沿非线性接触动力学反传时的梯度爆炸 |
| **回放比例与采样** | `replay_ratio = 16`，`buffer_size = 1000` 步，`num_envs = 4096`（全量） | 历史滑窗采用 `sample_causal` 因果取窗并对回合起点之前槽位共享最旧实帧噪声 |
| **冻结帧增强** | `freeze_frame_prob = 0.1`（32 步内随机冻结） | 50% 从推演起点冻结、50% 中途随机冻结，冻结后参考速度置零，显著增强静止站立稳健性 |
| **回报驱动 RSI** | `ReturnSampler`（`explore=0.5`, `focus=0.4`, `keep=0.1`, `steepness=25.0`, `memory=256`, `horizon=20`） | 按 bin 统计策略实得折扣回报 $V[b]$，对低回报难动作做 softmax 聚焦，并用 `effort` 平方记忆防止已学难动作遗忘 |
| **CUDA 加速栈** | PyTorch CUDA 13.0 + Warp CUDA 13.4 + `torch.compile` + `CapturedUpdate` CUDA Graph | 预热 3 步（分布式 11 步）后将整轮 WM/Policy 更新捕获为静态 CUDA Graph 重放；支持可选 `SUPERMIMIC_BF16_LINEAR=1` |
| **G1 大腿增益对齐** | `_align_hip_pitch_pd`：$K_p=99.10,\ K_d=6.31$ | 训练环境直接将左右 `hip_pitch` PD 增益对齐 SONIC 真机参数，缩小 Sim-to-Real 差距 |

---

### 1.4 数据集预处理、配对与物理可行性筛选（BONES-SEED 与 LAFAN1）

数据准备流水线定义于 `src/supermimic/scripts/prepare_bones_seed.py`（LAFAN1 复用同一筛选器，见 `scripts/eval/prepare_lafan_eval.py` 与 `results/sim/lafan_preprocessing.json`）：

1. **名称黑名单过滤**：包含 42 类非平地/依赖障碍物/坐卧/极端翻滚关键词（如 `chair`, `stair`, `box_`, `climb`, `handstand`, `cartwheel`, `sit_`, `fence` 等），以及手工剔除 `kick_back_001__A493`。
2. **MuJoCo 运动学可行性筛选（`FeasibilityFilter`）**：对重采样至 50 Hz 的 G1 轨迹逐帧前向运动学计算最低刚体高度 $h_{\min}(t)$ 与 14 个脚底碰撞体对平地面的几何距离，按以下三条规则拒绝：
   - **`elevated_support`**：$h_{\min}(t) > 0.20\text{ m}$ 连续出现 $\ge 30$ 帧（0.6 s）；
   - **`ground_penetration`**：存在任意帧 $h_{\min}(t) < -0.12\text{ m}$，或超过 80% 帧 $h_{\min}(t) < -0.08\text{ m}$；
   - **`floating_feet`**：在满足直立（$1 - 2(q_x^2 + q_y^2) > 0.9$）、站立高度（$z \in (0.60, 0.85)\text{ m}$）与静止（$\|v_{\text{root}}\| < 0.1\text{ m/s}$ 且关节速度 RMS $< 0.5\text{ rad/s}$）门控连续 $\ge 25$ 帧期间，全部 14 个脚底碰撞体距地均 $> 0.02\text{ m}$ 连续 $\ge 25$ 帧。
3. **SMPL 坐标系对齐与打包格式**：
   - 将原始 Y-up `pose_aa` 根旋转转换为 Z-up 并去除 SMPL rest 姿态：$R_{\text{root}} = R_x(90^\circ)\,R(\text{rotvec}_0)\,R_{\text{rest}}^{-1}$（$q_{\text{rest}} = [0.5, 0.5, 0.5, 0.5]$）；
   - 通过 SLERP / 线性插值统一重采样至 50 Hz（要求 G1 与 SMPL 源时长偏差 $\le 1$ 源帧），将 24 个关节点减骨盆原点并旋转至骨盆局部系，按 `float16` 存储为 `smpl_frames.npy`（每帧 76 维 = 72 局部关节坐标 + 4 根四元数）。
4. **两大评测基准规模统计**：
   - **BONES-SEED（In-Domain 训练集与全量域内测试库）**：由 142,220 条原始 G1 筛选配对得到 **129,484 条**配对轨迹、**47,236,406 帧**（50 Hz，约 262.4 小时；社区 129,491 筛选清单与公开 131,455 SMPL PKL 的精确配对覆盖率达 **99.9946%**）。
   - **LAFAN1（Out-of-Domain 零样本测试集）**：Ubisoft LAFAN1 共 77 条原始 BVH，其中 Unitree 公开重定向集提供 40 条 G1 参考轨迹；经同名/可行性过滤剔除 1 条 `ground_penetration` 和 1 条 `elevated_support` 后，最终保留 **38 条**配对轨迹、**420,398 帧**（50 Hz，约 2.34 小时，覆盖 `walk`, `run`, `sprint`, `jumps`, `dance`, `fight`, `fightAndSports`, `fallAndGetUp` 8 大类别）。经全量 ID 审计，77 条 LAFAN1 与 142,220 条 BONES-SEED **零重叠**。

---

## 2. mjlab 仿真环境与数据集回放实验技术细节及实测结果

### 2.1 mjlab (MuJoCo Warp) 仿真环境配置与执行器参数

所有仿真实验均在 `mjlab`（基于 `mujoco_warp` GPU 物理引擎）的 `SuperMimic-GenCoord-G1` 平地环境上执行，配备橡胶手 29-DOF G1 模型（`g1.xml`）：

- **物理步进与碰撞**：$\Delta t_{\text{sim}} = 0.005\text{ s}$（200 Hz），`decimation = 4`（50 Hz 策略控制）；脚底 14 个碰撞体 `condim=3, priority=1`（摩擦锥接触），其余体 `condim=1`；大规模并行评测可通过 `--nconmax / --njmax` 显式配置接触/约束容量防止求解器溢出。
- **G1 29 关节执行器参数对照表**（`g1_constants.py` + `env_cfgs.py` + `sonic_control.json`，默认角均采用 `KNEES_BENT_KEYFRAME` / `SONIC_DEFAULT_Q`）：

| 关节组 | 电机类型 | SuperMimic $K_p$ / $K_d$ | GEAR-SONIC $K_p$ / $K_d$ | 力矩上限 (N·m) | Armature ($\text{kg}\cdot\text{m}^2$) | SuperMimic / SONIC `action_scale` | 默认角 $q_{\text{default}}$ (rad) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `hip_pitch` (×2) | 7520_14 → 对齐 7520_22 | **99.10 / 6.31**（已对齐 SONIC） | 99.10 / 6.31 | 88 / 139 | 0.01018 / 0.02510 | 0.5475 / 0.3507 | -0.312 |
| `hip_roll`, `knee` (×4) | 7520_22 | 99.10 / 6.31 | 99.10 / 6.31 | 139.0 | 0.02510 | 0.3507 / 0.3507 | roll: 0.0, knee: 0.669 |
| `hip_yaw`, `waist_yaw` (×3) | 7520_14 | 40.18 / 2.56 | 40.18 / 2.56 | 88.0 | 0.01018 | 0.5475 / 0.5475 | 0.0 |
| `ankle_{pitch,roll}`, `waist_{roll,pitch}` (×6) | 并联双 5020 | 28.50 / 1.81 | 28.50 / 1.81 | 50.0 | 0.00722 | 0.4386 / 0.4386 | ankle_pitch: -0.363, 其余 0.0 |
| `shoulder_{p,r,y}`, `elbow`, `wrist_roll` (×10) | 5020 | 14.25 / 0.91 | 14.25 / 0.91 | 25.0 | 0.00361 | 0.4386 / 0.4386 | sh_p: 0.2, sh_r: ±0.2, elbow: 0.6 |
| `wrist_{pitch,yaw}` (×4) | 4010 | 16.78 / 1.07 | 16.78 / 1.07 | 5.0 | 0.00425 | 0.0745 / 0.0745 | 0.0 |

### 2.2 数据集回放评测协议（Fig. 3(a) 向量化协议与交互式 CCI 回放）

#### (1) 正式定量评测协议：SuperMimic 论文 Fig. 3(a)（`scripts/eval/fig3a/evaluate.py`）

- **复位与调度**：自定义 `FullClipPlayback` 将所有测试片段按长度降序排入队列，每次严格从该片段**第 0 帧无扰动写入仿真状态**（关闭 RSI 随机偏移、关闭所有 DR、关闭观测/动作噪声、固定 `foot_friction = 1.0`、`seed = 0`）。
- **历史缓冲**：每段复位时以首帧观测重复填充 10 帧历史，推进过程中连续滑窗更新。
- **失败判定与归一化指标**：
  - 触发 `anchor_pos`（骨盆高度误差 $> 0.25\text{ m}$）或 `anchor_ori`（骨盆投影重力 $z$ 分量偏差 $> 0.80$）记为 `failed = True` 并提前终止；顺利播放至最后一帧由 `motion_end`（`time_out=True`）正常结束。
  - 单片段归一化回报：
    $$\bar{R}_{\text{clip}} = \frac{\sum_{t=1}^{T_{\text{played}}} r_t}{W_{\max} \cdot \Delta t \cdot L_{\text{ref}}} = \frac{\sum_{t=1}^{T_{\text{played}}} r_t}{5.0 \times 0.02 \times L_{\text{ref}}}$$
  - 汇总统计同时报告：**片段均值归一化回报**（`mean_normalized_return`）、**帧加权归一化回报**（`frame_weighted_normalized_return`）、**平均回合奖励**（`mean_episode_reward`）与**失败片段数**（`failed_clips / total_clips`）。
- **公开 GEAR-SONIC ONNX 公平批量评测实现（`scripts/eval/fig3a/sonic_policy.py`）**：
  - 公开 GEAR-SONIC 发布权重（`model_encoder.onnx` 1762→64 FSQ + `model_decoder.onnx` 994→29，5 层 encoder / 7 层 decoder，SiLU 激活）原为单机器人 batch=1 图。`SonicNetwork` 精确提取全部 GEMM 权重与 FSQ 量化常数，实现 `num_envs` 向量化推理，并经 `verify_against_onnx` 逐项验证 **FSQ token 100% 比特级一致、动作输出最大绝对误差 $< 5 \times 10^{-5}$**；
  - 评测 SONIC 时通过 `configure_control(cfg, sonic_control.json)` 自动恢复其训练时的关节增益、动作缩放与 IsaacLab 关节顺序，确保公平对比。

#### (2) 交互式可视化回放协议（`src/supermimic/scripts/play_acp_smpl.py` & `cci_replay.py`）

用于定性检验与视频录制（支持 Viser 浏览器 `127.0.0.1:8080` 与原生 MuJoCo 窗口，50 FPS）：物理步长 5 ms、策略控制 50 Hz、零噪声（默认 `--action-noise 0.0`），并列渲染 32 步（0.64 s）世界模型想象轨迹，10 帧本体历史跨推演窗口连续保持（仅切片段/重置时重建），支持 `--encoder g1` 与 `--encoder smpl` 在线切换。

---

### 2.3 Exp 1 实测结果：Fig. 3(a) 主实验（BONES-SEED 129,484 条 ID & LAFAN1 38 条 OOD）

数据来源：`results/fig3a/imitate_sonic_bones_seed_summary.json`、`results/fig3a/sonic_public_bones_seed_summary.csv`、`results/sim/exp1_fig3a_id_ood_summary.json`、`results/sim/exp1_fig3a_lafan_category.csv`。

#### 表 2.1：全量 BONES-SEED（ID，129,484 条 / 47,236,406 帧）与筛选 LAFAN1（OOD，38 条 / 420,398 帧）总表

| 策略入口 | Checkpoint | BONES-SEED ID 归一化回报 (Clip Mean) | BONES-SEED ID 帧加权回报 | BONES-SEED ID 失败数 / 总数 | LAFAN1 OOD 归一化回报 (Clip Mean) | LAFAN1 OOD 帧加权回报 | LAFAN1 OOD 失败数 / 总数 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`imitate-sonic-g1`** | `step_20000` | 0.9426 | 0.9445 | 14 / 129,484 (0.011%) | — | — | — |
| **`imitate-sonic-g1`** | `step_40000` | 0.9481 | 0.9498 | 16 / 129,484 (0.012%) | — | — | — |
| **`imitate-sonic-g1`** | **`step_70000` (Ours)** | **0.9523** | **0.9540** | **5 / 129,484 (0.0039%)** | **0.7074** | **0.7311** | **10 / 38 (26.3%)** |
| **`imitate-sonic-smpl`** | `step_20000` | 0.9259 | 0.9291 | 27 / 129,484 (0.021%) | — | — | — |
| **`imitate-sonic-smpl`** | `step_40000` | 0.9314 | 0.9346 | 20 / 129,484 (0.015%) | — | — | — |
| **`imitate-sonic-smpl`** | **`step_70000` (Ours)** | **0.9349** | **0.9376** | **8 / 129,484 (0.0062%)** | 0.5258 | 0.5441 | **11 / 38 (28.9%)** |
| 公开 `sonic-g1` | GEAR-SONIC ONNX | 0.8972 | 0.9017 | 206 / 129,484 (0.159%) | 0.6249 | 0.6515 | 13 / 38 (34.2%) |
| 公开 `sonic-smpl` | GEAR-SONIC ONNX | 0.8775 | 0.8821 | 423 / 129,484 (0.327%) | **0.5511** | **0.5710** | 14 / 38 (36.8%) |

#### 表 2.2：LAFAN1（OOD，38 条）按 8 大动作类别拆解（Clip Mean 归一化回报 / 失败数）

| 动作类别（片段数） | `imitate-sonic-g1` (70k) | `imitate-sonic-smpl` (70k) | `sonic-g1` (公开) | `sonic-smpl` (公开) |
| :--- | :---: | :---: | :---: | :---: |
| `walk` (11) | **0.8613** (0/11) | 0.6807 (**0/11**) | 0.8032 (1/11) | 0.7176 (2/11) |
| `run` (4) | **0.7871** (0/4) | 0.6194 (**0/4**) | 0.7077 (0/4) | 0.6455 (0/4) |
| `sprint` (2) | **0.7514** (**1/2**) | **0.6133** (**1/2**) | 0.5724 (2/2) | 0.3125 (2/2) |
| `jumps` (3) | **0.7410** (**1/3**) | 0.5741 (**1/3**) | 0.6825 (2/3) | 0.6307 (1/3) |
| `dance` (8) | **0.7151** (2/8) | 0.5392 (**2/8**) | 0.6324 (2/8) | 0.5490 (3/8) |
| `fight` (3) | **0.7446** (1/3) | 0.4861 (1/3) | 0.6823 (1/3) | 0.6075 (1/3) |
| `fightAndSports` (2) | **0.7971** (0/2) | 0.3417 (1/2) | 0.7123 (0/2) | 0.6320 (0/2) |
| `fallAndGetUp` (5) | **0.1966** (5/5) | 0.1218 (5/5) | 0.0715 (5/5) | 0.0943 (5/5) |

**报告分析要点**：
1. **域内（BONES-SEED 129k）显著领先**：`imitate_sonic 70k` 在 G1 与 SMPL 两个入口均比公开 GEAR-SONIC 高出 **+5.51% / +5.74%** 归一化回报，失败片段减少 **41×（5 vs 206）** 与 **53×（8 vs 423）**，且从 20k → 40k → 70k 稳步收敛。
2. **域外（LAFAN1）鲁棒性与精细负面发现**：
   - G1 入口上 `imitate-sonic-g1` 全面领先 `sonic-g1`（`0.7074` vs `0.6249`，失败 10 vs 13，全部 8 类均更高）；
   - SMPL 入口上 `imitate-sonic-smpl` 的**存活率与高动态奔跑稳定性更优**（总失败 11 vs 14；`walk`/`run` 零失败；`sprint` 达到 `0.6133` 几乎是 `sonic-smpl` `0.3125` 的 2 倍），但整体平均回报略低于 `sonic-smpl`（`0.5258` vs `0.5511`）。其物理与输入机制原因值得在报告 Limitations 中重点剖析：① `sonic-smpl` 额外接收 60 维 G1 腕部目标角，而我们的 `smpl` 编码器零 G1 目标输入，在手部大幅度挥击类动作（`fight`, `fightAndSports`）中局部形态误差更大；② LAFAN1 的 SMPL 骨架经 BVH FK 提取，与 BONES-SEED 人体体型比例存在域偏移；③ 全部四条策略在 `fallAndGetUp`（5/5 失败）均失效，因俯卧起立在首帧无跌倒恢复预训练条件下极易触发 `anchor_ori` 倾倒终止。

---

### 2.4 Exp 2 实测结果：世界模型 1–32 步开环保真度与吞吐加速

数据来源：`results/sim/exp2_meta.json`、`results/sim/exp2_wm_horizon.csv`、`results/sim/exp2_throughput.csv`。  
评测对象：`imitate_sonic/step_70000`（`sim_ctx_dim=36`）；在全量 BONES-SEED（ID，129,484 条索引随机采样 256 个起点，`seed=0`）与 LAFAN1（OOD，38 条采样 256 个起点）上，同策略动作序列下对比 `WorldModel.dynamics` 与原生 MuJoCo 的 1–32 步开环误差（全部 256 样本无提前终止）。

#### 表 2.3：世界模型开环推演累积误差（ID vs. OOD 关键时间步）

| Horizon $H$（时间） | 域 | `root_pos_rmse` (mm) | `root_ori_err` (rad / °) | `joint_pos_rmse` (rad) | `joint_vel_rmse` (rad/s) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1 步** (0.02 s) | ID / OOD | 0.82 / 1.25 | 0.0056 (0.32°) / 0.0069 (0.40°) | 0.0100 / 0.0152 | 0.490 / 0.742 |
| **4 步** (0.08 s) | ID / OOD | 2.00 / 3.32 | 0.0098 (0.56°) / 0.0149 (0.86°) | 0.0113 / 0.0222 | 0.396 / 0.406 |
| **8 步** (0.16 s，WM 监督视界) | ID / OOD | **3.78 / 5.87** | **0.0166 (0.95°) / 0.0293 (1.68°)** | **0.0120 / 0.0269** | 0.308 / 0.500 |
| **16 步** (0.32 s) | ID / OOD | 8.40 / 13.61 | 0.0313 (1.79°) / 0.0602 (3.45°) | 0.0136 / 0.0305 | 0.257 / 0.510 |
| **24 步** (0.48 s) | ID / OOD | 16.10 / 27.04 | 0.0483 (2.77°) / 0.0973 (5.57°) | 0.0184 / 0.0394 | 0.341 / 0.613 |
| **32 步** (0.64 s，BPTT 视界末端) | ID / OOD | **28.01 / 49.19** | **0.0722 (4.14°) / 0.1562 (8.95°)** | **0.0245 / 0.0523** | 0.350 / 0.659 |

#### 表 2.4：世界模型推演 vs. 原生 MuJoCo 步进吞吐量（NVIDIA GeForce RTX 5060，`cuda:0`，20 warmup + 200 timed × 3 repeats）

| `num_envs` | BONES-SEED ID: MuJoCo (steps/s) | BONES-SEED ID: WM (steps/s) | ID 加速比 | LAFAN1 OOD: MuJoCo (steps/s) | LAFAN1 OOD: WM (steps/s) | OOD 加速比 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 64 | 1,145 | 45,039 | 39.3× | 1,142 | 42,736 | 37.4× |
| 128 | 2,100 | 93,210 | 44.4× | 2,127 | 88,670 | 41.7× |
| 256 | 4,060 | 194,278 | **47.9×** | 4,058 | 179,167 | **44.1×** |
| 512 | 7,812 | 329,452 | 42.2× | 7,739 | 324,889 | 42.0× |
| 1024 | 14,560 | 617,907 | 42.4× | 14,573 | 621,860 | 42.7× |
| 2048 | 26,723 | 713,001 | 26.7× | 25,939 | 720,466 | 27.8× |
| 4096 | 45,697 | **736,252** | **16.1×** | 44,010 | **739,506** | **16.8×** |

**报告分析要点**：世界模型仅通过 8 步监督学习（ID 8 步根位置误差仅 3.78 mm、朝向误差 0.95°），即可外推至 32 步 BPTT 视界仍保持 2.80 cm / 4.14° / 0.0245 rad 精度，验证了 32 步截断 + Critic 自举的合理性；同时在 GPU 上比 MuJoCo Warp 物理步进快 **16×–48×**（4096 并行环境达 ~74 万步/秒），这是 SuperMimic 样本与墙钟效率远超无模型 PPO 的核心来源。

---

### 2.5 Exp 3 实测结果：SenseCore 1×H100 联合训练 Loss 消融与训练速度权衡

数据来源：`results/sim/exp3_loss_ablation.json`、`results/sim/exp3_train_speed_1xh100.csv`、`results/sim/exp3_ablation_curves.csv`。  
**严格受控实验条件**：4 组消融全部在 **SenseCore 集群单卡 NVIDIA H100 80GB HBM3** 上串行重训，固定 `seed=0`、`iterations=10,000`、`num_envs=128`、`wm_batch_size=64`、`policy_batch_size=128`、`njmax=1024`、`slot_mix={motion:0.5, smpl:0.5}`、`latent_bc_weight=0.0`，并在完成后按 Fig. 3(a) 协议评测**全部 129,484 条 BONES-SEED (ID)** 与 **全部 38 条 LAFAN1 (OOD)**。

#### 表 2.5：4 组 `SonicAuxLoss` 消融精度与 1×H100 训练速度全景对照

| 消融组 | 损失权重 `(recon, lat, cyc)` | BONES-SEED ID: G1 / SMPL 回报 (失败数) | LAFAN1 OOD: G1 / SMPL 回报 (失败数) | 稳态速度 (`iter/s` / `ms/iter`) | 速度比 | 10k 墙钟耗时 (min) | 稳态策略步耗时 / 100 it (s) | 首次编译+捕获耗时 (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **① `full`** | `(0.01, 1.0, 1.0)` | 0.6957 (10,013) / 0.6900 (10,605) | 0.1634 (36) / 0.0803 (38) | 16.15 / 61.93 | 0.842× | 24.01 | 2.791 (+49.7%) | 366.1 |
| **② `wo_cycle`** | `(0.01, 1.0, 0.0)` | 0.7356 (**5,628**) / 0.7267 (6,502) | 0.3132 (29) / 0.3133 (27) | 16.87 / 59.26 | 0.880× | 13.68 | 2.569 (+37.7%) | 71.5 |
| **③ `latent_only`** | `(0.0, 1.0, 0.0)` | **0.7435** (6,322) / **0.7338** (**6,071**) | **0.3399** (**25**) / **0.3619** (**21**) | 18.63 / 53.69 | 0.972× | 13.58 | 2.003 (+7.4%) | 51.4 |
| **④ `no_align`** | `(0.0, 0.0, 0.0)` | 0.7326 (6,271) / 0.7263 (7,339) | 0.3190 (29) / 0.2874 (29) | **19.17 / 52.16** | **1.000×** | **12.06** | **1.865 (基准)** | **48.5** |

*(注：4 组的仿真采集耗时 `2.15–2.20 s / 100 it` 与世界模型学习耗时 `1.20 s / 100 it` 完全一致，全部速度差异均来自 `policy_learning_s` 与首次 `torch.compile` / CUDA Graph 捕获。)*

**深度机制剖析（高价值负面/权衡发现，强烈建议作为报告亮点写入 Section 4 & Limitations）**：
1. **隐空间对齐对 SMPL OOD 泛化的明确收益**：对比 `③ latent_only` 与 `④ no_align`，仅增加 pre-`tanh` 隐空间对齐（`g1_smpl_latent=1.0`），以微小的 **2.8% 吞吐开销**（`18.63` vs `19.17 iter/s`），将 SMPL 的 LAFAN1 OOD 回报提升 **+25.9%**（`0.2874 → 0.3619`）、失败数从 29/38 降至 21/38，BONES-SEED ID 失败数亦从 7,339 降至 6,071。
2. **完整三路对齐在短预算小批量（128 envs / 10k iters）下的早期退化现象**：加入冷启动 `kin_decoder`（`② wo_cycle`）后策略步开销上升 +37.7%；进一步开启循环再编码（`① full`）后，不仅稳态速度降至 84.2%、首次图编译耗时暴涨至 366.1 s，而且 10k 步精度显著低于 `latent_only`（ID `0.6900` vs `0.7338`，OOD `0.0803` vs `0.3619`）。从 `exp3_ablation_curves.csv` 终值可见原因：`full` 的 `g1_smpl_latent_loss` 被压低至 `0.0042`（`cycle=0.0032`），远低于 `latent_only` 的 `0.3189`，同时训练均值奖励停在 `19.68`（对比 `latent_only` `27.80`）。这是因为在 `detach_anchor=False` 双向耦合且 `kin_decoder` 尚未收敛的早期阶段，`latent + cycle` 强权重会驱动双编码器迅速收缩隐向量方差以最小化对齐误差，与 BPTT 跟踪梯度发生竞争；而在大规模长程训练（如 Exp 1 中的 `imitate_sonic` 70k 全批量）下，模型跨过该早期瞬态后收敛至 `0.9523 / 0.9349`。这直接引出了后续改进方向：**训练前期先用 `latent_only`（或 `detach_anchor=True`）快速收敛跟踪能力，待 `kin_decoder` 预热后再线性升温开启 `cycle` 一致性损失**。

---

## 3. Unitree G1 29-DOF 真机部署技术细节（SuperMimic 70k / GEAR-SONIC 遥操与 SuperMimic 回放）

### 3.1 硬件平台与双机分离部署拓扑

- **机器人机载端**：完整 29-DOF Unitree G1，机载计算平台 Jetson Orin（JetPack 6，主机名 `unitree-g1-nx`，固定 IP `192.168.123.164`，通过机载机器人以太网口 `enP8p1s0` 连接底层运控 CycloneDDS）。
- **本地遥操工作站端**：通过 Wi-Fi（`192.168.5.8`）连接 PICO VR 头显与 XRoboToolkit 全身追踪，通过千兆有线网口（`192.168.123.222`）直连 G1 机载 Jetson Orin：
  - `tcp://192.168.123.222:5556`（ZMQ PUB → SUB）：工作站 50 Hz 推送模式状态机心跳、10 帧 SMPL 骨架窗口与可选 Dex3 灵巧手目标；
  - `tcp://192.168.123.164:5557`（ZMQ PUB → SUB）：G1 回传实测关节角与根四元数供工作站监控链路鲜活度。

```mermaid
flowchart LR
    subgraph Workstation["本地遥操工作站 (192.168.123.222)"]
        PICO["PICO VR + XRoboToolkit<br/>全身追踪 + ABXY 手柄按键"] --> Streamer["50 Hz PoseStreamer<br/>SMPL 24 局部关节 + 根四元数"]
        Streamer -->|"SuperMimic: supermimic.pico.v1<br/>ZMQ PUB :5556 (CONFLATE=1)"| ZMQ5556["有线直连 TCP :5556"]
        Streamer -.->|"GEAR-SONIC: pose / planner / command<br/>ZMQ Manager"| ZMQSonic["ZMQ Manager (SONIC)"]
    end

    subgraph Orin["Unitree G1 机载 Jetson Orin (192.168.123.164)"]
        ZMQ5556 --> SMMain["SuperMimic 50 Hz 主控 (.venv)<br/>deploy_pico.py + G1TeleopPolicy<br/>C++ libsupermimic_trt.so (TRT 10 + CUDA Graph)"]
        SMMain <-->|"AF_UNIX SOCK_SEQPACKET"| DDSBridge["隔离 DDS 桥 (.runtime/teleop)<br/>g1_dds_bridge.py: KeepLast(1) 200 Hz 轮询<br/>100 Hz LowCmd 保活 + CRC"]
        ZMQSonic -.-> SonicCpp["GEAR-SONIC C++ 四线程引擎<br/>Input 100Hz / Control 50Hz / Planner 10Hz<br/>TRT Encoder+Decoder+Planner / DDS 500Hz"]
        DDSBridge <-->|"CycloneDDS rt/lowstate & rt/lowcmd"| G1HW["Unitree G1 29-DOF 电机 & IMU"]
        SonicCpp <-.->|"CycloneDDS 500 Hz"| G1HW
        SMMain -->|"ZMQ PUB :5557"| FB["状态监控回传"]
        SMMain --> Logger["RealDeployLogger<br/>零磁盘 I/O 内存缓冲 → 退出落盘"]
    end
```

---

### 3.2 SuperMimic 70k 真机 PICO 实时遥操部署（`deploy/g1 control` + `deploy/g1 pico`）

核心代码：`deploy/g1`、`deploy/install-g1`、`deploy/build-trt`、`src/supermimic/scripts/deploy_pico.py`、`src/supermimic/scripts/pico_publisher.py`、`src/supermimic/utils/{g1_teleop_policy.py,trt_runtime.py,trt_runner.cpp,g1_dds_bridge.py,sonic_idle_policy.py,pico_protocol.py,pico_input.py,sonic_pose.py,real_deploy_logger.py}`。

> **启动命令（使用 70k 联合权重）**：
> - G1 机载端：`~/supermimic/deploy/g1 control --smpl-checkpoint ~/supermimic/checkpoints/imitate_sonic/step_70000`（带 Dex3 灵巧手追加 `--dex3`）
> - 工作站端：`~/supermimic/deploy/g1 pico`

#### (1) 单任务静态导出与 TensorRT 10 + CUDA Graph 推理管线

为在 Jetson Orin 上稳定满足 **20 ms（50 Hz）** 实时控制周期红线，系统实现了轻量级 C++17 TensorRT 10 推理共享库（`src/supermimic/utils/trt_runner.cpp` → `.runtime/libsupermimic_trt.so`）：

1. **按需剥离单任务部署图（`_SingleTaskActorExport`）**：从联合 `imitate_sonic/step_70000/actor.pt` 加载后，通过 `actor.set_slot_mix({"smpl": 1.0})` 仅提取 `goal_normalizers["smpl"] + encoders["smpl"] (780→32) + tanh + obs_normalizer (93) + decoder (962→29)`，**彻底剔除训练期 `sonic_aux.pt` 与未使用的 `motion`/`velocity` 编码器**。
2. **SHA-256 缓存静态 ONNX 与 GPU 键控 `.trt` 引擎**：导出静态 batch=1 FP32 ONNX（opset 17，输入 `goal (1,780)`、`history (1,10,93)`，输出 `action (1,29)`），按 `GPU 型号 | TensorRT 版本 | 精度` 哈希编译序列化 `.trt` 引擎缓存于 `~/.cache/supermimic_trt/`（默认 FP32 与 SONIC 对齐，支持 `--fp16`；Workspace 上限 1 GiB）。
3. **Pinned Memory + CUDA Graph 确定性重放**：初始化时通过 `cudaMallocHost` 分配页锁定主机缓冲、绑定 GPU 设备显存与独立 `cudaStream_t`，执行一次预热 `enqueueV3` 后使用 `cudaStreamBeginCapture` 捕获 CUDA Graph，控制循环中每步仅需 `H2D cudaMemcpyAsync → cudaGraphLaunch → D2H cudaMemcpyAsync → cudaStreamSynchronize`，实现亚毫秒级确定性 GPU 推理。
4. **消除第 0 帧冷启动抖动**：在 Jetson Orin 启用 TRT 后将 PyTorch CPU 线程数设为 `torch.set_num_threads(1)`（防止微小张量 OpenMP 同步毛刺），并在进入 50 Hz 实时循环前主动执行一次 `@torch.jit.script` 四元数算子与空张量 TRT 预热。

#### (2) 双进程隔离与 CycloneDDS 零积压通信（`g1_dds_bridge.py`）

- **环境解耦**：主控进程运行于 `uv` 管理的 Python 3.13 + ARM CPU PyTorch 环境（`.venv`，由 `deploy/install-g1` 自动剔除训练期 CUDA 依赖），而 Unitree SDK2 与 CycloneDDS 运行在独立子进程 `.runtime/teleop/bin/python` 中，双方经非阻塞 `AF_UNIX SOCK_SEQPACKET` 传递紧凑二进制结构体（`G1_STATE_REAL` 含时间戳、IMU 四元数/陀螺仪、29 关节 `q`/`dq` 及机器人底层 `tick_ms`）。
- **规避 Python 1 kHz 回调 GIL 积压**：在真机模式下放弃 `ChannelSubscriber` Python 回调，直接创建原生 CycloneDDS `DataReader` + `Policy.History.KeepLast(1)` QoS，在 C 内存中始终只保留最新一帧，由子进程以 **200 Hz（5 ms）** 主动 `take()` 轮询并验证 CRC，彻底消除延迟累积。
- **100 Hz 指令保活与硬阻尼兜底**：子进程缓存最新目标包并以 **100 Hz（10 ms）** 持续向 `rt/lowcmd` 发布（`mode_pr=0`, `motor.mode=1`, `dq=0, tau=0`），一旦 250 ms 未收到主控新命令或 100 ms 未收到新 `LowState` 或进程异常退出，子进程立即自动下发全关节安全阻尼指令（$q=0,\ K_p=0,\ K_d=8.0$）。

#### (3) PICO 在线 SMPL 流与安全状态机（`pico_publisher.py` + `deploy_pico.py` + `g1_teleop_policy.py`）

- **前端采集与协议**：工作站端调用 SONIC `XRoboToolkit` `PicoReader` 与 `PoseStreamer`，按时间戳插值至稳定 50 Hz 连续 10 帧 SMPL 局部 24 关节点 + 根四元数（SONIC v3 二进制帧），封装为 `supermimic.pico.v1` 消息（带 UUID `session`、单调 `transition` 计数、`PicoMode ∈ {OFF, PLANNER, POSE}`、显式 `stop_requested` 标志）；机载端通过 `ZMQ SUB` + `CONFLATE=1` 零排队读取，超过 `PICO_TIMEOUT = 0.25 s` 自动判定链路中断。
- **完整上机安全状态机**：

```mermaid
stateDiagram-v2
    [*] --> WaitLowState: 等待 rt/lowstate
    WaitLowState --> InitControl: 悬吊架下人工 Enter (upright ≥ 0.2) + ReleaseMode
    InitControl --> InitHold: 3.0 s 线性插值至 SONIC_DEFAULT_Q (SONIC_KP/KD)
    InitHold --> PlannerIdle: 落地站稳 + 首次 A+B+X+Y (direct_init_handoff 0 s 无跳变)
    PlannerIdle --> Pose70k: 按 A+X (80 ms 防抖) + 0.25 s 平滑插值与航向对齐
    Pose70k --> PlannerIdle: 按 A+X (0.25 s 平滑切回站立)
    PlannerIdle --> DampedExit: 再次 A+B+X+Y 或看门狗触发 (kp=0, kd=8.0 阻尼退出)
    Pose70k --> DampedExit: 再次 A+B+X+Y 或看门狗触发 (kp=0, kd=8.0 阻尼退出)
```

- **核心工程稳健性设计**：
  1. **真机零跳变站立接管（`SonicIdlePolicy`）**：真机启动时检测到 `gear_sonic_deploy/policy/release/{model_encoder,model_decoder}.onnx` 后，自动采用 SONIC 原生站立策略（同样经 `TrtEngine` GPU 加速，mode-0 固定站立参考、锁定入口航向）作为 `Planner Idle`。由于其默认角与 PD 增益与 `InitControl` **逐关节完全一致**（`direct_init_handoff = True`），从 `InitHold` 进入 `Planner Idle` 时混合时间为 `0.0 s`，彻底消除了使用异构平衡策略时的姿态与刚度跳变。
  2. **进入 Pose 时的观测重置与航向锁定**：每次切入 `Pose`（或 PICO 流重置 `pose_revision` 递增）时，清空 10 帧本体历史并用当前帧重复填充、重置 `last_action = 0`，利用当前 IMU 四元数与首帧 SMPL 根四元数计算一次性偏航对齐 `pose_yaw = yaw(q_robot) ⊗ yaw(q_smpl,0)^{-1}`，同时保留完整 3D 俯仰/横滚角输入（`smpl_ori_mode = "3d"`）；模式切换时对 $(q^{\text{cmd}}, K_p, K_d)$ 执行 **0.25 s** 线性插值（`lerp`）。
  3. **真机关节保护策略**：真机端严格对目标关节角施加机械限位裁剪 $[q_{\text{lower}}, q_{\text{upper}}]$，且对齐大腿 `hip_pitch` 增益至 SONIC（`Kp=99.10, Kd=6.31`），同时**不在真机动态缩放 `Kp/Kd`**（仅仿真保留），确保电机阻抗响应确定。
  4. **三类硬保护看门狗**：① `LowState` 超时（`> 100 ms`）；② 躯干倾倒保护（`upright = 1 - 2(q_x^2 + q_y^2) < 0.2`，对应倾角约 > 78.5°）；③ PICO 心跳或 Pose 帧中断（`> 250 ms`）或输出非有限值（NaN/Inf）。此外，若 `InitControl` 期间 PICO 处于非 OFF 状态，系统将强制锁定 `InitHold` 直至 PICO 归零，杜绝上电瞬间误触发动作。
  5. **零 I/O 实时诊断记录（`RealDeployLogger`）**：50 Hz 循环内仅向内存列表追加标量/数组（无任何磁盘写操作），在正常退出、`Ctrl+C` 或异常中止的 `finally` 块中统一导出 SONIC `StateLogger` 同格式 CSV 分表、`diagnostics.csv`（含 `step_ms`, `state_age_ms`, `upright`, `blend`, `max_abs_q_err`）与 `trajectory.npz`。

---

### 3.3 GEAR-SONIC 真机 PICO 遥操部署（`gear_sonic_deploy` 对照架构）

核心代码位于配套仓库 `GR00T-WholeBodyControl/gear_sonic_deploy/`（主程序 `src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp`、`include/{control_policy.hpp,encoder.hpp,localmotion_kplanner_tensorrt.hpp,error_monitor.hpp,policy_parameters.hpp}`）及工作站端 `gear_sonic/scripts/pico_manager_thread_server.py`。

#### (1) 全 C++ 四线程实时控制架构

GEAR-SONIC 机载端由 Unitree SDK2 的 `CreateRecurrentThreadEx` 调度四个独立实时线程：

| 实时线程 | 运行频率 | 核心职责 |
| :--- | :---: | :--- |
| `Input` | **100 Hz** | 轮询 `zmq_manager`（接收工作站 `pico_manager_thread_server.py --manager` 发送的 `pose`、`planner`、`command` ZMQ 消息及双手控制量） |
| `Control` | **50 Hz** | 组装 IsaacLab 关节序与 term-major 10 帧历史，串行调用 TensorRT `EncoderEngine`（1762→64 FSQ）与 `PolicyEngine`（994→29）计算目标关节角 |
| `Planner` | **10 Hz** | 运行 TensorRT 运动规划器（`planner_planner_sonic.trt`，~747 MB）生成步行/转向/蹲起等 20 种 `LocomotionMode` 参考运动学 |
| `LowCommandWriter` | **500 Hz** | C++ 原生高速发布 `rt/lowcmd` 指令，并在 `LowStateHandler` 中以 500 Hz 调用 `ErrorMonitor` 实时监测 29 个电机的十六进制硬件故障码 |

#### (2) SuperMimic 70k 与 GEAR-SONIC 真机 PICO 遥操系统级对比

| 对比维度 | SuperMimic 70k 真机遥操（Ours） | GEAR-SONIC 真机遥操（公开基线） |
| :--- | :--- | :--- |
| **RL 训练范式** | 可微世界模型 + 32 步短视界 BPTT + `SonicAuxLoss` 三路对齐 | 大规模无模型 PPO 强化学习 + 多模态编码器与运动规划器 |
| **隐空间表征** | **32 维连续 `tanh`** 隐向量 | **64 维离散 FSQ** 量化 token |
| **SMPL 编码器输入** | **780 维纯人体 SMPL**（24 局部关节点 + 3D 根朝向，零 G1 目标） | **840 维**（24 局部关节点 + 3D 根朝向 + **60 维 G1 腕部关节角目标**） |
| **机载推理引擎** | **单个**融合导出 TensorRT 10 `.trt` 引擎（`smpl` 编码器 + 共享解码器，CUDA Graph，FP32 默认） | **三个** TensorRT 引擎（`encoder` ~50 MB + `decoder` ~41 MB + `planner` ~747 MB，CUDA Graph） |
| **机载软件栈** | Python 50 Hz 主控 + C++17 TRT `.so` + 隔离 DDS 子进程（200 Hz 轮询 / 100 Hz 下发） | 纯 C++ 单进程四线程（500 Hz 下发 / 100 Hz 输入 / 50 Hz 控制 / 10 Hz 规划） |
| **待机站立模式** | `Planner Idle`（复用 SONIC 站立模型，`direct_init_handoff` 零跳变） | 内置 10 Hz 运动规划器 + mode-0 G1 编码器（支持行走/VR 3pt/全身 Pose 多模式） |
| **安全保护机制** | 三类看门狗（`LowState` 100 ms、`upright < 0.2`、PICO 250 ms）+ 软限位 + 阻尼急停 | `INIT → WAIT_FOR_CONTROL → CONTROL` 状态机 + 500 Hz 电机故障码监控 + 阻尼急停 |
| **PICO 前端流水线** | 复用同一 XRoboToolkit `PoseStreamer`（50 Hz SMPL 流），外包 `supermimic.pico.v1` 心跳与双键/四键状态机 | 原生 `pico_manager_thread_server.py --manager`，支持 `POSE` / `PLANNER` / `PLANNER_VR_3PT` 与数据采集开关 |

---

### 3.4 SuperMimic 真机数据集回放部署（`deploy/g1 replay` 与 `deploy/g1 replay-g1`）

为了在真机上定量排除 PICO 人体追踪抖动与操作员差异，直接对比同一联合权重（`imitate_sonic/step_70000`）的 **SMPL 编码器**与 **G1 `motion` 编码器**在真实 Unitree G1 上的闭环跟踪精度与物理稳健性，系统提供单机可执行的数据集真机回放流水线（无需启动工作站 PICO 进程，详见 `deploy/g1`、`src/supermimic/utils/smpl_replay.py`、`src/supermimic/scripts/deploy_pico.py` 中 `_run_real_replay`）：

#### (1) 双编码器同权重回放入口

| 命令 | 激活编码器与数据加载器 | 参考窗口构造 | 航向对齐与推理引擎 |
| :--- | :--- | :--- | :--- |
| `deploy/g1 replay --checkpoint checkpoints/imitate_sonic/step_70000 [--motion-file <dir>] <clip>` | **`smpl` 编码器（780→32）**<br>`SmplReplayClip`（mmap 读取 `smpl_frames.npy`） | 10 帧连续 50 Hz 窗口 $[t, t+1, \dots, t+9]$（0.18 s，末帧 clamp） | 切入 Pose 时锁定首帧 `pose_yaw`，输入 3D 相对根朝向；单分支 TensorRT 10 + CUDA Graph（FP32） |
| `deploy/g1 replay-g1 --checkpoint checkpoints/imitate_sonic/step_70000 [--motion-file <dir>] <clip>` | **`motion` 编码器（640→32）**<br>`MotionReplayClip`（读取 `joint_pos`, `joint_vel`, `root_quat_w`，按 `joint_names.json` 重排至 `G1_JOINTS` 顺序） | 10 帧跨步前瞻窗口 $[t, t+5, \dots, t+45]$（0.90 s，末帧 clamp） | `build_motion_goal` 将目标四元数旋转 `pose_yaw` 后转 6D 相对根朝向；单分支 TensorRT 10 + CUDA Graph（FP32） |

#### (2) 真机四阶段人工确认闭环流程（`_run_real_replay`）

1. **阶段 1 — 悬吊就绪与 3 秒 `InitControl`**：等待 G1 `LowState` 到达后提示人工确认悬吊保护到位 → **第 1 次 Enter**（校验 `LowState` 鲜活与 `upright ≥ 0.2`）→ 调用 `MotionSwitcherClient.ReleaseMode()` 释放出厂内置运控 → 执行 3.0 s 线性插值至 `SONIC_DEFAULT_Q`（记录 `phase="init_ramp"` → `init_hold`）。
2. **阶段 2 — 落地站稳（`Planner Idle`，至少 5.0 s）**：下放 G1 至双脚平稳着地 → **第 2 次 Enter** → 调用 `policy.seed_command(SONIC_DEFAULT_Q, SONIC_KP, SONIC_KD)` 以 **0.0 s 无跳变**切入 `SonicIdlePolicy` 主动平衡站立，强制稳定保持 `_REPLAY_IDLE_SECONDS = 5.0 s`（记录 `phase="planner_idle"`）。
3. **阶段 3 — 50 Hz 轨迹闭环回放（`smpl_pose` 或 `g1_motion`）**：确认站稳后 **第 3 次 Enter** → 以 **0.25 s** 平滑插值将关节目标与 $(K_p, K_d)$ 从站立策略接管至 SuperMimic 70k 策略，按 50 Hz 逐帧下发动作直至播完片段（全程执行 `LowState` 100 ms 超时与 `upright < 0.2` 倾倒看门狗）。
4. **阶段 4 — 播后站立恢复（`post_idle`）与安全阻尼退出**：轨迹末帧播完后，**自动平滑切回 `Planner Idle`（`phase="post_idle"`）维持平衡站立**，避免播完瞬间失稳摔倒；待安全人员重新拉紧保护架后按 **第 4 次 Enter 或 `Ctrl+C`** 下发 `G1_STOP`（`kp=0, kd=8.0` 阻尼），并在退出时通过 `RealDeployLogger` 自动落盘完整逐帧遥测数据供报告绘制对比波形与计算延迟分布。

#### (3) 报告中真机实验建议呈现内容（待填入团队真机日志数据）

- **表 4（Jetson Orin 推理延迟对比）**：从 `diagnostics.csv` 的 `step_ms` 与 `state_age_ms` 汇总 `--backend cpu`（ARM PyTorch）vs. `--backend trt`（TensorRT 10 + CUDA Graph）的 Mean / P50 / P95 / P99 延迟及超过 20 ms 红线的帧占比；
- **图 6（SuperMimic 70k 真机回放跟踪分析）**：同一片段下 `deploy/g1 replay`（SMPL 入口）与 `deploy/g1 replay-g1`（G1 入口）的关键下肢/上肢关节 `cmd_q` vs. 实测 `q`、`upright` 稳定度与 `max_abs_q_err` 曲线，配合实拍关键帧序列；
- **SuperMimic 70k vs. GEAR-SONIC 真机 PICO 遥操对比**：对照实测视频序列与日志分析两套系统在实时跟手延迟、动态动作稳定性、大角度躯干动作以及典型失败/安全保护触发案例（如 `Excessive tilt`、快速转向滑移或腕部姿态偏差）上的表现差异。

---

## 4. 报告章节、源码文件与数据文件映射速查表

| 报告章节 | 建议涵盖内容 | 核心源码参考路径（`rl-project`） | 实测数据 / 产物路径 |
| :--- | :--- | :--- | :--- |
| **Sec. 2 / 3 Method: World Model & BPTT** | 68D GenCoord 半隐式积分、36D `SimContext`、Bryson's Rule 8 步 WM、32 步 BPTT + 软终止生存掩码 + GAE Critic、`ReturnSampler`、Muon+Adam | `src/supermimic/models.py`<br>`src/supermimic/representations.py`<br>`src/supermimic/sim_context.py`<br>`src/supermimic/learners/{wm_learner,policy_learner,learner_utils}.py`<br>`src/supermimic/runners/{supermimic_runner,reset_sampling}.py`<br>`src/supermimic/utils/tracking_reward.py` | `checkpoints/imitate_sonic/step_70000/`（Release `v2`）<br>`results/training/`（主模型 W&B 曲线） |
| **Sec. 3 Method: Dual Encoder & `SonicAuxLoss`** | 0.9 s G1 `motion` (640D) vs. 0.18 s 因果 `smpl` (780D + 3D 根朝向)、`SonicAuxLoss` 三路对齐公式（`g1_recon`, `g1_smpl_latent`, `reencoded_smpl_g1_latent`）、冻结帧与 BONES-SEED/LAFAN1 筛选 | `src/supermimic/models.py` (`MultiEncoderAE`, `SonicAuxLoss`)<br>`src/supermimic/tasks/{smpl,env_cfgs,task_spec}.py`<br>`src/supermimic/scripts/prepare_bones_seed.py` | `results/sim/lafan_preprocessing.json`<br>`results/sim/lafan_filter_manifest.csv` |
| **Sec. 4 Exp 1: Fig. 3(a) ID/OOD 主实验** | 全量 129,484 BONES-SEED (ID) + 38 LAFAN1 (OOD) 对比 `imitate_sonic` 70k（及 20k/40k/70k）vs. 公开 GEAR-SONIC；8 动作大类拆解 | `scripts/eval/fig3a/{evaluate.py,sonic_policy.py,sonic_control.json,summarize.py}` | `results/fig3a/imitate_sonic_bones_seed_summary.{csv,json}`<br>`results/fig3a/sonic_public_bones_seed_summary.csv`<br>`results/sim/exp1_fig3a_id_ood_summary.json`<br>`results/sim/exp1_fig3a_lafan_{summary,category,per_clip}.csv` |
| **Sec. 4 Exp 2: 世界模型保真度与吞吐** | ID vs. OOD 1–32 步开环误差曲线；RTX 5060 `num_envs=64..4096` 加速比 | `scripts/eval/{eval_wm_horizon.py,eval_throughput.py,assemble_exp2_v2.py}` | `results/sim/exp2_meta.json`<br>`results/sim/exp2_wm_horizon.csv`<br>`results/sim/exp2_throughput.csv` |
| **Sec. 4 Exp 3: Loss 消融与 1×H100 速度** | 4 组 `SonicAuxLoss` 递进消融（精度 + 1×H100 吞吐/编译开销 + 短预算早期退化机制分析） | `scripts/eval/{run_exp3_loss_ablation.py,eval_loss_ablation.py,plot_exp3_loss_curves.py}` | `results/sim/exp3_loss_ablation.{csv,json}`<br>`results/sim/exp3_train_speed_1xh100.csv`<br>`results/sim/exp3_ablation_curves.csv`<br>`results/sim/exp3_loss_curves_provenance.json` |
| **Sec. 4 / 5 Real-Robot Deploy** | SuperMimic 70k TRT+CUDA Graph 遥操、GEAR-SONIC C++ 四线程遥操对比、SuperMimic SMPL/G1 双入口真机回放、延迟与失败案例 | `deploy/{g1,build-trt,install-g1}`<br>`src/supermimic/scripts/{deploy_pico.py,pico_publisher.py}`<br>`src/supermimic/utils/{g1_teleop_policy,trt_runtime,g1_dds_bridge,sonic_idle_policy,smpl_replay,real_deploy_logger}.py`<br>`src/supermimic/utils/trt_runner.cpp` | `results/real_deploy/`（真机实测汇总与精简时序 CSV）<br>`results/media/links.md`（真机演示视频链接） |
