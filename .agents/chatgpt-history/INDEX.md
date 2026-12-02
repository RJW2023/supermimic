# ChatGPT 桌面端 `Supermimic` 项目对话历史归档

- **导入时间**: 2026-11-25 20:02:23 +08:00
- **来源**: 本地 ChatGPT / Codex 桌面端（`~/.codex/sessions/2026/11/`、`~/.codex/state_5.sqlite`、`~/.codex/.codex-global-state.json`）
- **源项目元数据**: 名称 `Supermimic`，Local Project ID `56d355e0-1a66-4e82-a9ce-440b78742cc5`（App Server ID `01a1d33b-7865-7043-8bc1-5fa0bade3003`），根目录 `/home/lkc/supermimic`
- **提炼后的项目上下文**: 见仓库根目录 [`AGENTS.md`](../../AGENTS.md)（Antigravity 在本工作空间会自动加载）
- **脱敏与清洗说明**: 已剥离内部浏览器环境注入标签、将插件链接还原为原始 URL，并对明文密码做了脱敏处理；完整保留用户提问、交互问卷问答、助手结论、命令与文件路径。

## 会话列表

| # | 文件 | 会话名称 | 归属 | 时间范围 (UTC+8) | 轮次 (用户/助手) | 大小 |
|---|---|---|---|---|---|---|
| 1 | [01_supermimic_vibed_setup_and_initial_pico.md](./01_supermimic_vibed_setup_and_initial_pico.md) | 安装并跑通 supermimic_vibed | Supermimic 项目 | 2026-11-02 14:16 ~ 2026-11-05 15:45 | 25 / 23 | 42 KB |
| 2 | [02_smpl_encoder_and_bones_seed_research.md](./02_smpl_encoder_and_bones_seed_research.md) | 集成 SMPL 编码器与 PICO 遥操 | Supermimic 项目 | 2026-11-13 12:51 ~ 2026-11-16 13:05 | 7 / 7 | 12 KB |
| 3 | [03_reclone_and_checkpoint_paths.md](./03_reclone_and_checkpoint_paths.md) | 查找 checkpoint 目录 | 同目录关联 | 2026-11-17 14:16 ~ 2026-11-17 14:42 | 4 / 3 | 3 KB |
| 4 | [04_pico_teleop_mujoco_and_real_g1_deploy.md](./04_pico_teleop_mujoco_and_real_g1_deploy.md) | 集成 PICO 遥操并验证部署（末轮进行中） | Supermimic 项目 | 2026-11-23 17:14 ~ 2026-11-25 20:02 | 40 / 35 | 38 KB |
| 5 | [05_sensecore_cci_ssh_setup.md](./05_sensecore_cci_ssh_setup.md) | 配置 SenseCore CCI SSH | Supermimic 项目 | 2026-11-24 16:08 ~ 2026-11-24 16:22 | 2 / 2 | 4 KB |

## 各会话内容概要

### 1. [安装并跑通 supermimic_vibed](./01_supermimic_vibed_setup_and_initial_pico.md)
- **Thread ID**: `01a19ae7-15c6-72f3-b6e9-60e7592b5528`
- **概要**: 早期社区复现仓库（supermimic_vibed / supermimic_repro）安装、40,000 轮 LAFAN1 社区权重验证、基于 IK 重定向的初版 PICO 遥操与稳定性诊断、SONIC vs SuperMimic 编码器输入空间对比、PyVista 合并可视化、Orin JetPack 6 真机部署包准备。

### 2. [集成 SMPL 编码器与 PICO 遥操](./02_smpl_encoder_and_bones_seed_research.md)
- **Thread ID**: `01a1d33e-f4c2-77a0-a425-bb9837d83722`
- **概要**: 官方 HybridRobotics/supermimic 仓库安装跑通、SMPL encoder 训练与部署设计调研、社区 40k 权重兼容移植、官方可视化与数据集机制梳理、BONES-SEED 129,514 筛选规则与 NVIDIA 131,455 SMPL PKL 配对核对（99.9946% 覆盖率，缺 7 段）。

### 3. [查找 checkpoint 目录](./03_reclone_and_checkpoint_paths.md)
- **Thread ID**: `01a1e823-7369-7cf2-8694-e86899812ce3`
- **概要**: 从个人 GitHub 重新克隆 supermimic 仓库后核对 checkpoint 目录结构与 G1 motion encoder 本地回放入口需求（注：此会话 cwd 为 /home/lkc/supermimic，未在侧边栏项目表显式绑定，一并归档供参考）。

### 4. [集成 PICO 遥操并验证部署](./04_pico_teleop_mujoco_and_real_g1_deploy.md)
- **Thread ID**: `01a207af-8c35-7dc0-9deb-01df91b68473`
- **概要**: 主开发会话：拉取 main & smpl-encoder、下载 AOSS 最新 G1/SMPL checkpoints 与 bones-seed-cci-smoke（91段）、修复 Viser 片段回跳、搭建 SONIC MuJoCo 三终端 PICO 遥操（Planner Idle + SMPL Pose，去 VR_3PT）、对齐 CCI play_acp_smpl.py、修复惯性/踝关节力矩/动作历史侧漂与预览地面高度、加入轨迹录制回放、完成 Unitree G1 双机真机部署（~/supermimic/deploy/g1）、加入 SONIC MuJoCo 数据集片段回放与两段 Enter 确认流程。

### 5. [配置 SenseCore CCI SSH](./05_sensecore_cci_ssh_setup.md)
- **Thread ID**: `01a20c99-9bda-7320-8bac-e72ddc08566f`
- **概要**: 本机到 SenseCore CCI 云容器实例（sensecore-cci-10058）的 ED25519 SSH 密钥生成、authorized_keys 替换及代理反向转发配置。

## 未纳入的同机器无关/临时会话说明

- `01a1a576-5e5e-7882-bc7b-c40c5035704c`（修复 GR00T 部署安装失败）：位于 `projectless-thread-ids`，属于 SONIC/GR00T 环境安装排查，未归入 `Supermimic` 项目。
- `01a1a5b8-e442-7cb2-92c0-ba3f0ff0fa45`（Say hello）：已归档的 1 轮测试消息。
