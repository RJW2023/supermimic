# 安装并跑通 supermimic_vibed

- **Thread ID**: `01a19ae7-15c6-72f3-b6e9-60e7592b5528`
- **归属 Supermimic 项目**: 是
- **工作目录 (CWD)**: `/home/lkc/supermimic_repro → /home/lkc/supermimic`
- **时间范围**: 2026-11-02 14:16:38 +08:00 ~ 2026-11-05 15:45:49 +08:00
- **轮次统计**: 25 条用户消息，23 条助手最终回复
- **概要**: 早期社区复现仓库（supermimic_vibed / supermimic_repro）安装、40,000 轮 LAFAN1 社区权重验证、基于 IK 重定向的初版 PICO 遥操与稳定性诊断、SONIC vs SuperMimic 编码器输入空间对比、PyVista 合并可视化、Orin JetPack 6 真机部署包准备。

---

## Turn 1 · User (2026-11-02 14:16:39 +08:00)

在当前工作空间根目录下载并安装以下仓库。如有需要为该仓库新创建一个conda环境。下载安装完成后进行跑通测试。
[GitHub - zita-ch/supermimic_vibed: vibe coded supermimic within 1h, LAFAN passed within 1.5 gpuh training · GitHub](https://github.com/zita-ch/supermimic_vibed)

### Assistant (2026-11-02 14:29:48 +08:00)

已完成下载安装和跑通测试。

- 仓库：[supermimic_vibed](/home/lkc/supermimic_repro/supermimic_vibed)
- 环境：Docker，已启用 RTX 5090，无需新建 Conda 环境。
- 验证：8 项回归测试通过，64 并行环境仿真、5 轮训练、检查点评估和视频渲染均正常完成。

本次仅验证运行流程；模型尚未收敛，评估中 40 个动作片段均失败。

详见[安装报告](/home/lkc/supermimic_repro/INSTALLATION_REPORT.md)。后续可运行[一键复测脚本](/home/lkc/supermimic_repro/run_smoke_test.sh)。

## Turn 2 · User (2026-11-02 16:30:54 +08:00)

如何仿真部署checkpoint?

### Assistant (2026-11-02 16:31:48 +08:00)

当前环境可以直接用 `evaluate.py` 加载 `.pt` 检查点，在 **Isaac Lab + MuJoCo-Warp** 中运行仿真，再生成回放视频。

目前已有的 `ckpt_000005.pt` 只训练了 5 轮，尚不能稳定跟踪动作。

1. **加载检查点并记录仿真轨迹**

在宿主机终端执行：

```bash
docker exec supermimic python supermimic/evaluate.py \
  --run_dir logs/installation_smoke \
  --ckpt logs/installation_smoke/ckpt_000005.pt \
  --record logs/installation_smoke/deploy_traj.npz
```

这会运行全部 40 个动作片段，并输出回报和失败数量。使用自己训练好的模型时，替换 `--ckpt` 和对应的 `--run_dir`。

2. **渲染仿真视频**

```bash
docker exec supermimic python tools/render.py \
  logs/installation_smoke/deploy_traj.npz \
  logs/installation_smoke/deploy.mp4 \
  --clips dance1_subject1 \
  --seconds 10
```

实体机器人表示策略控制结果，蓝色半透明机器人表示参考动作。`--clips` 选择视频中的动作。

视频保存在宿主机：

```text
/home/lkc/supermimic_repro/supermimic_vibed/logs/installation_smoke/deploy.mp4
```

容器内的 `/workspace/supermimic` 对应宿主机仓库目录。当前版本默认无窗口运行，命令中不用添加 `--headless`。以上是已验证的“仿真推理 → 视频回放”流程；实时交互窗口需要增加播放入口。

## Turn 3 · User (2026-11-02 16:38:45 +08:00)

仓库中是不是本身没有训练好的checkpoint？如果没有，下载并测通community-trained checkpoint。

### Assistant (2026-11-02 16:47:47 +08:00)

是，原仓库没有附带预训练权重。现已下载并测通[社区第 40,000 轮模型](https://huggingface.co/pantelismanouselis/g1-supermimic-lafan1)。

RTX 5090 本机完整评估结果：**归一化回报 0.86982，失败 0/40**。权重、源码和数据校验均通过。

- [权重目录](/home/lkc/supermimic_repro/supermimic_vibed/community_fork/checkpoints/g1-lafan1-040000)
- [测试报告与部署命令](/home/lkc/supermimic_repro/COMMUNITY_CHECKPOINT_REPORT.md)

以后在工作空间根目录运行 `./run_community_checkpoint.sh`，即可重新评估并渲染。

以下是本机生成的走路、跳跃、摔倒起身回放：

![社区模型本机仿真回放](/home/lkc/supermimic_repro/supermimic_vibed/community_fork/logs/community_040000/community_demo.mp4)

## Turn 4 · User (2026-11-02 19:22:02 +08:00)

告诉我checkpoint的目录，以及如何部署这些策略。有没有实时可视化窗口的仿真部署？

### Assistant (2026-11-02 19:35:19 +08:00)

Checkpoint 在这个[目录](/home/lkc/supermimic_repro/supermimic_vibed/community_fork/checkpoints/g1-lafan1-040000)：

```text
/home/lkc/supermimic_repro/supermimic_vibed/community_fork/checkpoints/g1-lafan1-040000/
```

主要文件是 `policy.safetensors` 和 `config.json`，加载时需要同时保留。40 个动作共用这一份策略，通过参考动作输入切换。

**实时可视化已配置并验证。** 打开[实时仿真窗口](http://127.0.0.1:8080/)即可使用：

- 当前已暂停，取消勾选 **Pause policy** 开始运行。
- **Motion**：切换动作。
- **Playback speed**：调节速度。
- **Restart motion**：重启当前动作。
- 取消 **Follow robot** 后可自由旋转、缩放视角。

以后重新启动：

```bash
docker stop supermimic-live
cd /home/lkc/supermimic_repro
./play_community_checkpoint.sh --clip walk1_subject1
```

目前验证的是 **Viser 浏览器实时 3D 窗口 + MuJoCo-Warp 物理仿真**；原生桌面窗口尚未配置。完整命令见[部署说明](/home/lkc/supermimic_repro/COMMUNITY_CHECKPOINT_REPORT.md)。

![实时仿真窗口](/home/lkc/supermimic_repro/supermimic_vibed/community_fork/logs/community_040000/live_view.jpg)

## Turn 5 · User (2026-11-02 19:53:43 +08:00)

如何执行仿真策略？从启动容器开始。

### Assistant (2026-11-02 19:54:59 +08:00)

下面从启动容器开始，使用已安装的 `supermimic:latest` 镜像。

1. **启动实时仿真容器**

先停止已有演示，再创建带浏览器端口的容器：

```bash
docker stop supermimic-live 2>/dev/null || true

docker run --rm -d --init \
  --name supermimic-live \
  --gpus '"device=0"' \
  --user root \
  --memory=128g --shm-size=16g \
  -p 127.0.0.1:8080:8080 \
  -e WARP_CACHE_PATH=/workspace/supermimic/.cache/warp \
  -e MPLCONFIGDIR=/tmp/supermimic-mpl \
  -v /home/lkc/supermimic_repro/supermimic_vibed:/workspace/supermimic \
  -w /workspace/supermimic/community_fork \
  supermimic:latest sleep infinity
```

可以确认 GPU 是否可用：

```bash
docker exec supermimic-live nvidia-smi
```

2. **加载 checkpoint 并启动策略**

```bash
docker exec -it supermimic-live \
  python /workspace/supermimic/community_fork/tools/play_policy.py \
  --ckpt /workspace/supermimic/community_fork/checkpoints/g1-lafan1-040000 \
  --clip walk1_subject1 \
  --paused
```

等待终端出现 `LIVE_READY`。该命令加载社区权重，以 50 Hz 控制机器人；`--paused` 表示先暂停，等你打开窗口。

3. **打开实时窗口**

访问 [http://127.0.0.1:8080/](http://127.0.0.1:8080/)。

- 取消 **Pause policy**：开始仿真。
- **Motion**：切换走路、跳跃、起身等参考动作。
- **Playback speed**：调节速度。
- **Restart motion**：重新开始当前动作。
- 取消 **Follow robot**：自由旋转、缩放视角。

4. **结束仿真**

在运行策略的终端按 `Ctrl+C`，然后停止容器：

```bash
docker stop supermimic-live
```

以后也可以用已准备好的脚本，合并完成“创建容器 → 加载策略 → 启动窗口”：

```bash
/home/lkc/supermimic_repro/play_community_checkpoint.sh \
  --clip walk1_subject1 --paused
```

执行前确保上一个 `supermimic-live` 容器已停止。

## Turn 6 · User (2026-11-02 20:28:19 +08:00)

将当前仓库连带checkpoint保存到我的github中[GitHub](https://github.com/) 。

### Assistant (2026-11-02 20:55:32 +08:00)

已保存到你的**私有仓库**：[RJW2023/supermimic_repro](https://github.com/RJW2023/supermimic_repro)。

包含源码、实时仿真脚本、验证报告和完整社区 checkpoint，远端校验通过。直接克隆仓库即可获得权重。

固定版本：[snapshot-2026-11-02](https://github.com/RJW2023/supermimic_repro/releases/tag/snapshot-2026-11-02)。

![GitHub 保存完成](/home/lkc/supermimic_repro/github_saved.jpg)

### Assistant (2026-11-02 20:55:46 +08:00)

已通过 GitHub 连接完成保存，源码与 checkpoint 均已包含在[私有仓库 RJW2023/supermimic_repro](https://github.com/RJW2023/supermimic_repro) 中，并已校验一致。

## Turn 7 · User (2026-11-02 21:05:20 +08:00)

根据~/reprod/SONIC/GR00T-WholeBodyControl中的gear sonic

## Turn 8 · User (2026-11-02 21:11:55 +08:00)

根据本地~/reprod/SONIC/GR00T-WholeBodyControl中的gear sonic使用PICO遥操作框架，给当前仓库的supermimic reproduction加入遥操作功能，在仿真可视化窗口中进行遥操作。新建分支，在新分支上扩展此功能。完成后测通。

### Assistant (2026-11-02 21:13:19 +08:00)

PICO 现在能连接这台工作站并提供全身追踪数据吗？我会先完成自动化仿真测试；若设备可用，再验证真人操作链路。
- 暂未连接，先完成软件与仿真测试
- 设备可用，我可以配合真人测试

## Turn 9 · User (2026-11-02 21:13:57 +08:00)

**交互提问回复：**
- **问**：PICO 现在能连接这台工作站并提供全身追踪数据吗？我会先完成自动化仿真测试；若设备可用，再验证真人操作链路。
  **答**：暂未连接，先完成软件与仿真测试

## Turn 10 · User (2026-11-03 09:44:23 +08:00)

继续任务

### Assistant (2026-11-03 10:04:39 +08:00)

已完成并推送到新分支：[feature/pico-teleop](https://github.com/RJW2023/supermimic_repro/tree/feature/pico-teleop)。

已接入本机 SONIC 的 PICO 姿态流，支持校准、启用/暂停、断流自动暂停和参考点显示。**7 项单元测试通过，两条仿真链路各完成 989 步，均无跌倒。**

[实时窗口](http://127.0.0.1:8081/)已启动，当前暂停。连接 PICO 后，在另一个终端运行：

```bash
cd /home/lkc/supermimic_repro/github_export
./start_pico_stream.sh
```

然后在窗口点击 **Calibrate and reset**，再勾选 **Enable teleoperation**。

本次未连接 PICO，已测通软件与仿真，真人操作尚未验证。当前支持固定平面根位置的姿态遥控，不包含摇杆行走规划。

[完整使用说明](/home/lkc/supermimic_repro/github_export/PICO_TELEOP.md) · [测试报告](/home/lkc/supermimic_repro/github_export/PICO_TELEOP_TEST_REPORT.md)

![遥操作仿真测试画面](/home/lkc/supermimic_repro/pico_teleop_live.jpg)

## Turn 11 · User (2026-11-03 15:27:29 +08:00)

如何在终端执行仿真和遥操命令？

### Assistant (2026-11-03 15:28:36 +08:00)

目前**仿真容器和 PICO 发布器都在运行**，可以直接打开[遥操作窗口](http://127.0.0.1:8081/)。

如果要从头启动，先在原 PICO 发布器终端按 **Ctrl+C**，释放 5556 端口，然后按下面操作。无需手动激活 Conda 或虚拟环境。

**终端 1：启动容器和仿真策略**

```bash
cd /home/lkc/supermimic_repro/github_export

docker stop supermimic-teleop
./play_pico_teleop.sh
```

等待出现：

```text
TELEOP_READY http://127.0.0.1:8081
```

**终端 2：启动 PICO 遥操作输入**

```bash
cd /home/lkc/supermimic_repro/github_export
./start_pico_stream.sh
```

在头显 XRoboToolkit 中连接工作站 IP，开启全身追踪数据发送。没有收到头显数据时，程序会持续等待。

**浏览器：校准并执行遥操作**

打开 [http://127.0.0.1:8081/](http://127.0.0.1:8081/)：

1. 等待 **Connection** 显示 `Receiving smpl`。
2. 保持站立，点击 **Calibrate and reset**。
3. 勾选 **Enable teleoperation**，开始缓慢抬臂或小幅屈膝。
4. 取消勾选即可暂停。

最近日志中有一次跟踪失败暂停记录，建议先重新校准再启用。若先测试上身，可将终端 1 的启动命令改为：

```bash
./play_pico_teleop.sh --scope upper
```

结束时，两个终端分别按 **Ctrl+C**。[完整说明](/home/lkc/supermimic_repro/github_export/PICO_TELEOP.md)

## Turn 12 · User (2026-11-03 15:54:55 +08:00)

遥操时我先使用了只测试上半身，但是机器人G1下半身无法保持稳定。查找问题，先看策略输入是否合理，查看是否保存了遥操时的日志。

### Assistant (2026-11-03 15:56:01 +08:00)

你看到的下半身不稳主要是哪种表现？我会继续检查输入和现有日志。
- 双脚基本不动，但膝盖或身体持续晃动
- 双脚滑动或迈步，站位逐渐漂移
- 很快失去平衡或摔倒

### Assistant (2026-11-03 15:57:53 +08:00)

目前 PICO 发布器还在运行，但连续 20 秒没有收到姿态帧。方便的话，请恢复头显的数据发送并保持站立约 20 秒；我会自动保存输入，不需要启用仿真控制。
- 可以，现在恢复发送并保持站立
- 暂时无法连接，先用合成输入定位

## Turn 13 · User (2026-11-03 16:00:29 +08:00)

**交互提问回复：**
- **问**：你看到的下半身不稳主要是哪种表现？我会继续检查输入和现有日志。
  **答**：双脚滑动或迈步，站位逐渐漂移
- **问**：目前 PICO 发布器还在运行，但连续 20 秒没有收到姿态帧。方便的话，请恢复头显的数据发送并保持站立约 20 秒；我会自动保存输入，不需要启用仿真控制。
  **答**：可以，现在恢复发送并保持站立

### Assistant (2026-11-03 16:29:08 +08:00)

确认了一个输入问题，已修复并推送到原功能分支：**上身模式虽然固定了腿部关节，仍会让根朝向跟随 PICO，连带旋转整条腿链的脚部参考，诱发迈步。**现在上身模式固定根位置和朝向。

检查结果：

- 策略输入的 `10×99` 历史、`730` 维目标和 `29` 维动作均正确，数值有限。
- 旧遥操日志只有启停、断流和高度摘要，**没有当时的完整逐帧输入**。已保存[旧日志](/home/lkc/supermimic_repro/diagnostics/pico_upper_20261103/container.log)。
- 已新增默认会话记录，保存原始 PICO 消息、观测、目标、动作和实际状态。本次保存了 548 步，抽样重算的策略动作完全一致。

修正后，合成倾斜测试的平面范围从 **99 厘米降到 2.8 厘米**。真人站立回放也有改善，但脚部仍有约数厘米移动；目前不能保证严格锁脚。10 项回归测试通过。

当前容器已退出，下次启动会启用修复和默认记录：

```bash
cd /home/lkc/supermimic_repro/github_export
./play_pico_teleop.sh --scope upper
```

日志保存在仓库内 `supermimic_vibed/community_fork/logs/teleop_sessions/`，启动时会打印具体目录。

[完整诊断报告](/home/lkc/supermimic_repro/diagnostics/pico_upper_20261103/DIAGNOSIS.md) · [本次完整记录摘要](/home/lkc/supermimic_repro/github_export/supermimic_vibed/community_fork/logs/teleop_sessions/20261103T081259_641036Z/summary.json)

![输入与脚部移动对照](/home/lkc/supermimic_repro/diagnostics/pico_upper_20261103/input_stability_comparison.png)

## Turn 14 · User (2026-11-03 20:00:34 +08:00)

半身遥操作已经修复，全身PICO遥操作也存在机器人一直向一边偏移和机身不稳的问题。查看是不是同样的原因，尝试修复该问题。

### Assistant (2026-11-03 20:16:57 +08:00)

存在同类根姿态问题，全身模式还缺少支撑脚约束。已在原功能分支修复：

- 默认保持骨盆直立，保留腰、手臂和腿部动作。
- 增加支撑脚水平位置、脚底朝向及高度约束；抬脚时释放对应约束。
- 断流后清空旧目标，避免恢复时产生突变。

**13 项回归测试通过。**同一段输入的离线对照中，脚部最大偏移从约 **5.78 米降至 2.7 厘米**；完整 SMPL 链路完成 802 步，无跌倒。

重新启动即可使用修复版：

```bash
cd /home/lkc/supermimic_repro/github_export
./play_pico_teleop.sh --scope full
```

连接 PICO 后，在窗口重新校准再启用。默认现在是**原地站立的全身姿态遥操**：支持屈膝、抬腿，骨盆转身和倾倒不跟随，尚不保证任意动作严格锁脚。

[详细诊断报告](/home/lkc/supermimic_repro/diagnostics/pico_full_20261103/DIAGNOSIS.md) · [已推送的修复](https://github.com/RJW2023/supermimic_repro/commit/aa8daab95e8a6fb7b5c1c5bf4d52af143a51f448)

## Turn 15 · User (2026-11-04 11:30:44 +08:00)

详细一点解释你进行的修复。你的修复对全身跟随遥操会产生限制吗？

### Assistant (2026-11-04 11:32:07 +08:00)

**会，而且限制比较明显。**这次修复把默认全身模式收窄成了“直立、原地的全身姿态跟随”。腰、手臂和腿仍能动，但骨盆转身、倾倒、自由迈步等动作不再完整跟随。

我之前把它概括成“全身遥操修复”不够准确：**稳定性的提升，一部分来自修正不合理的目标，另一部分来自限制动作自由度。**

**具体修改了什么**

1. **固定骨盆的平面位置和朝向**

   原来 PICO 的骨盆朝向直接进入参考动作，但脚部和腿部目标没有一起满足接触条件。例如，人略微侧倾，就可能让整条参考腿链倾斜，机器人通过迈步去追踪。

   现在默认 `--root-mode fixed`：
   
   - 骨盆参考的 X、Y 保持不变。
   - 骨盆的偏航、俯仰、侧倾保持不变。
   - Z 高度仍可随腿部姿态调整。

   因此，抬手、弯肘、屈膝和部分抬腿仍能跟随；**整个人向前倾、侧倾或转身时，骨盆不会照着做**。部分躯干动作仍可由腰部关节表达。

2. **给支撑脚增加位置和朝向约束**

   原来的 IK 主要匹配人体肢段方向。膝髋角度改变后，脚底可能倾斜，或者脚部参考向一侧移动。

   现在额外要求：

   - 脚底尽量维持机器人初始站姿的朝向。
   - 被判断为支撑脚的脚，水平位置尽量维持初始站位。
   - 双脚支撑时，两脚参考尽量等高。

   这些都是 **IK 的软约束**。它们作用于送给策略的参考动作，实际机器人仍由策略和物理仿真控制。因此，约束冲突时可能出现动作幅度减小、跟随不完全，也仍可能有少量实际脚滑。实现见 [retarget.py](/home/lkc/supermimic_repro/github_export/supermimic_vibed/community_fork/supermimic/teleop/retarget.py:95)。

3. **用脚踝高度差粗略判断抬脚**

   当前没有使用接触力来判断支撑状态，而是比较两侧人体脚踝的相对高度。相对于校准基线，一侧抬高约 **8 厘米**后，释放该脚的水平位置约束。

   这会带来几个限制：

   - 小幅抬脚可能仍被当作支撑脚，动作会受抑制。
   - 判断可能受追踪噪声影响。
   - 抬起的脚仍受到脚底朝向约束，脚尖下压、翻脚等动作会受限。
   - **落脚后没有建立新的站位锚点**，目标仍倾向于原始站位，所以还不支持自然地迈一步并停在新位置。
   - 双脚同时跳起，不能靠这种相对高度判断可靠识别。

4. **修改骨盆高度计算**

   原来按两脚高度的平均值计算骨盆高度。一脚抬起时，这可能让另一只支撑脚的参考进入地面。

   现在根据较低的脚计算高度，让支撑脚维持地面余量。骨盆高度参考还限制在 **0.35–0.85 米**，所以深蹲、跪姿或倒地动作也会受到限制。

5. **清空断流前的目标缓冲**

   超时恢复后，即使帧号连续，也会清掉旧目标，避免把停顿两侧的姿态当作相隔 20 毫秒的动作。这主要改善恢复时的突变，不影响正常动作自由度。

**当前能跟随到什么程度**

| 动作 | 默认模式的表现 |
|---|---|
| 手臂、肘部、手腕动作 | 可跟随，受关节限位和速度限制 |
| 腰部弯曲、身体姿态调整 | 可部分跟随，受固定骨盆和支撑要求影响 |
| 原地屈膝、一定范围的下蹲 | 可跟随 |
| 明显抬起一条腿 | 可跟随，但脚底朝向受到限制 |
| 骨盆转身、前倾、侧倾 | 不直接跟随 |
| 向前走、侧移、连续换站位 | 尚不支持自然跟随 |
| 踮脚、翻脚、跳跃、跪地或倒地 | 受限或未验证 |

**`--root-mode tracked` 能否恢复完整跟随？**

```bash
./play_pico_teleop.sh --scope full --root-mode tracked
```

这个选项恢复实验性的骨盆相对朝向跟踪，同时不施加上述站立脚部约束。但它没有补齐人体全局平移、可靠接触判断和运动规划，可能重新出现之前的漂移与失稳。它不能视为已经修好的自由全身模式。

**这次验证能说明什么**

受控回放中，脚部最大偏移降到了约 2.7 厘米，保留了腿部动作，也没有跌倒。这支持“站立范围内更稳定”的结论，不能证明走路、转身、跳跃等全身动作已经稳定。

如果目标是自由的全身跟随，下一步应建立**接触感知的全身重定向**：允许骨盆移动和旋转，同时在支撑期保持足端、在落脚时更新站位，并验证现有策略能否跟踪这些目标。当前的固定骨盆方案只是一个范围受限的稳定模式。

[完整诊断与回放报告](/home/lkc/supermimic_repro/diagnostics/pico_full_20261103/DIAGNOSIS.md)

## Turn 16 · User (2026-11-04 11:44:05 +08:00)

默认的SONIC模型PICO遥操框架中这方面是怎么设置的，能否直接使用他的设置？

### Assistant (2026-11-04 11:46:19 +08:00)

**可以复用 SONIC 的 PICO 采集和预处理，但不能把它的配置直接套给当前 SuperMimic checkpoint，就获得同样的全身跟随能力。关键差别在策略模型本身。**

我也需要说明：**固定骨盆、8 厘米抬脚阈值和支撑脚 IK，是我在 SuperMimic 接入中增加的稳定性约束，不是 SONIC 原生 PICO 模式的默认设置。**

**SONIC 原生是怎样处理的**

你本机的 [observation_config.yaml](/home/lkc/reprod/SONIC/GR00T-WholeBodyControl/gear_sonic_deploy/policy/release/observation_config.yaml) 定义了三种编码模式：

| 模式 | 主要输入 | 用途 |
|---|---|---|
| `g1`，模式 0 | G1 关节参考、速度、根朝向 | 跟踪机器人运动参考 |
| `teleop`，模式 1 | 下半身参考、头和双手目标、根朝向 | 规划器控制下半身，上身跟随 VR |
| `smpl`，模式 2 | 人体关节点、根朝向、手腕补充量 | PICO 全身姿态跟随 |

其中，PICO 的 **POSE 模式使用 SMPL 编码器**；摇杆行走对应的 PLANNER 模式则使用 G1 编码器和运动规划器。两条链路的职责不同。[官方模式说明](https://nvlabs.github.io/GR00T-WholeBodyControl/tutorials/vr_wholebody_teleop.html)

核心流程是：

```text
SONIC：
PICO 人体姿态 → 已训练的 SMPL 编码器 → SONIC 控制策略 → 机器人动作

当前 SuperMimic：
PICO 人体姿态 → 我增加的 IK 重定向 → G1 未来运动目标 → SuperMimic 策略
```

SONIC 的 SMPL 编码器输出 **64 维运动表示**，由配套控制策略结合机器人状态生成动作。它不是一个单独输出 G1 关节角的 IK 求解器。因此，它学到的人体姿态映射、平衡和动作执行能力，不能通过复制 YAML 参数移植过来。[编码器配置说明](https://nvlabs.github.io/GR00T-WholeBodyControl/references/observation_config.html)

**骨盆朝向方面，SONIC 也有处理，但不是直接冻结**

本地部署代码会：

- 对齐参考动作的初始朝向与机器人的初始朝向。
- 支持额外的 heading 调整与重新初始化。
- 将参考朝向转换到配置指定的相对坐标系，再送入编码器。

本机 release 配置中的 `smpl_anchor_orientation_10frame_step1` 使用机器人完整朝向作为相对基准。代码还提供只按 heading 归一化的其他观测形式。**这些形式需要与训练时使用的模型匹配，不能随意互换。**

这意味着，SONIC 可以保留人体倾斜等信息，让配套策略处理；当前 SuperMimic 接口则需要先把人体动作转换成物理上合理的 G1 参考。之前的问题发生在这一步：根、腿和支撑脚目标之间不一致。

**哪些能直接用，哪些不能**

| 内容 | 对当前 SuperMimic 的适用性 |
|---|---|
| XRoboToolkit、PICO 采集、ZMQ 协议 | 已复用 |
| 坐标变换、四元数插值、时间戳处理 | 可以借鉴并验证后复用 |
| 初始朝向对齐、重新校准流程 | 可以移植，但要保持 SuperMimic 的观测语义 |
| SONIC 的观测 YAML | 不能直接替换；输入布局与模型绑定 |
| SONIC 的 SMPL 编码器 | 不能单独接到当前 SuperMimic 策略 |
| SONIC 编码器＋控制策略整套模型 | 可以走原生 SONIC 仿真部署，但运行的是 SONIC 策略 |
| SONIC 运动规划器输出的 G1 轨迹 | 可以研究转换后给 SuperMimic 跟踪，需要验证接口与跟踪能力 |

同样，SONIC 的控制增益、动作缩放和关节顺序，也应与对应机器人模型和训练设置一起使用，不能只挑几个参数覆盖当前实现。

**对于你希望的自由全身跟随，我建议先建立原生 SONIC 对照。**本机已经有 SONIC 的 encoder、decoder 和配套配置，可以用同一段 PICO 记录比较原生 SONIC 与当前接入。这样能区分追踪数据问题、重定向问题和策略能力差异。

如果继续保留 SuperMimic，下一步应完善接触一致的全身重定向：允许骨盆运动，在支撑期保持足端，落脚后更新站位，再验证现有权重是否能跟踪这些目标。**复制 SONIC 参数可以改善接口处理，但不能替代它已经训练好的全身控制能力。**

## Turn 17 · User (2026-11-04 13:57:10 +08:00)

_附加文件引用: ## supermimic.pdf: /home/lkc/supermimic_repro/supermimic.pdf_

## My request:
supermimic的策略架构和SONIC不是一样的吗？supermimic策略中没有smpl encoder吗？

### Assistant (2026-11-04 13:59:26 +08:00)

**你说得对：SuperMimic 和 SONIC 的策略在总体设计上属于同一类——目标编码器把不同输入映射到潜在空间，再由共享解码器结合机器人观测生成动作。**我之前应当更明确地区分“论文架构”和“当前复现及权重”。

准确的结论是：**SuperMimic 框架允许接入 SMPL encoder，但我们当前使用的复现和社区 checkpoint 没有这个模块。**

你给的 `/home/lkc/supermimic_repro/supermimic.pdf` 中，有三处关键信息：

- **附录 B，第 13–14 页**：明确提出不同目标接口使用各自的编码器，并共享解码器。列举的接口包括完整参考运动、速度命令、末端位姿和 **SMPL 人体姿态目标**。
- **第 14 页公式 A.1**：策略写成  
  \[
  z=\mathrm{enc}_i(g_i),\qquad a=\mathrm{dec}(z,o)
  \]
  这与 SONIC 的多接口共享控制器思路相近。
- **第 15 页表 A.4，以及第 4.5 节、附录 G**：具体给出并报告实验的是 **motion encoder 和 velocity encoder**。这份 PDF 没有给出一个可直接部署的 SMPL encoder 的具体网络、训练结果和权重。因此，不能把“SMPL 被列为可扩展接口”理解为当前 checkpoint 已包含它。

**我们实际运行的模型是什么**

我同时检查了本地代码和 Safetensors 权重：

| 项目 | 当前复现与 checkpoint |
|---|---|
| 编码器 | 单个 motion encoder |
| 编码器输入 | 10 帧 G1 运动参考，共 730 维 |
| 潜在向量 | 32 维 |
| 解码器输入 | 32 维潜在向量＋10 帧、每帧 99 维观测 |
| SMPL 专用编码器 | 没有 |
| velocity 专用编码器 | 当前这个 checkpoint 也没有 |

这不仅是模块名称的问题。[Policy 实现](/home/lkc/supermimic_repro/github_export/supermimic_vibed/community_fork/supermimic/networks.py:137) 只有一套 `enc` 和 `dec`；权重中编码器第一层的形状为 **2048×730**，解码器第一层为 **2048×1022**，后者正好对应 `32 + 10×99`。

而且，[目标构造代码](/home/lkc/supermimic_repro/github_export/supermimic_vibed/community_fork/supermimic/motion.py:100) 输入的是机器人根运动、29 个关节角和关节速度，并不是人体 SMPL 关节点。

所以，当前这条链路是：

```text
PICO → SMPL 人体数据 → 我增加的 IK 重定向
     → G1 运动目标 → SuperMimic motion encoder → decoder
```

**它还没有实现论文允许的这条链路：**

```text
PICO → SMPL 人体数据 → 为 SuperMimic 训练的 SMPL encoder
     → 共享 decoder
```

因此，你指出的是一个更合适的方向：**可以保留 SuperMimic 的控制器，为它补充并训练 SMPL 编码器，而不是长期依赖固定骨盆的 IK 接口。**训练时需要让新编码器输出与当前 decoder 相容的潜在表示，例如利用配对的人体／机器人运动做蒸馏或潜在对齐，再验证闭环控制。

但“架构支持”并不意味着这个编码器可以直接启用：当前权重缺少它，SONIC 的 64 维潜在表示也不能直接接到这里的 32 维 decoder。之前增加的固定骨盆、支撑脚约束，是当前 **IK 接入方案的折中**，不能据此判断 SuperMimic 架构本身只能做受限的全身遥操。

## Turn 18 · User (2026-11-04 14:30:40 +08:00)

PICO的SMPL人体数据上下半身分别是什么？上半身是头+双手位置加姿态六维数据，下半身是关节空间数据吗？

### Assistant (2026-11-04 14:31:37 +08:00)

**你描述的是 SONIC 的“三点遥操＋下半身规划”模式，不是 PICO 全身 SMPL 数据本身的上下半身划分。**这两种输入方式需要分开理解。

**1. 全身 SMPL：上、下半身使用同类表示**

本机 PICO 发布器发送的主要字段是：

| 字段 | 每帧形状 | 含义 |
|---|---:|---|
| `smpl_joints` | `24×3` | 全身 24 个人体关节点的三维位置，转换到根局部坐标系 |
| `smpl_pose` | `21×3` | 人体关节相对旋转，采用轴角表示 |
| `body_quat_w` | `4` | 人体根节点朝向，采用四元数 |
| `joint_pos` | `29` | 本地发布器主要填入 G1 手腕补充量，并非完整的机器人关节目标 |

因此：

- 上半身包含脊柱、肩、肘、腕等人体关节的信息。
- 下半身包含髋、膝、踝、脚等人体关节的信息。
- **两部分都有空间位置和人体关节旋转信息。下半身并不是天然已经转换好的 G1 关节角。**

尤其要注意：`smpl_joints` 中的 **joint positions 指关节点的 XYZ 坐标**；机器人控制中的 **joint positions 通常指关节角 \(q\)**。名字相近，物理含义不同。[官方字段说明](https://nvlabs.github.io/GR00T-WholeBodyControl/references/observation_config.html)

**2. 三点遥操：确实接近你说的“上半身位姿＋下半身关节参考”**

SONIC 的 `teleop` 编码模式使用：

```text
上半身：
头部/双手的目标位置和朝向
                 ＋
下半身：
规划器生成的 G1 下半身关节位置、速度参考
                 ＋
根朝向参考
```

这里的下半身关节空间数据，**来自运动规划器生成的机器人运动参考**，不是把 PICO 腿部数据直接当作 G1 关节角。摇杆等命令控制规划器产生行走、转向等运动，上半身则跟随三个追踪点。[官方模式说明](https://nvlabs.github.io/GR00T-WholeBodyControl/tutorials/vr_wholebody_teleop.html)

本地 [编码配置](/home/lkc/reprod/SONIC/GR00T-WholeBodyControl/gear_sonic_deploy/policy/release/observation_config.yaml) 正是这样区分的：

| 编码模式 | 人体/机器人参考输入 |
|---|---|
| `smpl` | 全身人体关节点＋根朝向＋手腕补充量 |
| `teleop` | 三点位姿＋机器人下半身关节位置/速度＋根朝向 |
| `g1` | 完整机器人关节运动参考 |

**3. “头＋双手六维位姿”还需要区分自由度和存储维数**

如果你说的是每点“3 个位置自由度＋3 个旋转自由度”，概念上是对的。但当前三点数据使用四元数保存旋转：

- 每点：位置 `3` 个数＋四元数 `4` 个数，共 **7 个标量**。
- 三点：`vr_position` 共 **9** 个数，`vr_orientation` 共 **12** 个数。

另外，你本地这份三点提取代码用**颈部点代理头部**，以降低头部独立转动的影响。

**对应到当前 SuperMimic 接入**

我们现在主要走的是：

```text
全身 SMPL 关节点
    → IK 转换成人工构造的 G1 全身关节参考
    → SuperMimic motion encoder
```

还没有实现 SONIC 原生的“上身三点目标＋规划器下身参考”学习接口。因此，不能把当前 `--scope upper` 理解为已经接上了 SONIC 的三点遥操模式；它目前只是限制 IK 允许改变哪些机器人关节。

## Turn 19 · User (2026-11-04 14:56:40 +08:00)

对比SONIC使用的smpl encoder输入空间和当前supermimic checkpoint encoder的输入空间。

### Assistant (2026-11-04 14:59:21 +08:00)

**SONIC 的 SMPL encoder 输入主要是“人体关节点的空间运动”；当前 SuperMimic checkpoint 的 encoder 输入则是“G1 机器人未来运动参考”。**两者都编码时间序列，但输入的物理含义、坐标系和排列方式不同。

以下对比针对你本机的 SONIC `policy/release/observation_config.yaml`，以及当前 SuperMimic 40000 checkpoint。

**SONIC：人体空间输入**

本地配置在 `smpl` 模式下使用这些字段：

| 输入 | 单帧维度 | 帧数 | 总维度 | 含义 |
|---|---:|---:|---:|---|
| `smpl_joints_10frame_step1` | 24×3＝72 | 10 | **720** | 人体全身关节点的 XYZ 坐标 |
| `smpl_anchor_orientation_10frame_step1` | 6 | 10 | **60** | 经过朝向对齐、转换到相对坐标系的根朝向 |
| `motion_joint_positions_wrists_10frame_step1` | 6 | 10 | **60** | G1 六个手腕关节的补充目标 |
| `encoder_mode_4` | — | — | **4** | 当前模式编号及填充值 |
| **有效特征槽合计** | | | **844** | 输出为 64 维 latent |

人体关节点坐标来自发布器的**根局部坐标系**。根朝向单独输入；本地 release 配置使用相对当前机器人完整根朝向的表示，并应用初始 heading 对齐。[官方观测说明](https://nvlabs.github.io/GR00T-WholeBodyControl/references/observation_config.html)

这里有三个容易混淆的地方：

- **720 维是人体关节点 XYZ，不是人体或机器人关节角。**
- PICO 消息虽然包含 `smpl_pose` 的 `21×3` 轴角数据，但本机这个 SMPL 编码模式**没有直接选择该字段**。
- “头＋双手”的三点位姿属于另一种 `teleop` 编码模式，不是这里的主要输入。

另外，**844 是有效特征槽数量，不是这份配置的完整拼接缓冲长度**。按本机 YAML 与 C++ 注册维度计算，完整缓冲是 **1762 维**：SMPL 模式填写上述 844 个槽，其他模式预留的 918 个槽填零。不能把 844 维直接紧凑拼接后送入这个统一编码器。具体配置见 [本地 YAML](/home/lkc/reprod/SONIC/GR00T-WholeBodyControl/gear_sonic_deploy/policy/release/observation_config.yaml)。

**SuperMimic：机器人运动参考输入**

当前 checkpoint 每个未来参考帧是：

| 输入 | 每帧维度 | 具体含义 |
|---|---:|---|
| 根位置增量 \(\Delta p\) | 3 | 未来参考根位置相对当前参考根位置的变化 |
| 根朝向 | 6 | 未来参考朝向，在当前参考的 heading 坐标系中表示 |
| 根线速度 | 3 | 未来帧自身根局部坐标系中的线速度 |
| 根角速度 | 3 | 未来帧自身根局部坐标系中的角速度 |
| G1 关节角 \(q\) | 29 | 机器人关节空间目标 |
| G1 关节速度 \(0.1\dot q\) | 29 | 缩放后的机器人关节速度 |
| **合计** | **73** | |

10 帧拼成 **730 维**，经过 checkpoint 中的 `goal_norm` 和 motion encoder，输出 **32 维 latent**。实现见 [目标构造代码](/home/lkc/supermimic_repro/github_export/supermimic_vibed/community_fork/supermimic/motion.py:100)。

其单帧表达可以写成：

\[
g_k=
\left[
H_f^\top(p_{f+k}-p_f),\
\operatorname{rot6d}(H_f^\top R_{f+k}),\
R_{f+k}^\top v_{f+k},\
R_{f+k}^\top\omega_{f+k},\
q_{f+k},\
0.1\dot q_{f+k}
\right]
\]

其中 \(H_f\) 是**当前参考帧的纯偏航旋转**。这里的位置与朝向都来自机器人参考运动。

**两者最关键的差异**

| 对比项 | SONIC SMPL 模式 | 当前 SuperMimic checkpoint |
|---|---|---|
| 主要描述对象 | 人体骨架 | G1 机器人 |
| 肢体信息 | 24 个关节点的空间位置 | 29 个机器人关节角 |
| 速度信息 | 没有显式速度项，时间序列隐含动作变化 | 显式根速度、关节速度 |
| 根朝向的相对基准 | 本地 release 使用当前机器人根朝向 | 当前参考运动的 heading |
| encoder 是否间接用到当前机器人状态 | 是，根相对朝向构造会用到 | 当前 motion encoder 的 goal 构造不使用实际机器人状态 |
| 潜在向量 | 64 维 | 32 维 |
| 数据排列 | 按字段分块：关节点序列、朝向序列、手腕序列等 | 按帧排列：每帧完整 73 维，然后拼接 |

SuperMimic 的当前机器人状态进入的是后面的 decoder：32 维 latent 加上 `10×99` 的观测历史。不要把这 990 维历史观测算进 motion encoder 的 730 维输入。[Policy 实现](/home/lkc/supermimic_repro/github_export/supermimic_vibed/community_fork/supermimic/networks.py:137)

本地代码还有一个时间索引差异：SONIC 从当前参考帧起取连续 10 帧，即 `0…+9`；SuperMimic 取 `+1…+10`。间隔均为 20 毫秒，但移植时不能忽略这个起点差异。

**对当前遥操接入意味着什么**

PICO 的 `smpl_joints` 不能直接改一下维度就送给现有 SuperMimic encoder。当前必须先补出：

```text
人体空间动作
  → G1 关节角、关节速度、根运动
  → 730维机器人参考
  → 当前 SuperMimic motion encoder
```

我们加入的 IK 正是在完成这一步，之前根和支撑脚目标不一致的问题也发生在这里。

如果为 SuperMimic 训练新的 SMPL encoder，可以让它直接消费人体空间序列，再输出**与当前 32 维潜在空间兼容的表示**。这样可以绕开当前手工 IK 接口的一部分限制，但需要训练与闭环验证，不能通过复制 SONIC 的输入排列或替换现有第一层实现。

## Turn 20 · User (2026-11-04 16:40:55 +08:00)

参考标签页中的命令python gear_sonic/scripts/pico_manager_thread_server.py --manager \\\
    \--vis_vr3pt --vis_smpl中的可视化，在执行./start_pico_stream.sh中加入PICO smpl和IK的可视化。
[PICO VR Whole-body Teleop — GR00T-WholeBodyControl Documentation](https://nvlabs.github.io/GR00T-WholeBodyControl/tutorials/vr_wholebody_teleop.html)

## Turn 21 · User (2026-11-04 16:42:33 +08:00)

hello

## Turn 22 · User (2026-11-04 16:48:49 +08:00)

参考标签页中的命令python gear_sonic/scripts/pico_manager_thread_server.py --manager \\\
    \--vis_vr3pt --vis_smpl中的可视化，在执行./start_pico_stream.sh中加入PICO smpl和IK的可视化。\
[PICO VR Whole-body Teleop — GR00T-WholeBodyControl Documentation](https://nvlabs.github.io/GR00T-WholeBodyControl/tutorials/vr_wholebody_teleop.html)

### Assistant (2026-11-04 17:03:52 +08:00)

已在 `feature/pico-teleop` 分支完成。现在执行：

```bash
cd /home/lkc/supermimic_repro/github_export
./start_pico_stream.sh
```

默认打开两个桌面窗口：

- **SONIC 原生窗口**：SMPL 人体骨架、头手三点和 G1 校准参考模型。
- **SuperMimic IK 窗口**：使用当前重定向算法，实时显示 G1 的 IK 目标姿态及人体骨架。

IK 窗口按 **K** 独立重新校准；策略仍需在 [仿真窗口](http://127.0.0.1:8081/) 中校准并启用。

```bash
./start_pico_stream.sh --scope upper  # 上身预览，与仿真参数保持一致
./start_pico_stream.sh --no-ik        # 只开 SONIC 原生窗口
./start_pico_stream.sh --no-vis       # 只发送数据
```

合成输入测试已通过：全身、上身各 **400 帧**，零无效消息，窗口渲染和退出清理正常。本轮未进行真人遥操验证。

详细说明：[PICO_TELEOP.md](/home/lkc/supermimic_repro/github_export/PICO_TELEOP.md:45)。

## Turn 23 · User (2026-11-05 13:46:50 +08:00)

supermimic IK窗口中的浅蓝色人体骨架好像是和SONIC原生窗口中的人体骨架是相同的？将两个窗口合并到SONIC原生窗口，只保留sonic窗口中的smpl骨架和supermimic窗口中的IK目标姿态。

### Assistant (2026-11-05 14:00:19 +08:00)

是的，之前是同一份 PICO SMPL 数据的重复绘制，主要区别是配色和显示坐标。

现已合并成**一个 SONIC/PyVista 窗口**，只保留：

- SONIC 原生 SMPL 骨架。
- SuperMimic G1 的 IK 目标姿态。

重新执行即可：

```bash
cd /home/lkc/supermimic_repro/github_export
./start_pico_stream.sh
```

上身模式加 `--scope upper`；窗口中按 **K** 重新校准预览。

全身、上身各 **400 帧合成数据测试通过**，单窗口显示和退出清理均正常。[合并效果截图](/home/lkc/supermimic_repro/github_export/supermimic_vibed/community_fork/logs/pico_visualization_test/20261105T055922Z/full.png)。

## Turn 24 · User (2026-11-05 14:38:59 +08:00)

参考gear sonic，在仓库加入第三方checkpoint的真机部署代码。真机部署代码之后将运行在G1的机载电脑。

### Assistant (2026-11-05 14:40:11 +08:00)

目标 G1 是否为完整 29 自由度型号（腰部 roll/pitch、双腕 pitch/yaw 均可动）？当前 checkpoint 按这个型号训练。
- 完整 29 自由度
- 23 自由度或腰部锁定
- 暂不确定

G1 机载电脑是什么平台？这会决定安装与推理加速方式；我会先完成可离线测试的部署代码。
- Jetson Orin，JetPack 6
- Jetson Thor
- 其他或暂不确定

## Turn 25 · User (2026-11-05 14:55:45 +08:00)

**交互提问回复：**
- **问**：目标 G1 是否为完整 29 自由度型号（腰部 roll/pitch、双腕 pitch/yaw 均可动）？当前 checkpoint 按这个型号训练。
  **答**：完整 29 自由度
- **问**：G1 机载电脑是什么平台？这会决定安装与推理加速方式；我会先完成可离线测试的部署代码。
  **答**：Jetson Orin，JetPack 6

### Assistant (2026-11-05 15:45:49 +08:00)

已加入面向 **完整 29 自由度 G1、Orin / JetPack 6** 的机载部署代码，支持：

- 社区 checkpoint 的 FP32 ONNX 推理。
- 50Hz 策略与独立的 500Hz DDS 通信进程。
- 站立、LAFAN1 动作和 PICO 输入。
- 只读检查、手动启用、超时阻尼及诊断日志。

[部署说明与命令](/home/lkc/supermimic_repro/github_export/G1_DEPLOY.md)  
[机载迁移包，约 76 MiB](/home/lkc/supermimic_repro/artifacts/supermimic_g1_orin_jp6_20261105.tar.gz)：包含源码、ONNX、原 checkpoint 和机器人资源。

本机已通过 **15 项测试、DDS 回环、原策略数值对比和短时物理闭环测试**。尚未在 Orin 或真实 G1 验收；首次上机应先只读检查，再在外部支撑下启用策略。

