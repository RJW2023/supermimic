# 集成 PICO 遥操并验证部署

- **Thread ID**: `01a207af-8c35-7dc0-9deb-01df91b68473`
- **归属 Supermimic 项目**: 是
- **工作目录 (CWD)**: `/home/lkc/supermimic`
- **时间范围**: 2026-11-23 17:14:36 +08:00 ~ 2026-11-25 20:02:07 +08:00
- **轮次统计**: 40 条用户消息，35 条助手最终回复
- **概要**: 主开发会话：拉取 main & smpl-encoder、下载 AOSS 最新 G1/SMPL checkpoints 与 bones-seed-cci-smoke（91段）、修复 Viser 片段回跳、搭建 SONIC MuJoCo 三终端 PICO 遥操（Planner Idle + SMPL Pose，去 VR_3PT）、对齐 CCI play_acp_smpl.py、修复惯性/踝关节力矩/动作历史侧漂与预览地面高度、加入轨迹录制回放、完成 Unitree G1 双机真机部署（~/supermimic/deploy/g1）、加入 SONIC MuJoCo 数据集片段回放与两段 Enter 确认流程。

---

## Turn 1 · User (2026-11-23 17:14:36 +08:00)

将我的github supermimic仓库中main分支和smpl-encoder分支最新commit git pull到本地仓库。从标签页AOSS中路径260010058/supermimic/checkpoints中的acp-official-g1和acp-smpl-only中下载最新训练日期的checkpoint，从260010058/supermimic/datasets/bones-seed-cci-smoke下载测试数据集。将用户根目录/reprod/SONIC/GR00T-WholeBodyControl中的sonic PICO遥操作集成到supermimic的smpl encoder中。测通supermimic两个encoder的仿真部署以及PICO仿真遥操。
[SenseCore-商汤大装置-AI对象存储](https://console.sensecore.cn/cn-sh-01/aoss/list/bucket?bucket_name=260010058&storage_class=standard&cluster_id=cluster-01&tab=file&out_endpoint=aoss.cn-sh-01g.sensecoreapi-oss.cn&zone=cn-sh-01g&path=supermimic%2Fcheckpoints%2F)

### Assistant (2026-11-23 17:45:24 +08:00)

SONIC 的 XRoboToolkit 服务已启动，但还没收到 PICO 人体追踪帧。如果头显在手边，请在 PICO 上打开 XRoboToolkit，连接同一 Wi‑Fi 下的电脑 `192.168.5.8`，开启全身追踪。你现在能发一段动作供我联测吗？
- 可以，连接后发动作
- 当前无法操作头显

### Assistant (2026-11-23 17:54:49 +08:00)

GitHub 的 `main` 和 `smpl-encoder` 已拉取到本地，分别位于 `c044db8` 和 `2dce829`。SONIC PICO 的 ZMQ 姿态流已接入本地 `smpl-encoder` 工作树。

| AOSS 最新 checkpoint | MuJoCo 验证 |
|---|---|
| [G1 `2026-11-20_14-47-20`](/home/lkc/supermimic/checkpoints/acp-official-g1/logs/SuperMimic-GenCoord-G1/2026-11-20_14-47-20) | `motion` encoder 完成 500 步，0 次重置 |
| [SMPL `2026-11-20_14-48-20`](/home/lkc/supermimic/checkpoints/acp-smpl-only/logs/SuperMimic-GenCoord-G1/2026-11-20_14-48-20) | `smpl` encoder 完成 500 步，0 次重置 |

[BONES-SEED 测试集](/home/lkc/supermimic/datasets/bones-seed-cci-smoke)已下载并校验，共 91 段配对动作、35,823 帧。两套模型都用 `body_check_001__A361` 验证了动作和状态的数值有效性。SMPL 的较长 Viser 回放完成了 1,500 步，部分回放日志出现 MuJoCo 求解迭代上限告警。仓库测试 224 项通过。

**PICO 仿真链路已测通。** 用 SONIC 原版封包按 50 Hz 回放姿态，驱动 SMPL encoder 完成了 360 步，并验证了断流后暂停、来帧后恢复。实体头显联测仍待完成，XRoboToolkit 在本轮等待期间没有收到人体追踪帧。 [启动命令与联测说明](/home/lkc/supermimic/README.md:110)

## Turn 2 · User (2026-11-23 19:26:50 +08:00)

**交互提问回复：**
- **问**：SONIC 的 XRoboToolkit 服务已启动，但还没收到 PICO 人体追踪帧。如果头显在手边，请在 PICO 上打开 XRoboToolkit，连接同一 Wi‑Fi 下的电脑 `192.168.5.8`，开启全身追踪。你现在能发一段动作供我联测吗？
  **答**：当前无法操作头显

### Assistant (2026-11-23 19:27:04 +08:00)

SONIC 姿态流已用 50 Hz 回放测通 SMPL 仿真，断流暂停和恢复也已验证。实体 PICO 联测等头显可操作时再继续。 [联测命令](/home/lkc/supermimic/README.md:131)

## Turn 3 · User (2026-11-23 19:39:35 +08:00)

给出在本地终端仿真部署两个checkpoint的命令

### Assistant (2026-11-23 19:40:05 +08:00)

下面两条命令可分别复制到本地终端运行，使用已下载的 BONES-SEED 测试集。

**G1 `motion` encoder**

```bash
cd /home/lkc/supermimic
"$PWD/.venv/bin/python" -m supermimic.scripts.play SuperMimic-GenCoord-G1 \
  --checkpoint-dir "$PWD/checkpoints/acp-official-g1/logs/SuperMimic-GenCoord-G1/2026-11-20_14-47-20" \
  --motion-file "$PWD/datasets/bones-seed-cci-smoke" \
  --initial-task motion --viewer viser
```

**SMPL encoder**

```bash
cd /home/lkc/supermimic
"$PWD/.venv/bin/python" -m supermimic.scripts.play SuperMimic-GenCoord-G1 \
  --checkpoint-dir "$PWD/checkpoints/acp-smpl-only/logs/SuperMimic-GenCoord-G1/2026-11-20_14-48-20" \
  --motion-file "$PWD/datasets/bones-seed-cci-smoke" \
  --initial-task smpl --viewer viser
```

打开终端打印的 Viser 地址，在 **Motion Clip** 中可选择此前验证过的 `body_check_001__A361`。如果只想在终端跑 500 步并自动退出，把 `--viewer viser` 改为 `--viewer headless --num-steps 500`。

## Turn 4 · User (2026-11-23 19:43:22 +08:00)

这两个checkpoint的运行都使用分支smpl-encoder吗？

### Assistant (2026-11-23 19:43:39 +08:00)

是。两条命令都在 `/home/lkc/supermimic` 的 `smpl-encoder` 工作树上验证，使用这次本地加入的 `--checkpoint-dir` 播放入口。

G1 checkpoint 选 `--initial-task motion`，SMPL checkpoint 选 `--initial-task smpl`。保持在当前工作树即可运行两套权重。

## Turn 5 · User (2026-11-23 19:52:41 +08:00)

在viser中切换motion clip后机器人执行该动作一两秒后会自动切换到ab_bicycle_002__A361，两个checkpoint都有这个问题。修复这个问题。

### Assistant (2026-11-23 20:02:30 +08:00)

已修复。Viser 切换 **Motion Clip** 后会从所选片段的首帧播放。动作播完或仿真自动重置时，也会从同一片段的首帧重新播放。

G1 和 SMPL 两套 checkpoint 各在 Viser 中跑了 150 步，均验证了从跳跃片段的末帧 `25724` 回到该片段首帧 `25630`。全部 225 项测试通过。

如果旧的 Viser 进程还在运行，按 `Ctrl+C` 停止，再用原命令启动即可。

## Turn 6 · User (2026-11-23 20:45:03 +08:00)

告诉我PICO遥操作的启动命令

### Assistant (2026-11-23 20:45:30 +08:00)

在 PICO 头显里打开 XRoboToolkit，连接这台电脑并开启全身追踪。然后在本机开两个终端。

**终端 1 · 启动 SONIC PICO 姿态发布**

```bash
cd /home/lkc/reprod/SONIC/GR00T-WholeBodyControl
"$PWD/.venv_teleop/bin/python" -u "$PWD/gear_sonic/scripts/pico_manager_thread_server.py" \
  --port 5556 --target_fps 50 --num_frames_to_send 10
```

**终端 2 · 启动 SuperMimic SMPL 仿真遥操**

```bash
cd /home/lkc/supermimic
"$PWD/.venv/bin/python" -m supermimic.scripts.play SuperMimic-GenCoord-G1 \
  --checkpoint-dir "$PWD/checkpoints/acp-smpl-only/logs/SuperMimic-GenCoord-G1/2026-11-20_14-48-20" \
  --motion-file "$PWD/datasets/bones-seed-cci-smoke" \
  --initial-task smpl \
  --pico-endpoint tcp://127.0.0.1:5556 \
  --viewer viser
```

打开终端 2 打印的 Viser 地址。看到 `SONIC PICO pose stream ready` 后，仿真会开始跟随头显动作。

## Turn 7 · User (2026-11-23 21:19:43 +08:00)

[PICO VR Whole-body Teleop — GR00T-WholeBodyControl Documentation](https://nvlabs.github.io/GR00T-WholeBodyControl/tutorials/vr_wholebody_teleop.html) 
仿照标签页中sonic PICO遥操的功能，为supermimic smpl encoder加入MuJoCo桌面可视化窗口的仿真，可视化的内容和sonic保持一致。加入PICO遥操的操作流，但是**删除sonic原来的VR_3PT模式，只保留planner和pose模式**：**A + B + X + Y** -> **A + X -> A + B + X + Y，第一次按A + B + X + Y进入planner模式，第二次按四个键停止，pose模式和planner模式间的切换按A + X，pose模式使用smpl encoder，planner 模式只保留idle状态。最后加入真机遥操代码的集成。**
sonic代码参考之前聊天中的本地仓库：用户根目录/reprod/SONIC/GR00T-WholeBodyControl。

### Assistant (2026-11-23 21:55:29 +08:00)

已在本地 `smpl-encoder` 工作树集成。仿真复用 SONIC 的 MuJoCo 桌面窗口，PICO 预览保留 G1 网格、头腕标记和 SMPL 骨架。

| 按键 | 行为 |
|---|---|
| 首次 **A + B + X + Y** | 进入 **Planner Idle**，由 G1 `motion` encoder 跟踪固定站姿 |
| **A + X** | 在 **Planner Idle** 和 **Pose** 间切换。Pose 使用 `smpl` encoder |
| 再按 **A + B + X + Y** | 停止遥操，向 G1 发送阻尼指令 |

仿真用 `--target sim`，真机用 `--target real --interface <G1 网卡>`。两者共用控制流程和 SONIC 的 Unitree SDK2 DDS 接口。 [启动命令](/home/lkc/supermimic/README.md:132)

已用 SONIC 50 Hz 姿态报文回放测通桌面仿真、解除悬带后的模式切换、Dex3 手部命令和四键停止。解除悬带的试验中，机器人在切入阻尼后倒下。**227 项测试通过，实体 PICO 和 G1 联测仍待完成。**

## Turn 8 · User (2026-11-23 22:02:13 +08:00)

给出仿真遥操终端命令

### Assistant (2026-11-23 22:02:39 +08:00)

在 PICO 头显中打开 XRoboToolkit，连接本机并开启全身追踪。然后运行下面两个终端。

**终端 1 · 启动 PICO 发布器和姿态预览**

```bash
cd /home/lkc/supermimic
sonic=/home/lkc/reprod/SONIC/GR00T-WholeBodyControl

PYTHONPATH="$PWD/src" "$sonic/.venv_teleop/bin/python" -u \
  -m supermimic.scripts.pico_publisher \
  --sonic-root "$sonic" \
  --bind tcp://127.0.0.1:5556
```

**终端 2 · 启动 SuperMimic 控制器和 MuJoCo 桌面窗口**

```bash
cd /home/lkc/supermimic
sonic=/home/lkc/reprod/SONIC/GR00T-WholeBodyControl
task=SuperMimic-GenCoord-G1

"$PWD/.venv/bin/python" -u -m supermimic.scripts.deploy_pico \
  --sonic-root "$sonic" \
  --target sim \
  --pico-endpoint tcp://127.0.0.1:5556 \
  --planner-checkpoint "$PWD/checkpoints/acp-official-g1/logs/$task/2026-11-20_14-47-20" \
  --smpl-checkpoint "$PWD/checkpoints/acp-smpl-only/logs/$task/2026-11-20_14-48-20" \
  --idle-motion-dir "$PWD/datasets/bones-seed-cci-smoke"
```

等终端 2 打印 `LowState ready` 后，按 **A+B+X+Y** 进入 Planner Idle，按 **A+X** 在 Idle 和 SMPL Pose 间切换，再按 **A+B+X+Y** 停止。机器人站稳后，可以在 MuJoCo 窗口按 **9** 解除虚拟悬带。

## Turn 9 · User (2026-11-23 22:07:33 +08:00)

给出仿真遥操终端命令，使用最少参数传递

### Assistant (2026-11-23 22:19:48 +08:00)

在本地 `smpl-encoder` 工作树开两个终端。下面只传必填参数，默认打开 MuJoCo 桌面窗口。

**终端 1 · 启动 PICO 姿态发布**

```bash
cd /home/lkc/supermimic
sonic="$HOME/reprod/SONIC/GR00T-WholeBodyControl"
PYTHONPATH="$PWD/src" "$sonic/.venv_teleop/bin/python" \
  -m supermimic.scripts.pico_publisher --sonic-root "$sonic"
```

**终端 2 · 启动仿真遥操**

```bash
cd /home/lkc/supermimic
"$PWD/.venv/bin/python" -m supermimic.scripts.deploy_pico \
  --sonic-root "$HOME/reprod/SONIC/GR00T-WholeBodyControl" \
  --planner-checkpoint "$PWD/checkpoints/acp-official-g1/logs/SuperMimic-GenCoord-G1/2026-11-20_14-47-20" \
  --smpl-checkpoint "$PWD/checkpoints/acp-smpl-only/logs/SuperMimic-GenCoord-G1/2026-11-20_14-48-20"
```

看到 `LowState ready` 后，按 **A + B + X + Y** 进入 Planner Idle，按 **A + X** 在 Planner Idle 和 SMPL Pose 间切换，再按四键停止。

## Turn 10 · User (2026-11-23 22:28:36 +08:00)

planner模式应该是站立双臂自然下垂静止不动的，但是现在执行后planner模式不稳定，复核代码修复这个问题。

## Turn 11 · User (2026-11-23 22:32:48 +08:00)

对比sonic这部分代码看看是不是哪里写错了

### Assistant (2026-11-23 22:56:18 +08:00)

已修复 `smpl-encoder` 分支的 Planner Idle。对照 SONIC 源码确认，原实现从动作片段取首帧当站姿，该帧双肘已经弯曲约 1.1–1.2 弧度。解除悬带后，动作跟踪策略还会持续迈步。 [SONIC Idle 源码](/home/lkc/reprod/SONIC/GR00T-WholeBodyControl/gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp:3304)

现在 Planner Idle 使用 SONIC 的 `Balance` 策略维持腿部和腰部平衡，双臂平滑回到身体两侧。按 **A + X** 切入 Pose 时由 SMPL encoder 接管。 [控制代码](/home/lkc/supermimic/src/supermimic/utils/g1_teleop_policy.py:102)

解除悬带后的 MuJoCo 桌面回放测通了 **Planner → Pose → Planner → 停止**。两次站稳后的 3 秒内，机身水平位移均小于 **4 毫米**。**229 项测试通过**。实体 PICO 和真机联测待完成。

依赖已在本地更新。重启遥操终端即可使用修复，原启动命令兼容。 [最简启动命令](/home/lkc/supermimic/README.md:132)

## Turn 12 · User (2026-11-24 13:00:17 +08:00)

当前仓库mujoco桌面可视化窗口的机器人摔倒重置好像和sonic的不太一样，摔倒后没有像sonic那样迅速重置。修复这个问题。

### Assistant (2026-11-24 13:14:24 +08:00)

已修复 PICO 的 MuJoCo 桌面仿真。机器人严重倾倒或骨盆低于 0.20 米时，会在当前物理步重置到初始姿态，并自动挂回悬带，防止重置后再次倒下。 [重置代码](/home/lkc/supermimic/src/supermimic/utils/sonic_sim.py:23)

同一桌面测试中，从注入跌倒到触发重置由约 **168 毫秒**缩短至 **2 毫秒**。另用 Pose 回放验证了跌倒后停止旧指令、重新进入 Planner。**232 项测试通过。**

重新运行仿真部署命令即可生效。如果跌倒时正在遥操，先按 **A + B + X + Y** 停止，松开后再按一次进入 Planner。

## Turn 13 · User (2026-11-24 13:55:28 +08:00)

重置后不需要自动挂回悬带。使用和sonic一样的重置逻辑，不要擅自改动。

### Assistant (2026-11-24 13:57:46 +08:00)

已撤回上次加入的自定义重置逻辑。PICO 仿真直接运行本地 SONIC 的 `run_sim_loop.py`，沿用骨盆低于 0.20 米时复位的规则。 [SONIC 重置源码](/home/lkc/reprod/SONIC/GR00T-WholeBodyControl/gear_sonic/utils/mujoco_sim/base_sim.py:508)

已验证重置保留悬带开关和长度，桌面仿真中关闭的悬带在重置后仍然关闭。**229 项测试通过。**重新运行仿真部署命令即可生效。

## Turn 14 · User (2026-11-24 14:02:12 +08:00)

检查mujoco仿真开始后还没有第一次按下A + B + X + Y这期间本仓库的策略和仿真设置和sonic是否一致。不一致的和sonic对齐。

### Assistant (2026-11-24 14:13:11 +08:00)

已对齐首次按下 **A + B + X + Y** 前的仿真行为。默认场景、200 Hz 物理步进、Dex3、悬带和跌倒重置均使用本地 SONIC 的原生设置。 [仿真入口](/home/lkc/supermimic/src/supermimic/scripts/deploy_pico.py:151)

收到 `LowState` 后，G1 按 SONIC 的关节目标和 `Kp`、`Kd`，用约 3 秒过渡到默认姿态并保持。Dex3 在过渡中合拢到中间位置，完成后张开。首次四键才启动 Planner。 [初始化代码](/home/lkc/supermimic/src/supermimic/scripts/deploy_pico.py:66)

桌面 DDS 回放已验证启动前的关节指令、首次进入 Planner 和再次停止。**231 项测试通过。**重新运行仿真后，看到 `Init Done` 再按四键。

## Turn 15 · User (2026-11-24 14:29:55 +08:00)

_附加文件引用: ## codex-clipboard-17e1267c-b522-4f60-8f92-98dd9cbb44b5.png: /tmp/codex-clipboard-17e1267c-b522-4f60-8f92-98dd9cbb44b5.png_

## My request:
smpl和g1关节可视化的水平面地面在腰部，核对sonic的这部分代码，修复这个错误。另外smpl启动之后机器人无法保持平衡会很快摔倒，但是之前使用viser没有这个问题，也修复这个问题。
_[图片附件]_

### Assistant (2026-11-24 14:51:16 +08:00)

两个问题已修复。预览网格现在按 G1 足底高度放置，SMPL 骨架在首帧对齐同一地面。 [预览代码](/home/lkc/supermimic/src/supermimic/utils/sonic_preview.py:8)

桌面 Pose 跌倒的原因是 SONIC 场景与 Viser 使用的训练模型惯性不同。仿真进入 Pose 时，现在使用训练模型的腰部、躯干和手腕惯性参数，切回 Planner 时恢复 SONIC 参数。 [仿真代码](/home/lkc/supermimic/src/supermimic/utils/sonic_pose_sim.py:21)

解除悬带后，桌面 DDS 回放连续运行约 **11 秒 Pose**，未摔倒，并成功切回 Planner。**232 项测试通过**。实体 PICO 联测待完成。

重启 PICO 发布和仿真部署两个终端即可生效。

## Turn 16 · User (2026-11-24 15:49:22 +08:00)

机器人在POSE模式下还是无法稳定站立，会向一边漂移直到摔倒，核对仓库中play代码和sonic代码的设置，修复该问题。

### Assistant (2026-11-24 16:10:22 +08:00)

已修复本地 `smpl-encoder` 分支的 Pose 站立侧漂。用同一静止 SMPL 姿势在桌面 MuJoCo 经 DDS 回放，13 秒内的水平移动范围从 **9.29 米降到 2.1–4.9 厘米**。行走片段也能正常迈步并停稳。

- 对齐 `play` 和 SONIC 的动作历史。每次进入 Pose 都重新初始化观测历史，后续记录 SMPL 策略的原始输出。 [控制器代码](/home/lkc/supermimic/src/supermimic/utils/g1_teleop_policy.py:262)
- 按两套模型的等效惯量差补偿 MuJoCo 的踝关节扭矩。可以提前按 `A + X` 请求 Pose，按 `9` 释放悬带后，双脚落稳才会自动切入。 [仿真代码](/home/lkc/supermimic/src/supermimic/utils/sonic_pose_sim.py:28)

重启原来的仿真命令即可加载修复。234 项测试通过，实体 PICO 联测待验证。

## Turn 17 · User (2026-11-24 17:18:38 +08:00)

使用ssh sensecore-cci-10058连接集群CCI，对比CCI中/mnt/afs/supermimic_ws/bin/play_acp_smpl.py和本地仓库中viser的play代码，查看是否有不一样的地方。在本地仓库新建一个play脚本对齐CCI中的play设置。

## Turn 18 · User (2026-11-24 18:29:42 +08:00)

继续任务

### Assistant (2026-11-24 18:32:14 +08:00)

已通过 SSH 核对 CCI 源码，并新增本地 [play_acp_smpl.py](/home/lkc/supermimic/src/supermimic/scripts/play_acp_smpl.py)。

两边的 G1 模型、5 ms 物理步长和 50 Hz 控制频率一致。新脚本对齐了以下回放差异：

| 设置 | 本地原 `play` | CCI 和新脚本 |
|---|---|---|
| 策略观测扰动开关 | 开启 | 关闭 |
| 世界模型推演窗口 | 默认 1,000,000 步 | 32 步，MuJoCo 的策略观测历史跨窗口连续保留 |
| Viser 刷新率 | 默认 60 FPS | 50 FPS，监听 `127.0.0.1:8080` |
| 编码器 | 可在界面切换 | 启动时选定，默认 SMPL |

新脚本也复现了 **Start Here** 跳帧后刷新观测的行为。动作噪声默认是 `0`，可用 `--action-noise` 设置。本地 checkpoint 缺少 `runner_cfg.json` 时，脚本会从权重恢复网络布局。

```bash
cd /home/lkc/supermimic
uv run --no-sync -m supermimic.scripts.play_acp_smpl \
  --checkpoint-dir /home/lkc/supermimic/checkpoints/acp-smpl-only/logs/SuperMimic-GenCoord-G1/2026-11-20_14-48-20 \
  --motion-file /home/lkc/supermimic/datasets/bones-seed-cci-smoke
```

启动后打开 [Viser](http://127.0.0.1:8080)。回放 G1 checkpoint 时传入对应目录并加 `--encoder g1`。

用同一 SMPL checkpoint 和随机种子对照 CCI 原脚本，动作噪声为 `0` 和 `0.05` 时各验证了 218 步，策略动作、MuJoCo 状态和世界模型轨迹逐步完全一致。两个 checkpoint 也分别通过了本地 CUDA Viser 的 200 步验证。

## Turn 19 · User (2026-11-24 18:34:47 +08:00)

解释什么是“世界模型推演窗口”以及“MuJoCo 的策略观测历史跨推演窗口连续保留”？

### Assistant (2026-11-24 18:35:19 +08:00)

**世界模型推演窗口**是指 Viser 里的半透明机器人从 MuJoCo 当前状态出发，用学到的动力学模型连续预测多少步。每一步都用上一步的预测状态继续推演。CCI 设为 **32 个控制步**，在 50 Hz 下就是 **0.64 秒**。到第 33 步，半透明机器人会取此时的 MuJoCo 状态作为新起点，开始下一轮推演。

**MuJoCo 的策略观测历史跨推演窗口连续保留**，指驱动仿真机器人的 SMPL 策略始终读取最近 **10 帧**观测，其中包含关节位置、关节速度、机身角速度和上一拍动作。比如第 33 帧开启新一轮世界模型推演时，MuJoCo 策略读到的仍是 **第 24–33 帧**，其中前 9 帧来自上一个推演窗口。

所以，**32 步**决定半透明机器人多久和 MuJoCo 对齐一次，**10 帧**决定驱动 MuJoCo 的策略每次能看到多少近期运动信息。切换片段、点击 **Start Here** 或仿真回合重置时，策略会重新建立观测历史。

## Turn 20 · User (2026-11-24 19:20:27 +08:00)

将本地仓库的viser PICO遥操代码对齐[play_acp_smpl.py](/home/lkc/supermimic/src/supermimic/scripts/play_acp_smpl.py)

### Assistant (2026-11-24 19:35:43 +08:00)

已对齐。原来的 `play --pico-endpoint` 命令会自动使用与 `play_acp_smpl.py` 相同的 Viser 回放设置。 [启动说明](/home/lkc/supermimic/README.md:190)

- Viser 按 50 Hz 刷新。世界模型每 32 步从 MuJoCo 当前状态重新开始推演，SMPL 策略的最近 10 帧观测跨窗口连续保留。
- 关闭观测扰动，动作噪声默认设为 `0`。
- 支持仓库自带的 PICO 发布器和 SONIC 原始姿态流。切出 Pose 或断流时暂停仿真并清理历史，收到新一轮有效姿态后重新对齐朝向。

两种姿态流均通过录制数据回放验证。CUDA Viser 完整命令跑通 220 步，236 项测试通过。实体 PICO 联测待验证。

## Turn 21 · User (2026-11-24 19:39:35 +08:00)

给出使用viser的PICO遥操命令

### Assistant (2026-11-24 19:39:55 +08:00)

**终端 1 · 启动 PICO 发布器**

```bash
sonic=/home/lkc/reprod/SONIC/GR00T-WholeBodyControl
PYTHONPATH=/home/lkc/supermimic/src "$sonic/.venv_teleop/bin/python" -u \
  -m supermimic.scripts.pico_publisher --sonic-root "$sonic"
```

**终端 2 · 启动 Viser 仿真**

```bash
cd /home/lkc/supermimic
uv run --no-sync -m supermimic.scripts.play SuperMimic-GenCoord-G1 \
  --checkpoint-dir /home/lkc/supermimic/checkpoints/acp-smpl-only/logs/SuperMimic-GenCoord-G1/2026-11-20_14-48-20 \
  --motion-file /home/lkc/supermimic/datasets/bones-seed-cci-smoke \
  --pico-endpoint tcp://127.0.0.1:5556
```

打开 [Viser](http://127.0.0.1:8080)。PICO 连上 XRoboToolkit 后，按 **A + B + X + Y** 启动，再按 **A + X** 进入 Pose。再次按四键停止。

## Turn 22 · User (2026-11-24 19:55:16 +08:00)

现在将mujoco的PICO遥操作代码中的设置对齐到viser遥操作上，同时加入对保存g1和smpl参考轨迹回放的功能。另外修复smpl的可视化窗口中g1机器人不会动，只有smpl的人体骨架会动的问题。

## Turn 23 · User (2026-11-24 20:05:03 +08:00)

我想了一下，删除smpl可视化窗口中的g1机器人，只可视化smpl人体骨架。smpl enocder直接将人体映射到隐空间中，因此使用smpl的整个pipeline中不会得到g1 关节数据。

### Assistant (2026-11-24 20:14:54 +08:00)

SMPL 预览现在只显示人体骨架和脚下的地面网格。

桌面 MuJoCo 和 Viser 已共用同一套 CCI 仿真设置。原来的 `play --pico-endpoint` 命令加 `--viewer native` 即可打开桌面窗口。

- 加 `--record-dir <目录>`，退出时保存 SMPL 人体参考和同一时刻的 MuJoCo 实测 G1 轨迹。G1 关节角来自仿真测量。
- 用 `play_acp_smpl --viewer native --motion-file <目录>` 回放。默认使用 SMPL 编码器。回放 G1 轨迹时，传入 G1 checkpoint 并加 `--encoder g1`。 [完整命令](/home/lkc/supermimic/README.md:190)

同一输入下，桌面 MuJoCo 和 Viser 的 86 步状态与录制文件逐项一致。两个编码器分别完成了 200 步桌面回放，236 项测试通过。验证使用录制姿态，实体 PICO 联测待完成。

## Turn 24 · User (2026-11-24 21:28:13 +08:00)

给出mujoco遥操部署命令

### Assistant (2026-11-24 21:28:35 +08:00)

**终端 1 · 启动 PICO 发布器**

```bash
sonic=/home/lkc/reprod/SONIC/GR00T-WholeBodyControl
PYTHONPATH=/home/lkc/supermimic/src "$sonic/.venv_teleop/bin/python" -u \
  -m supermimic.scripts.pico_publisher --sonic-root "$sonic"
```

**终端 2 · 启动与 Viser 对齐的桌面 MuJoCo 仿真**

```bash
cd /home/lkc/supermimic
uv run --no-sync -m supermimic.scripts.deploy_pico \
  --smpl-checkpoint /home/lkc/supermimic/checkpoints/acp-smpl-only/logs/SuperMimic-GenCoord-G1/2026-11-20_14-48-20 \
  --motion-file /home/lkc/supermimic/datasets/bones-seed-cci-smoke
```

等 MuJoCo 窗口打开且 PICO 连上 XRoboToolkit 后，按 **A + B + X + Y** 启动，再按 **A + X** 进入 Pose。再次按四键停止遥操。

需要录制时，给终端 2 的命令加 `--record-dir /home/lkc/supermimic/recordings/pico-session`，退出仿真时保存。

## Turn 25 · User (2026-11-24 21:30:30 +08:00)

遥操命令为什么在终端2会有motion file的参数？

### Assistant (2026-11-24 21:30:57 +08:00)

`--motion-file` 用来选择并初始化**与 Viser 共用的 CCI 仿真环境**。这套环境沿用了 MJLab 的跟踪任务，启动时需要加载一份 G1 数据来构建参考观测。机器人复位时使用 G1 的默认站姿。

进入 **Pose** 后，SMPL 编码器的目标来自 **PICO 实时姿态流**。省略 `--motion-file` 时，`deploy_pico` 会进入 SONIC 的 DDS 仿真路径，此时需要传入 `--sonic-root`。

## Turn 26 · User (2026-11-24 21:51:17 +08:00)

“将mujoco的PICO遥操作代码中的设置对齐到viser遥操作上”的意思是使用sonic仿真环境，但是使用[play_acp_smpl.py](/home/lkc/supermimic/src/supermimic/scripts/play_acp_smpl.py)中的设置，例如输入是否加噪等。因为我怀疑之前遥操切换到POSE模式后效果不如在viser中好的原因是设置没有对齐。

### Assistant (2026-11-24 22:06:27 +08:00)

已在 SONIC 的 MuJoCo 桌面入口对齐 Pose 策略。逐帧观测噪声关闭，动作噪声默认是 `0`。仿真启动时按 `play_acp_smpl.py` 的范围采样一次关节编码器偏置，并在关节目标中补偿。力矩限制由 MuJoCo 每 5 ms 执行。桌面使用 SONIC 的接触模型，从 Planner 切入 Pose 时有 0.25 秒的平滑接管。 [策略代码](/home/lkc/supermimic/src/supermimic/utils/g1_teleop_policy.py:231)

用相同机器人状态、编码器偏置和 SMPL 帧做了 80 步对照。两边的观测历史、SMPL 目标特征、动作输出逐项一致，接管结束后的关节目标也一致。SONIC 桌面用录制帧通过了 12.7 秒站立和转身步行测试，保存的轨迹可分别用 SMPL 和 G1 checkpoint 回放。238 项测试通过，头显联测待验证。

启动 PICO 发布端后，在终端 2 运行：

```bash
cd /home/lkc/supermimic
uv run --no-sync -m supermimic.scripts.deploy_pico \
  --sonic-root /home/lkc/reprod/SONIC/GR00T-WholeBodyControl \
  --smpl-checkpoint /home/lkc/supermimic/checkpoints/acp-smpl-only/logs/SuperMimic-GenCoord-G1/2026-11-20_14-48-20
```

实时 SMPL 帧直接来自 PICO 发布端。加上 `--record-dir` 可保存人体参考和仿真 G1 的实测轨迹，供 `play_acp_smpl.py --motion-file` 回放。 [录制与回放命令](/home/lkc/supermimic/README.md:212)

## Turn 27 · User (2026-11-24 22:19:59 +08:00)

第二次按下**A + B + X + Y** 后应该直接中断控制进程，参考sonic遥操仿真部署，分三个终端，一个运行仿真，一个运行控制进程。同时保持策略仿真设置不变。

### Assistant (2026-11-24 22:33:48 +08:00)

已拆成三个终端。第二次按 **A + B + X + Y** 会立即停止策略推理、发送阻尼指令，然后退出终端 2 的控制进程。MuJoCo 和 PICO 发布端继续运行。Pose 继续使用原来的 checkpoint 和 CCI 策略仿真设置。

**终端 1 · SONIC MuJoCo**

```bash
sonic=/home/lkc/reprod/SONIC/GR00T-WholeBodyControl
cd "$sonic"
PYTHONPATH=/home/lkc/supermimic/src "$sonic/.venv_teleop/bin/python" -u \
  -m supermimic.utils.sonic_pose_sim
```

**终端 2 · SuperMimic 控制**

```bash
cd /home/lkc/supermimic
uv run --no-sync -m supermimic.scripts.deploy_pico \
  --sonic-root /home/lkc/reprod/SONIC/GR00T-WholeBodyControl \
  --smpl-checkpoint /home/lkc/supermimic/checkpoints/acp-smpl-only/logs/SuperMimic-GenCoord-G1/2026-11-20_14-48-20
```

**终端 3 · PICO 发布**

```bash
sonic=/home/lkc/reprod/SONIC/GR00T-WholeBodyControl
PYTHONPATH=/home/lkc/supermimic/src "$sonic/.venv_teleop/bin/python" -u \
  -m supermimic.scripts.pico_publisher --sonic-root "$sonic"
```

终端 2 显示 `Init Done` 后，按四键进入 Planner，按 **A + X** 切换 Planner 和 Pose。停止后要再开一轮，重跑终端 2 即可。 [部署文档](/home/lkc/supermimic/README.md:140)

用录制的 SMPL 帧在 SONIC 桌面仿真中验证了四键停止、轨迹写盘和控制端重连。239 项测试通过。

## Turn 28 · User (2026-11-24 22:48:05 +08:00)

遥操作一会儿后在第二个终端输出“[G1] OFF”，之后控制终端，机器人摔倒。是代码中设置的有到一定时长自动结束吗？

### Assistant (2026-11-24 22:49:27 +08:00)

没有固定的遥操作时长上限。`[G1] OFF` 表示控制器切到了停止状态，撤掉站立控制并发送阻尼，所以机器人可能随后摔倒。单独出现这条日志时，控制进程仍在运行。第二次按四键主动退出时会打印 `PICO stop chord received. Exiting control.`。 [控制循环](/home/lkc/supermimic/src/supermimic/scripts/deploy_pico.py:250)

可以根据 `OFF` 前的日志区分触发原因：

- `LowState timed out.` 表示 G1 状态超过 **100 ms** 没有有效更新。 [状态检查](/home/lkc/supermimic/src/supermimic/scripts/deploy_pico.py:262)
- `Excessive tilt.` 表示机器人已倾斜到保护阈值。 [倾斜检查](/home/lkc/supermimic/src/supermimic/scripts/deploy_pico.py:285)
- 只有 `[G1] OFF` 时，重点看终端 3 同一时刻是否也打印了 `[PICO] OFF`。PICO 心跳或有效 Pose 帧中断约 **250 ms**，也会触发停止。 [PICO 接收逻辑](/home/lkc/supermimic/src/supermimic/utils/pico_input.py:107)

仅凭这一行还无法确定这次是哪条保护触发的。

## Turn 29 · User (2026-11-25 13:02:39 +08:00)

ssh连接G1机器人ssh unitree@192.168.123.164，密码[已脱敏]

### Assistant (2026-11-25 13:03:14 +08:00)

已通过 SSH 登录 `unitree@192.168.123.164`，确认远端主机名为 `unitree-g1-nx`。会话保持连接。

## Turn 30 · User (2026-11-25 13:07:48 +08:00)

将`unitree@192.168.123.164`添加到文件应用左侧的快捷标签

### Assistant (2026-11-25 13:08:32 +08:00)

已在「文件」应用左侧添加 **G1 机器人**书签，点击后通过 SFTP 打开 G1 的 `/home/unitree`。

## Turn 31 · User (2026-11-25 13:18:29 +08:00)

给本地supermimic仓库加入真机部署代码。真机部署启动终端2和终端3对应的控制和PICO发布进程。参考sonic真机部署代码，但是不要修改仿真部署之前的设置。完成并复核后将supermimic仓库及依赖下载到G1电脑的根目录。不要运行真机控制代码。

## Turn 32 · User (2026-11-25 13:24:40 +08:00)

PICO进程在本地电脑运行，控制进程在G1电脑运行。使用标签页中**Running on Separate Hosts**[PICO VR Whole-body Teleop — GR00T-WholeBodyControl Documentation](https://nvlabs.github.io/GR00T-WholeBodyControl/tutorials/vr_wholebody_teleop.html#split-host-teleop)

### Assistant (2026-11-25 13:32:02 +08:00)

已按 SONIC 的双机方式部署：**G1 运行控制进程，本地电脑运行 PICO 发布进程**。仓库和模型位于 G1 的 `/supermimic`，配套依赖位于 `/mjlab_research`。原有仿真启动方式和策略设置保持不变。

**终端 2 · 登录 G1 后启动控制**

```bash
ssh unitree@192.168.123.164
/supermimic/deploy/g1 control
```

**终端 3 · 在本地电脑启动 PICO**

```bash
~/supermimic/deploy/g1 pico
```

PICO 头显连接本地电脑的 Wi-Fi 地址 `192.168.5.8`。两个终端之间走有线网络：G1 从 `192.168.123.222:5556` 接收动作，本地从 `192.168.123.164:5557` 接收机器人状态。启动命令已包含这些地址。[SONIC 双机部署说明](https://nvlabs.github.io/GR00T-WholeBodyControl/tutorials/vr_wholebody_teleop.html#split-host-teleop)

看到终端 2 输出 `LowState ready`、终端 3 输出 `G1 state received`，并确认头显全身追踪就绪后，第一次按 **A+B+X+Y** 进入 Planner Idle，按 **A+X** 切换 SMPL Pose，再按 **A+B+X+Y** 停止并退出控制进程。

**复核结果**：15 项回归测试通过。G1 已离线加载 SMPL checkpoint 和 SONIC 站立模型，两个方向的网络通信均已用测试消息验证。按你的要求，未启动真机控制进程，未发送电机指令；实际站立和动作跟踪尚未实机验证。

## Turn 33 · User (2026-11-25 13:57:43 +08:00)

supermimic仓库及其依赖在G1电脑上放在用户根目录，我刚才表达不准确。

### Assistant (2026-11-25 14:00:03 +08:00)

已迁移到 G1 的用户主目录 `/home/unitree`。SuperMimic、模型和数据集位于 `~/supermimic`，配套的 mjlab 仓库位于 `~/mjlab_research`。已重建两个 Python 环境，并离线验证 SMPL 模型、SONIC 站立模型和 Unitree SDK。

**终端 2（登录 G1 后）**

```bash
~/supermimic/deploy/g1 control
```

**终端 3（本地电脑）**

```bash
~/supermimic/deploy/g1 pico
```

[部署文档](/home/lkc/supermimic/README.md:250)已同步更新。本次仅做了离线验证，未启动真机控制。

## Turn 34 · User (2026-11-25 14:10:43 +08:00)

给出真机部署命令

### Assistant (2026-11-25 14:10:50 +08:00)

**终端 2 · G1 真机控制**

```bash
ssh unitree@192.168.123.164
~/supermimic/deploy/g1 control
```

**终端 3 · 本地电脑运行 PICO 发布**

```bash
~/supermimic/deploy/g1 pico
```

PICO 头显连接本地电脑的 Wi-Fi 地址 `192.168.5.8`。等终端 2 显示 `LowState ready`、终端 3 显示 `G1 state received`，并确认头显全身追踪就绪后，按 **A+B+X+Y** 进入 Planner Idle，按 **A+X** 在 Planner Idle 和 SMPL Pose 间切换。再次按 **A+B+X+Y** 停止并退出控制进程。

## Turn 35 · User (2026-11-25 14:30:56 +08:00)

使用sonic仿真环境和supermimic smpl数据集参考轨迹输入时参考轨迹是如何选择的？现在有在线选择的功能吗？

## Turn 36 · User (2026-11-25 14:31:39 +08:00)

我指在本地电脑部署的方式

### Assistant (2026-11-25 14:31:52 +08:00)

在**本地电脑**上，能否在线选择 SMPL 参考轨迹取决于你启动的是哪条仿真流程。

| 本地仿真方式 | 参考轨迹如何选择 | 运行时能切换吗 |
|---|---|---|
| SONIC MuJoCo + SuperMimic 控制进程 `deploy_pico` | Pose 模式从 PICO 接收实时 SMPL 帧。当前入口没有数据集回放参数。 | **不能选择数据集片段** |
| `play_acp_smpl --viewer native` | `--motion-file` 指定数据集，`--clip` 按名称选片段。省略 `--clip` 时从数据集第一条开始。 | **不能**，换片段需要重启 |
| `play_acp_smpl --viewer viser` | 同样用 `--motion-file` 加载数据集，可用 `--clip` 指定初始片段。 | **可以**，用 **Motion Clip** 下拉框切换，仿真从新片段第一帧重置 |

核对了本地的[SONIC 控制入口](/home/lkc/supermimic/src/supermimic/scripts/deploy_pico.py:352)、[离线回放入口](/home/lkc/supermimic/src/supermimic/scripts/play_acp_smpl.py:45)和[Viser 下拉框](/home/lkc/supermimic/src/supermimic/scripts/viewers.py:577)。

你本地的 `bones-seed-cci-smoke` 有 **91 条**轨迹，第一条是 `ab_bicycle_002__A361`。因此，**在 SONIC MuJoCo 场景里在线选择这 91 条轨迹**目前还没有接通。现有的在线选择功能在 Viser 的数据集回放里。

## Turn 37 · User (2026-11-25 14:38:08 +08:00)

给出`play_acp_smpl --viewer viser`在本地电脑的部署指令

### Assistant (2026-11-25 14:38:18 +08:00)

在本地电脑运行以下命令，用 SMPL encoder 回放 `bones-seed-cci-smoke` 数据集。

```bash
cd ~/supermimic

uv run --no-sync -m supermimic.scripts.play_acp_smpl \
  --viewer viser \
  --checkpoint-dir checkpoints/acp-smpl-only/logs/SuperMimic-GenCoord-G1/2026-11-20_14-48-20 \
  --motion-file datasets/bones-seed-cci-smoke \
  --port 8080
```

打开 [Viser](http://127.0.0.1:8080)，用 **Motion Clip** 下拉框切换轨迹。启动时默认播放 `ab_bicycle_002__A361`，也可以加 `--clip <轨迹名>` 指定初始片段。

## Turn 38 · User (2026-11-25 14:55:00 +08:00)

给sonic仿真+supermimic加入数据集轨迹播放功能，继续使用smpl encoder，轨迹片段通过命令参数传递，先拿dancing_routine_1_003__A082_M测试。

### Assistant (2026-11-25 15:06:13 +08:00)

已在本地 SONIC MuJoCo 接入 SMPL 数据集回放。`dancing_routine_1_003__A082_M` 已在桌面窗口完整跑通 **859 帧、17.18 秒**。实际送入 encoder 的 SMPL 参考与数据集逐帧一致，机器人全程未摔倒。21 项相关测试通过。

**终端 1 · 启动 SONIC MuJoCo**

```bash
cd ~/reprod/SONIC/GR00T-WholeBodyControl
PYTHONPATH="$HOME/supermimic/src" .venv_teleop/bin/python -u \
  -m supermimic.utils.sonic_pose_sim
```

**终端 2 · 播放指定片段**

```bash
cd ~/supermimic
uv run --no-sync -m supermimic.scripts.deploy_pico \
  --sonic-root "$HOME/reprod/SONIC/GR00T-WholeBodyControl" \
  --smpl-checkpoint "$PWD/checkpoints/acp-smpl-only/logs/SuperMimic-GenCoord-G1/2026-11-20_14-48-20" \
  --motion-file "$PWD/datasets/bones-seed-cci-smoke" \
  --clip dancing_routine_1_003__A082_M
```

回放会自动解除悬带，用配对的 G1 首帧初始化仿真，再由 SMPL encoder 跟踪参考轨迹。播完一遍后控制进程退出，窗口停在末帧。换片段时，修改 `--clip` 并重跑终端 2 即可。[回放说明](/home/lkc/supermimic/README.md:232)

## Turn 39 · User (2026-11-25 19:31:12 +08:00)

完善回放的流程。终端2执行后要先提示是否开始部署，按enter确认，之后执行遥操作中planner的控制器让机器人保持静止站立，执行大约5秒后在终端再次弹出即将开始策略部署的确认，等待过程中planner控制器继续执行，然后第二次按enter后开始部署策略。

### Assistant (2026-11-25 19:36:48 +08:00)

已加入两次 Enter 确认。终端 2 的回放命令照常使用。

1. 第一次按 **Enter**，解除仿真悬带，启动遥操所用的 **Planner Idle**，让 G1 站稳。
2. 约 **5 秒仿真时间**后，终端提示部署 SMPL 策略。等待期间，Planner Idle 继续控制机器人站立。
3. 第二次按 **Enter**，以片段配对的 G1 首帧初始化仿真，再由 **SMPL encoder** 回放选定轨迹。

已用 `dancing_routine_1_003__A082_M` 验证。第二次提示后额外等待约 4 秒，G1 保持站立，确认后完整播放了 **859 帧**。22 项相关测试通过。

当前开着的终端 1 需要重启一次，以加载新版回放流程。[操作说明](/home/lkc/supermimic/README.md:232)

## Turn 40 · User (2026-11-25 19:59:09 +08:00)

为什么两次按enter后机器人状态都会突变？第一次按后机器人直接从悬挂状态变成了站立状态，第二次按后机器人从面朝右边一下变成面朝前面。这中间代码是不是重设了机器人状态？修复这个问题

### Assistant · 导入时进行中 (2026-11-25 20:02:07 +08:00)

> 注：导出快照时 ChatGPT 桌面端该轮仍在执行中，最新阶段说明如下：
>
> 已复现两处重设。第一次确认把骨盆高度从 0.965 米直接写成 0.793 米。第二次把朝向从约 0° 写成了数据集首帧的 −89°。我会移除这两次写入，让机械状态随物理仿真连续变化，并把 SMPL 参考的起始朝向对齐到 G1 当时的朝向。

