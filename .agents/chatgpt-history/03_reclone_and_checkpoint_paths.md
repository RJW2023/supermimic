# 查找 checkpoint 目录

- **Thread ID**: `01a1e823-7369-7cf2-8694-e86899812ce3`
- **归属 Supermimic 项目**: 关联会话（同工作目录 `/home/lkc/supermimic`）
- **工作目录 (CWD)**: `/home/lkc/supermimic`
- **时间范围**: 2026-11-17 14:16:40 +08:00 ~ 2026-11-17 14:42:13 +08:00
- **轮次统计**: 4 条用户消息，3 条助手最终回复
- **概要**: 从个人 GitHub 重新克隆 supermimic 仓库后核对 checkpoint 目录结构与 G1 motion encoder 本地回放入口需求（注：此会话 cwd 为 /home/lkc/supermimic，未在侧边栏项目表显式绑定，一并归档供参考）。

---

## Turn 1 · User (2026-11-17 14:16:40 +08:00)

我已经删除聊天历史中的supermimic仓库并从我的github重新下载同名仓库。告诉我仓库中checkpoint的目录。

### Assistant (2026-11-17 14:17:12 +08:00)

当前重新下载的仓库 `/home/lkc/supermimic` 中，**没有 checkpoint 目录或模型权重文件**。

[README.md 第 102 行](/home/lkc/supermimic/README.md:102) 使用的 checkpoint 路径是：

```text
/mnt/aoss/supermimic/checkpoints
```

但该路径目前在本机不存在。按 README 的命令启动训练后，权重会保存在：

```text
/mnt/aoss/supermimic/checkpoints/logs/<任务名>/<时间戳>/
```

其中包括 `world_model.pt`、`actor.pt`，以及可选的 `critic.pt`。

## Turn 2 · User (2026-11-17 14:25:05 +08:00)

如何使用G1 encoder仿真部署？

### Assistant (2026-11-17 14:25:44 +08:00)

如果你说的 **G1 encoder 是仓库中处理 G1 动作参考的编码器**，仿真时选择 `motion` 分支即可，入口是 [play.py](/home/lkc/supermimic/src/supermimic/scripts/play.py:35)。它会加载完整 actor，由 motion encoder 和共享 decoder 一起控制 G1。

**1. 安装环境**

你的同级目录已经有版本匹配的 `mjlab_research`，当前仓库尚未建立 `.venv`：

```bash
cd /home/lkc/supermimic
uv sync --locked
uv run wandb login
```

**2. 准备训练结果和参考动作**

当前 `play.py` 需要：

- W&B run 路径：`实体名/项目名/run_id`，其中保存了训练配置和模型 artifact。
- 模型 artifact 中的 `actor.pt`、`world_model.pt`。
- 参考动作：可以使用训练 run 关联的 motion artifact，也可以用 `--motion-file` 指定本地动作。

当前入口**没有 `--checkpoint` 参数**，所以仅有本地 `.pt` 文件还不能直接用这个脚本启动。此前 README 中的离线训练命令，也需要先同步 W&B run 和模型 artifact 才能走该入口。

**3. 启动 G1 动作跟踪仿真**

```bash
cd /home/lkc/supermimic

uv run python -m supermimic.scripts.play \
  SuperMimic-GenCoord-G1 \
  --wandb-path '实体名/项目名/run_id' \
  --initial-task motion \
  --viewer viser \
  --device cuda:0
```

启动后打开终端打印的 Viser 地址。若训练时使用 `SuperMimic-MaxCoord-G1`，这里也必须使用对应任务名。

指定本地参考动作时追加：

```bash
  --motion-file '/绝对路径/动作.npz'
```

有本地桌面环境时，可以把 `--viewer viser` 换成 `--viewer native`。

**目前还缺少可用的训练权重。** 重新下载的仓库没有自带 checkpoint；需要先取得已有训练 run，或者训练并保存模型。如果你指的是 **SONIC 官方 G1 encoder 权重**，当前入口并未提供直接加载它的接口。

## Turn 3 · User (2026-11-17 14:38:56 +08:00)

已经将训练好的checkpoint加入仓库，里面包含了G1 encoder和smpl

## Turn 4 · User (2026-11-17 14:40:37 +08:00)

已经将训练好的checkpoint加入仓库，里面包含了G1 encoder和smpl ecnoder。先在仿真里面跑通G1 encoder。

### Assistant (2026-11-17 14:41:37 +08:00)

checkpoint 中目前只有 actor.pt、world_model.pt 和 critic.pt。训练时的配置文件（如 W&B config.yaml）及 G1 参考动作数据放在哪个路径？如果有 W&B run 链接，也可以直接提供。

