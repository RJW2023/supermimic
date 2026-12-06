# Exp 3 扩容复跑

四组均从头训练 10,000 轮，固定种子 0、Motion/SMPL 槽位各 0.5、旧版 latent BC 为 0，并沿用正式消融的四组损失权重。两轮使用字节相同的公开来源重建版 BONES-SEED，含 129,484 条配对动作、47,236,406 帧。与团队 AOSS 原包的逐文件哈希尚未对照。

| 训练口径 | 128 环境正式消融 | 2,048 环境复跑 |
|---|---:|---:|
| H100 调度 | 同一张 80 GB H100 串行四组 | 四组各占一张 80 GB H100 并行 |
| 每组动力学 / 策略批大小 | 64 / 128 | 1,024 / 2,048 |
| 每组仿真交互 | 1,280,000 | 20,480,000 |

扩容复跑还调整了训练接触与约束容量并关闭 Warp 仿真图捕获。两轮评测均用 Fig. 3(a) 协议和 512 环境，于相同的 BONES-SEED 129,484 条与 LaFAN1 38 条上测试 G1、SMPL 两入口。完成率以全片完成数为分子，回报为逐片归一化后取均值。

[双域对照 CSV](exp3_scale_comparison.csv) 包含 16 项配对结果。[速度 CSV](exp3_scale_train_speed.csv) 中的速度比均以同轮 No Alignment 为基准。稳态环境步数每秒等于轮每秒乘训练环境数，总训练时长含初始化与编译。

16 项的完成率与平均归一化回报同时提高。LaFAN1 上 Full 的改善最大，G1 由 2/38 增至 19/38，SMPL 由 0/38 增至 22/38。扩容后，G1 完成数最高为 w/o Cycle 与 No Alignment 的 20/38，SMPL 最高为 Latent-Only 的 23/38。两轮各配置只跑一个种子，观察到的变化对应整套训练配置。

论文主消融表引用 [128 环境正式同卡速度表](exp3_train_speed_1xh100.csv) 和 [主消融结果](exp3_loss_ablation.csv)。扩容对照和示例回放见 [公开仿真页](https://supermimic-course-simulation.pastel-acorn-1132.chatgpt.site/#v2-exp3-scale) 和 [70k 主模型回放](https://supermimic-course-simulation.pastel-acorn-1132.chatgpt.site/#v2-videos)。
