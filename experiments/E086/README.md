# E86　目标预测、局部历史与通信

[实验索引](../INDEX.md) · [下一轮 E87](../E087/README.md)

| 环节 | 实现与调度 |
|---|---|
| 模型与评测 | [目标预测](../../code/e56/e86_fit.py) · [历史模仿](e86_direct.py) · [通信](e86_comm.py) · [评测](e86_eval.py) |
| 运行入口 | [通用启动器](../../code/e56/e86.sh) · [采集加速](e86_accel_start.sh) · [通信队列](e86_link_queue.sh) |
| 分机与后续批次 | [副机](e86_titan.sh) · [部分训练](e86_partial.sh) · [后续评测](e86_next.sh) |
| 直接策略 | [数据](e86_direct_data.py) · [模仿](e86_direct.py) · [训练](e86_direct_rl.py) · [评测](e86_direct_eval.py) |
| 加速与对照 | [加速入口](e86_accel_run.py) · [对照](e86_compare.py) · [回放](e86_replay_check.py) |
| 阶段统计 | [里程碑汇总](e86_milestone_summary.py) 直接运行时从 E86 输出目录读取数据。使用 `e86.sh` 时启动器自动进入该目录，脚本读取其中的 `results/`、`eval_*` 和对应策略目录 |

本机主目录为 `current/E系列实验输出/e56_1000_cruise/e86/learned_hmcts32/`。常规启动脚本使用 `code/e56/` 作为工作目录。副机脚本依赖原有目录约定和进程环境。
