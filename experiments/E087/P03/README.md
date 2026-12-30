# E87 P03　外部策略的本地训练与采样

[返回 E87](../README.md) · [P01 适配接口](../../../code/legacy_runs/e87_p1/README.md) · [下一阶段 P04](../P04/README.md)

这批代码把外部策略放到本地训练场景，按策略版本分批采样，并在相同预算节点取出对应版本。代码沿革见 `ab503c7` 与 `25ffdbd`。

| 环节 | 代码 |
|---|---|
| 环境交互与数据采集 | [外部策略采样](../../../code/legacy_runs/e87_ext_roll.py) · [双机协作](../../../code/legacy_runs/e87_p3_assist.py) |
| 学习与阶段选择 | [策略训练](../../../code/legacy_runs/e87_ext_fit.py) · [分阶段选择](e87_p3_validate.py) · [提前评测](e87_p3_early.py) |
| 性能分析 | [训练片段性能分析](e87_p3_profile.py) · [双核采样](e87_p3_paircpu.py) |
| 安全筛选 | [筛选入口](e87_p3_screen.sh) · [批处理](../../../code/legacy_runs/e87_s_batch.py) · [扩展筛选](e87_s_expand.py) |
| 运行与收尾 | [并行启动器](e87_parallel.sh) · [采样交接](e87_p3_relay.py) · [收尾评测](e87_p3_finish.py) |

本机目录为 `current/experiments/E087/P03/`。原分析与后续计划分别在 `analysis/report.md`、`analysis/next_round.md`。筛选入口会切回 `code/legacy_runs/` 再调用并行脚本。

## 复核脚本

[分析源码](analysis/)依赖其所在目录。按[恢复说明](../../../docs/git.md#恢复分析脚本)放回数据旁再使用。先用 `check_results.py` 生成 `external.csv`，`diagnose.py` 再生成 `B2_S9.csv`。`audit_execution.py` 同时读取副机的 `titan_stats.json`。
