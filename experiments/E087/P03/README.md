# E87 P03　外部策略的本地训练与采样

[返回 E87](../README.md) · [P01 适配接口](../../../code/e56/e87_p1/README.md) · [下一阶段 P04](../P04/README.md)

这批代码把外部策略放到本地训练场景，按策略版本分批采样，并在相同预算节点取出对应版本。代码沿革见 `ab503c7` 与 `25ffdbd`。

| 环节 | 代码 |
|---|---|
| 环境交互与数据采集 | [外部策略采样](../../../code/e56/e87_ext_roll.py) · [双机协作](../../../code/e56/e87_p3_assist.py) |
| 学习与阶段选择 | [策略训练](../../../code/e56/e87_ext_fit.py) · [分阶段选择](../../../code/e56/e87_p3_validate.py) |
| 性能分析 | [训练片段性能分析](e87_p3_profile.py) |
| 安全筛选 | [筛选入口](e87_p3_screen.sh) · [批处理](../../../code/e56/e87_s_batch.py) · [扩展筛选](e87_s_expand.py) |
| 运行与收尾 | [并行启动器](../../../code/e56/e87_parallel.sh) · [收尾评测](../../../code/e56/e87_p3_finish.py) |

本机目录为 `current/E系列实验输出/e56_1000_cruise/e87/body_r030/parallel3/`。原分析与后续计划分别在 `analysis/report.md`、`analysis/next_round.md`。筛选入口会切回 `code/e56/` 再调用并行脚本。
