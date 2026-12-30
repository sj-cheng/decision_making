# E87 P07　安全余量、排序决策、外部策略与通信鲁棒性

[返回 E87](../README.md) · [P06 复核入口](../P06/README.md) · [输入检查与计划生成](prepare.py)

**已完成。** [分析报告](../../../current/E系列实验输出/e56_1000_cruise/e87/body_r030/parallel7/docs/report.md) · [本地进度、模型及运行记录](../../../current/E系列实验输出/e56_1000_cruise/e87/body_r030/parallel7/README.md)。 本轮开发集筛选使用种子 771、P04 的 12 张开发地图和 120 个起点比较 63 组，A–D 完成 1,800 局，通信 E 完成 5,760 局，共 7,560 局。沿用 0.30 米半径、中心距小于 1 米且无遮挡、100 Hz 正式判捕、80 秒时限。A–D 沿用 5 Hz，E 仅用 0、5、10 Hz。全程同一决策框架，不按首捕切换。P05 和 P06 测试图仅用于核查隔离。

| 工作 | 新增组数 | 目的 |
|---|---:|---|
| V2、F2 和 F2spread 各加两档静态净距下限 | 6 | 比较同一安全设置下的捕获与否决 |
| 用 P05 数据重训移除显式队友特征的 V2 | 1 | 验证 V2 排序器对队友特征的依赖 |
| V3 单车单次、单车持续替换，交换车辆编号 | 4 | 诊断单步标签和连续决策的偏差 |
| MAPPO 和 R-MAPPO 各比较均值及采样动作 | 4 | 复核策略输出与局部可行性映射 |
| [通信鲁棒性](comm_plan.py) | 48 | 6 种策略配置分别测 8 个新增条件，复用通过复核的 5 Hz 标准对照 |

## 运行和复核

从仓库根目录执行 `python experiments/E087/P07/status.py` 查看本次主机评测、TITAN 复核和 B 组训练状态。所有运行产物按运行编号保存在 `current/E系列实验输出/e56_1000_cruise/e87/body_r030/parallel7/runs/20261230_1048/`。

- [准备脚本](prepare.py) 与 [链路检查](comm_plan.py) 用于生成最初方案。历史清单包含准备时的 Git 版本，工作区变化后只读原始记录。[对照提取](references.py) 生成双机重放的检查输入。
- [运行脚本](run.sh) 仅从冻结快照启动。[拟合](peer_fit.py) · [回放与评测入口](runner.py) · [冻结](freeze.py) · [并行调度](evaluate.py) · [单局验收](episode.py)。
- [A–C 策略](abc_policy.py) · [D 策略](ppo_policy.py) · [E 链路](comm_runtime.py) · [链路自测](comm_runtime_test.py)。
- [主机发送已发布轨迹](relay.py) · [TITAN 独立复核](review.py)。两机 5 Hz 完整回放存在差异，正式仿真统一在主机执行，第二次复核只读已完成的轨迹。

## 离线分析

从项目根目录用 dm_env_py311 执行下列命令。读取原始记录和冻结检查点，输出到本轮运行目录的 analysis/。不启动仿真或训练。

```bash
python experiments/E087/P07/inspect_results.py
python experiments/E087/P07/summarize.py
python experiments/E087/P07/age_probe.py
python experiments/E087/P07/results_view.py
```

[逐局读取和一致性检查](inspect_results.py) · [地图配对重采样](summarize.py) · [固定候选的包龄扰动](age_probe.py) · [交互图生成](results_view.py)。包龄扰动额外需要 P05 的 771、772、773 三份原始模型及内部验证元数据。

[追溯早期计划](../../../docs/git.md#p07-早期计划) · [从 Git 恢复正式快照及后续脚本](../../../docs/git.md#恢复-p07-和-p08-的运行目录源码)
