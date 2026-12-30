# E87 P04　候选安全筛选与分支价值 V1

[返回 E87](../README.md) · [P03 外部策略](../P03/README.md) · [P05 多种子与独立测试](../P05/README.md)

参考提交 `a3c04e5`。候选先通过局部安全规则，V1 再使用分支回报学习排序。训练中抽取的分支子集与部署时排序的完整安全动作集合要分开理解。

| 环节 | 代码 |
|---|---|
| 开发面板 | [地图与起点](e87_p4_maps.py) · [候选安全约束](../../../code/legacy_runs/e87_p4_safety.py) |
| 策略 | [本地决策](../../../code/legacy_runs/e87_p4_agents.py) · [NTE](../../../code/legacy_runs/e87_p4_nte.py) · [训练](../../../code/legacy_runs/e87_p4_train.py) |
| 价值学习 | [训练分支](../../../code/legacy_runs/e87_p4_branches.py) · [V1 排序](../../../code/legacy_runs/e87_p4_value.py) · [双机调度](../../../code/legacy_runs/e87_p4_value_run.py) |
| 双机训练 | [采样分配](e87_p4_split.py) · [阶段验证](e87_p4_validate.py) |
| 评测 | [评测入口](../../../code/legacy_runs/e87_p4_eval.py) · [运行环境与锁](e87_p4.sh) |
| 测试 | [策略](../../../tests/E087/test_e87_p4_agents.py) · [NTE](../../../tests/E087/test_e87_p4_nte.py) · [安全](../../../tests/E087/test_e87_p4_safety.py) · [排序](../../../tests/E087/test_e87_p4_value.py) |

## 本机文件

根目录为 `current/experiments/E087/P04/`。

- `development/verified.json` 记录 120 个开发起点，P05 继续引用这一组。
- `value/manifest.json` 与 `value/fit/model.pt` 对应 V1 训练清单及权重。
- `analysis/report.md`、`analysis/episodes.csv` 和 `analysis/paired.csv` 分别存放分析、逐局数据和配对比较。

## 复核脚本

[分析源码](analysis/)依赖其所在目录。按[恢复说明](../../../docs/git.md#恢复分析脚本)放回数据旁再使用。先用 `analyze.py` 生成 `episodes.csv`。`paired.py` 还需 [P03](../P03/README.md) 的 `analysis/external.csv`，`chart.py` 使用本批次的逐局表。
