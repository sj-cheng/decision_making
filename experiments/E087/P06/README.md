# E87 P06　采集、价值拟合与配对评测

[返回 E87](../README.md) · [P04](../P04/README.md) · [P05](../P05/README.md) · [P07 计划](../P07/README.md)

本机已完成 40,000 个状态采集、24 个正式模型拟合及 12,720 局新增评测。主仓 HEAD `9ba62b6` 是 P05 的版本，P06 以运行时源码及权重清单为准。

| 环节 | 源码 |
|---|---|
| 面板和策略 | [地图](../../../code/e56/e87_p6_maps.py) · [策略](../../../code/e56/e87_p6_policy.py) · [NTE](../../../code/e56/e87_p6_nte.py) |
| 分支和分机采集 | [分支](../../../code/e56/e87_p6_branches.py) · [采集](../../../code/e56/e87_p6_collect.py) · [任务分派](../../../code/e56/e87_p6_dispatch.py) |
| 价值拟合 | [训练](../../../code/e56/e87_p6_fit.py) · [分片同步](../../../code/e56/e87_p6_sync.py) |
| 评测 | [配对评测](../../../code/e56/e87_p6_eval.py) · [外部策略](../../../code/e56/e87_p6_ext.py) |
| 运行与状态 | [启动器](../../../code/e56/e87_p6.sh) · [本地状态工具](../../../code/e56/e87_p6_status.py) |

脚本仍以 `code/e56/` 为工作目录。本机输出路径为 `current/E系列实验输出/e56_1000_cruise/e87/body_r030/parallel6/`。该目录与 P05 分开，保留原有的双机目录映射。

## 结果复核

在上述本机输出目录打开 `docs/report.md` 和 `analysis/results.html`。正式测试为 20 张新图、每图 10 个开局，主方法种子为 771、772、773。外部三项短训练诊断只有 771。完整协议、映射和来源见 `eval/plan.json`、`pipeline.json`、`external/README.md` 和各模型的 `verified.json`。

使用 dm_env_py311 环境从仓库根目录运行以下离线步骤。所有派生表都在本机 `parallel6/analysis/`。保留 P05 分析表供跨轮比较，保留 P04 训练数据供外部诊断。重跑会更新派生表，不启动新对局。

| 顺序 | 脚本 | 用途 |
|---|---|---|
| 1 | [audit.py](audit.py) | 对照各组清单、模型与场景，重算 100 Hz 计捕、运动限制、净距及全局否决 |
| 2 | [compare.py](compare.py) | 按地图自举，生成成对差值、净距曲线及跨轮比较 |
| 3 | [behavior.py](behavior.py) | 复核 8,400 局三层策略的目标可见性、队形与近距转化 |
| 4 | [label_diagnosis.py](label_diagnosis.py) | 研究推演时长、训练权重和内部验证与整局之间的差异 |
| 5 | [external_diagnosis.py](external_diagnosis.py) | 复核外部策略权重、训练记录和可见后的运动 |
| 6 | [safety_view.py](safety_view.py) · [页面模板](safety_view.html) | 分离起点净距和行驶中新增风险，生成交互图 |

```bash
python experiments/E087/P06/audit.py --workers 24
python experiments/E087/P06/compare.py
python experiments/E087/P06/behavior.py
python experiments/E087/P06/label_diagnosis.py
python experiments/E087/P06/external_diagnosis.py
python experiments/E087/P06/safety_view.py
```
