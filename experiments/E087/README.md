# E87　质点与圆车实验

[全部实验](../INDEX.md) · [P03 外部策略](P03/README.md) · [P04 安全筛选与价值排序](P04/README.md) · [P05 独立面板与通信消融](P05/README.md) · [P06 结果复核](P06/README.md) · [P07 复核](P07/README.md) · [P08 通信与学习曲线](P08/README.md)

先按车体模型区分实验。质点第一批使用 [地图生成](../../code/legacy_runs/e87_maps.py)、[批量评测](point/e87_batch.py)、[审计](point/e87_audit.py) 和 [调度脚本](point/e87.sh)及[双机汇总](point/e87_merge.sh)，本机入口为 `current/experiments/E087/point/`。

## 圆车阶段

下表的路径都相对 `current/experiments/E087/`。参考提交指向该部分代码或文档的历史版本。具体某次运行使用了哪些脚本，以该次记录为准。

| 阶段 | 从哪里看 | 本机子目录 | 参考版本或运行号 |
|---|---|---|---|
| 圆形车体 | [B2 规则、运动与回放](body.md) · [报告](B2/e87_body_report.py) | `B2/evaluation/`、`B2/models/` | `76a90b9` |
| P00 | [安全余量与首捕后拦截](P00/README.md) · [入口](P00/e87_p0.sh) | `P00/` | `f5fab32` |
| P01 | [外部配对与诊断](P01/README.md) · [适配接口](../../code/legacy_runs/e87_p1/README.md) | `P01/` | `bf1379d`、`1f5be24` |
| 全网络微调 | [微调与首捕后切换](full_tune/README.md) | `full_tune/` | `b1030d2` |
| 联合教师 | [采集、训练和诊断](joint_teacher/README.md) | `joint_teacher/` | `3759706` |
| 重采与重训 | [5 Hz 重采](rebuild/README.md) · [地图与排程](../../code/legacy_runs/e87_r_maps.py) | `rebuild/` | `f54bdda` |
| P03 | [外部策略训练、采样与分阶段对照](P03/README.md) | `P03/` | `ab503c7`、`25ffdbd` |
| P04 | [候选安全与分支价值 V1](P04/README.md) | `P04/` | `a3c04e5` |
| P05 | [价值 V2、多种子与队友信息消融](P05/README.md) | `P05/` | `9ba62b6`，辅助工具 `25358e1` |
| P06 | [分机采集、拟合与配对评测](P06/README.md) | `P06/` | `b21afd8` 事后归档 |
| P07 | [净距、排序、外部诊断与通信鲁棒性](P07/README.md) | `P07/` | `1324684` 开发快照，`db9a245` 运行与复核 |
| P08 | [通信延迟与外部策略学习曲线](P08/README.md) | `P08/` | 运行号 `20261230_1410` |

P00、P01、P03、P04、P05、P06 分别沿用原脚本中的 P0、P1、P3、P4、P5、P6。现有的微调、联合教师与重采记录按原主题保存，未额外分配 P02。[早期试跑](rebuild_trial/)的代码和输出单独保留，见[两秒通信试跑说明](rebuild/README.md)。

P06 与 P07 的早期说明中，`9ba62b6` 是当时的主仓基线。上表另列后续保存的源码版本。P07 的[快照启动脚本](P07/run.sh)与[队列冻结脚本](P07/freeze.py)需要独立的运行目录。复查早期计划前先看[恢复原计划的代码布局](../../docs/git.md#p07-早期计划)。

## 按阶段定位

代码和输出采用相同的阶段名。例如，`experiments/E087/point/` 对应 `current/experiments/E087/point/`，`B2/` 下的报告脚本读取 `current/experiments/E087/B2/evaluation/`。P03、P04、P05 的启动器仍会切回 `code/legacy_runs/`，以便使用登记的源码文件名和锁。

从仓库根目录运行 `python experiments/E087/locations.py P04` 可查看本机阶段入口。加 `--historical` 会显示旧脚本或双机同步使用的路径。该命令只定位目录，不检查实验是否完成。

## 模型与运行记录

[模型来源表](models.tsv) 登记 P07 和 P08 两次运行的权重来源、运行内路径和计划记录的 SHA-256。表中的 `source` 从仓库根目录算起，`run_relative_path` 从 `current/experiments/E087/<阶段>/runs/<运行号>/` 算起。权重、场景和训练分片只保存在本地。

| 复用内容 | 来源与代码 |
|---|---|
| B2 | `B2/models/` · [圆车加载器](../../code/legacy_runs/e87_body.py) 也保留 E86 A4 的历史回退逻辑 |
| A1C、A2C | `P04/titan/train/` · [策略训练](../../code/legacy_runs/e87_p4_train.py) · P08 的探针和续训还依赖 `P04/train/` 的中间策略、训练分片和续训状态 |
| V2、V3 | [P05 拟合](../../code/legacy_runs/e87_p5_fit.py) 对应 `P05/value/fit/`， [P06 拟合](../../code/legacy_runs/e87_p6_fit.py) 对应 `P06/models/V3/` |
| V2 去队友特征 | [P07 拟合](P07/peer_fit.py) · `P07/runs/20261230_1048/models/` |

从仓库根目录运行以下命令。第一条定位原始模型，第二条定位这次运行的冻结副本。两条命令都只打印位置，缺文件时会报错。新脚本可调用 [model_path](locations.py)。

```bash
python experiments/E087/locations.py P08 20261230_1410 V2
python experiments/E087/locations.py P08 20261230_1410 V2 --frozen
```

P03–P08 和 `p1_sources/` 目前通过相对链接访问。P07 和 P08 的启动脚本依赖快照层级，保留原始运行目录。恢复本机数据后可用 `python scripts/experiment_layout.py` 预览缺少的链接，加 `--link` 创建。工具跳过两侧都缺少的文件，遇到两份不同的原件会停止。

## 跨轮依赖

- 5 Hz 重采排程引用 E79、E84 和 E85 场景。相对路径以原始数据树为准。
- P05 同时使用 P04 开发集和独立测试集。比较时先区分来源，再看各自的评测记录。
- [共享实现](../../code/legacy_runs/) 保留裸模块导入和原有工作目录。单独归档的分析、汇总和启动脚本见各阶段目录。[路径对照](../../docs/path-changes.tsv) 可用于追溯旧说明。
