# 技术文档

[仓库首页](../README.md) · [实验索引](../experiments/INDEX.md) · [Git 与依赖恢复](git.md) · [代码迁移对照](path-changes.tsv)

| 查找内容 | 入口 |
|---|---|
| 基准评测与使用方式 | [基准工具](benchmarks.md) · [障碍地图](protocols/BENCHMARK_OBSTACLES.md) · [等预算对照](protocols/MATCHED_BUDGET.md) |
| 局部观测、规划与强化学习 | [历史研究记录](local-observation.md) · [搜索与强化学习](protocols/SEARCH_RL.md) |
| L45 | [局部追击](protocols/L45_LOCAL_PURSUIT.md) · [PPO 延续](protocols/L45_PPO.md) · [搜索因素分析](protocols/L45_SEARCH_FACTORIAL.md) |
| E44–E46 | [分支条件 NTE](protocols/E44_PROTOCOL_20261027.md) · [E45 双队协议](protocols/E45_TEAM_PROTOCOL_20261027.md) · [E46 几何教师](protocols/E46_GEOMETRY_TEACHER_PROTOCOL_20261105.md) |
| E87 | [按批次查入口](../experiments/E087/README.md) · [P06 结果复核](../experiments/E087/P06/README.md) · [P07 运行与复核](../experiments/E087/P07/README.md) |

## 去哪里找原件

- [protocols/](protocols/) 按历史文件名保存各轮协议及相关技术说明。部分脚本用文件名读取协议并保存到该次运行的快照中。
- [experiments/](../experiments/) 按编号组织实验说明、分析与运行入口。复用多轮的代码仍在 [code/](../code/)。
- 本机打开 `docs/LOCAL.md` 查找实车资料、计划、研究笔记与汇总，打开 `current/README.md` 查找输出。两份本地索引与原始数据不随主仓分发。
- 历史说明里的命令、路径和状态对应当时的工作环境。要追溯某次运行，请结合该次提交和原始登记清单。
