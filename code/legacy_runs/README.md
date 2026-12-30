# E56–E87 历史兼容区

[按编号查实验](../../experiments/INDEX.md) · [E87 各阶段](../../experiments/E087/README.md) · [测试](../../tests/)

按编号独立使用的分析、训练和调度脚本已归入 [分轮目录](../../experiments/)。这里保留跨轮直接导入的模块、双机协作入口和冻结清单依赖的文件。迁移前后的文件名见[路径对照](../../docs/path-changes.tsv)。

旧目录 `code/e56` 是指向本目录的相对链接。新脚本放入 [对应实验](../../experiments/)，只在历史调用需要时保留旧名。双机运行前，请在两端部署同一版本的 `code/` 和 `experiments/` 并保留软链接。旧快照按生成时的结构使用。

## 保留边界

本目录的结构已经固定。以下文件随历史实验保留，不再按编号拆分。新增代码、说明和独立入口直接放在 `experiments/` 对应轮次。

- **冻结源码**。E56 初筛、E87 的教师、采集、评测与策略脚本按文件名读取源码并核对摘要。P04 和 P06 的清单还引用 `e87_p1/` 及相邻的 `../solvers/`，请保留这些相对位置。
- **跨轮导入**。E68、E74、E76、E79 的历史实现及 E80–E87 仍共享的模块以原名导入。回放模板也由同名 Python 脚本就近读取。
- **双机与进程管理**。E80 副机打包、E85–E87 调度及采样交接依赖工作目录、命令行或进程锁。保留这些入口和调用所需的相对链接。P07、P08 运行时使用各自的快照。
- **路径与发布工具**。`experiment_paths.py` 统一定位分轮输出并兼容旧数据，`experiment_publish.py` 供多轮副机发布结果。现有本机路径在 `current/experiment-paths.tsv`。

## 按用途查找

| 要找的内容 | 分轮入口 | 这里保留的依赖 |
|---|---|---|
| E56–E59 | [初筛与千起点](../../experiments/E056/) · [教师记录](../../experiments/E057/) · [航点策略](../../experiments/E058/) · [决策](../../experiments/E059/) | [初筛源码](start_e56.py)已登记摘要。[搜索环境](../../experiments/E058/network_search_positions.py)和[模仿工具](../../experiments/E059/e59_imitation.py)供后续轮次导入 |
| E80–E86 | [E80 策略和仿真](../../experiments/E080/) · [E82 团队策略](../../experiments/E082/) · [E83 采样](../../experiments/E083/) | [副机包](e80_peer.py)沿用历史目录。[E83 运行时](e83_runtime.py)的摘要在 E87 P04 中有记录 |
| E87 早期 | [质点](../../experiments/E087/point/) · [圆车报告](../../experiments/E087/B2/) · [P00](../../experiments/E087/P00/) · [P01](../../experiments/E087/P01/) | [圆车模型](e87_body.py)与[外部策略适配](e87_p1/)被多轮复用 |
| E87 训练 | [微调](../../experiments/E087/full_tune/) · [联合教师](../../experiments/E087/joint_teacher/) · [重采](../../experiments/E087/rebuild/) | [采集器](e87_r_collect.py)按原文件名记录教师代码和几何实现的摘要 |
| E87 分批评测 | [P03 启动器](../../experiments/E087/P03/e87_parallel.sh) · [P04](../../experiments/E087/P04/) · [P05](../../experiments/E087/P05/) · [P06](../../experiments/E087/P06/) | [P04](../../experiments/E087/P04/e87_p4.sh)和[P05](../../experiments/E087/P05/e87_p5.sh)由双机脚本按原名调用。P06 仍用原始文件和目录约定 |

[P07](../../experiments/E087/P07/) 和 [P08](../../experiments/E087/P08/) 的实际运行依赖各自的冻结快照。查阅历史版本时请按运行号定位。

## 数据和旧导入

[实验路径](experiment_paths.py) 以本仓库为起点。分轮脚本直接按编号查找数据。已登记的 `e68_belief.py`、`e74b_transfer.py`、`e76_networks.py` 和 `e79_comm.py` 仍依赖原先的相邻目录。用 [恢复工具](../../scripts/experiment_layout.py) 重建旧入口。

本目录的相对链接指向各轮目录下的源码和启动器。修改时只需维护目标文件。E80 副机打包程序也会收录这些链接的目标。对照旧包时以该包自带的 `peer.json` 为准。
