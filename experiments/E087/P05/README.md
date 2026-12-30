# E87 P05　独立评测、价值 V2 与队友信息消融

[返回 E87](../README.md) · [P04 开发集和 V1](../P04/README.md) · [策略测试](../../../tests/E087/test_e87_p5_policy.py)

参考提交 `9ba62b6`。查这一轮时，先区分沿用的 P04 开发集与新建的独立测试集，再按训练种子、策略和面板查找记录。

| 环节 | 代码 |
|---|---|
| 手动检查 | [分支](e87_p5_branches_test.py) · [NTE](e87_p5_nte_test.py) · [训练与评测入口](e87_p5_verify.py) |
| 测试起点与数据分片 | [独立地图](e87_p5_maps.py) · [分支](../../../code/legacy_runs/e87_p5_branches.py) · [采集](../../../code/legacy_runs/e87_p5_collect.py) |
| 训练与决策 | [V2 拟合](../../../code/legacy_runs/e87_p5_fit.py) · [NTE 复本](../../../code/legacy_runs/e87_p5_nte_train.py) · [策略和消融](../../../code/legacy_runs/e87_p5_policy.py) |
| 评测 | [评测矩阵](../../../code/legacy_runs/e87_p5_eval.py) · [公共起点交叉对照](../../../code/legacy_runs/e87_p5_cross.py) |
| 辅助工具 | [采样性能对照](e87_p5_bench.py) · [AVX 对照](e87_p5_bench_avx.py) · [发布模型](e87_p5_fast_publish.py) |
| 双机协作 | [启动器](e87_p5.sh) · [同步程序](e87_p5_sync.py) |

使用 [AVX 启动器](../../../code/legacy_runs/e87_p5_avx.sh) 前先进入 `code/legacy_runs/`，它从当前目录调用 `e87_p5.sh`。

## 本机文件

P06 的跨批比较和回放会读取 P05 原始目录中的 `analysis/episodes.csv`，恢复这两项分析时需要保留这份逐局表。

根目录为 `current/experiments/E087/P05/`。

| 查找内容 | 相对路径 |
|---|---|
| 沿用的 120 个开发起点 | `current/experiments/E087/P04/development/verified.json`（从仓库根目录） |
| 独立的 200 个测试起点 | `holdout/verified.json` |
| 评测计划与进度 | `eval/plan.json`、`eval/progress.json` |
| 主评测与交叉对照 | `eval/scores.json`、`eval/cross/scores.json` |
| 训练素材和模型 | `value/`、`titan/train/` |

同步程序会根据本机源码目录构造副机路径。运行目录仍为 `code/legacy_runs/`。辅助调度脚本可能操作其他进程，不能从评测入口或进度文件推断它们的运行状态。

## 复核脚本

[分析源码](analysis/)依赖其所在目录。按[恢复说明](../../../docs/git.md#恢复分析脚本)放回数据旁再使用。先用 `audit.py` 生成 `episodes.csv`。`compare.py` 还需 [P04](../P04/README.md) 的 `analysis/episodes.csv`。`view.py` 使用随附的 `template.html`。
