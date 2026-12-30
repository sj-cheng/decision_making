# Decision Making

## 从这里开始

| 要找的内容 | 入口 |
|---|---|
| 新机器恢复代码和实验记录 | [Git 分支、第三方依赖与结果归档](docs/git.md) |
| 按实验编号查代码、协议和输出位置 | [实验索引](experiments/INDEX.md) · [E87 分阶段导航](experiments/E087/README.md) |
| 旧实验的运行依赖 | [历史兼容区](code/legacy_runs/README.md) · [旧路径对照](docs/path-changes.tsv)。`code/e56` 仅供旧命令使用 |
| 最近的圆车实验 | [P03 外部基线](experiments/E087/P03/README.md) · [P04 安全与排序](experiments/E087/P04/README.md) · [P05 独立评测](experiments/E087/P05/README.md) · [P06 结果复核](experiments/E087/P06/README.md) · [P07 运行与复核](experiments/E087/P07/README.md) · [P08 通信与学习曲线](experiments/E087/P08/README.md) |
| 研究和工具 | [局部观测与搜索](docs/local-observation.md) · [绘图](scripts/figures/) · [报告](scripts/reports/) · [监控](scripts/monitoring/) · [示例](scripts/examples/) |
| 基线评测 | [使用说明](docs/benchmarks.md) · [评测程序](code/benchmarks/benchmark_baselines.py) · [等预算扫描](code/benchmarks/run_matched_budget_sweep.sh) · [障碍地图](code/benchmarks/run_benchmark_obstacles.sh) |
| 测试 | [按实验编号查找](tests/) · [集成测试](tests/integration/) · [历史实验配套测试及固定输入](code/tests/) |
| 本地实验、论文复核、旧备份 | 本机打开 `current/README.md` 和 `current/图表与报告/README.md`。E80 副机包随 E80 保存，SGPD 两项实验在 `current/SGPD/paper/` |
| 环境与历史文件 | [Titan 环境](environments/environment-titan.yml) · [MINCO 原型与依赖说明](legacy/README.md) · [Python 3.11 导出](environments/dm_env_py311-export.yml) · [Python 3.7 导出](environments/dm_env_py37-export.yml) |

[文档目录](docs/README.md) 收录技术说明和实验协议。本机的计划、研究笔记与总结见 `docs/LOCAL.md`。Git 忽略这些本地材料和 `current/`。新克隆需要另行恢复模型、场景、运行清单与结果。复查某轮结果时，先核对该轮提交和源码清单，再用同一批输入、配置和种子在独立目录验证。历史环境导出保留原机器的路径，创建新环境从根目录的 [environment.yml](environment.yml) 开始。

**旧训练入口有清理操作。** `code/train_v2.py` 和 `code/traincopy.py` 会按工作目录清空 `../current/data` 和 `../current/models` 下的文件。请在隔离副本中检查这些脚本。

## Original publication

This repository contains code for the following publication, please cite our work if you use this repo:

B. Riviere, W. Hönig, M. Anderson, S-J. Chung. "Neural Tree Expansion for Multi-Robot Planning in Non-Cooperative Environments" in IEEE Robotics and Automation Letters (RA-L) June 2021.

## Dependencies and build

Run from the repository root. The original implementation was developed on Ubuntu 20.04.
The environment file selects Python 3.11. Building the C++ bindings also requires Eigen3 and pybind11.

```bash
conda env create -f environment.yml
conda activate dm_env_py311
cmake -S code/cpp -B code/cpp/build -DPYTHON_EXECUTABLE="$(command -v python)" -DCMAKE_BUILD_TYPE=Release
cmake --build code/cpp/build
```

主机以 Python 3.11、NumPy 2.2.6、Numba 0.61.2、llvmlite 0.44.0 和 Torch 2.10.0 为基准。E49 适配使用 Gymnasium 和 Stable Baselines3，部分测试需要 pytest。[requirements.txt](requirements.txt) 仅列 Python 补充包，系统库、求解器和编译工具见 Conda 文件。历史导出保留原文，其中的 NumPy 2.4.2 与本次主机组合不同。

旧版构建脚本会强制使用 Debug 并追加 `-O2`。追溯这批构建时请在独立构建目录显式指定 `-DCMAKE_BUILD_TYPE=Debug`，单配置生成器未指定时也沿用这一选择。上方 Release 命令现在按 Release 配置生效。

## Script examples

Run `python run.py` or `python train.py` from `code/` after checking the parameters and local model paths.
The [historical examples](scripts/examples/) include regression, waypoint planning and model comparisons.

## Error Messages

If you get an error message such as: 

```No such file or directory: '/home/ben/projects/decision_making/saved/example9/model_value_l0.pt```

it means that the solver tried to query a neural network oracle that does not exist. You can either disable neural network search or create a new model. 

To disable the neural network search, change `oracles_on` in `param.py` to `oracles_on = False`

To create a model, run `python train.py`. After training, you can query the newly created model (under the configured output directory) by changing the `dirname` parameter in `param.py` to the corresponding location.
