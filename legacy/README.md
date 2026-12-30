# 历史原型

原先散放在仓库根目录的四份轨迹原型按原文件名保存在 [minco/](minco/)。移动时保留了内容和文件间的相对位置。

| 文件 | 复用前需要核实的依赖 |
|---|---|
| [MincoTrajFactory.cpp](minco/MincoTrajFactory.cpp) 和 [头文件](minco/MincoTrajFactory.h) | C++ 轨迹构造，和 [Example8 的 Python 实现](../code/problems/example8.py) 分开维护 |
| [MincoTrajSolverBatch.cu](minco/MincoTrajSolverBatch.cu) | 仓库缺少它引用的 `MincoTrajSolverBatch.cuh` |
| [experiment2.py](minco/experiment2.py) | 依赖原工程的 `config`、`toolbox`、`debug_casadi`、`evaluate` 模块，来源待确认 |

这些文件未接入 [当前绑定的构建入口](../code/cpp/CMakeLists.txt)。复查 E50 请从 [MINCO 对照代码](../code/solvers/e50_minco_corrected.py) 进入。
