# G3 · NTE 在 E87 的输入和动作转换

当前仅准备适配接口。未执行原仓库代码、模型推理、搜索、训练或仿真。没有可报告的成绩。

## 源码定位

[论文 v3](https://arxiv.org/abs/2104.09705v3) 首页给出[作者仓库](https://github.com/bpriviere/decision_making/tree/f41c884d29773c78faba025b408d38b063b15c04)。核对远端 HEAD 后，发现该提交已在本项目 Git 历史中。提交、Git 树和本地论文的 SHA-256 记录在 [upstream.json](upstream.json)。在项目根目录可只读核对，保留当前工作树。

```bash
ref=f41c884d29773c78faba025b408d38b063b15c04
git rev-parse "$ref^{tree}"
git show "$ref:code/solvers/c_puct.py"
git show "$ref:code/problems/example8.py"
git ls-tree -r --name-only "$ref"
```

作者 README 要求引用论文。该提交的文件清单未见许可文件、预训练权重或现成的 E87 适配模型。只记录来源与版本，未复制作者代码。原 [Example8](https://github.com/bpriviere/decision_making/blob/f41c884d29773c78faba025b408d38b063b15c04/code/problems/example8.py) 是一追一单积分器，原 [C_PUCT](https://github.com/bpriviere/decision_making/blob/f41c884d29773c78faba025b408d38b063b15c04/code/solvers/c_puct.py) 的入口接收问题和根状态。不能把当前仓库同名文件、内部 L45 试验或全局状态搜索直接列作论文 NTE 的复现成绩。

## 已实现的转换

- 每辆追捕车各持有一个 `NTEAdapter(learner)`。未来的 `learner.search(observation)` 须返回本车的二维世界系加速度，单位为米/秒²。缺少搜索器时无法构造有效适配器。不会临时切换到内部策略。
- 论文式 (6) 的攻击方对应逃逸车，防守方对应追捕车。E87 没有需要保卫的固定目标，故去掉该项。只从 `LocalView` 读取本地目标轨迹、已送达的队友状态与已知捕获标志。相机目标和队友分成两个可变长度集合，行向量为相对位置、相对速度和消息年龄。位置来自轨迹时间戳，相对量以当前本车状态为参照。未检测时保留空集，已捕获目标不再加入攻击方集合。静态点和匿名圆盘单独记录，不给匿名回波分配目标身份。
- 论文第 III-D 节的局部学习器在无通信条件下利用可观测邻居重建局部状态。E87 的同信息对照允许使用已送达的队友消息，属于适配。若单列无通信版本，必须在上游同时屏蔽队友状态和来自队友的捕获标记。
- 论文式 (3) 按 0.1 秒更新双积分器。E87 每秒重规划，按两秒五次多项式执行第一秒。当前转换将本车动作视为两秒恒加速度请求，将预期末速度投影到半径 1.125 米/秒的速度球，反解 E50 的 `pass_through` 终点，再交由统一执行层检查实际运动。该近似仅匹配预期末速度，无法保留原 0.1 秒控制序列。训练、搜索和比较时都须使用同一转换。
- 论文第 IV-A 节的专家与学习器预算分别为 10,000 和 500，策略和价值引导概率均为 0.5。后续应单独记录实际搜索预算、决策耗时及信息权限。

## 作者接口和迁移缺口

1. 固定提交的 [code/train.py](https://github.com/bpriviere/decision_making/blob/f41c884d29773c78faba025b408d38b063b15c04/code/train.py) 提供专家数据和训练入口。训练文件默认 problem 为 example6，而 code/param.py 默认是 example8。两者均需改到新任务。code/learning/oracles.py 的 get_oracles 负责加载各机器人策略与价值网络，原 code/solvers/c_puct.py 中的 create_cpp_policy_oracle 和 create_cpp_value_oracle 只按 psi.layers.* 传递全连接层。论文 DeepSet 编码和变长集合需要专门适配。
2. 原生调用顺序为 C_PUCT.search → cpp.build.bindings.cpp_search → Solver_Wrapper → PUCT_V1.search。相关源码为 [bindings.cpp](https://github.com/bpriviere/decision_making/blob/f41c884d29773c78faba025b408d38b063b15c04/code/cpp/bindings.cpp)、[solver_wrapper.hpp](https://github.com/bpriviere/decision_making/blob/f41c884d29773c78faba025b408d38b063b15c04/code/cpp/solvers/solver_wrapper.hpp) 和 [puct_v1.hpp](https://github.com/bpriviere/decision_making/blob/f41c884d29773c78faba025b408d38b063b15c04/code/cpp/solvers/puct_v1.hpp)。上游 C_PUCT.search 的问题白名单和 [problem_wrapper.hpp](https://github.com/bpriviere/decision_making/blob/f41c884d29773c78faba025b408d38b063b15c04/code/cpp/problems/problem_wrapper.hpp) 尚未注册 e87_nte。旧问题均不能直接替代。
3. 本目录的 [author.py](author.py) 提供绑定层。未来接入时每车构造独立的 `NTEAdapter(AuthorLearner(solver, problem_factory))`。这里的 solver 是已加载策略与价值网络的 E87 版 C_PUCT_V1，problem_factory 只接受本地 Observation，负责把可见静态点、匿名车心以及运动约束传给本地问题。不得访问仿真地图原件或真实对手状态。每次只调用一次 search，按本车 turn 从 best_action 提取两个分量。避免调用原 policy 对所有车轮流求解。
4. 适配端提出的根状态是 27×1 float32 列向量，依次为 E0、E1、P0、P1 的四行观测，每行六项为观测时的世界系 x、y、vx、vy、观测年龄和状态。1 代表存在观测，0 为未知，−1 为已捕获。末三项为时刻及本车当前加速度。未观测车辆不能当作在原点，已捕获车辆若仍有雷达回波则保留为匿名障碍。动作顺序相同，每车两维加速度。此布局是新接口约定，原作者问题未支持。
5. 上游构建需要 C++14、CMake、Eigen3、pybind11 以及 Python 科学计算和 PyTorch 环境。主机静态检查可见 g++、cmake、Eigen 头文件，以及 dm_env_py311 的 NumPy、PyTorch、pybind11。尚未编译或验证 ABI。缺少独立的 E87 游戏类及原生扩展、专家数据、适配后的网络编码和相应权重，不能误载当前仓库中的其他 bindings 或现有 B2 权重。

## 正式评测前仍需完成

将到达目标区域的终局奖励替换为双捕任务目标，迁移专家搜索、局部学习器及策略与价值网络，使其使用相同的车体、遮挡、制动和判捕规则。需要相符的训练数据与权重。任何正式对比都应标为 NTE 适配版。仅有转换层不能据此判断 NTE 在两追二中的表现。

从 `code/e56` 目录执行纯数据转换单测。

```bash
python -m unittest e87_p1.nte.test_conversion
```
