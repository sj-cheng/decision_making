# E87 P1 · 外部基线适配

2026-12-28 已启动 B2-common、Pierson-local 和 DACOOP-A-local 的 200 起点配对迁移评测。见[本轮方案](../../../experiments/E087/P01/README.md)和[动作诊断](../../../current/E系列实验输出/e56_1000_cruise/e87/body_r030/followup_v1/P1/diagnostics/report.md)。

## 2026 年 12 月 29 日适配复核

[圆盘场景对比](../../../current/E系列实验输出/e56_1000_cruise/e87/body_r030/followup_v1/search_expand_v1/comparison.md) · [同起点三方回放](../../../current/E系列实验输出/e56_1000_cruise/e87/body_r030/followup_v1/search_expand_v1/replay.html) · [全局干预来源](../../../current/E系列实验输出/e56_1000_cruise/e87/body_r030/followup_v1/search_expand_v1/interventions.md)

完成 320 局新增评测，连同原先 80 局搜索初筛，两种修正版各 200 个起点。全程同一套追捕决策，捕获状态只更新观测和候选目标。B2-common 双捕 118/200。Pierson 从 14 增至 28，DACOOP-A 从 12 变为 9。后者依然使用原作者的单一发布权重，没有在本场景训练。原环境的 3 追 1 仅用于核查实现。R-MAPPO、NTE、PSTO 尚未形成可比较成绩。

- [扩样脚本](../e87_p1_expand.py) 复用原 40 个起点、冻结搜索修正和共用执行器，新增 160 个起点，单列扩样和合并结果。
- [回放诊断](../../../experiments/E087/P01/e87_p1_verify_search.py) 核对 400 局修正版的本地请求。[原生核验](../../../experiments/E087/P01/e87_p1_verify.py) 独立比较几何计算、策略网络、动作转换与固定版本的作者代码。
- [干预统计](../../../experiments/E087/P01/e87_p1_interventions.py)、[交互回放](../../../experiments/E087/P01/e87_p1_replay.py) 和[汇总](../../../experiments/E087/P01/e87_p1_digest.py) 读取已完成结果。初版与修正版都保留，同一组开发图的结果不足以证明 SOTA。

## 统一评测口径

[api.py](api.py) 定义单车观测与动作。[methods.py](methods.py) 提供方法构造入口，[evaluation.py](evaluation.py) 负责单局评测。[批处理](../e87_follow.py)在不同进程间分配工作。每次只允许显式给定一个方法、地图起点、模型种子和输出目录，同一进程串行处理单局。

- 一车一个私有策略实例。外部策略通过 `propose(LocalView) -> Command` 获取本地数据。坐标为世界系，长度为米，时间为秒，航向为弧度。输入只包含本车运动状态、256 束静态扫描及滚动点云、匿名可见车辆中心、带时间戳的相机目标与最近已送达的队友状态、本地已知的捕获标志。不会给策略地图文件、全局目标位置或未送达的队友动作。
- 使用原 B2 传感和通信。传感 10 Hz，队友状态与捕获标志 5 Hz，两个方向合计 710 字节/秒，不含传输层开销。每秒发一个 MINCO 请求，执行前 1 秒。外部方法请求 2 秒，B2 也可选短于 2 秒的制动动作。每辆车半径 0.30 米，速度上限追 1.125、逃 1.5 米/秒，加速度上限 1.5 米/秒²。100 Hz 判捕，车心距严格小于 1 米且无静态遮挡。对手沿用同一 learned HMCTS32。
- 统一执行层固定为 B2 圆形车体 v2 的局部过滤、短步和绕行备选、连续制动和全局否决。所有方法都去掉 B2 专有的备用菜单。**B2-common 也必须重新评测**，旧 B2 或 P0 筛选结果不能填入统一口径的对照表。当前入口比较统一执行层下的高层决策，原生控制频率、原生仿真结果应单列。
- 结果按方法、起点和种子隔离保存。记录命令、执行选择、备选原因、计时、否决、真实轨迹与事件，经过离线回放核对再写入目录。无权重的确定性方法和只有一个发布权重的方法每起点只计一次。后续比较按起点匹配，多训练种子先在起点内平均，然后以地图为单位计算配对区间。独立测试地图需另行冻结。
- 对每个新方法先核实输入单位、不可见遮罩、原生小场景表现和执行器改写动作的比例。若动作大量退化为共用避让逻辑，应先修复接口，避免将执行器的表现当作策略表现。

## 复现进度

| 方法与代码 | 已准备 | 仍缺少的验证或实现 |
|---|---|---|
| [Pierson 局部 Voronoi](voronoi.py) | 按[原文 Algorithm 2 与式 (10)](https://msl.stanford.edu/papers/pierson_intercepting_2017.pdf#page=5)计算共享边中点，优先最近的相邻逃逸车，无相邻者时直接追最近目标 | 原文使用有界凸域。这里按已知车位、短时外推和 ±9 米规划域计算，遮挡时加扫描探索，障碍交给统一执行层。无权重，已完成几何与迁移测试 |
| [DACOOP-A](dacoop/adapter.py) | [作者版本及校验值](dacoop/upstream.json)，已核对原仓库 4000.pt 的字节摘要并加载权重，启用注意力 Q 网络、势场动作、单队友掩码 | 已完成原环境小规模核验和单邻居动作对照。按车体半径比例换算长度，双目标取最近可见者，无目标时沿最远扫描方向搜索，属于任务扩展 |
| [G3 NTE](nte/README.md) | 锁定[作者提交](nte/upstream.json)，完成局部集合、未知槽位、[搜索根状态和返回值转换](nte/author.py)及加速度映射 | 原始目标到达任务与 E87 不同。仍需适配搜索的状态转移和终局规则，生成示范并训练局部策略与价值网络。现有旧搜索器不能直接当 NTE 成绩 |
| [R-MAPPO](rmappo.py) | 沿用[本地上游版本](../../../third_party/MAPPO_E45I.md)，实现 296 维局部编码、时序状态及作者 R_Actor 权重绑定 | 需要按这个观测及动作协议重新训练。拒绝加载 E45 旧团队观测权重。模型包应含 schema、revision、actor |
| [PSTO](psto/adapter.py) | [作者源码与版本](psto/upstream.json)，二维激光映射、目标历史、移动热图、预测器与 Beta 策略模块转换 | 作者代码未提供所需权重。地面版 1 Hz、局部目标历史、单队友外推与原无人机协议不同，需配套网络、重训并单列原生频率结果 |

[DACOOP-A](https://github.com/Zero8319/DACOOP-A) 与 [PSTO](https://github.com/HITSZ-MAS/psto-aav-pursuit) 的独立检出位于 `current/E系列实验输出/e56_1000_cruise/e87/p1_sources/`。NTE 使用本项目 Git 历史。未修改原作者代码。Mix-Attention/IPPO、OPEN 等仍在候选清单内，本轮没有实现其适配器。

## 仅测试数据转换

从 `code/e56` 执行以下命令只测试合成观测、动作转换、几何关系、时间戳和接口约束，未启动策略或仿真。

```bash
"$HOME/miniconda3/envs/dm_env_py311/bin/python" -m unittest e87_p1.test_contract e87_p1.nte.test_conversion e87_p1.planar.test_transforms
```
