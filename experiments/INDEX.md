# 实验索引

[仓库首页](../README.md) · [E87 圆车实验](E087/README.md) · [P04 安全与价值排序](E087/P04/README.md) · [P05 独立评测](E087/P05/README.md) · [P06 结果复核](E087/P06/README.md) · [P07 运行与复核](E087/P07/README.md) · [P08 通信与学习曲线](E087/P08/README.md) · [旧路径对照](../docs/path-changes.tsv)

按研究编号查找代码和记录。目录名补齐三位，如 E79 对应 `E079/`。有独立材料的批次才建目录，部分跨轮调用、双机同步和冻结记录依赖的脚本仍在 [历史兼容区](../code/legacy_runs/README.md)。本页收录现有入口，不根据目录名推断是否完成或取得了什么成绩。

脚本沿用原文件名。需要传给启动器时，先看各轮说明中的工作目录。双机使用分轮脚本时，两边都需要相同版本的 `code/` 和相应的 `experiments/E0xx/`。旧副机包保留打包当时的目录结构。

配套测试可按编号在 [tests](../tests/) 查找。历史源码快照依赖的测试与固定输入仍在 [code/tests](../code/tests/)。

## 分轮目录与本机数据

E56–E87 的代码在 `experiments/E编号/`，本机输出统一放在 `current/experiments/E编号/`，编号补齐三位。`current/` 由 Git 忽略，包含模型、数据和运行记录。E58–E86 的常用工作目录是各轮下的 `learned_hmcts32/`。E71、E74 先选分组。

### 恢复本机路径

1. 先恢复需要的本机数据。`python scripts/experiment_layout.py --list` 可列出相对 `current/` 的实验入口和历史位置。完整保留 P07、P08 的 `parallel7/`、`parallel8/` 及相邻依赖，快照会按真实路径寻找同级目录。
2. 在仓库根目录运行 `python scripts/experiment_layout.py` 预览可补的相对链接，再运行 `python scripts/experiment_layout.py --link` 创建。两边都没有的文件会跳过，遇到冲突会停止。链接无法代替原件。
3. 用 `python code/legacy_runs/experiment_paths.py E074/A` 定位某组的 `learned_hmcts32/` 目录。E87 的权重按[阶段和运行编号](E087/README.md#模型与运行记录)查询。

后续脚本可使用[分轮路径表](../code/legacy_runs/experiment_paths.py)中的 `round_dir` 和 `output`。部分历史脚本依赖旧父目录，双机同步也保留原始相对路径，迁移时请同时保存 `code/` 和 `experiments/`。

## E79–E87　通信、协同与车体模型

| 编号 | 问题与记录 | 主要代码 | 本机位置 |
|---|---|---|---|
| [E87](E087/) | [质点、圆车与各批次](E087/README.md) | [P03](E087/P03/README.md) · [P04](E087/P04/README.md) · [P05](E087/P05/README.md) · [P06](E087/P06/README.md) · [P07](E087/P07/README.md) · [P08](E087/P08/README.md) | `current/experiments/E087/` · [模型来源](E087/models.tsv) |
| [E86](E086/) | [目标预测、通信与阶段调度](E086/README.md) | [预测](../code/legacy_runs/e86_fit.py) · [通信](E086/e86_comm.py) | `current/experiments/E086/` |
| [E85](E085/) | [采集加速](E085/README.md) | [离线训练](../code/legacy_runs/e85_offline.py) · [恢复队列](E085/e85_resume.sh) | `current/experiments/E085/` |
| [E84](E084/) | [双机训练](E084/README.md) | [训练](E084/e84_train.py) · [评测](E084/e84_eval.py) | `current/experiments/E084/` |
| [E83](E083/) | [提案](E083/proposal.md) · [双机运行记录](E083/README.md) | [采集](E083/e83_collect.py) · [联合策略](E083/e83_joint.py) · [状态](E083/e83_status.py) | `current/experiments/E083/` |
| [E82](E082/) | [循环策略与队友意图](E082/README.md) | [分析](E082/e82_analysis.py) · [意图审查](E082/e82_intent_audit.py) | `current/experiments/E082/` |
| [E81](E081/) | [本地观测与辅助预测](E081/README.md) | [模型](E081/e81_models.py) · [评测](E081/e81_eval.py) | `current/experiments/E081/` |
| [E80](E080/) | [低频通信与双车协同](E080/README.md) | [副机打包](../code/legacy_runs/e80_peer.py) · [状态](E080/e80_status.py) · [审查](E080/e80_audit.py) · [副机收集](E080/e80_e_peer.py) | `current/experiments/E080/learned_hmcts32/`、`current/experiments/E080/e80-peer-run1/` |
| [E79](E079/) | [队友通信与局部动作价值](E079/README.md) | [通信](../code/legacy_runs/e79_comm.py) · [拟合](E079/e79_fit.sh) · [状态](E079/e79_status.py) · [配对分析](E079/e79_posthoc.py) | `current/experiments/E079/` |

E80 主机输出和副机包单独存放。旧副机包只收录当时的 `code/` 和选定输入。当前打包程序也会收录该提交中 E80 依赖的分轮脚本。E80–E83 的 Titan 副机记录见 [experiment-results 分支恢复说明](../docs/git.md#副机结果)。[Titan 环境](../environments/environment-titan.yml) 和 [结果发布程序](../code/legacy_runs/experiment_publish.py) 适用于副机承担的部分。

## E56–E78　搜索、预测与局部策略

E71 在 `main/`、`A/` 下分别保存主线和 A 组，E74 另有 `B/`。E78 的零通信实验单独保存在 `current/experiments/E078/`。

| 编号 | 研究内容 | 入口与资料 |
|---|---|---|
| [E56](E056/) | 难度初筛、千起点与网络比较 | [初筛](../code/legacy_runs/start_e56.py) · [千起点](E056/run_1000_cruise.py) · [汇总和可视化](E056/README.md) · `current/experiments/E056/` |
| [E57](E057/) | 历史干预与动作价值初始化 | [历史样本](E057/historical_value_pairs.py) · [配对补齐](E057/paired_backfill.py) · [教师记录复用](E057/reuse_teacher_results.py) · `current/experiments/E057/advanced/` |
| [E58](E058/) | 候选筛选与直接航点策略 | [搜索](E058/network_search_positions.py) · [策略](E058/direct_waypoint_rl.py) · [汇总](E058/report_search_positions.py) · `current/experiments/E058/` |
| [E59](E059/) | 搜索预算与根动作决策 | [搜索](E059/e59_search.py) · [决策](E059/e59_decision.py) |
| [E60](E060/) | 低预算搜索与 MINCO 运动模仿 | [运动对照](E060/e60_motion.py) |
| [E61](E061/) | 预算消融与动作排序 | [排序](E061/e61_rank.py) |
| [E62](E062/) | 航点干预与策略对照 | [学生策略](E062/e62_students.py) · [后续对照](E062/e62_followup.py) |
| [E63](E063/) | 在可行航点中学习选择 | [候选选择](E063/e63_choices.py) |
| [E64](E064/) | 观测信息与联合搜索分解 | [协同实验](E064/e64_coordination.py) |
| [E65](E065/) | 航点模仿与几何控制 | [学生策略](E065/e65_student.py) |
| [E66](E066/) | 反事实航点回报与几何教师 | [优势估计](E066/e66_advantage.py) |
| [E67](E067/) | 单步可达动作与几何修正 | [动作可达性](E067/e67_reachable.py) |
| [E68](E068/) | 遮挡下的局部目标预测 | [预测](../code/legacy_runs/e68_belief.py) · [调度](E068/e68_jobs.py) |
| [E69](E069/) | 相机视角与目标重获 | [视角规划](E069/e69_reacquisition.py) |
| [E70](E070/) | 选择性预测与提议筛选 | [选择策略](E070/e70_selective.py) |
| [E71](E071/) | 单动作干预与候选排序 | [排序](E071/e71_ranking.py) · [A 组](E071/e71a_parallel.py) · `current/experiments/E071/A/` |
| [E72](E072/) | 可见性计算的成本与批处理 | [成本对照](E072/e72_cost.py) |
| [E73](E073/) | 预算规划与首捕后切换 | [分阶段策略](E073/e73_phase.py) |
| [E74](E074/) | 候选提出、可行性与价值迁移 | [候选](E074/e74_candidates.py) · [A 组](E074/e74a_dual.py) · [B 组](../code/legacy_runs/e74b_transfer.py) · `current/experiments/E074/A/`、`current/experiments/E074/B/` |
| [E75](E075/) | 可行动作价值与探索 | [独立布局评测](E075/e75_value_exploration.py) |
| [E76](E076/) | 局部策略和配对联合干预 | [网络](../code/legacy_runs/e76_networks.py) · [后续对照](E076/e76_followup.py) |
| [E77](E077/) | 局部策略、运动与动作菜单 | [策略](E077/e77_actor.py) · [运动](E077/e77_motion.py) · [队列](E077/e77_queue.sh) |
| [E78](E078/) | 零通信和严格局部信息 | [实现](E078/e78_zero_comm.py) · [队列](E078/e78_queue.sh) · `current/experiments/E078/` |

## 早期实验与公共基线

| 编号或主题 | 入口 |
|---|---|
| L45 | [局部追击](../code/l45/run_l45_local_pursuit.py) · [原策略 PPO 延续](../code/l45/train_l45_ppo.py) · [研究记录](../docs/local-observation.md) |
| E44 | [分支条件 NTE](../code/e44/run_e44_branch_nte.py) |
| E45 | [双队试验](../code/e45/run_e45_team_pilot.py) · [联合训练](../code/e45/run_e45w_joint_training.py) · [全部子轮](../code/e45/) |
| E46 | [几何教师](../code/e46/run_e46_geometry_teacher.py) |
| E47 / L5 | [同池归因与独立确认](../code/l5/run_l5_followup.py) · [执行延迟](../code/l5/l5_delay_evaluation.py) |
| E48 | [逃跑速度难度标定](../code/e48/run_speed_difficulty.py) |
| E49 | [持续追击双捕获基准](../code/e49/run_e49_benchmark.py) |
| E50 | [分布式部署](../code/e50/run_e50_distributed_capturable_batch.py) · [动态场景](../code/e50/run_e50_distributed_dynamic_smoke.py) |
| E52 | [组合方法训练与评测](../code/e52/run_e52_experiments.py) |
| E53 | [逃跑侧 H-MCTS](../code/solvers/e53_evader_hmcts.py) · [捕获条件](../code/solvers/e53_capture.py) |
| E54 | [协同追击](../code/solvers/e54_pursuer_coordination.py) · [联合搜索](../code/solvers/e54_joint_search.py) |
| E55 | [慢速追击](../code/e55/run_e55_parallel.py) · [MLP 训练](../code/e55/train_e55_mlp.py) |
| 其他工作 | [基准评测](../docs/benchmarks.md) · [V3 消融](../code/v3/run_v3_component_ablation.py) · [搜索与强化学习](../code/search_rl/run_search_rl_pipeline.py) · [大规模追击](../code/large_pursuit_exp/run_large_pursuit.py) |

E47 与 L5 的原件统一存于 `current/L系列实验输出/l5_followup_20261107/`。旧 E48–E51 四批看图演示归入 `current/plots/trajectory_visualizations_20261107/`，不列为正式实验。表中的 E48、E49、E50 按后来使用的研究主题登记。E53、E54 的链接指向共享实现。

## 新增一轮实验时

沿用 `experiments/E编号/`，分阶段时再建 `P编号/`。把已存在的说明、代码入口、实际工作目录、对应提交、参数和种子写在同一页。模型、场景和原始轨迹留在 `current/` 或有权限的外部存储，记录其来源、位置和已有校验值。历史记录缺项时明确写明，保留原始清单。
