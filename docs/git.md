# 在新机器上恢复工作区

从 `dev_base` 上的[仓库首页](../README.md)查找实验编号和阶段。优先使用该轮原始登记的代码提交、输入清单与源码摘要。后续整理提交说明文件如何归档，不能单凭归档日期推断当时运行的版本。

| 位置 | 收录内容 | 如何使用 |
|---|---|---|
| `dev_base` | 代码、运行与分析入口、环境、技术协议、测试和固定小样本 | 先看该阶段 README，再查脚本的工作目录与输入 |
| `experiment-results` | 按实验和执行机器发布的部分结果 | 在 `current/experiment-results/` 单独检出 |
| `dev_minco` | SGPD / MINCO 历史版本，含 `sgpd325/` | 对照 `40aa8fd` 的 README 和该次归档 |
| 本机 `current/` | 原始输出、场景、模型、运行快照、论文复核及归档 | 从对应机器或备份单独恢复，保留相对路径 |
| 本机资料 | 实车设备清单、工作笔记、个人计划和环境导出 | 本机索引为 `docs/LOCAL.md`，新克隆不包含这些资料 |

历史文档中指向 `current/`、`docs/plans/` 和 `docs/summaries/` 的相对链接仅在恢复对应本机材料后可用。

## 第三方代码

从主仓根目录执行。只有使用相关基线时才需要恢复这两份依赖。以下命令适用于新克隆，Git 根据当前主仓提交取回固定的版本。已有改动的子目录请先单独保存。

```bash
git clone --filter=blob:none --depth 1 --no-checkout "$(git config -f .gitmodules submodule.third_party/harl_source.url)" third_party/harl_source
git -C third_party/harl_source fetch --filter=blob:none --depth 1 origin "$(git rev-parse HEAD:third_party/harl_source)"
git -C third_party/harl_source sparse-checkout init --no-cone
git -C third_party/harl_source sparse-checkout set --stdin < third_party/harl.sparse-checkout
git submodule update --init --depth 1 -- third_party/harl_source third_party/mappo_on_policy
git submodule status
```

- E45-M 在记录源码摘要时枚举 HARL 检出目录的 Python 文件。固定提交 `b1af98b0dbab72a2eee9d160751cd09aedbb8ce2` 配合[稀疏检出规则](../third_party/harl.sparse-checkout)保留 75 个 Python 文件。不需要递归检出 JSBSim。E45-U 另有独立来源，按该轮记录处理。
- [E45-I 的 MAPPO](../third_party/MAPPO_E45I.md) 固定在 `de66d7a4b23fac2513f56f96f73b3f5cb96695ac`。需要按现有记录恢复时不要加 `--remote`。
- 主仓默认环境见 [environment.yml](../environment.yml)。不同机器的历史环境导出和双机脚本含原机路径，运行前核对目录、主机和设备配置。

## 副机结果

`experiment-results` 与主仓代码有独立历史。下面的操作只在新建工作区使用，已有结果目录时先核对其分支和提交，不覆盖它。

```bash
git clone --single-branch --branch experiment-results "$(git remote get-url origin)" current/experiment-results
git -C current/experiment-results rev-parse HEAD
```

参考版本 `b9ff3e8adcf8948616b4adb618f5d2d2d675d2b1` 包含 E80–E83 的 Titan 分片。历史版本可在独立副本中用 `git checkout --detach <结果提交号>` 检出。按 `E编号/titan/index.json` 定位相应的 `batch_*.jsonl.gz`。其余主机记录、权重和场景仍需另行准备。发布脚本会写入远端，只读恢复时无需运行。

## 保存下一轮

1. 在对应的实验目录记录目的、运行工作目录、入口命令、配置与种子。沿用其他批次的代码或输入时写清来源。
2. 记录运行时的代码提交和未提交差异，保存实际使用的源码、依赖和输入清单。保留失败与中止的状态。
3. 主仓收录可复查的结论、分析程序和必要的小型表格。原始轨迹、模型和大规模数据另行归档，记录存放位置、版本、文件大小、摘要与恢复步骤。仅存本机时注明尚无异机备份。
4. 有独立结果提交时同时记下结果提交号、机器和覆盖范围。区分计划、已执行、已复核与已在新机器复现。

## P07 早期计划

[prepare.py](../experiments/E087/P07/prepare.py) 在生成计划时读取当前 Git 提交号。[comm_plan.py](../experiments/E087/P07/comm_plan.py) 会对比整份计划，包括这个提交号。早期 `pilot_inputs.json` 登记的是 `9ba62b6`，当时 P06 和 P07 源码尚未提交。直接在较新的分支上重新生成计划，会出现提交号差异。

仅在追溯这份旧计划时，从包含 `1324684` 的主仓根目录执行以下命令。它在独立副本中还原原基线和后来保存的脚本，保留原始校验逻辑。

```bash
copy=$(mktemp -d)
git clone --no-checkout --single-branch --branch dev_base . "$copy"
git -C "$copy" checkout --detach 9ba62b662e6e1098e08145547bdba5b7c5b2da1e
git -C "$copy" restore --source 1324684091a90a7353eab0b07519445a6dee13ff --worktree -- code experiments
printf '%s\n' "$copy"
```

副本出现工作区改动是预期现象。仅恢复代码后仍需在副本的 `current/` 下另行恢复清单、场景、历史对照和权重。保留旧计划和已登记的脚本摘要，新计划使用独立版本。

## 双机连接配置

E80、E83、E84、E85 与 E87 的可编辑双机脚本通过 `DM_TITAN_HOST` 读取 SSH 目标，未设置时使用 `dm-titan` 别名。在本机已配置该文件的终端中，先从仓库根目录运行 `source environments/local/titan.env`。新机器可在 `~/.ssh/config` 配置别名，或在此忽略文件写入 `export DM_TITAN_HOST=你的SSH别名`。按实际服务器核实远端路径和 `~/.ssh/e80_known_hosts` 的主机密钥，保留严格校验。

P06 调度器及历史提交保留登记时的连接信息。恢复冻结脚本前单独检查其目标。公开发布前须另行检查待推送的整个提交范围。

## 恢复分析脚本

分析程序按实验保存在 `experiments/`。部分脚本会用自己的物理路径推算输入、相邻阶段和输出，直接从 Git 源码目录执行可能读错位置。先在独立工作副本恢复所需数据。E87 P03、P04、P05 须放在 `current/E系列实验输出/e56_1000_cruise/e87/body_r030/parallel3`、`parallel4`、`parallel5`，然后按需要运行 `python scripts/experiment_layout.py --link` 建立编号入口。

从仓库根目录指定需要的轮次。第一条仅预览，第二条只补缺失脚本和模板。遇到同名异版会在写入前停止。工具不运行分析，实际执行原脚本时可能改写分析表，须与原始输出分开。

```bash
python scripts/restore_analysis.py P03 P04 P05
python scripts/restore_analysis.py P03 P04 P05 --apply
```

| 参数 | 恢复位置和使用条件 |
|---|---|
| [E081](../experiments/E081/audit/) | `learned_hmcts32/audit/`。将仓库的 `code/legacy_runs` 和 `code` 绝对路径加入 `PYTHONPATH`，工作目录为 `code/legacy_runs/`。`budget.py` 会调用规划器。 |
| [E084](../experiments/E084/analysis_dec20/) | `learned_hmcts32/analysis_dec20/`。`audit_peer.py` 从本机读取 E079、E080、E083、E084，另从 Titan 的历史目录读取 E083 和 E084。可用 `DM_TITAN_REPO` 指定副机仓库绝对路径，默认将本机路径前缀 `/data2/` 换为 `/data1/`。`check_prefix.py` 和 `ablate.py` 会执行仿真，工作目录用 `experiments/E083/`，`PYTHONPATH` 同 E081。 |
| [E086](../experiments/E086/analysis_1227/) | `extract.py` 在各机 `learned_hmcts32/` 下提取，`stats.py` 在 `analysis_1227/` 读取 `main.jsonl.gz` 和 `titan.jsonl.gz`。 |
| [point](../experiments/E087/point/analysis_1228/) | E87 质点阶段的 `analysis_1228/`。先合并两机的提取表。`next/` 中轨迹脚本的工作目录为质点数据根目录，`summarize.py` 在 `next/` 汇总。 |
| [P03](../experiments/E087/P03/README.md) | `parallel3/analysis/`。`audit_samples.py` 在副机 `parallel3/` 读取训练记录。`audit_execution.py`、`audit_pierson.py`、`audit_probes.py` 的工作目录为 `code/legacy_runs/`，其余从 `analysis/` 使用。 |
| [P04](../experiments/E087/P04/README.md) | `parallel4/analysis/`。配对还需要 P03 的 `analysis/external.csv`。 |
| [P05](../experiments/E087/P05/README.md) | `parallel5/analysis/`。比较还需要 P04 的 `analysis/episodes.csv`，生成报告需同目录的 HTML 模板。 |

## 恢复 P07 和 P08 的运行目录源码

[恢复工具](../scripts/restore_e87_sources.py)适用于 P07 的 `20261230_1048` 和 P08 的 `20261230_1410`。需要带有 `1324684` 和 `443e9a7` 的完整 Git 历史。上文独立检出用于追溯早期计划。以下操作直接还原运行目录的 Python 与 Shell 文件，适合比对正式快照。

```bash
# 不指定输出目录时只核对 Git 中的代码
python scripts/restore_e87_sources.py P07
python scripts/restore_e87_sources.py P08
# 新建独立副本，可另加 --plan /path/to/meta/plan.json 对照当次计划
work=$(mktemp -d)
python scripts/restore_e87_sources.py P07 --output "$work/parallel7/runs/20261230_1048"
python scripts/restore_e87_sources.py P08 --output "$work/parallel8/runs/20261230_1410"
python scripts/restore_e87_sources.py P08 --titan --output "$work/titan/parallel8/runs/20261230_1410"
```

- P07 初始快照含 878 个脚本，另有 `post/review.py` 和 `post/relay.py`。P08 初始快照在 P07 基础上补入 `communication.py`、`run.sh`、`schedule_p08.py`，共 881 个脚本。工具以原计划中这部分相对路径与文件摘要的汇总值校验 Git 源码。
- P08 主机另外保存 17 个后续脚本于 `post/`。通信入口是 `snapshot/experiments/E087/P08/run.sh`。不要在主机归档的 `post/` 下直接执行 `titan.sh`。
- P08 的 `--titan` 会把 `titan.sh`、`baselines.py`、`probe.py`、`probe_curve.py` 放在 `launch/experiments/E087/P08/`，从这里向上四层正好是本次运行目录。`launch/experiments/E087/P07` 指向冻结的 P07 脚本。`post/split.sh` 保持原位，`post/` 下三个 Python 相对链接让分流采样与探针检查读到同一版本。额外文件均在 `snapshot/` 外。此布局按脚本推导，已在本机核对目录与导入位置，未登录 Titan 验证。
- 工具拒绝写入已存在的输出目录，不会运行实验或连接副机。部署时需另行恢复 `inputs/`、`meta/`、`models/`、第三方快照、编译产物与其他非脚本材料，保留相邻的 `parallel3/libs/` 和 P07 记录。按原机区分 `/data1/`、`/data2/`。核对完整 `meta/plan.json` 后再使用。
