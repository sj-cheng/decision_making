# E56　从初筛到千起点评测

[实验索引](../INDEX.md) · [初筛](../../code/legacy_runs/start_e56.py) · [千起点评测](run_1000_cruise.py) · [网络对照](compare_cruise_networks.py)

| 查找内容 | 代码 | 本机位置 |
|---|---|---|
| 初筛与配对回放 | [制作轨迹图](render_cruise_pairs.py) | `current/experiments/E056/network_screen/` |
| 多方法配对汇总 | [按共同起点汇总](summarize_1000_cruise.py) | `current/experiments/E056/cruise/` 下的 `cases/`、`results/` 和 `manifest.json` |
| 网络差异 | [按地图成组汇总](summarize_cruise_networks.py) · [注意力与扩散](attention_diffusion_experiment.py) | `current/experiments/E056/h80/` |

后续实验继续使用 E56 的部分实现和目录。E57 的动作价值样本与 E58 的搜索入口分别列在[实验索引](../INDEX.md)。

## 本机模型与旧路径

- 初筛引用 [E55 训练](../../code/e55/train_e55_mlp.py) 的 `current/E系列实验输出/e55_slow_pursuit/trained/mlp_52.pt`，场景还用到 E49。初筛源码摘要已登记，保留原脚本和旧目录入口。
- `current/experiments/E056/cruise/new_nar_old_value.pt` 由[网络对照脚本](compare_nae_1000.py)组合两份已有权重。模型和结果均留在本机。
- H80 原件在 `current/experiments/E056/h80/`。其中 `network_scale_trials/advanced` 和 `e58_search_positions` 分别链接到 `current/experiments/E057/advanced/` 与 `current/experiments/E058/`。备份时一并保存这三轮目录。旧的 `e56_1000_cruise/h80/` 入口继续可用。
- 换机器后，先恢复本机数据，再用 `python scripts/experiment_layout.py` 预览路径。加 `--link` 只补相对链接，不下载数据或重跑实验。
