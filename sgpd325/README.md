# SGPD 双方新版价值网络 · 40,000 局冻结版

2026-12-25 完成两批评测。归档沿用评测脚本的 V3.25 文件名。基线是 `d47d18868846321abe43ae7ba60ff1d25e76d06c`，其父提交是旧 dev_minco 的 `39f79e8`。本次在基线上保存实际运行的 C++ 改动、驱动、权重、场景、记录和汇总工具。历史表格只作为对照输入，不能用来恢复当时未保存的轨迹。

[完整 Excel](results/SGPD_V3.25_最新仿真汇总.xlsx) · [40 组汇总](results/summary.csv) · [合并逐局记录](results/episodes.csv) · [非 LB](results/nonlb.csv) · [LB](results/lb.csv) · [配对比较](results/paired.md)

| 分组 | 独立对阵 | 主机 | TITAN | 原始记录 |
|---|---:|---:|---:|---|
| 第一批，无 LB | 30 | 18,000 | 12,000 | [主机](records/local.csv) / [TITAN](records/titan.csv) |
| 第二批，任一方 LB | 10 | 6,019 | 3,981 | [主机](records/lb50/local.csv) / [TITAN](records/lb50/titan.csv) |

每组 1,000 局。两个批次合起来覆盖 56 个双捕率和 13 个计时位置，重复对阵复用同一批结果。LB 每队每步 50,000 次模拟，旧缩样的 10,000 次预算结果未混入。每行是一局的统计记录，未记录完整逐帧轨迹。

## 1. 核对归档

以下命令从仓库根目录运行，使用 Linux Bash、Python 3.11。复算报表只需要 NumPy 和 openpyxl，无需编译或启动搜索。所有新输出写入忽略的 `sgpd325/work/` 下。不要使用 Python 的 -O 选项，实验用断言检查访问次数与动作范围。

```bash
sha256sum -c --quiet sgpd325/SHA256SUMS
python -m pip install numpy==2.2.6 openpyxl==3.1.5
bash sgpd325/run.sh verify
```

verify 使用四个分片重新检查编号、地图、种子、步数、模拟预算和双捕状态，逐字节比对 CSV 和配对报告，按单元格比对完整 Excel。校验和清单针对 Git 归档路径。records/inputs.sha256 和 records/lb50/driver.sha256 保留评测时的旧目录路径，供溯源。

## 2. 运行环境与编译

- 主机为双路 Xeon Gold 6330，112 逻辑核，100 个 worker。原运行用 CPU 亲和性将整机利用率控制在约 95% 至 98%。TITAN 为 Xeon E5-2680 v4，56 逻辑核，56 个 worker。搜索和推理走 CPU，单进程单线程。计时受硬件、负载和并发度影响。
- 主机 Ubuntu 20.04.6，CPython 3.11.9，系统 GCC 7.5.0，环境中的 Eigen 3.4.0、pybind11 3.0.2。主机 PyTorch 2.10.0+cu128，TITAN 2.10.0+cpu，关闭 CUDA。其余版本见 [requirements.txt](requirements.txt)。
- 下例用 CPU 版 PyTorch。需要系统 g++、curl、sha256sum 和 Python 开发头文件。若系统 Eigen 与 3.4.0 不同，可用 conda 环境内的 Eigen 3.4.0。编译器、数学库或 CPU 差异可能改变个别轨迹。

```bash
conda create -y -n sgpd325 -c conda-forge python=3.11.9 eigen=3.4.0 pip
conda activate sgpd325
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r sgpd325/requirements.txt
CXX=/usr/bin/g++ EIGEN_INCLUDE="$CONDA_PREFIX/include/eigen3" bash sgpd325/build.sh
bash sgpd325/run.sh generate
bash sgpd325/run.sh smoke
```

首次编译从 [swarm_ai 固定提交](https://github.com/bpriviere/swarm_ai/blob/77b19ef394c1bd8bee23dfb90e801438ace53e19/code/cpp/monte_carlo_tree_search.hpp) 下载 NTE 模板并校验原始和修改后哈希，负回报下将选子节点的初始分数下界从 −1 调为负无穷。离线时可预放原始文件到 code/cpp/build/monte_carlo_tree_search.hpp。若使用原项目 CMake，先运行 `bash sgpd325/build.sh --headers-only`。原实验编译参数为 C++14、-O2、-DNDEBUG。generate 重新生成地图与初态，smoke 用 4 个短局检验 SGPD、NTE+、去策略引导及残差 MAPPO 对 LB 的实际运行，排除耗时字段。

## 3. 重新仿真

```bash
bash sgpd325/run.sh init
bash sgpd325/run.sh full local 100
bash sgpd325/run.sh full titan 56
bash sgpd325/run.sh lb local 100
bash sgpd325/run.sh lb titan 56
bash sgpd325/run.sh report
```

单机可顺序跑完，最后一个参数可根据可用核数调小。local 和 titan 是固定的任务分片名。双机各自编译并 init，分别运行对应的两条分片命令，全部结束后将 TITAN 的 `sgpd325/work/rerun/repro325/full325/` 下的 `titan.csv` 和 `lb50/titan.csv` 复制到主机同一相对位置，再在主机运行 report。新汇总位于该目录的 lb50/。同一分片仅启动一次，停止后重跑原命令可跳过已落盘的局。完全重跑前先移走 work/rerun。不同实验版本不要共用工作目录。

full.py 和 lb.py 是原始驱动。replay.py 在运行副本中替换原机器的根路径。第一批按组内序号模 5 分配，第二批原先动态分派，重放直接读取已结束的两份 queue。report/ 中的 queuegen、dispatch 和 throttle 仅保留历史调度逻辑，不需要运行。report 命令只在所有分片完成后使用。原表在 inputs/ 下，供汇总程序读取行号和旧值，仿真不读取旧指标。

## 4. 场景、模型与统计

- 使用 Example8 的 2 对 2 相互淘汰设置。地图种子 325，250 张重建地图，每图 2 至 6 个边长 2 的静态方形障碍，中心位于 [-8,8]²，中心间无穷范数大于 2.2。共用 1,000 个初态，追逃最小初距大于 4，5 组种子各 200 局。j 对应地图 j%250，令 s=j%5、i=j//5，初态种子为 1000+s+10000i。追捕搜索种子为 580000+100s+i%100+10000×(i//100)，逃逸加 100000，NTE 仅剩一个存活个体时对应求解器再加 500000。
- 1 秒一步，最多 80 步，捕获半径 1，限速均为 1。MINCO 按 state_lims 读取追捕和逃逸加速度上限 1.2、1.0。初态公开，遮挡后保留末次可见状态。树内两队轮流行动，以团队均值选分支，外层同步执行。以冻结实现为准。
- inputs/l58 包含四个冻结的策略网络与原加载器需要的旧价值模型。启用价值引导时实际替换为 inputs/aware.pt，双方一致。SGPD 默认每队 1,000 次、深度 100、βπ=βv=0.5，后缀数字表示不同预算。Policy 关价值，Value 关策略，PO 直接执行策略，SO 与 LB 纯搜索，RM 使用 mappo_50k_v4.pt。NTE 和 NTE+ 共用策略与价值模型，按存活个体均分每队预算，NTE+ 对齐搜索参数。未另外训练原版 NTE。
- p/e 是追捕/逃逸方，j 为共享初态编号。steps、first 分别为总步数、首次捕获步数，未捕获时 first=0。captures 为捕获数，double 为双捕标志，invalid 标记终态无效。所有终止保留在分母，另列无效且双捕的局数。ms 是每局追捕决策毫秒总和，平均耗时取总毫秒除以总步数，不含环境推进。pu_sim/ev_sim 为当局双方累计模拟次数。分机详情见 Excel。
- results/paired.md 为第一批按地图配对的统计，matched.md 仅是与更早缩样的辅助比较，旧缩样未计入这 40,000 局。

## 5. 可选的价值网络重训

仿真直接使用冻结权重。此处只重训新价值网络，四个原策略和残差 MAPPO 使用已保存的检查点。训练目录保留原超参数、选模记录与 216 个分片的校验值，约 1.3 GiB 可再生的训练中间数组未放入 Git。采集默认用 76 个进程，训练用 6 个 CPU 线程。

```bash
bash sgpd325/run.sh train-init
(
  export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
  cd sgpd325/work/train-init/repro325/full325/training
  python collect.py
  sha256sum -c --quiet ../../../../../training/sample.sha256
  python fit_titan.py aware
  sha256sum aware.pt ../aware.pt
)
```

冻结 L58 策略，生成 6,912 张训练相关地图，每次以追捕为根做 512 次仅策略引导搜索。非终止叶记录随机 rollout 的四维回报。按地图切分，训练、验证、测试分别为 2,744,975、170,532、170,766 条。72→64→48→4，ReLU，个体 MSE 与团队均值 MSE 之和，AdamW，批量 8192，学习率 0.003 余弦退火到 0.0002，种子 314，14 个 epoch 中验证集选择第 13 个。不同 CPU 和 PyTorch 构建重训可能有数值差异。重训练产物写到 work 下，不替换归档模型。

归档校验时，主机按原训练分片重训也选中第 13 个 epoch，测试个体 RMSE 为 0.23766，原模型为 0.23774。两份权重哈希不同。复跑论文评测请使用 inputs/aware.pt。
