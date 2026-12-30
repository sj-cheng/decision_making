# E85 采集加速试验

2026-12-21 在 Titan 独立进程运行性能试验，试验文件与正式数据隔离。下列结果来自同一台繁忙服务器，无法据此推算 56 个并行环境的整批吞吐量。

## 实测

三场完整短局交替执行原版 R、优化 CPU 版 C、混合 GPU 版 G。单位为墙钟秒，均在启动计时前预热，搜索次数、规划器、捕获判定与传感器均沿用 E85。

| 训练局编号（省略 e85u10000_） | 决策周期 | R | C | G | GPU 每次平均轨迹数 |
|---|---:|---:|---:|---:|---:|
| 213_s09 | 5 | 15.373 | 10.349 | 9.412 | 10.27 |
| 08_s07 | 6 | 28.085 | 15.294 | 16.779 | 13.21 |
| 65_s07 | 7 | 8.872 | 4.369 | 5.612 | 12.68 |

三局的历史观测、候选及选择、双方运动轨迹、捕获事件和通信年龄逐项相同。短局用于快速检查，不能代表所有场景。另在 174_s02（41 周期）上比较训练文件，R 耗时 186.66 秒，C 耗时 103.31 秒，G 耗时 108.56 秒，三者与历史记录的 h、mask、y、enemy、captures、first、double 七个数组逐个核对了类型、形状和原始字节。271_s07（80 周期）C 用时 232.44 秒，七个数组也逐字节一致。对照的是解压后的数据内容。

只测五次多项式采样与碰撞判定时，CPU 为 Numba 编译的批处理循环，GPU 已包含系数传入、全路径回传和同步，地图和采样基已常驻显存，使用固定页内存。时间为微秒每批。

| 批大小 | CPU | GPU |
|---:|---:|---:|
| 1 | 27 | 205 |
| 24 | 512 | 194 |
| 128 | 2720 | 242 |
| 1024 | 21499 | 1210 |

4096 条真实输入的轨迹数值逐位一致，碰撞与越界判断均一致，拒绝 288 条。另通过 10 个边界用例。独立审计中对 5801 次轨迹请求检查 CPU 优化结果，其中 1174 次命中缓存。

## 复跑

E 组的训练入口为 [e85_rl.py](e85_rl.py)。

在 Titan 的 decision-making 环境、code/legacy_runs 目录执行。使用 CUDA 13.4、TITAN RTX。每次只运行一个独立脚本，避免在线程中共享临时替换的 Python 函数。使用默认启用断言的 Python。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0 DM_SIM_SCRATCH=/dev/shm
tmp=$(mktemp -d)
/usr/local/cuda/bin/nvcc -arch=sm_75 -O3 --fmad=false --prec-div=true -shared -Xcompiler -fPIC e85_sample.cu -o "$tmp/sample.so"
python -u e85_gpu_check.py train "$tmp/sample.so"
python -u e85_gpu_play.py train "$tmp/sample.so" e85u10000_213_s09 RCG
python -u e85_gpu_play.py train "$tmp/sample.so" e85u10000_08_s07 GRC
python -u e85_gpu_play.py train "$tmp/sample.so" e85u10000_65_s07 CGR
python -u e85_gpu_play.py train "$tmp/sample.so" e85u10000_174_s02 G
python -u e85_gpu_play.py train "$tmp/sample.so" e85u10000_271_s07 C
```

命令中的 train 仅用于加载 Titan 已有 CUDA 包。单字母模式在临时目录重建训练文件并核对历史数据。三字母模式按给定顺序分别重放同一局、核对决策及轨迹。C 仅替换逃跑者内部轨迹计算，缓存精确重复的请求，预计算时间基、编译系数和采样循环与线段检测。G 沿用 CPU 连续极值求解、巡航和树搜索，仅批处理同一节点的普通候选。GPU 仅用于独立测试，未参与正式样本写入。


## 正式切换记录

2026-12-21 14:50（北京时间）两机分队列切到 C。已有训练样本与检查点沿用，未落盘的局按原种子重算。主机 E85-D、E85-E、E85-eval、E85-live、E84-A 及 Titan E85-A 通过 e85_run.sh 启用 E85_FAST_CPU=1。启动时先在该机比较原版与新版计算，再派发仿真。日志目录下 cpu-switch.log 和各队列的 fast CPU enabled 记录标记了切换时间。不要合并两段机器负载不同的墙钟耗时来报告部署性能。GPU 训练和模型传输沿用原队列。

两机都可在仓库根目录用 `bash experiments/E085/e85_resume.sh` 补启动缺失队列。Titan 统一使用 56 个进程处理一个采集清单，不再另起补采脚本。需要回退时对新启动的仿真使用 `E85_FAST_CPU=0 bash experiments/E085/e85_run.sh ...`，不会改动已有进程。
