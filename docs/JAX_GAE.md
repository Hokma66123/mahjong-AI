# JAX GAE 验证

## 文件作用

- `mahjong_zero/jax_advantages.py`：新增设备端按座位 GAE，使用 JAX lax.scan；训练器以后用它把轨迹转成策略优势与价值回归目标。不是 ACH 学习器，也不更新任何模型。
- `tests/test_jax_advantages.py`：新增 3 项测试，逐项比较 NumPy 参考版与 JIT 执行结果；随机组覆盖 gamma=0/0.9/1、lambda=0/0.5/1、单步/多桌/2或4名玩家、终局与截断重合等。比较全部五种输出，而不只比较平均值。
- `scripts/verify_gae.slurm`：独立 GPU 作业，只运行 JAX 数学测试，避免重复编译麻将环境。复用已有 conda 环境，不安装任何依赖。

## 数据契约

输入沿用 advantages.decision_gae，time-major 的 T/B/P；奖励与价值单位须一致。gamma 按环境动作、lambda 按同座位决策应用。所有结果采用 float32，durations 为 int32。

如果显式传入 truncated，必须同时传形状 (T,B,P) 的 truncation_values，即使标记全为 false。真正终局优先于截断。无显式截断时不需要该数组。

设备函数只做静态形状和类型检查。调用方必须确保有限值、座位索引合法、gamma/lambda 在 [0,1]，并保证 bootstrap 是各座位合法信息的价值预测。不要把当前玩家的单个标量复制给四名玩家。

## 超算同步

本地根目录：`C:/Users/25153/Documents/ChatGPT/mahjax/`
远端根目录：`~/mahjong-zero/training/`

只新增以下三个同相对路径文件：

1. mahjong_zero/jax_advantages.py
2. tests/test_jax_advantages.py
3. scripts/verify_gae.slurm

原 NumPy 参考文件与现有环境均不变。文档不影响运行，无需上传超算。

```bash
cd ~/mahjong-zero/training
ls -l mahjong_zero/jax_advantages.py tests/test_jax_advantages.py scripts/verify_gae.slurm
sbatch scripts/verify_gae.slurm
```

获得 JOB_ID 后：

```bash
squeue -j JOB_ID
# 结束后：
cat gae-check-JOB_ID.log
cat gae-check-JOB_ID.err
sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed
```

## 验收与限制

预期本作业只运行 3 项测试（不是 42 项），全部 OK、无跳过；日志包含 GAE_EQUIVALENCE_OK: 27 randomized cases，sacct 为 COMPLETED 0:0。

通过只能说明本次测试输入上 JAX 与 NumPy 实现一致，不证明 PPO/ACH 更新正确或模型变强。公式正确性还有之前的手算与 Monte Carlo 测试支持，但仍不等于理论收敛证明。

本地无 JAX/MahJax，因此开发时仅运行了未依赖这些包的 CPU 测试。GPU 对照待用户回传日志。
