# 2026-12-06 验收汇总

研究目标：在相同 BC 初始化、任务和预算下比较 ACH/PPO 的独立单局期望净得点。当前没有学习更新或棋力结论。

## 已通过（用户回传的 GPU 证据）
1. BC：固定 TanyaoDojo commit 0ea35103c7cb2a17e8775b582488e13a666b4bcb；权重 SHA256 b94b6768f6dbcc0b92a23faa1173b70936fc5db1413312c0488e293c5d86d512。MahJax commit 773e9efaf8f6c3fad5ada1b98b567e28e3cfedee。当前手牌向听兼容层和 JIT 初始化修复；137 次决策覆盖四席，观测/logits/probabilities 同源差分误差为 0。
2. 真实轨迹收益：62/75 步两局，净得点 [-4000,-5000,-4000,13000] / [8700,-1000,0,-7700]，残棒均 0。lambda=1 用独立未来支付求和核对；lambda=.95 用 NumPy/JAX 对照。零/人工基线不是训练 critic。最大 target 误差 2.6815117148970558e-6（1000 点单位）。REAL_TRAJECTORY_RETURNS_PASS，退出 0。
3. padding：作业 3300129，COMPLETED 0:0，19 秒，RTX3090。5 项通过，9 固定+12随机组合；原 GAE 3 项通过，27随机组合；真实两局回归通过。PADDING_ACCEPTANCE_ALL_PASS。

## 重跑入口（需事先配置环境、固定上游和权重）
在项目根目录：
```
python -m unittest discover -s tests -v
```
默认设备测试跳过，不能计作通过。
已分配 GPU 且激活环境后：
```
MAHJONG_RUN_PADDING_TESTS=1 python -m unittest discover -s tests -p test_cohort_returns.py -v
MAHJONG_RUN_JAX_TESTS=1 python -m unittest discover -s tests -p test_jax_advantages.py -v
python scripts/check_bc_returns.py runs/已有BC运行目录 --output runs/新的收益检查目录 --jax
```
BC 全流程见 scripts/verify_bc.slurm、docs/BC_INFERENCE.md 和 docs/BC_OBSERVATION_FIX.md。新输出目录不可与旧结果重名。GPU 代码不可在 HPC 登录节点执行。

## 本次提交内容与限制
上传 BC 推理与兼容层、固定版源文件及许可证、收益核验器、padding GAE 和对应测试。不上传模型权重、运行原始日志、私人 HTML、临时压缩包、未验收的 collector。
同源差分不是独立特征/规则验证；两局不是统计棋力评估。尚未验证完整 collector、训练 critic、loss/梯度、PPO 更新、ACH 或训练稳定性。
下一步先验收实时完整小局采样器，再接独立 V critic、masked loss 和单次更新。人工检查需同时核对动作合法、行动前观测、四席支付、终局边界、padding 和版本。
