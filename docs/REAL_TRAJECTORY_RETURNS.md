# 真实轨迹回报验收（2026-12-06）

目的：BC推理/结算账目已通过后，检查未来训练信号归属，不重采样、不更新网络。上一关确认“整局各席赚赔多少”，本关确认“某席一次决策之后，属于该席的后续支付有没有进入其目标”。

新增文件：C:/Users/25153/Documents/ChatGPT/mahjax/scripts/check_bc_returns.py → ~/mahjong-zero/training/scripts/check_bc_returns.py；C:/Users/25153/Documents/ChatGPT/mahjax/tests/test_bc_returns.py → ~/mahjong-zero/training/tests/test_bc_returns.py。前者读取已通过check_bc_artifacts的两局日志，以单独未来求和oracle验证lambda=1，并可逐字段比较JAX。后者5项合成测试含非行动席支付、途中支付与未来回报区分、错误目标被拒绝。运行依赖此前已上传的check_bc_artifacts.py、NumPy/JAX GAE，非全量自含包。

本地66项51通过15跳过；未本地运行设备对照。增量包work/deploy/bc-returns-check-20261206.zip，SHA256 b2743bedf52fe660f630b33d17c6ec50b86ef713fe375eaaaea4fc5d82ee1ac7。包内仅两个新增文件和LF checksum；hash/zip完整性通过。

人工解释：gamma=1、lambda=1时，零价值基线下优势等于该席从这步开始的未来净支付/1000。不是整局收益机械复制给该席全部动作：若之前已扣1000立直成本，之后动作的未来回报不再包含过去成本。lambda=.95时目标一般不等于完整MC，必须比较其预定义GAE实现。人工非零baseline仅是测试信号，不是成熟critic。

GPU仍可用时：上传至~/mahjong-zero，校验/解压补丁；CPU运行test_bc_returns应5项OK；从training/bc-last-obsfix-run.txt找回成功BC_RUN_NAME，先cat对应summary确认确实137决策、两局非零支付；运行python scripts/check_bc_returns.py "runs/$BC_RUN_NAME" --output "runs/returns-$SLURM_JOB_ID-$(date +%Y%m%d-%H%M%S)" --jax。只在计算节点使用--jax。输出不允许覆盖旧目录。没有GPU时可先去掉--jax得到CPU oracle证据，但summary.jax_checked=false，不能当设备对照通过。

验收：REAL_TRAJECTORY_RETURNS_PASS、summary.jax_checked=true、两局137决策，lambda1/.95×zero/synthetic四种组合的五字段均匹配；nonactor_payment_events>0。CSV的future_own_points为当前记录起到终局本席奖励之和，zero_value_mc_advantage为该数/1000；单位必须分清。检查首/末记录，挑一个非行动席支付，从该席较早决策向后求和。不同局不混合，未丢弃途中支付。

局限：仅完整局、无padding日志后处理；不含观测保存/collector、value训练、分块padding、更新或强度评测。JAX/NumPy对照共用算法合同，独立求和仅lambda=1；不将lambda=.95匹配声明为完全独立数学证明。通过后进入完整局collector合同与padding实现，不直接启动长RL。
