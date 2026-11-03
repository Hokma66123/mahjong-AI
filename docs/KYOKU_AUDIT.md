# 单局净得点适配与奖励对账

本模块实施主实验约定：独立小局、局初等分且供托/本场为零、净持分变化为效用、流局不退还或分配未结算立直棒。不是半庄任务，也不添加 Fan Backward 奖励。

## 接口

`mahjong_zero.kyoku.make_single_kyoku_env()` 延迟导入 MahJax 并配置有赤四麻 `single`、`dict`、无顺位奖励。

`SingleKyokuAudit` 是单桌 CPU 审核器，不是 GPU 训练循环。状态传入时会同步到主机，后续 JAX 实现需另外做等价性检查。

```python
import jax
from mahjong_zero.kyoku import make_single_kyoku_env, SingleKyokuAudit

env = make_single_kyoku_env()
state = env.init(jax.random.PRNGKey(0))
audit = SingleKyokuAudit.from_state(state)
# 每次真实 env.step 后、任何 reset 前：
# result = audit.append_state(next_state)
# result 为 None 表示继续；否则是本场终局摘要，再创建新环境状态与审核器。
```

MahJax 输入持分/奖励是百点单位。审核器输出实际点数，不做训练归一化。每步检查：

1. 即时奖励 = 新持分 − 上一步持分。
2. 累计奖励 = 当前持分 − 初始持分。
3. 四人持分增量之和 + 1000 × 当前供托根数 = 0。
4. 状态步数连续；不重复记步，不接受提前 reset 状态。

不满足时抛出异常且不修改记账。非法动作导致的惩罚不属于真实点数结算，会被对账拒绝；不能吞掉错误继续训练。外部截断不冒充完整小局。供托以每根 1000 点计，不能直接将根数与百点奖励相加。

当前工厂明确使用环境默认初始条件；审核器检查等分、零供托、零本场和新 episode 步数。场风/座位覆盖需要后续评测配置，不由本模块决定。

## 本地手算测试

```bash
python -m unittest discover -s tests -v
```

手算案例包含立直后流局、自摸、荣和、双响分步结算、特殊流局的假定结算数据及错误输入。这些只测试本项目对账模块，不证明真实环境按该场景正确运行。

## 真实环境集成测试（需显式启用）

要求与超算已安装环境一致：JAX 0.6.2、MahJax 0.1.6，MahJax 源码固定为 `773e9efaf8f6c3fad5ada1b98b567e28e3cfedee`。

两种测试：

- 人工设置状态后调用环境内部 `_accept_riichi`、`_abortive_draw_normal`，核查立直 −1000 和一人听牌流局；这是隔离规则函数的构造测试，**不是合法完整牌谱重放**。
- 4 个种子的真实随机合法单局，从 `env.init` 运行到终止，每一步对账；不保证随机样本覆盖和牌、立直或双响。

双响、特殊流局、自摸/荣和的受控完整牌谱回放仍待补充。本地缺少 JAX/MahJax 时集成测试默认跳过；启用后缺少依赖应报错，不能静默跳过。

将本训练仓库同步至超算独立目录后，在其根目录执行：

```bash
sbatch scripts/verify_kyoku.slurm
```

脚本复用已验证的个人 conda 环境并强制 CUDA 后端；不安装依赖、不升级 MahJax。脚本路径中的 `~/mahjong-zero/envs/mahjax` 是目前已有环境。若账户/分区变化，需按平台配置调整。

也可在明确分配的 CPU 资源内运行：

```bash
MAHJONG_RUN_INTEGRATION=1 JAX_PLATFORMS=cpu python -m unittest discover -s tests -p 'test_mahjax_integration.py' -v
```

禁止把耗时的环境编译和随机对局直接放在超算登录节点运行。

## 发布前验收

本地单元测试通过不等于真实 GPU 集成通过。只有超算日志显示集成测试通过后，才能报告“真实单局奖励对账已验证”。保留作业日志、源码版本及依赖版本；不要提交个人账号/敏感路径或完整聊天记录。


## 验证进展（2026-11-03）

用户回传作业 3120601 日志显示：原有 31 项测试全部通过（包含 2 项环境集成，49.716 秒），JAX 0.6.2 / MahJax 0.1.6 / RTX 3090。随机种子 0/1/2/3 分别走了 89/87/93/86 步，全部净得点为零、供托为零。因此不能用该随机样本声称覆盖了和牌或立直。

现新增 4 项环境集成测试，尚未执行：荣和、自摸、双响，以及三家和回滚。它们通过人工构造缓存番符、掩码来触发公开 env.step 的结算，不验证手牌合法性或番符识别。

**特殊流局边界限制**：固定版 `_special_next_round` 在 KYUUSHU 分支重新发牌。`single` 并不自动保证特殊流局立即终止。三家和测试仅验证回滚和供托恢复，明确要求此时尚未终局；不是说我们的独立小局适配已经完整。后续需在环境适配层区分“拒绝先前荣和支付后的特殊流局”与“正常新开局”，并禁止把它默默混为同一训练 episode。

上传更新后的 `tests/test_mahjax_integration.py` 后，在训练仓库根目录重新执行 `sbatch scripts/verify_kyoku.slurm`。预期发现 35 项测试；集成成功仍不足以关闭上述特殊流局边界任务。


### 作业 3120783：测试夹具类型错误（已修复，待重跑）

35 项中 4 项新增结算测试在 JAX 分支类型检查时报错，尚未进入结算断言。原因是测试构造把 `round_state.next_deck_ix` 从环境原生 int32 改成 int8，导致 `lax.switch` 各分支输出类型不一致。旧的两项环境测试仍通过。

修复仅涉及测试文件：使用 `full_like` 保留原始字段类型，并在构造完毕后比较全部状态叶子的形状/类型。没有修改 MahJax 或收益定义。修复后本地只能验证非环境测试；环境测试仍需重跑，不能宣称这四个场景已通过。


## 作业 3120783：夹具类型错误与修复

用户回传日志：35 项中 31 项通过、4 项错误，耗时 88.997 秒。4 项新增构造结算测试均在进入结算之前失败：夹具把 `round_state.next_deck_ix` 改成 int8，环境重新发牌分支返回 int32，违反 JAX lax.switch 各分支输出形状／类型必须一致的约束。此日志不是计分实现错误的证据。

当前修复使用 `jnp.full_like(state.round_state.next_deck_ix, 60)` 保留原类型，且在夹具完成后逐叶比较整个状态的形状与 dtype，提前拦截同类错误。无须修改超算 MahJax 源码或安装依赖。

本次远端验证只需覆盖测试文件：

| 本地文件 | 超算目标文件 |
|---|---|
| `C:/Users/25153/Documents/ChatGPT/mahjax/tests/test_mahjax_integration.py` | `~/mahjong-zero/training/tests/test_mahjax_integration.py` |

随后执行：

```bash
cd ~/mahjong-zero/training
# 此查询只检查文件内容，不在登录节点运行环境测试。
grep -n 'full_like\|original_signature' tests/test_mahjax_integration.py
sbatch scripts/verify_kyoku.slurm
```

记录新作业编号，在 training 目录使用 `squeue -j JOB_ID` 查询；结束后执行：

```bash
cat kyoku-audit-JOB_ID.log
cat kyoku-audit-JOB_ID.err
sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed
```

把 JOB_ID 替换成实际编号。预期 35 项全部 OK、无跳过、作业 COMPLETED 0:0；本地无 JAX；四项修复后的 GPU 测试已由下述远端日志确认通过。


## 修复后 GPU 验证结果：3120801

2026-11-03 用户回传日志：`Ran 35 tests in 165.204s`、`OK`，没有 skip；sacct 显示 COMPLETED 0:0，作业用时 00:02:55。四项新增结算测试全部通过，XLA 自动调优警告未阻止执行。

本次验证结束，不需要重复提交相同作业。上述特殊流局 episode 边界限制仍然存在，三家和测试的通过仅确认回滚结算正确，不代表特殊流局已被适配成真正终局。


## 特殊流局终止适配（实现完成，GPU 验证待执行）

新增 `mahjong_zero/single_kyoku_env.py`，工厂默认返回适配器；`adapt_special_draws=False` 可用于原环境对照。适配器不修改 MahJax 源码，不退款、不分配供托，也不自动重置。

- 主动选择合法 KYUUSHU：在环境发下一副牌之前终止，保留牌山、持分、供托与本场；清空旧一步奖励，行动步数只增加一次。
- 环境结算后仅允许 KYUUSHU（强制特殊流局）：当步终止，保留结算奖励，尤其三家和撤销先前支付的负奖励。
- 正常和牌走原环境路径；已经终局的状态不再行动或重复支付奖励。
- 依赖固定版本的动作掩码约定。仅“有 KYUUSHU 可选”不等于流局；必须玩家选择或环境仅允许这一动作。

新增 3 项 JIT 环境测试：主动流局保持状态且终局调用不重复支付、三家和回滚在当步终止并完成收益对账、普通荣和与原环境逐叶一致。真实随机对局改用适配器。当前本地 29 项通过、9 项 GPU 集成未执行，合计 38 项。不能将已通过的旧 35 项自动视为新适配器通过；四风连打、四杠与四家立直的完整事件链覆盖仍待补充。

本次全部运行必需文件：

| 本地（根目录 C:/Users/25153/Documents/ChatGPT/mahjax/） | 超算（根目录 ~/mahjong-zero/training/） |
|---|---|
| mahjong_zero/kyoku.py | mahjong_zero/kyoku.py |
| mahjong_zero/single_kyoku_env.py（新增） | mahjong_zero/single_kyoku_env.py |
| tests/test_mahjax_integration.py | tests/test_mahjax_integration.py |

文档本身只需用于 GitHub 进度同步，不影响超算运行；Slurm 脚本未修改。


## 作业 3120826：适配器复测与回滚断言修正

用户回传日志显示 38 项中 37 项通过、1 项断言失败，作业 FAILED 1:0。主动 KYUUSHU 保持状态测试、正常荣和逐叶一致性通过；三家和适配的终局判定、累计净得点 [0,0,0,-1000] 及逐步对账也已通过，但之后的回滚奖励断言错误地期待放铳者收回 17000 点。正确值为 16000 点：退回两次 8000 的支付；先前赢家多领的 1000 点退回桌面供托，而非退给立直者。

修正仅涉及测试，不修改适配器或环境计分。增加独立的 CPU 手算序列测试来核对完整立直、两次支付、三家和撤销及供托恢复。当前 30 项 CPU 测试通过，9 项环境测试待复测，合计 39 项；不能提前宣称全部通过。

本次需覆盖：`tests/test_mahjax_integration.py` 与 `tests/test_kyoku.py`。其余运行文件沿用上次已上传版本。超算命令仍为在 training 根目录执行 `sbatch scripts/verify_kyoku.slurm`。
