# plan.md：基于 TanyaoDojo 的四人单局 ACH / PPO 自博弈实施计划

> 编制日期：2026-11-03。  
> 实施基座：TanyaoDojo，固定提交 `0ea35103c7cb2a17e8775b582488e13a666b4bcb`。  
> 共同初始化：`bc_v2_g186.pkl`，v2 观测、`LeanACNet(channels=256, blocks=10)`。  
> 研究依据：[suggest.md](suggest.md)。最新范围按用户决定：可以直接以上游为基础，现有小型仓库作为可选的正确性参考。  
> 本文交付的是源码审查与实施计划；“拟新增”模块、CLI、实验结果均尚未实现或运行。

## 执行结论

**建议 fork TanyaoDojo，在其 `jax_rl/` 下增加独立的 `phase1/` 训练模块，复用 v2 观测和 BC 网络，建立 PPO、ACH 共用的单局采样、四席回报和评测流程。**

不用重新训练人类数据 BC，也不需要从空白搭网络。但不能把现有 `ppo_qcritic.py` 的 PPO loss 直接替换成 ACH 后开始大规模训练：当前源码存在终局边界、短 rollout 尾部价值、局中对手切换等需要先处理的问题；该脚本还默认包含半庄、顺位奖励、特权 Q critic 和 BC 锚定，混入这些条件会改变我们要检验的问题。源码依据见 [第2节](#audit)。

第一张有意义的结果表是：**同一个 BC0 出发，冻结 BC0、PPO 四席自博弈、ACH 四席自博弈，在相同独立单局、相同冻结对手和配对牌山上，每局净得点及其置信区间分别是多少。** 强模型固定对手组随后接入，作为第二条实验轴。

首版明确采用：

- 四人日麻，含赤牌；一局结束就是 episode 结束。
- 原始净得点目标；`gamma=1`；训练和主要评测采用相同奖励合同。
- 四席当前共享策略，各自优化本席收益；一批采样期间固定行为策略版本。
- 完整单局采样，长局跨内部 chunk 继续；不以补零方式假装长局已经结束。
- actor 使用合法 v2 观测；独立的普通可见信息 V critic。
- PPO 与 ACH 共用环境、模型、critic 初态、轨迹格式、采样协议、回报和评测口径；正式训练由各自行为策略生成轨迹。
- 第一轮关闭历史池、GRP shaping、永久 BC magnet、特权 Q critic；需要时各自做独立消融。

---

## 目录

1. [范围、资产与本次验证边界](#scope)
2. [逐文件复用判断与必须处理的问题](#audit)
3. [目标目录、接口与依赖顺序](#architecture)
4. [按步骤执行的工作包](#workpackages)
5. [四人轨迹、奖励与优势的具体合同](#contracts)
6. [ACH / PPO 学习器实现要求](#learners)
7. [实验矩阵、预算与结果判定](#experiments)
8. [配置、命令、产物与恢复协议](#operations)
9. [完成标准与后续路线](#acceptance)
10. [源码与资料索引](#sources)

<a id="scope"></a>

## 1. 范围、资产与本次验证边界

### 1.1 已确定的目标与本计划的默认值

| 项目 | 第一阶段约定 | 理由或边界 |
| --- | --- | --- |
| Episode | 独立完整单局 | 不训练半庄顺位决策 |
| 初始持分 | 建议四席各 25,000 点 | 四席相同，便于奖励核验 |
| 初始本场、供托 | 都为 0 | 不引入前局结转价值 |
| 初始场风 | 首版固定东场，局序 0；庄家均衡 | 这是拟定任务分布，写入配置；扩展南场另记版本 |
| 庄家与座位 | 训练均衡抽样；评测候选轮换四席 | 庄家改变时须一致重建手牌、摸牌和风位，不能只改一个字段 |
| 原始效用 | 单局结算后、自动重置前，各席原始持分减局初持分 | 不包含顺位点、马点或终场残棒再分配 |
| 流局残棒 | 已接受立直成本保留；残棒不退、不重分、不带入下一独立局 | 继承上传仓库 `docs/PROGRESS.md` 的具体方案；不估计续局供托价值 |
| 日志单位 | 点 | Mahjax 候选版本中百点单位要显式换算 |
| 学习器单位 | 建议原始点数除以固定 `C=1000` | 仅在学习器入口缩放一次；与上游 `MAX_REWARD=320` 区分 |
| 折扣 | `gamma=1` | 不因行动距离偏好提前结算；`lambda` 是估计器参数 |
| 初始化 | `bc_v2_g186.pkl` | 不再把 scratch 与小 BC 当作未决主线 |
| 主要训练模式 S | 四席都是当前策略 | 同参数，不同合法信息和行动随机性；无三人联盟 |
| 解释训练模式 F | 一席 learner、三席冻结强模型 | learner 席位每局均衡；整局固定对手和席位 |
| 主要评测 | 单局平均净得点，候选对三个固定对手 | 半庄结果只能作为后续迁移指标，不能替代本阶段结论 |

残棒规则会影响相对于连续半庄的立直选择。这是本阶段明确定义的任务，而不是可以忽略的实现细节。[C3] [S0] 第5节

### 1.2 资产版本与可获取状态

| 资产 | 已核验信息 | 实施动作 |
| --- | --- | --- |
| TanyaoDojo | 本次取得的默认分支为 `master`；源码 HEAD 为 `0ea35103c7cb2a17e8775b582488e13a666b4bcb` | 从该提交建立自己的实验分支；保留上游历史 |
| BC 权重 | HF 模型仓库 revision `67fbc93eb93fbdda5abd2b847bc22073ce7ec59c`；文件 `bc_v2_g186.pkl` | 下载真实权重，核验 hash，再加载 |
| BC 网络 | `LeanACNet(256,10)`；输入 `(34,36)` 平面与 `(32,)` 标量；87 个动作 logits | 不使用脚本默认 `128×6`，不使用旧 lean 观测 |
| Mahjax | 上传进度记录候选提交 `773e9efaf8f6c3fad5ada1b98b567e28e3cfedee`；已静态查读其 red 环境源码 | 优先作为兼容性试验候选；通过规则与 v2 观测验证后才能锁为训练版本 |
| 另一 Mahjax 版本 | `suggest.md` 引用 `0a08b74775b0d3c507ec313c32eeb7f802ac26d1` | 仅作源码对照，不能与上一版本的行为混用 |
| 强对手候选 | 公开 HF Space `Twu31/TanyaoDojo-decisions` 中有 `model.pth`，项目标识为 tpt408k | 已核验公开文件元数据；尚未下载或加载验证 |
| ACH 参考 | `Liuweiming/ACH_poker` 的 `2f8613f73749117ee2156aa549773e2fbffca98e` | 本次实际读取该版本 loss；不搬迁 TensorFlow/OpenSpiel 训练框架 |
| 上传的小型仓库 | Git HEAD `4861911054d07688e5bee372b628d8c2c631649e` | 仅移植有用的 NumPy 记账、GAE 和测试；不是新的训练主框架 |

BC 文件预计大小为 **25,015,327 字节**，发布方 LFS SHA256：

```text
b94b6768f6dbcc0b92a23faa1173b70936fc5db1413312c0488e293c5d86d512
```

强对手候选的 Space revision 为 `04acc64954837ec5364021ec0fe38b0d063fe297`；`model.pth` 预计 **43,698,835 字节**，发布方 LFS SHA256：

```text
3f469bdb08d19b9d1783d66003ed51a171d950295c6299ee9b79f6fd97997a3c
```

这些是公开元数据与 LFS 指针，不代表本次已经下载模型并成功推理。固定下载链接见 [S9]、[S10]。

**关于“最终版强模型”的更新：**HF 的模型仓库没有收录这份较强 Mortal 路线权重，但公开 Space 中有可获取的候选。因此不能再笼统写成“强权重未公开”。同时，`model.pth` 属于 PyTorch/Mortal 模型，不能与 BC-v2 的 Flax 参数直接堆叠成一个 JAX 对手池。权重可获取、合法输入可转换、能批量对战，是三个分别需要验收的阶段。[S8] [S10] [S13]

### 1.3 本次实际做过什么

已完成：

1. 解包并阅读本轮上传的 `mahjong-AI.zip`，核查现有 `suggest.md`、旧 `plan.md` 和 CPU 代码。
2. 上传仓库的 **16 项 unittest 全部通过**，运行环境为 Python 3.12.14、NumPy 2.3.5。
3. 对上传代码的状态恢复做了窄范围反例检查，确认 `uint64` 超界计数器和复数收益可被错误接受。
4. 获取并静态审查固定提交的 TanyaoDojo 源码，包含观测、网络、BC、四种 PPO 入口、奖励、评测及启动脚本。
5. 读取固定 ACH 参考 loss，以及 Mahjax 候选版本的关键单局结算路径。
6. 核对公开 BC 与强对手候选的版本、文件元数据。

没有完成，也不据此作成功声明：

- 本次环境未安装 JAX、Flax、Optax、Mahjax；没有执行 TanyaoDojo 的 GPU 训练。
- 没有加载 BC 大文件、验证实际推理、跑真实单局对账或测量新的强度。
- 远端 RTX 3090 / A800 的 smoke 记录来自上传文档；对应脚本和完整日志不在上传项目中，不能当成本次复现。
- 审查对象是上传压缩包，不是直接访问用户 Mac 路径；本文也没有修改 Mac 上的目录。

<a id="audit"></a>

## 2. 逐文件复用判断与必须处理的问题

### 2.1 TanyaoDojo：哪些可以使用

下列路径相对于 TanyaoDojo 仓库根目录。所有源码判断限于固定提交 [S1]。

| 文件 / 入口 | 复用级别 | 具体实施方式 |
| --- | --- | --- |
| `jax_rl/obs_lean.py::observe_lean` | 作为 v2 的基础复用 | 保留特征定义；核对候选 Mahjax 的手牌、河、副露、向听与摸牌字段语义 |
| `jax_rl/obs_v2.py::observe_v2` | 核心复用 | 第一版保持 36 平面、32 标量；补差分验证，不在算法比较时同时改特征 |
| `jax_rl/net_lean.py::LeanACNet` | 核心复用 | 用 `256×10` 加载 BC；保留原参数树，取 raw logits；忽略原附带 value 输出 |
| `jax_rl/net_lean.py::LeanCriticNet` | 可直接实例化复用结构 | 尽管注释提到 oracle，代码并未固定特权输入；以合法 v2 输入初始化独立 V critic |
| `jax_rl/bc_stream.py` | 复用权重加载和输入编码约定 | 不重跑 BC；核对 pkl 是供 `net.apply` 使用的完整 Flax variables 字典 |
| `jax_rl/bc_lean.py` | 辅助参考 | 不能只因文件名含 BC 就选为 v2 的唯一权威入口 |
| `jax_rl/ppo_fast.py` | 复用批处理结构和 PPO 表达式思路 | `vmap` 环境、`lax.scan`、minibatch、JIT 同步可参考；GAE、边界、日志与 v2 路由需要新实现 |
| `jax_rl/ppo_league.py` | 复用对手路由思路 | 第一版 S 模式不启用历史池；F 模式固定整局分配，异构网络另建 adapter |
| `jax_rl/ppo_oracle.py`、`ppo_qcritic.py` | 复用 actor / critic 独立优化器组织方式 | 不继承其特权输入、Q backup、默认 half / placement / magnet；不要直接 import 顶层训练脚本作为库 |
| `jax_rl/data_bridge/` 的解析与回放工具 | 条件复用 | 用于规则和特征回放夹具；需要适配选定 Mahjax API，报告拒绝样本 |
| `jax_rl/mjai_bot/tracker.py`、`jax_engine.py` | 条件复用 | 可帮助建立独立观测参照和外部评测；现有主要推理走 argmax，采样模式需补 |
| `jax_rl/mjai_bot/test_tracker_diff.py` | 改造后复用 | 增加严格失败码、最少有效样本、全部 v2 字段和拒绝率 |
| `jax_rl/mjai_bot/group_ci.py` | 复用“按牌山组统计”的思想 | 不复用其半庄最终得分、残棒分配与顺位点输出作为单局指标 |
| `jax_rl/reward_placement.py` | 本阶段不接入 | 该模块目标是半庄顺位 / GRP shaping，与本阶段净得点目标不同 |
| `scripts/run_clean.sh` | 仅作启动参数资料 | 旧路径、旧权重名、half、shaped、GRP、magnet、league 需另写配置 |
| `scripts/run_selfplay.sh` | 不作为 JAX 入口 | 它属于 Mortal/PyTorch 路线，不能因名字叫 selfplay 就用于本主线 |
| `SETUP.md`、`cloud_setup.sh` | 作为依赖候选清单 | 在实际 GPU 上验证后生成自己的环境锁；脚本不是已经验证的跨版本安装保证 |
| `LICENSE`、`LICENSING.md` | 保留来源说明 | 核心训练与 mjai/Mortal 桥的目录许可不同，迁移时保留原声明 |

特别注意：`bc_stream.py` 中历史数据平面可能按 24 编码后在读盘时还原；**在线 `observe_v2` 已输出归一化浮点特征，不能再除一次 24**。[S2] [S3] [S4]

### 2.2 当前训练脚本中需要先处理的具体问题

以下是“当前源码行为”与“对本任务的影响”，不是对上游历史成绩的因果定论。

| 优先级 | 源码事实 | 本任务需要的修改 / 验收 |
| --- | --- | --- |
| P0 | `ppo_fast / ppo_league / ppo_oracle` 的 rollout 保存行动前的 `state.terminated \| truncated`；反向 GAE 直接把该条 `is_new_episode` 当成终局边界 | 新轨迹保存行动后的 `terminated`；按同席下一决策计算，终局严格切断。覆盖相邻两局反例 |
| P0 | `ppo_qcritic.calculate_gae` 使用 `done=is_new`，但 carry 又写回 `done`；初值为 False，递推从不消费 `t.is_new_episode` | 不能只相信“边界已修复”的注释；统一采用经过 oracle 验证的新 returns 模块 |
| P0 | 四种脚本的 GAE 没有显式 rollout 尾部四席 value 输入；初始化 `next_value=0`，即使尾样本被标 invalid，其 GAE 仍可能进入前面有效样本 | 首版完整单局；未来短 rollout 必须有正确的四席边界值，不能靠屏蔽末条样本代替 |
| P0 | `ppo_fast` 没有 v2 观测选项，默认网络也不匹配 g186 | 新 policy adapter 固定 v2、256×10，并检查参数树和输入语义 |
| P0 | Mahjax 候选 `773e9e` 开启特殊流局时，`KYUUSHU → _special_next_round` 直接重新发牌，可能绕过 single 终止检查 | WP01 在真实特殊流局结算处终止；保留立直成本和三家和 rollback，不丢弃这些牌山 |
| P0 | `ppo_qcritic` 的 `sample_assign` 每个外层训练块重做，环境状态跨块延续 | learner seat、对手 ID 和对手版本绑定 episode；只在新局重分配 |
| P1 | qcritic 的预热只是把 actor loss 乘零，仍执行 `tsa.apply_gradients`，actor 使用 AdamW | 预热和无 actor 样本批次直接跳过 actor optimizer；同时验证参数、动量、step counter 不变 |
| P1 | 现有 actor mask 没有把唯一合法动作明确排除 | actor mask 增加 `legal_count>1`；这些步骤的奖励仍留在回报链 |
| P1 | 当前自动重置路径让最终状态字段被新局状态替代 | 在 reset 之前保存原始结算；首版采样器由外层管理 reset |
| P1 | 保存函数主要写 actor / critic 参数，缺少 optimizer、RNG、采样进度等 | 区分“推理导出”与“可恢复 checkpoint”；首版实现批次边界恢复 |
| P1 | 全桌平均 reward、旧 `steps` 等指标不是外部实力或新有效决策数 | 另记有效 learner 决策、完成局、外部配对得点和 GPU 时间 |
| P1 | `test_tracker_diff.py` 可以在零样本时打印 ALL_MATCH；不因 mismatch 返回非零；v2 明细仍只打印旧 20/26 维 | 增加样本下限、36/32 全维统计、失败退出码和事件覆盖 |
| P1 | 默认评测是半庄顺位，`group_ci.final_scores` 包含终场残棒处理 | 新建单局净得点评测与逐局原始明细，不复用旧 summary 的指标名称 |
| P2 | upstream `.gitignore` 忽略整个 `docs/` | 本计划放根目录；若新增正式文档目录，调整忽略规则后检查实际入库文件 |

[S5] [S6] [S7] [S11] [S12]

**为什么短 rollout 的问题不能只靠“丢弃最后一条”解决：**设同一玩家在一个未结束片段中两次行动，`V=[10,20]`，奖励都为 0，片段尾的真实估计值为 20，`gamma=1, lambda=0.95`。带正确边界值时，第一条优势为 10、target 为 20；把尾值当 0 的递推会把第一条优势变成 −9、target 变成 1。即使最后一条不进 loss，前一条已经受影响。这是估计器边界问题，与 ACH 或 PPO 的选择无关。

### 2.3 上传的小型仓库如何保留价值

可以不把它作为主工程，但建议迁移三类文件作为 CPU 参考。

| 原文件 | 建议去向 / 处理 | 已验证和需要补充的范围 |
| --- | --- | --- |
| `mahjong_zero/accounting.py` | 可复制到 `jax_rl/phase1/reference/accounting.py` | 四席累计、清账、copy 语义可用；修复 `load_state_dict` 的 dtype / 范围验证 |
| `mahjong_zero/advantages.py` | 可复制到 `reference/advantages.py`，核心公式保持 | NumPy 的同席决策 GAE、终局、截断、边界定义可作为 JAX 真值对照 |
| `tests/test_accounting_advantages.py` | 迁移并保留全部回归用例 | 已有 16 项通过；新加有效步、λ<1 独立参照、真实环境测试 |
| `mahjong_zero/__init__.py` | 保持参考层轻量 | 不因为引入训练器而强制 CPU oracle 导入 JAX |
| `pyproject.toml` | 不覆盖 TanyaoDojo 工程布局 | NumPy-only 参考环境的约定可以保留；GPU 环境单独锁 |
| `README.md`、`docs/PROGRESS.md` | 提取有效合同与历史事实 | 标清哪些是远端自报、哪些本次复现；更新 BC 主线，不把缺失功能写成已有 |
| `suggest.md` | 放 fork 根目录作研究依据 | 本计划引用其理论和实验设计，不再复制整篇讨论 |
| 原 `plan.md` | 保留历史副本后以本文作为执行版 | 原版方向可取，但需要本次新增的上游事实、文件映射、接口、验收和步骤 |

`RewardLedger.load_state_dict` 的两个已复现问题：

- `uint64` 中大于 `int64` 上限的计数被接受，cast 后成为负数。
- 复数 returns 被接受，转为实数时丢失虚部。

迁移时先校验实数 dtype；计数必须为非负、可表示的整数；转换后复检。全部字段通过后再统一写回，测试失败时原状态不变。正常麻将奖励量级下的数值溢出不是首要风险。[C1] [C2]

**两个 CPU 模块均假设每条记录都是真实动作，没有 padding mask。**保持其清晰合同即可：JAX 对照测试按桌抽出真实事件再调用 CPU 参考；不要直接把 padded tensor 送进它们。

<a id="architecture"></a>

## 3. 目标目录、接口与依赖顺序

### 3.1 拟新增目录

保留上游文件，新增训练模块。下列文件都是拟交付项；可按同一职责合并小模块，不能合并掉它们的数据合同和测试。

```text
plan.md
suggest.md
configs/phase1/
  base.yaml
  smoke.yaml
  p_s.yaml
  a_s.yaml
  p_f.yaml
  a_f.yaml
jax_rl/phase1/
  __init__.py
  config.py
  assets.py
  upstream.py
  policy.py
  env_single.py
  opponents.py
  rollout.py
  returns.py
  losses.py
  evaluate.py
  train.py
  checkpoint.py
  cli.py
  reference/
    __init__.py
    accounting.py
    advantages.py
tests/phase1/
  test_reference.py
  test_env_single.py
  test_policy.py
  test_rollout_returns.py
  test_losses.py
  test_evaluate.py
  test_resume.py
scripts/phase1/
  smoke.slurm
  train.slurm
requirements/
  phase1-<validated-platform>.lock
```

运行输出统一进入 `runs/phase1/<run_id>/`。正式配置、源代码和小型可再分发夹具入库，大权重与完整轨迹按现有忽略规则保存在运行目录，不提交人类牌谱数据。

`upstream.py` 负责集中解决原文件 `from obs_lean import ...` 等路径约定，校验实际导入文件属于固定源码目录。避免到处改 `sys.path`，也避免 import 原训练脚本触发其顶层 CLI 解析、环境创建和全局参数。

### 3.2 模块接口

| 模块 | 核心拟定接口 | 关键约束 |
| --- | --- | --- |
| `assets.py` | `inspect_assets / verify_hashes / write_manifest` | 保存源码提交、权重 hash、网络规格和环境版本 |
| `env_single.py` | `reset_hand / step_hand / settlement_record` | 返回真实四席 reward；不在记录结算前自动 reset |
| `policy.py` | `encode / raw_logits / distribution / act / value` | raw logits 与 masked distribution 分开；actor 与 critic 参数独立 |
| `opponents.py` | `assign_episode / route_action` | 整局固定映射；S 四席当前策略，F 一席学习 |
| `rollout.py` | `collect_complete_hands` | 固定行为版本；显式 valid；长局继续、不丢弃 |
| `returns.py` | `decision_gae_jax` | 按本席决策连接；全席奖励累计；与 NumPy 各字段对照 |
| `losses.py` | `ppo_actor_loss / ach_actor_loss / value_loss` | 纯函数，显式 mask，target 和 behavior 概率停止梯度 |
| `evaluate.py` | `run_paired_eval / summarize_groups` | 输出逐局明细及组内配对差；原始点数 |
| `train.py` | `warmup / train / profile` | 共享训练环，算法通过配置选择 |
| `checkpoint.py` | `save_training / restore_training / export_actor` | 推理导出与完整恢复文件分开 |
| `cli.py` | 统一子命令 | 参数错误、空样本、核验失败均非零退出 |

### 3.3 工作依赖

```mermaid
flowchart TD
    A["WP00 版本与工程入口"] --> B["WP01 单局环境与结算"]
    A --> C["WP02 BC 与普通 critic"]
    C --> D["WP03 PPO / ACH loss"]
    B --> E["WP04 完整局采样与回报"]
    C --> E
    B --> F["WP05 单局评测与 BC0"]
    C --> F
    D --> G["WP06 预热、训练与恢复"]
    E --> G
    F --> G
    G --> H["WP07 吞吐与短程校准"]
    H --> I["WP08 正式自博弈比较"]
    F --> J["WP09 强对手接入"]
    J --> K["WP10 固定强对手比较"]
    H --> K
    I --> L["WP11 统计报告与后续决策"]
    K --> L
```

WP01 与 WP02 可以并行；纯 loss 在 BC 接口确定后即可用合成批次开发；WP05 可以和 WP04 并行。强对手接入不会阻塞主实验 S。最终报告允许 F 尚未完成，但必须写明原因，不能把缺项包装成完整 2×2 实验。

<a id="workpackages"></a>

## 4. 按步骤执行的工作包

所有工作包都要提交：对应源文件、运行配置、实际命令、机器可读产物和简短验收记录。下面的 CLI 是拟新增接口，统一说明见 [第8节](#operations)。

### WP00：建立固定上游基线和最小工程入口

**前置：**无。  
**修改 / 新增：**根目录 `plan.md`、`suggest.md`，`configs/phase1/base.yaml`，`config.py`、`assets.py`、`upstream.py`、`cli.py`，环境锁文件。

实施步骤：

1. 从固定 TanyaoDojo 提交建立自己的实验分支，记录 upstream remote 和 SHA；旧半庄脚本保持其历史用途。
2. 将本计划与 `suggest.md` 放根目录。可迁入 CPU 参考层和 16 项测试，不保留原小项目的主框架约束。
3. 建立严格配置结构：未知键、缺失权重、环境提交不符、网络规格不符应报错。
4. 下载 BC 的固定 revision，先核验真实字节数和 SHA256，再允许 pickle 加载；不得把 LFS 指针当权重。
5. 生成 `assets.json`、`resolved_config.yaml`、`environment.json`：记录 Python/JAX/Flax/Optax、GPU、驱动、CUDA、Mahjax commit、源码补丁和所有 checkpoint hash。
6. 用上游 SETUP 的依赖清单作为候选，在目标 GPU 实际验证导入与设备；生成验证后的锁文件。不把作者的 conda 路径或单卡环境原样复制进 Slurm。
7. 若迁移 ledger，修复前述恢复验证缺陷；CPU 参考仍能在 NumPy-only 环境运行。

**验收产物：**`assets.json`、候选兼容矩阵、CPU 测试记录、环境锁。  
**通过条件：**命令能报告实际导入的代码路径和版本；没有未知来源权重；CPU 参考不依赖 GPU 包。  
**阻塞范围：**缺少 GPU 时可继续写纯接口和 CPU loss oracle，但不能把 JAX/Mahjax 兼容性标成已通过。

### WP01：实现真正的独立单局环境与奖励合同

**前置：**WP00。可与 WP02 并行。  
**文件：**`env_single.py`、`tests/phase1/test_env_single.py`、小型可重放 fixtures。

实施步骤：

1. 先在 Mahjax 候选 `773e9e…` 建立 `red_mahjong` 单局实例，显式设规则、零顺位奖金、起始分、本场、供托。
2. 实现 `reset_hand`：返回可追溯的初始状态、牌山 hash、庄家、初始分和规则 hash；环境与动作 RNG 分开。
3. 实现 `step_hand`：只执行真实事件，保留行动前玩家；返回行动后四席奖励、原始持分、供托、真实单局边界。
4. 普通荣和、自摸、流局先做源码与轨迹核验。本次静态读到候选版本 single 路径旁路多局 `_final_score`，但仍需用真实样例确认没有马点或残棒再分配。
5. **专门修正特殊流局边界。**该候选版本的 `KYUUSHU` 分支会调用 `_special_next_round` 直接发下一局，外层 single 检查来不及截住。自愿九种九牌应在选择该动作时结束；自动特殊流局应在触发动作完成必要结算后的状态结束，不能悄悄续局。
6. 双响 / 三家和按固定规则处理。不能看到 `has_won.any()` 就提前结束；若三家和需要撤销前两笔支付，必须先保留 rollback，再判终局。
7. 在 reset 前生成结算记录；分别用环境 step reward 的累计与原始持分差核对。若环境本身不满足合同，提交最小、有版本的适配补丁，记录差异；不要用事后“看起来合理”的修正数掩盖问题。
8. 确认“已接受立直”的成本时点。声明后立即被荣和、声明成功后流局、立直者自己和牌，应有分开的样例。

**必须覆盖：**荣和 / 放铳、自摸、普通流局听牌罚符、立直后和牌和流局、立直声明未接受、双响、按所选规则处理的三家和、九种九牌及自动特殊流局。

**验收产物：**每个样例的初始 state / seed、动作序列、四席逐步 reward、结算前后持分、供托和结算原因。  
**通过条件：**

- 每席累计原始 reward 等于该席原始持分差。
- 无额外调整时，`sum(net_points) + 1000 * final_kyotaku == 0`。
- 特殊流局也恰好完成一个 episode，没有第二副牌山进入同一局。
- 不重复扣立直、不重复追加“局末总差”、不丢失多人结算。
- 同初态、同动作序列可重放。

这是进入训练的硬门槛；代码能跑完并不代替对账。[S14]

### WP02：接通 BC-v2，建立普通信息的 actor / critic 接口

**前置：**WP00；真实局面测试依赖 WP01。  
**文件：**`policy.py`、`upstream.py`、`test_policy.py`。

实施步骤：

1. 原样实例化 `LeanACNet(channels=256, blocks=10)`，加载 BC variables dict。打印实际参数树、输入输出 shape 和参数计数；不沿用模型卡未复核的参数量。
2. 用固定状态同时调用原上游 `observe_v2 + net.apply` 与新 adapter；逐项比较输入、原始 logits、合法 mask 和分布。
3. 核对 87 动作编号及赤牌、摸切、弃牌、鸣牌、立直、荣和、PASS 的映射；不能用权重 shape 一致代替动作语义一致。
4. 通过回放器 / tracker 构建独立特征参照。修复差分脚本的空样本通过、维度显示与退出码；记录重放拒绝原因。稀有事件用专门构造的合法样例补齐。
5. 针对 hidden tiles 改变但本席合法信息不变的成对状态，确认 actor 输入和 logits 不受他家暗手、牌墙、里宝影响。不要把私有字段直接送进 actor。
6. 实例化独立 `LeanCriticNet`，输入同一套合法 v2；首版随机初始化后预热。若复制 BC trunk，必须按 key 与 shape 显式映射并另做验证。
7. 分离 `raw_logits`、安全的 masked 分布、行动采样与 value；存真实采样 log-prob。
8. 冻结 BC0 资产：权重 hash、适配代码 hash、规则 / 观测版本和策略执行模式一起冻结。

**建议的差分门槛：**离散结构和 mask 完全一致；FP32 logits / 概率记录最大误差，默认以 `atol=1e-5, rtol=1e-5` 起步，经平台实测确认；至少有非空、覆盖四席及不同动作类别的真实决策集。绝不能通过放宽容差吞掉字段语义差异。

**通过条件：**原推理与 adapter 一致，非法动作概率为零、合法动作概率和为一；发现特征缺陷时，先统一修复或版本化，再冻结新的 BC0 和两算法共同输入。原 BC 的附带 value 头未经 RL 回报监督，不作为训练成熟 critic。[S2] [S3] [S4] [S11]

### WP03：先独立实现 PPO 与 ACH 的纯 loss

**前置：**WP02 的张量接口确定；可以和 WP01 / WP04 并行。  
**文件：**`losses.py`、`test_losses.py`。

实施步骤：

1. 设计共同 loss batch：raw logits、legal mask、action、old log-prob、detached advantage、value target、actor mask、value mask。
2. 实现 PPO clipped surrogate，显式配置 entropy、优势处理、epoch 数；第一轮先以易核对的一次 pass 验证。
3. 实现本文 [第6节](#learners) 的 ACH：概率比与中心化 logit 门控，原始选中 logit 乘停止梯度的 `c*A/mu`。
4. 将参考代码的 raw-logit 门控保留为命名明确的可选消融，不能默默替换主方法。
5. 用独立手算 / NumPy 小动作空间 oracle 验证 loss 和 logit 梯度；数值差分测试避开不可导的 gate 阈值点，等号边界另作布尔测试。
6. 覆盖强制动作、全 padding、全批无 learner actor 数据、极小行为概率、所有 gate 关闭、非法动作、正负零优势和 logits 整体平移。
7. 检查梯度不流入旧概率、advantage、target 与 gate；检查 actor 和 critic 参数树不共享可更新对象。

**验收产物：**一张可读的单批表，逐样本列 `mu / pi / rho / A / centered_logit / gates / actor_gradient`。  
**通过条件：**PPO 与 ACH 各自匹配预定数学定义；门控关闭只表示该 actor 项贡献为零，不把 entropy 或历史优化器动量误判成门控错误。没有 actor 样本时跳过整个 actor optimizer。

### WP04：完整单局 collector 与四席 JAX 回报

**前置：**WP01、WP02。  
**文件：**`opponents.py`、`rollout.py`、`returns.py`、`test_rollout_returns.py`。

实施步骤：

1. 每个 collection batch 冻结一份行为 actor；S 模式四席使用此版本，F 模式另绑定整局不变的冻结对手。
2. `lax.scan` 每次推进固定内部 chunk，例如 32 个真实事件槽；该长度只是执行分块，不是任务截断。
3. 已结束桌进入 inactive；未结束桌跨 chunk 继续。首版收齐该 cohort 的完整局后再更新策略，不把结束桌立即换成新局并混入旧 batch。
4. 记录 [第5节](#contracts) 的字段。每个终局只产出一个 `EpisodeResult`；padding 不增加长度、收益、决策数、RNG 事件计数或 episode 数。
5. 先实现每席完整 return-to-go，验证 `gamma=lambda=1`；再加同席 GAE，并逐字段对照 NumPy oracle。
6. 对 padding 后的 JAX batch，按桌抽取真实事件重放 CPU oracle；强制动作和对手动作仍是真实事件，不能在计算回报前删掉。
7. 加入上游发现的反例：跨局标志错位、边界标志永远 False、尾部零 bootstrap 污染；这些应在新模块测试中被明确防住。
8. 保存一批可重放轨迹用于后续 loss、统计和恢复调试。

**通过条件：**

- 同席链上的 `advantages / targets / interval_rewards / discounts / durations` 与 CPU 一致。
- 多桌异步结束、同席连续响应、终局最后行动属于其他玩家、长局跨 chunk 均正确。
- actor mask 只在 loss 和样本预算处使用；冻结席产生的支付会回传给 learner。
- 一批所有完成局的总收益与结算记录逐席一致。
- 内部缓存耗尽时继续分块或明确报错，不静默丢弃长局、补零结算或选择性过滤。

首版接受一定的长局等待开销，后续 WP07 用数据判断是否值得优化。不能为了吞吐先破坏终局定义。

### WP05：建立单局配对评测并交付 BC0

**前置：**WP01、WP02。可与 WP04 并行。  
**文件：**`evaluate.py`、`test_evaluate.py`、开发与保留牌山清单。

实施步骤：

1. 首先在 Mahjax 单局环境中做候选一席对三个冻结 BC0，使用与训练同一规则和残棒合同。
2. 固定完整牌山和初始化记录；每组轮换候选四席。候选模型与 BC0 对照使用同组初态，分别完整运行，允许动作路径不同。
3. 将牌山 RNG、行动 RNG、训练 RNG 分开；配对行动随机流按 `wall_group / rotation / seat / own_decision_index` 生成。
4. 对同一模型、同初态、同随机流做零差自检；另用独立行动随机流测自然波动。零差自检不能替代 WP02 的跨实现语义核验。
5. 输出逐局 CSV / JSONL 与组级配对差；检查每组四个轮换完整、无重复、终局有效、牌山 hash 一致。
6. 按组计算置信区间，保存随机数种子和统计代码版本。不能把四个相关轮换当作四个独立样本。
7. 将主评测采样策略与 argmax 结果分开。若采用现有 `jax_engine`，要显式加执行模式，不能让默认 argmax 偷换主评测。
8. 开发牌山用于调参；保留牌山在选择规则锁定后使用。

**验收产物：**`BC0_eval_details.csv`、`group_deltas.csv`、`summary.json`、评测配置与完整运行命令。  
**通过条件：**独立脚本从明细重建均值、置信区间和局数；没有无说明的 fallback 或缺失局。这里的 BC0 自对局均值在残棒留桌规则下不必精确为零，**配对同模型差**才是零差自检对象。

### WP06：critic 预热、共用 trainer 和真正的恢复

**前置：**WP03、WP04、WP05。  
**文件：**`train.py`、`checkpoint.py`、`test_resume.py`。

实施步骤：

1. 用冻结 BC0 完整单局数据预热普通 V critic；以留出牌山报告价值误差、解释方差及不同动作类别表现。
2. 预热时完全跳过 actor optimizer，包括 Adam 动量、weight decay 与 step counter。逐叶比较 actor 参数，并比较固定观测的 logits。
3. 保存共同初始化。每个配对训练种子内，PPO / ACH 及 S / F 采用同一份 actor 与 critic 起点；不要从诊断组继续训练当作正式组。
4. 将 collector、returns、losses、optimizer、评测和日志接成统一 trainer。算法切换仅影响清楚命名的 loss / 更新配置。
5. 先完成一次 PPO 更新和一次 ACH 更新，再各跑短闭环；PPO 不要求先“变强”才能做 ACH，要求的是正确性与数值稳定。
6. 所有训练统计按总量累计后求比率：有效 actor 决策、真实环境事件、已完成局、训练点数、实际更新次数分别保存。
7. 只在“完整局 batch 收齐且本次 optimizer 更新结束”的边界保存首版 checkpoint。
8. 在相同硬件与锁定依赖下比较不中断运行与恢复运行的下一批牌山、动作、收益和下一次参数更新。
9. 单独导出兼容上游模型推理的 actor pkl；该 pkl 不叫完整训练 checkpoint。

**通过条件：**预热前后 actor 不变；训练短跑无 NaN / Inf、非法动作或计数重复；恢复后下一批和更新符合预定数值容差；BC0、PPO、ACH 的零步 / 短跑外部评测都能产出报告。

### WP07：吞吐测量、数值校准与预算冻结

**前置：**WP06。  
**文件：**`profile` CLI、`smoke.yaml`、Slurm 脚本、校准报告。

实施步骤：

1. 实测小、中、大 batch，分别记录编译、环境 / 观测、actor / critic 推理、回报、更新、评测与总墙钟时间。
2. 使用 `jax.block_until_ready` 测量实际完成时间；不要把异步排队提交速度当作训练吞吐。
3. 记录有效 actor 决策每秒、真实环境事件每秒、完整局每秒、padding 比例、最长局、峰值显存。
4. 扩大 `num_envs` 时同时记录单位样本更新次数；不以“更多环境步”掩盖策略更新数下降。
5. 校准 learning rate、entropy、PPO epoch 等设置，提前固定两算法相同的调参预算。ACH 先一 pass；只有门控与 KL 诊断支持时再研究复用。
6. 若 ACH 的 `A/mu` 尾部、梯度裁剪比例或 KL 异常，先核对概率记录、优势尺度与 critic，不默认追加隐藏的概率截断。
7. 对每种硬件和对手模式单独测量，不能把纯 JAX S 模式吞吐移用于异构 F 模式。
8. 由实测资源确定 N、3N、10N、评测量、种子数和模型选择规则，写入固定实验配置。

**验收产物：**profile 明细、校准表、冻结后的实验协议。  
**通过条件：**预算以“新有效学习决策”与 GPU 小时双口径表达；调参耗时、正式训练耗时、评测耗时分别可查。

### WP08：正式运行四席当前策略主实验

**前置：**WP07。  
**文件：**`p_s.yaml`、`a_s.yaml`、运行结果目录。

实施步骤：

1. 每个配对种子从共同初始化分别运行 PPO 和 ACH，至少三个训练种子。
2. S 模式每个采样 batch 四席均使用该 batch 当前策略，各自记录本席收益，参数更新在采样完成后发生。
3. 在预定 N、3N、10N 检查点导出模型；是否继续更大档位按 [第7节](#experiments) 的门槛决定。
4. 每档在相同外部对手、相同牌山组上评估 BC0、P-S、A-S。
5. 直接计算 `A-S minus P-S` 的配对差，同时给各自相对 BC0 的差；不要通过两个独立显著性结论推导算法优劣。
6. 保留历史模型交叉对局用于检查循环和退化；第一轮不自动把它们混入训练池。

**验收产物：**至少 BC0、P-S@N、A-S@N 的完整表、各种子结果和配对差。  
**通过条件：**能够区分“评测不够精确”“当前预算无增益”“可继续扩大”的三种情况，不以训练 loss 或全桌平均收益代替结论。

### WP09：接入 tpt408k 等冻结强模型

**前置：**WP00、WP02、WP05；可独立于主实验继续。  
**文件：**`opponents.py` 的异构 adapter、必要的 mjai bridge 与专门测试。

实施步骤：

1. 从固定 Space revision 下载模型及对应源代码，核验 hash；记录实际模型结构、动作编码、输入编码、推理模式和许可。
2. 在其原生 PyTorch / libriichi 路径上验证固定局面推理，先建立强对手自身的参考输出。不能直接复用 Space 的二进制扩展而忽略 Python / ABI。
3. 选择并记录一条精确接入路径：在 Mahjax 上构造合法观测 / 事件并调用本地批量 PyTorch 推理；或对模型及输入做严格等价的 JAX 移植。
4. 上游 JAX→libriichi 桥不能视为现成的反向桥。对每种弃牌、赤牌、鸣牌、立直、和牌、PASS 验证双向动作含义。
5. 若先在外部引擎评测，另实现独立单局 / 原始单局结算协议；旧全半庄排名报告只能作兼容性诊断。
6. 用同一局面比较原生与接入后的合法动作、选择、数值输出；统计 fallback / 拒绝率，正式评测不能靠静默回退维持运行。
7. 冻结强对手资产和执行方式；实际验证它在本阶段任务下相对 BC0 的表现，不能仅凭半庄成绩把“强”当作已测事实。
8. 测量异构推理传输与批量吞吐。若使用蒸馏近似体，必须另命名，重新测强度，不能继续标作原始 tpt408k。

**通过条件：**强模型可以在目标单局协议下完成无未解释 fallback 的对战，输入与动作语义一致，性能成本可计量。  
**未通过时：**继续完成 S 主实验；F 组标记未接入，并保留明确原因。不能用较弱公开 RL checkpoint 或 BC0 冒充“最终强模型”。

### WP10：运行固定强对手解释实验

**前置：**WP07、WP09。  
**文件：**`p_f.yaml`、`a_f.yaml`。

实施步骤：

1. 固定三席强对手，每局随机 / 均衡 learner 席位；整局保持 assignment、模型版本与推理模式。
2. 只有 learner 的 actor 数据进入更新。对手行为仍进入环境和四席奖励链。
3. 重新测有效 learner 决策吞吐并落实 N；每桌大部分动作属于冻结席，不计 learner 预算。
4. PPO 与 ACH 使用同样对手、共同初态、配对训练种子和相同外部评测。
5. 区分训练见过的强模型与未用于训练 / 调参的保留对手。
6. 比较 `(A-S − P-S) − (A-F − P-F)` 的不确定性，作为“算法差异是否受对手非平稳性影响”的统计线索。

**通过条件：**报告同时包含样本效率、GPU 时间与泛化；不把对某个固定模型的 exploitation 进步称作四人均衡收敛。

### WP11：汇总、归档与下一阶段决策

**前置：**WP08；有 F 时合并 WP10。  
**文件：**report CLI、`summary.json`、`results.md`、三张学习曲线。

实施步骤：

1. 从逐局明细重新生成所有汇总，检查规则、模型 hash、执行模式、牌山组和种子。
2. 展示净得点随新有效决策、随 GPU 小时、在不同冻结对手上的变化。
3. 分别报告训练种子波动和固定模型的对局采样误差；不把大量对局当作大量独立训练重复。
4. 说明算法实现与论文 / 参考代码的差异，报告已执行的消融和未执行的工作包。
5. 冻结最终代码提交、环境锁、资产 hash、配置、模型和评测明细。
6. 按证据选择下一项：扩大训练、提升评测精度、处理 critic / 稀有动作问题，或加入历史池等单一干预。

**完成条件：**第三方可以在同一资产与依赖下重建主要结论。第一阶段最多支持“在所定义独立单局任务上，某算法在某预算下的改善”；不能据此宣称已达到 LuckyJ / Suphx 的完整系统性能。

<a id="contracts"></a>

## 5. 四人轨迹、奖励与优势的具体合同

### 5.1 一条记录的时点与 shape

采用时间优先 `(T,B,...)`。与上游 `(B,T,...)` 不同之处在 adapter 内统一，不在各函数中临时猜轴。

| 字段 | Shape / 类型 | 时点和用途 |
| --- | --- | --- |
| `valid_step` | `(T,B) bool` | 是否真实环境事件；padding 为 False |
| `episode_id / step_in_episode` | `(T,B) integer` | 属于哪一局及局内事件序号 |
| `player` | `(T,B) integer` | 动作前的绝对座位，0–3 |
| `planes / scalars` | `(T,B,34,36) / (T,B,32)` | 动作前本席合法 v2 信息 |
| `legal_mask` | `(T,B,87) bool` | 动作前合法集合 |
| `action` | `(T,B) integer` | 实际执行动作 |
| `old_log_prob` | `(T,B) float` | 真实行为分布给该动作的 log-prob |
| `value_old` | `(T,B) float` | learner critic 对该行动席合法信息的旧预测 |
| `rewards_points` | `(T,B,4) float` | 动作后四席原始点数变化 |
| `terminated` | `(T,B) bool` | 此动作之后，该独立单局真正结束 |
| `truncated` | `(T,B) bool` | 外部中止；首版正式训练不允许将其冒充正常终局 |
| `is_learner` | `(T,B) bool` | 当前行动席是否参与学习 |
| `behavior_version / opponent_id` | 每局 + 每条必要索引 | 行为参数和对手来源 |
| `wall_group / rule_hash` | 每局 metadata | 重放、配对与完整性审计 |

`value_old` 必须来自共同 learner critic；不能把冻结对手自己的 value / Q 头拿来当 learner 的基线。F 模式只需要训练 learner 决策处的 value；为实现方便也可以对所有真实事件算同一个 critic，但 value loss mask 必须明确。

完整终局样本的所有席未来 value 都为 0。首版不需要实现任意非行动席状态的 bootstrap，但**接口未实现不能写成问题已经解决**。

### 5.2 四席奖励与供托

原始点数记：

\[
u_i = \mathrm{score}_{i,\mathrm{raw\ settlement}}
      - \mathrm{score}_{i,\mathrm{initial}}.
\]

逐步奖励应累积成该差值。我们推荐保留环境的真实逐步支付，在合法立直接受、和牌及罚符发生时记账；若改用终局总差作为唯一奖励，需要显式改变配置，并保证不再重复累计途中支付。

使用推荐的残棒规则且无外部调整时：

\[
\sum_{i=0}^{3} u_i + 1000 K_{\mathrm{final}} = 0.
\]

因此不能强行把每条四人 reward 减去均值“修复成零和”，也不能用全桌平均收益为零作为必过测试。单局供托留桌使四人合计收益可以为负。

例：四人起始都 25,000 点，一家成功立直，随后四家都听牌而流局。无其他转移时，立直家 `u=-1000`，其他三家为 0，桌上残棒 1。累计得到 −2,000 说明可能重复扣款；把那 1,000 分给最高分者则改变了本计划的效用。

### 5.3 同席 GAE，而非相邻环境步 GAE

玩家 i 在 `t_k` 行动，下次该玩家行动在 `t_{k+1}`，或当前局在中间结束。该区间长度为 `d_k`：

\[
R_k^{(i)}=\sum_{j=0}^{d_k-1}\gamma^j r_{t_k+j,i},
\qquad
D_k=
\begin{cases}
0 & \text{区间在真终局结束},\\
\gamma^{d_k} & \text{连接本席下一决策或合法边界值}.
\end{cases}
\]

\[
\delta_k=R_k^{(i)}+D_k V_{k+1}^{(i)}-V_k^{(i)},
\qquad
A_k=\delta_k+D_k\lambda A_{k+1},
\qquad
G_k=A_k+V_k^{(i)}.
\]

本计划 `gamma` 按真实全局环境事件计，`lambda` 每次同席真实事件之间的区间应用一次，包含唯一合法动作所形成的节点；首版 `gamma=1`。从 actor mask 排除强制动作，不等于从 GAE 链删除它。强制响应较多时，`lambda=0.95` 的衰减会加快，因此保留 `lambda=1` 完整回报对照。与上游直接每次乘一次 gamma 的语义差别要写进代码注释，不能在未来改为 gamma<1 时悄悄改变。

未来的外部截断或 rollout 尾部可以用合法边界 value bootstrap，但边界外的 `A_next=0`；不连接下一批或 reset 后新局的优势。真终局的 value 与 advantage 延续都为 0。

**四人的共享参数更新是各席自身收益的梯度聚合，不是先把四人收益相加再反传。**对手行动产生的 learner 支付必须保留；没有轮流出手的假设，也没有两人零和的“换人就取负”。

### 5.4 Padding、强制动作与数值安全

定义：

```python
actor_mask = valid_step & is_learner & (legal_mask.sum(-1) > 1)
value_mask = valid_step & is_learner
```

这里的 `value_mask` 是首版 F 组的明确选择；S 组所有真实行动席都是 learner。强制行动保留在环境事件、回报链和 value 样本中。

执行顺序必须是：

1. 真实 active 行若没有合法动作，立即报告环境 / 适配错误。
2. padding 行在 softmax 前使用安全的占位观测、合法 mask 和 action，例如唯一占位动作概率为 1。
3. 再计算有限的 log-prob / entropy / loss，并用有效 mask 排除占位行。
4. padding 不更新 returns 的 carry、duration、ledger、episode ID 或真实事件计数。
5. 若 actor mask 计数为 0，跳过整个 actor optimizer；critic 有真实样本时仍可更新。

`0 * NaN` 仍是 NaN；仅在最后乘 mask 不足以保证数值安全。ACH actor 分母使用**全部有效 actor 样本数**，不是 gate 通过数。

### 5.5 完整单局的内存与长局处理

直接把上游 `num_envs=8192` 搬到完整局采样可能超显存。仅保存 `B=8192, T=256` 的 FP32 v2 平面与标量就约需：

\[
8192\times256\times(34\times36+32)\times4
=10{,}536{,}091{,}648\ \text{bytes}
\approx9.81\ \text{GiB}.
\]

这还没有算 mask、环境状态、两套网络、优化器、梯度与 activation。

因此 smoke 从 32 或 64 桌开始，按实测提高。内部 chunk 固定形状，长局继续存下一块；上限用于报警或资源扩容，不作为“超过就删除”的规则。先保留 FP32 观测的正确性基线，之后才考虑压缩存储、按需重算或更复杂的异步收集。

未来若改用固定短 rollout，必须专门实现合法的 `value_for_seat(state, seat)`，包括 off-turn 训练分布、回合阶段、向听与摸牌语义。`observe_lean` 使用 `shanten_current_player` 等行动席缓存，**只替换 `current_player` 不构成合法的四席观测**。[S23]

<a id="learners"></a>

## 6. ACH / PPO 学习器实现要求

### 6.1 主实现与参考实现的区别要在配置中可见

本次已经实际读取固定版本 ACH 参考代码。其中心化 logit 计算被注释，门控直接使用 selected raw logit；actor 项为 raw logit 乘 `A / old_probability`。[S15]

主实验按照 `suggest.md` 选择论文式中心化门控，并定义麻将的合法动作均值：

\[
\pi(a\mid I)=\operatorname{softmax}_{b\in\mathcal A(I)}z_b,\quad
\rho_a=\frac{\pi(a\mid I)}{\mu(a\mid I)},\quad
\widetilde z_a=z_a-\frac{1}{|\mathcal A(I)|}\sum_{b\in\mathcal A(I)}z_b.
\]

\[
c_a=
\begin{cases}
\mathbf1[\rho_a<1+\epsilon]\mathbf1[\widetilde z_a<\ell],
& \widehat A_a\ge0,\\
\mathbf1[\rho_a>1-\epsilon]\mathbf1[\widetilde z_a>-\ell],
& \widehat A_a<0.
\end{cases}
\]

\[
L_{\mathrm{ACH,actor}}
=
-\frac{1}{M}\sum_{n:\,m_n=1}
z_{\theta,n,a_n}\,
\operatorname{sg}\left(c_n\frac{\widehat A_n}{\mu_n}\right),
\qquad M=\sum_n m_n.
\]

这里 `eta=1`，`m` 就是 actor mask。`M=0` 时不计算该商，actor 项安全返回 0，并跳过 actor optimizer；不能先除零再期待外层 mask 清除结果。value 回归与熵项独立：

\[
L_V=\frac{1}{2}\operatorname{mean}_{m_V}
(V_\phi-\operatorname{sg}(G))^2,\qquad
L_H=-\beta\operatorname{mean}_{m}H(\pi).
\]

文档与日志使用 `ach_gate=centered_legal`；raw gate 消融使用 `ach_gate=raw_reference`。两者均需报告与论文、参考代码的差异；不能称其在四人单局上具有已证明的 Nash 收敛保证。[S0] 第6节、[S15]、[S16]

### 6.2 不可悄悄替换的运算

- actor 分子使用所选动作 **raw logit**，不换成 log-prob，也不换成 centered logit。
- ratio 参与 gate；不在 actor 权重上额外再乘一次 ratio。
- `mu` 是采样时的实际行为概率。温度、探索混合、合法动作归一化之后的分布才是行为分布。
- `A`、`mu`、gate 都停止梯度；不能让 actor loss 经 advantage 回传 critic。
- 合法动作均值不含非法动作填充值 `-1e9`。
- 逆概率只校正当前动作的采样项，不自动校正旧策略造成的整段状态分布变化。保持新鲜采样，并监控 minibatch 后的策略漂移。
- 不默认将 `A` 减去 batch 均值。ACH 的正负号决定门控方向；首版用固定奖励缩放，标准化作为明确实验。
- 极小 `mu` 导致权重溢出时，报告并停止该异常更新、回查记录和配置；任何概率下限、`A/mu` 截断都应另命名为稳定化变体。

### 6.3 PPO 的公平基线

\[
L_{\mathrm{PPO,actor}}
=-\operatorname{mean}_{m}
\min\left(\rho A,\operatorname{clip}(\rho,1-\epsilon,1+\epsilon)A\right).
\]

PPO 不应被故意限制为未经调参的弱对照。分开回答两个问题：

| 比较 | 共同条件 | 要回答的问题 |
| --- | --- | --- |
| 机制核验 | 同一冻结 BC 采样批、同一 critic 与优势、一次更新 | 两种更新是否按预定公式工作 |
| 受控初轮 | 同一模型 / 奖励 / 采样协议，默认一次 pass、同优势处理 | 换 actor 更新本身会产生什么差异 |
| 正式实用比较 | 相同调参资源，允许各方法采用已记录的合适 LR / epoch 等 | 同样样本或 GPU 预算下，哪个方法效果更好 |

**正式训练分叉后，两算法各自由自己的行为策略产生轨迹。**它们共享数据格式、采样规则和预算，可以配对初始牌山 / RNG；不能把其中一方的轨迹直接当作另一方的 on-policy 数据。

PPO 多 epoch、优势标准化、value clipping 应明确记录；ACH 从新样本一次 pass 起步。共同的 critic 回归方案首版建议使用普通 MSE，避免把 Q backup 或只对一方启用的 value 技巧混入主比较。

### 6.4 必须记录的诊断

| 类别 | 记录 |
| --- | --- |
| 概率 | 行为概率分位数、ratio 分布、实际 KL、非法动作计数 |
| ACH | ratio gate / logit gate 的各自和联合通过率，按优势正负及行为概率分桶，`abs(A/mu)` 尾部 |
| PPO | clip fraction、实际 epoch / pass 数、样本复用次数 |
| Critic | MSE、解释方差、target 分位数、按动作类别的误差 |
| 优化器 | 更新前后梯度范数、裁剪触发比例、actor / critic 的实际 step 数 |
| 数据 | 有效 actor / value 样本数、强制动作比例、padding 比例、局长度 |
| 外部表现 | 每局净得点、放铳 / 和牌 / 立直 / 鸣牌率、流局和残棒情况 |

整体 logits 加常数时，策略与 centered gate 应不变；raw-logit actor **loss 数值**可以改变，不要求其数值平移不变。测试关注定义下的 logit 梯度和 gate，而不是提出错误的不变量。

<a id="experiments"></a>

## 7. 实验矩阵、预算与结果判定

### 7.1 最小必要实验

| 编号 | 初始化 | 训练对手 / 席位 | 主要用途 |
| --- | --- | --- | --- |
| BC0 | 固定 g186 | 无训练 | 共同参照 |
| P-S | BC0 + 共同预热 critic | 四席当前 PPO 策略 | 主实验 |
| A-S | 同上 | 四席当前 ACH 策略 | 主实验 |
| P-F | 同上 | 一席 PPO + 三席冻结强模型 | 固定对手解释实验 |
| A-F | 同上 | 一席 ACH + 三席同一冻结强模型 | 固定对手解释实验 |
| D-P / D-A，可选 | 同上，诊断后丢弃 | 一席学习 + 三席冻结 BC0 | 排查学习链，不能冒充 F |

不为追求表格完整先开大量消融。先跑通 BC0、P-S、A-S；F 的桥接独立推进。历史池、特权 critic、raw gate、额外 clipping、序列网络和搜索都在出现具体诊断问题后再加。

### 7.2 冻结共同条件

每个正式比较锁定：任务规则、初态分布、actor 观测 / 容量、critic 类型、reward scale、优势定义、评测对手、牌山分组、策略执行模式、模型选择规则和预算。

每个训练种子都保存共同起点；至少三个训练种子分别展示。共同预热成本单独报告，并给两方法同样的计费口径；现成 BC 的历史训练成本不计入本次增量 RL 成本，也不能因此声称这是从零训练的总成本。

可采用以下**短程校准起点**，它们不是已证明最优的超参数：

| 参数 | 初始建议 | 校准与锁定方式 |
| --- | --- | --- |
| `gamma` | 1.0 | 本阶段固定 |
| `gae_lambda` | 0.95；正确性测试用 1.0 | 若比较 1.0，双方都列入同等调参预算 |
| `reward_scale_points` | 1000 | 双方相同，日志保持原始点数 |
| critic | 独立普通 V，先 128×6 | 保持类型和容量一致 |
| actor LR | 以 `1e-5, 3e-5, 1e-4` 为候选范围 | 若 ACH 尾部要求更小步长，调整搜索范围并记录，不强迫双方同 LR |
| ratio ε | 0.2 作为初始候选 | 同时看实际 KL；不按默认值宣称公平 |
| ACH logit ℓ | 5.0 作为初始候选 | 检查 BC 初态的 gate 占比，必要时在预定预算内校准 |
| entropy β | 0.01 作为初始候选 | 结合固定奖励尺度校准 |
| actor weight decay | 明确设为 0 起步 | 不继承 AdamW 的隐式默认 |
| pass / epoch | 机制核验都 1；正式 PPO 可校准 1/2/4 | ACH 先 1；额外复用单独验证 |
| advantage 处理 | 初轮不减均值 | PPO 标准化可以纳入正式预算；配置与报告可见 |
| magnet / GRP / oracle | 关闭 | 需要时单独做消融 |

不能一边为 ACH 大量搜索，一边只拿 PPO 的一个默认参数点作结论。正式最优配置由开发集选择，最终保留集只用于确认。

### 7.3 训练量与预算

主样本计数：

\[
N_{\mathrm{new\ learner\ decisions}}
=\sum \mathbf1[
\mathrm{valid}\land \mathrm{learner}\land
|\mathcal A|>1].
\]

以下不增加 N：padding、reset、冻结对手动作、唯一合法动作、同批数据重复 epoch、critic 预热。它们的环境步和计算成本仍应另记。

完整单局 cohort 不能保证恰好在目标 N 停止。规定在第一个“采样与更新均完成、且 `N_actual >= N_target`”的 batch 边界保存，记录实际计数与超额。不能截断或丢弃单局凑数。若算法间超额比例影响比较，提前缩小末段 cohort 或采用预定的预算容差，仍须保留完整局；正式表展示各自 `N_actual`，不一律填写理想 N。

对每个模式 / 算法测量实际吞吐 q。训练小时 H 对应的规划量可粗估为 `3600*q*H`，但最终预算以实际计数为准。先预留评测、多种子与调参资源，再确定 N；不沿用上游 narrow-net 的吞吐推算本次 256×10 完整局训练。

同时报告：

- 新有效 learner 决策数；
- 全部真实环境事件数、完成局数；
- learner 更新数及样本复用；
- 训练 GPU 小时；
- 评测 GPU 小时；
- 包含初始化、编译及共享预热说明的总计算成本。

多 GPU 的 GPU 小时为设备数乘占用墙钟时间，并注明设备型号。异构 F 组若消耗大量 CPU，也报告 CPU 时间和传输等待，不能只报核函数速度。

### 7.4 配对统计与样本量

对同一冻结对手、同一独立牌山组 g、四个轮换 r，定义：

\[
d_g(M,\mathrm{BC0})
=\frac14\sum_{r=0}^{3}
\left[u_{g,r}(M)-u_{g,r}(\mathrm{BC0})\right].
\]

跨独立牌山组计算均值与 95% 区间，可用按组 bootstrap。模型间直接比较也用同样的逐组差：

\[
d_g(\mathrm{ACH},\mathrm{PPO})
=\frac14\sum_r[u_{g,r}(\mathrm{ACH})-u_{g,r}(\mathrm{PPO})].
\]

牌山组主键必须包含完整来源、seed/key、规则和初始化身份；不要只取旧日志文件名的一部分。每组四席缺一、重复、终局未完成，都应使 strict 汇总失败。

先导试验估计组级配对差标准差 s。若希望 95% 区间半宽约 h，独立组数的正态近似为：

\[
G\approx(1.96s/h)^2.
\]

这是精度规划，不是保证检出效应的 power 公式。若预定最小有意义增益 Δ、双侧 5% 水平和约 80% power，可用 `G≈((1.96+0.84)s/Δ)^2` 作初估，再结合先导分布确定。

主指标、主对手和最终检查点需预先声明。多个对手与多个检查点的探索结果分开展示；不要反复看保留集、挑出最漂亮的一项后仍按单次检验解释。

### 7.5 第一份正式表的格式

对每个训练种子、每个外部对手分别输出：

| 模型 | 新有效决策 | 训练 GPU h | 总 GPU h | 原始点 / 局 | 相对 BC0 的配对差及 95% CI |
| --- | ---: | ---: | ---: | ---: | --- |
| BC0 | 0 | 0 | 评测成本 | 待测 | 参照 |
| P-S @ N_target | 实际 N_P-S | 待测 | 待测 | 待测 | 待测 |
| A-S @ N_target | 实际 N_A-S | 待测 | 待测 | 待测 | 待测 |
| P-F @ N_target | 实际 N_P-F | 待测 | 待测 | 待测 | 接入后填写 |
| A-F @ N_target | 实际 N_A-F | 待测 | 待测 | 待测 | 接入后填写 |

另附 `A-S − P-S`、`A-F − P-F` 和差值之差的直接估计。大量评测牌山可以让某个模型的测量更精确，却不能替代多个独立训练种子。

### 7.6 何时扩大到 3N / 10N

| 观察 | 下一步 |
| --- | --- |
| 区间同时容纳有意义的提升和退化 | 固定模型，先增加独立牌山提高测量精度 |
| 多个种子方向一致、开发牌山与预先指定的监测对手集均改善 | 进入 3N，再按同规则考虑 10N |
| F 学得动，S 平台 | 查策略循环、对手非平稳和版本滞后；有证据后加入历史池 |
| S 提高，只对训练同系对手有效 | 扩充开发对手诊断，避免把局部克制当普遍增强；最终保留对手仍只用于锁定后的确认 |
| ACH 梯度尾部大、KL 跳变 | 查真实 μ、critic、奖励尺度和 gate；稳定化改动必须独立命名 |
| 两者都平台且测量足够精确 | 查回报正确性、critic、稀有动作覆盖、实际更新量；报告当前预算未检出增益 |
| 点数随样本提高、随 GPU 时间不占优 | 区分样本效率与工程成本，不选一个轴掩盖另一个 |

上游 JAX 的负结果包含特定任务、观测、训练设置和历史修正；不能据此断言 PPO 不适合麻将，也不能把所有平台归因于算力。我们这套实验首先消除任务不一致与实现边界问题，然后才能讨论规模效应。[S18] [S19]

这里的“监测对手”可以不参加训练，但允许用于开发选择；它们不同于最终保留对手。真正的保留牌山与保留对手不参与决定扩大预算、调参或挑选检查点。若反复查看某一集合，应将其标为开发集合并重新建立最终保留集合。

<a id="operations"></a>

## 8. 配置、命令、产物与恢复协议

### 8.1 基础配置示例

以下约定拟新增配置的语义，**不是宣称上游已经支持这些键**。CLI 应加载 base 后合并实验配置，输出完整 resolved config；正式训练的预算、Mahjax 验收状态、评测清单不能为空。

```yaml
schema_version: 1

task:
  name: riichi_single_hand_equal_points_v1
  env_name: red_mahjong
  round_mode: single
  candidate_mahjax_commit: 773e9efaf8f6c3fad5ada1b98b567e28e3cfedee
  initial_points: [25000, 25000, 25000, 25000]
  initial_round: 0
  honba: 0
  kyotaku: 0
  dealer_distribution: balanced
  order_points: [0, 0, 0, 0]
  remaining_riichi_sticks: leave_on_table
  special_draw: terminate_after_settlement
  reward_source: verified_native_step_points
  reward_scale_points: 1000.0

model:
  actor:
    architecture: LeanACNet
    channels: 256
    blocks: 10
    observation: v2
    checkpoint: weights/bc_v2_g186.pkl
    sha256: b94b6768f6dbcc0b92a23faa1173b70936fc5db1413312c0488e293c5d86d512
  critic:
    architecture: LeanCriticNet
    channels: 128
    blocks: 6
    observation: legal_v2
    shared_parameters_with_actor: false

collect:
  mode: complete_hands
  num_envs: 64
  chunk_steps: 32
  policy_version_scope: collection_batch
  assignment_scope: episode
  incomplete_hand: continue
  action_mode: sample
  temperature: 1.0

train:
  algorithm: ppo
  opponent_mode: current_self
  gamma: 1.0
  gae_lambda: 0.95
  advantage_transform: none
  update_epochs: 1
  actor_lr: 0.00003
  critic_lr: 0.0001
  actor_weight_decay: 0.0
  entropy_coef: 0.01
  clip_epsilon: 0.2
  ach_gate: centered_legal
  ach_logit_threshold: 5.0
  ach_eta: 1.0
  magnet_coef: 0.0
  use_grp_shaping: false
  use_oracle_critic: false
  use_history_pool: false
  effective_decision_budget: null  # WP07 确定 N 后填写；正式 train 不接受空值

eval:
  primary_metric: net_points_per_hand
  primary_policy_mode: sample
  secondary_policy_mode: argmax
  rotations: 4
  strict: true
  bootstrap_unit: wall_group
  development_manifest: manifests/eval_dev.json
  holdout_manifest: manifests/eval_holdout.json

checkpoint:
  boundary: complete_batch_after_update
  export_actor_separately: true
```

`p_s / a_s` 首先改变算法与经相同调参预算选出的优化配置；`p_f / a_f` 再改变对手模式和固定强对手 manifest。不允许仅依赖文件名推断到底运行了哪种实验。

### 8.2 CLI 合同与建议执行顺序

**下面都是 WP00–WP11 要交付的新入口，本次没有执行，也不能在未经实现的上游直接运行。**真实路径和命令应写进每次运行的 manifest。

```bash
python -m jax_rl.phase1.cli inspect-assets \
  --config configs/phase1/base.yaml \
  --out runs/phase1/assets

python -m jax_rl.phase1.cli verify-env \
  --config configs/phase1/base.yaml \
  --out runs/phase1/verify_env

python -m jax_rl.phase1.cli verify-policy \
  --config configs/phase1/base.yaml \
  --out runs/phase1/verify_policy

python -m jax_rl.phase1.cli collect \
  --config configs/phase1/smoke.yaml \
  --hands 64 \
  --out runs/phase1/bc_trajectories

python -m jax_rl.phase1.cli evaluate \
  --config configs/phase1/base.yaml \
  --checkpoint weights/bc_v2_g186.pkl \
  --manifest manifests/eval_dev.json \
  --out runs/phase1/bc0_eval

python -m jax_rl.phase1.cli warmup \
  --config configs/phase1/base.yaml \
  --data runs/phase1/bc_trajectories \
  --out runs/phase1/common_init

python -m jax_rl.phase1.cli train \
  --config configs/phase1/smoke.yaml \
  --init runs/phase1/common_init/train_state \
  --out runs/phase1/ppo_smoke

python -m jax_rl.phase1.cli profile \
  --config configs/phase1/p_s.yaml \
  --init runs/phase1/common_init/train_state \
  --out runs/phase1/profile_p_s

python -m jax_rl.phase1.cli train \
  --config configs/phase1/p_s.yaml \
  --init runs/phase1/common_init/train_state \
  --out runs/phase1/p_s_seed0

python -m jax_rl.phase1.cli train \
  --config configs/phase1/a_s.yaml \
  --init runs/phase1/common_init/train_state \
  --out runs/phase1/a_s_seed0

python -m jax_rl.phase1.cli train \
  --resume runs/phase1/a_s_seed0/checkpoints/latest \
  --out runs/phase1/a_s_seed0

python -m jax_rl.phase1.cli report \
  --runs runs/phase1/p_s_seed0 runs/phase1/a_s_seed0 \
  --out runs/phase1/report
```

`smoke.yaml` 明确限定小桌数、有限更新和开发用牌山，不走正式 N；`profile` 也有独立批次数上限。正式配置在 WP07 锁定 N 后才进入 train。重复其他训练种子时，从对应共同初态重新开始，不能从 seed0 checkpoint 改一个随机种子伪装独立训练。

| 命令 | 必须失败退出的条件 | 主要输出 |
| --- | --- | --- |
| inspect-assets | hash、参数树、版本或路径不符 | assets / environment manifest |
| verify-env | 无真实样例、对账不符、终局越界 | 逐步结算报告 |
| verify-policy | 零决策、字段语义错误、超容差、漏测必要类别 | 特征 / mask / logits 差分 |
| collect | 非法动作、真实步无合法集合、未完成局被丢弃 | trajectories、episode records |
| evaluate | 缺轮换、重复、fallback 未解释、无有效终局 | details、group deltas、summary |
| warmup | actor 改变、数据不完整、target 非有限 | 共同初始化与价值诊断 |
| train | 缺前置验收、预算空值、概率 / 梯度非有限 | metrics、checkpoint、actor exports |
| report | 混规则、混执行模式、无法从明细复算 | tables、figures、results.md |

对于有意允许的误差或例外，必须有具体字段、范围和原因；不能只加一个全局 `--ignore-errors` 让验收通过。

### 8.3 每次运行保留的最小产物

```text
runs/phase1/<run_id>/
  resolved_config.yaml
  assets.json
  environment.json
  command.txt
  metrics.jsonl
  checkpoints/
    <update_id>/
      train_state
      metadata.json
    latest
  exports/
    actor_<effective_decisions>.pkl
  eval/
    <checkpoint>/<opponent>/<policy_mode>/
      details.csv
      group_deltas.csv
      summary.json
  profile.json
  results.md
```

`details.csv` 至少包含：

```text
run_id,checkpoint_hash,opponent_hash,rule_hash,
wall_group,wall_hash,rotation,candidate_seat,dealer,
policy_mode,action_rng_id,episode_id,termination_reason,
candidate_net_points,seat0_net_points,seat1_net_points,
seat2_net_points,seat3_net_points,final_kyotaku,valid_events
```

配置、metadata 与日志要有 schema version。失败或中断时保留诊断，不把同名输出覆盖成另一次成功运行。写文件使用临时文件加原子替换；manifest 应在完成后标记有效。

### 8.4 首版 checkpoint 保存什么

支持的恢复点：**完整单局 batch 已收齐，当前 learner update 全部结束。**

至少保存：

- actor variables / critic variables；
- 两套 optimizer state、更新 step、学习率 schedule 位置；
- 环境发牌、行动采样、shuffle、对手分配、评测抽样的随机状态 / 计数器；
- 下一批牌山 / episode ID 的分配位置；
- 已完成局、真实环境事件、新有效决策、实际更新计数；
- 当前策略版本、固定对手资产和执行模式；
- 完整 resolved config、源码 SHA、依赖锁、权重 hash；
- 已执行和待执行的检查点评测计划；
- 序列化格式版本与兼容性检查信息。

这一边界没有未完成牌局和未消费 minibatch，恢复时从下一完整 batch 开始；下一批环境状态由保存的 RNG / ID 重建并验证。

若以后支持任意中途恢复，还要保存：env_state、各桌 ledger、未完轨迹、valid mask、实际行为参数快照、每桌 assignment、shuffle permutation 与 minibatch cursor。单独保存 actor / critic pkl 或只有 ledger，均不满足这个承诺。

### 8.5 Slurm 与运行资源

新脚本只负责资源申请、加载已验证环境、解析项目路径、执行统一 CLI 和记录退出码。GPU 型号、partition、CPU 数量、内存与时间由实际集群填写；计划不假定用户学校的调度参数。

建议先提交单卡 smoke，记录首次编译时间和显存，再提交正式 job。长跑采用上述安全边界 checkpoint；任务到时前保存最后完整边界，未完成批次恢复后重做，不把未消费样本算入 N。若采集已完成但更新未完成，计数提交时点也必须保持事务一致。

不要继承作者固定的 `~/jax_rl_lean`、conda 名、PID 文件或旧权重别名。多 GPU 暂不是首版前提；单卡端到端 profile 通过后才评估分布式扩展的收益。

<a id="acceptance"></a>

## 9. 完成标准与后续路线

### 9.1 每个里程碑都应有可检查交付

| 里程碑 | 完成内容 | 交付物 |
| --- | --- | --- |
| M0 | 固定上游、资产和候选环境 | manifest、下载 hash、CPU 参考通过 |
| M1 | BC 在正确单局环境中完整对战 | v2 推理一致性、结算 fixtures、BC0 零步评测 |
| M2 | 共同训练链正确 | 完整局 / padding / GAE 对照、PPO / ACH 梯度、预热冻结检查 |
| M3 | 能稳定短训并恢复 | smoke 日志、恢复等价性、实测吞吐和预算 |
| M4 | 三种模型的第一份实测比较 | BC0、P-S@N、A-S@N 的多种子配对报告 |
| M5，可并行推进 | 强对手可用并完成解释比较 | tpt adapter、固定对手 2×2 结果或明确未完成原因 |
| M6 | 第一阶段结论可复现 | 代码提交、锁文件、模型、逐局明细和完整报告 |

### 9.2 开工清单

- [ ] 从 TanyaoDojo 固定提交建立实验分支，复制本计划与 suggest。
- [ ] 下载并校验真实 BC 文件，确认 256×10 / v2 / 87 动作。
- [ ] 锁定并验证 Mahjax 候选；处理 single 模式特殊流局续局路径。
- [ ] 核验立直、残棒、多荣和、rollback 和点数单位。
- [ ] 完成 v2 观测 / actor 差分，冻结 BC0。
- [ ] 采集完整单局，验证 valid / episode / policy version。
- [ ] JAX 回报逐字段对齐 CPU oracle。
- [ ] 完成 PPO / ACH 数学测试，明确 centered / raw gate。
- [ ] 冻结 actor 预热普通 V critic，保存共同初态。
- [ ] 新单局评测能从逐局明细重建配对报告。
- [ ] 训练恢复、有效决策计数、GPU 时间口径通过。
- [ ] 短程校准后冻结 N、调参预算、种子与模型选择规则。
- [ ] 运行 P-S / A-S；强对手接入完成后运行 P-F / A-F。
- [ ] 输出直接算法差值、对手泛化和两类预算学习曲线。

### 9.3 根据结果再做的工作

| 后续改动 | 进入条件 | 独立验证的问题 |
| --- | --- | --- |
| 固定短 rollout | 完整局正确，长局等待 / 内存确为瓶颈 | 四席合法边界 value、off-turn critic 与截断恢复 |
| 历史池 / league | 当前 self-play 有循环或对历史对手退化的证据 | 泛化和稳定性是否改善，是否只是多花计算 |
| 特权 critic | 普通 critic 的误差和优势噪声已量化 | 不泄漏 actor、条件基线是否合适、计算收益 |
| Q critic / Expected SARSA | 已有可靠 V 基线 | 估计器变化的独立贡献，不与 ACH 同时引入 |
| 更完整的时序观测 | 错误分析显示 v2 信息压缩限制 | 性能提升来自表示还是更新算法 |
| Fan Backward / 额外 shaping | 已定位稀疏或低概率动作问题 | 是否改变目标、方差、计算成本和泛化 |
| 不完全信息搜索 | 策略训练已得到可靠提升 | 固定思考时间下的强度与训练贡献分开测量 |
| 半庄 | 单局结论清楚且系统稳定 | 连庄、供托延续、末局攻守、顺位效用与长期信用分配 |

第一阶段的成功标准是拿到可信的增量学习证据和可扩展训练链。ACH 值得作为重点研究候选，PPO 应保留为认真校准的对照；单局实验不能直接解决 LuckyJ / Suphx 全部能力要求。[S0] 第16节

<a id="sources"></a>

## 10. 源码与资料索引

<a id="uploaded-sources"></a>

### 10.1 本轮上传资料

| 编号 | 文件与核验用途 |
| --- | --- |
| C1 | 上传 `mahjong-AI.zip` 中 `mahjong_zero/accounting.py`：四席账本、state restore 和已复现验证缺陷 |
| C2 | 同包 `mahjong_zero/advantages.py`、`tests/test_accounting_advantages.py`：CPU GAE 合同和 16 项测试 |
| C3 | 同包 `docs/PROGRESS.md`、`README.md`：残棒方案、远端 smoke 的来源边界与已有能力 |
| C4 | 同包旧 `plan.md`：本次补充前的概念计划；本文件按用户最新授权改为 TanyaoDojo fork 主线 |
| S0 | [suggest.md](suggest.md)：研究背景，第5–8节对应任务 / loss / 四人回报，第10–13节对应对手 / 实验 / 评测 / 预算 |

本次读取的上传仓库 HEAD 为 `4861911054d07688e5bee372b628d8c2c631649e`；`suggest.md` 与旧 `plan.md` 是随压缩包提供的未跟踪文件，不视为该提交的组成部分。16 项测试的命令是 `python3 -m unittest discover -s tests -v`；这项结果只证明当前 CPU 参考测试通过。

### 10.2 上游固定源码

除特别注明，TanyaoDojo 文件都指向 `0ea35103c7cb2a17e8775b582488e13a666b4bcb`，不依赖浮动 master。

| 编号 | 来源 | 本计划使用内容 |
| --- | --- | --- |
| S1 | [TanyaoDojo 固定快照] [S1] | 工程基座与文件布局 |
| S2 | [obs_v2.py] [S2] | 36 平面、32 标量的在线观测 |
| S3 | [net_lean.py] [S3] | actor、普通 V / Q critic 的结构 |
| S4 | [bc_stream.py] [S4] | v2 数据尺度、policy-only BC 训练、checkpoint 格式 |
| S5 | [ppo_fast.py] [S5] | 四席采样、PPO、边界和尾部问题 |
| S6 | [ppo_league.py] [S6] | 对手参数路由与分配时机 |
| S7 | [ppo_qcritic.py] [S7] | v2、独立 critic、GAE carry、预热与保存 |
| S8 | [HF 模型卡固定版本] [S8] | checkpoint 规格与作者报告；不作为本次棋力测量 |
| S9 | [BC 固定文件元数据] [S9] | 预期文件大小、hash 与下载来源 |
| S10 | [Space 固定模型文件] [S10] | tpt408k 公开权重候选 |
| S11 | [test_tracker_diff.py] [S11] | 差分覆盖、空样本与退出码问题 |
| S12 | [group_ci.py] [S12] | 旧半庄分组统计、残棒和排名口径 |
| S13 | [jax_engine.py] [S13] | JAX→libriichi 桥与默认 argmax |
| S14 | [Mahjax red env，773e9e] [S14] | single、特殊流局、供托、多荣和与终局路径 |
| S15 | [ACH deep_cfr_model.py，2f8613] [S15] | raw-logit actor、概率门控、被注释的中心化 |
| S16 | [ACH 原论文，ICLR 2022] [S16] | 方法定义；与 suggest 中的数学说明对照 |
| S17 | [SETUP.md] [S17] | 依赖候选、旧 API / RNG 修正说明 |
| S18 | [HISTORY.md] [S18] | 历史条件与作者观察，不外推为一般结论 |
| S19 | [RESULTS.md] [S19] | 公开实验协议与结果来源 |
| S20 | [run_clean.sh] [S20] | 旧 JAX 启动参数与硬编码路径 |
| S21 | [LICENSING.md] [S21] | 目录来源与许可说明 |
| S22 | [ppo_oracle.py] [S22] | 特权 V 结构与旧 GAE |
| S23 | [obs_lean.py] [S23] | 当前行动席缓存、特征与信息边界 |
| S24 | [reward_placement.py] [S24] | 旧半庄奖励包装，与本任务的差异 |
| S25 | [Space 应用源码] [S25] | 公开强模型的身份与 PyTorch 推理路线 |

### 10.3 固定下载地址与证据解释

BC 实际文件：

<https://huggingface.co/Twu31/TanyaoDojo/resolve/67fbc93eb93fbdda5abd2b847bc22073ce7ec59c/bc_v2_g186.pkl>

强模型候选实际文件：

<https://huggingface.co/spaces/Twu31/TanyaoDojo-decisions/resolve/04acc64954837ec5364021ec0fe38b0d063fe297/model.pth>

元数据来自 Hugging Face 官方模型 / Space API 与 Git LFS 指针。本次未加载这些权重。模型卡的半庄强度和训练吞吐是作者报告，不是本次测量；不要将它们换算成已知的单局基线。

对本计划标识为源码缺陷的项目，依据是固定文件控制流和独立小反例，不据此追溯断言历史某次训练的失败一定由该问题造成。真正进入新 GPU 实验前，仍须通过各工作包列出的真实运行验收。

[C1]: #uploaded-sources
[C2]: #uploaded-sources
[C3]: #uploaded-sources
[C4]: #uploaded-sources
[S0]: suggest.md
[S1]: https://github.com/twu3202/TanyaoDojo/tree/0ea35103c7cb2a17e8775b582488e13a666b4bcb
[S2]: https://github.com/twu3202/TanyaoDojo/blob/0ea35103c7cb2a17e8775b582488e13a666b4bcb/jax_rl/obs_v2.py
[S3]: https://github.com/twu3202/TanyaoDojo/blob/0ea35103c7cb2a17e8775b582488e13a666b4bcb/jax_rl/net_lean.py
[S4]: https://github.com/twu3202/TanyaoDojo/blob/0ea35103c7cb2a17e8775b582488e13a666b4bcb/jax_rl/bc_stream.py
[S5]: https://github.com/twu3202/TanyaoDojo/blob/0ea35103c7cb2a17e8775b582488e13a666b4bcb/jax_rl/ppo_fast.py
[S6]: https://github.com/twu3202/TanyaoDojo/blob/0ea35103c7cb2a17e8775b582488e13a666b4bcb/jax_rl/ppo_league.py
[S7]: https://github.com/twu3202/TanyaoDojo/blob/0ea35103c7cb2a17e8775b582488e13a666b4bcb/jax_rl/ppo_qcritic.py
[S8]: https://huggingface.co/Twu31/TanyaoDojo/blob/67fbc93eb93fbdda5abd2b847bc22073ce7ec59c/README.md
[S9]: https://huggingface.co/Twu31/TanyaoDojo/blob/67fbc93eb93fbdda5abd2b847bc22073ce7ec59c/bc_v2_g186.pkl
[S10]: https://huggingface.co/spaces/Twu31/TanyaoDojo-decisions/blob/04acc64954837ec5364021ec0fe38b0d063fe297/model.pth
[S11]: https://github.com/twu3202/TanyaoDojo/blob/0ea35103c7cb2a17e8775b582488e13a666b4bcb/jax_rl/mjai_bot/test_tracker_diff.py
[S12]: https://github.com/twu3202/TanyaoDojo/blob/0ea35103c7cb2a17e8775b582488e13a666b4bcb/jax_rl/mjai_bot/group_ci.py
[S13]: https://github.com/twu3202/TanyaoDojo/blob/0ea35103c7cb2a17e8775b582488e13a666b4bcb/jax_rl/mjai_bot/jax_engine.py
[S14]: https://github.com/nissymori/mahjax/blob/773e9efaf8f6c3fad5ada1b98b567e28e3cfedee/mahjax/red_mahjong/env.py
[S15]: https://github.com/Liuweiming/ACH_poker/blob/2f8613f73749117ee2156aa549773e2fbffca98e/algorithms/deep_cfr_model.py
[S16]: https://openreview.net/forum?id=DTXZqTNV5nW
[S17]: https://github.com/twu3202/TanyaoDojo/blob/0ea35103c7cb2a17e8775b582488e13a666b4bcb/SETUP.md
[S18]: https://github.com/twu3202/TanyaoDojo/blob/0ea35103c7cb2a17e8775b582488e13a666b4bcb/HISTORY.md
[S19]: https://github.com/twu3202/TanyaoDojo/blob/0ea35103c7cb2a17e8775b582488e13a666b4bcb/RESULTS.md
[S20]: https://github.com/twu3202/TanyaoDojo/blob/0ea35103c7cb2a17e8775b582488e13a666b4bcb/scripts/run_clean.sh
[S21]: https://github.com/twu3202/TanyaoDojo/blob/0ea35103c7cb2a17e8775b582488e13a666b4bcb/LICENSING.md
[S22]: https://github.com/twu3202/TanyaoDojo/blob/0ea35103c7cb2a17e8775b582488e13a666b4bcb/jax_rl/ppo_oracle.py
[S23]: https://github.com/twu3202/TanyaoDojo/blob/0ea35103c7cb2a17e8775b582488e13a666b4bcb/jax_rl/obs_lean.py
[S24]: https://github.com/twu3202/TanyaoDojo/blob/0ea35103c7cb2a17e8775b582488e13a666b4bcb/jax_rl/reward_placement.py
[S25]: https://github.com/twu3202/TanyaoDojo/blob/0ea35103c7cb2a17e8775b582488e13a666b4bcb/deploy/hf_space/app.py




