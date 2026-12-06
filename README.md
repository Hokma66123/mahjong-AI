# Mahjong Zero：单局净得点研究与训练基础

> 2026-11-05：已读取用户提供的 GitHub 源码快照。后续主线改为固定 TanyaoDojo BC-v2 初始化，详情见 [快照审查与修订计划](docs/UPSTREAM_REVIEW.md)。快照中的旧 README 和历史记录存在状态滞后；未声称已核实远端 HEAD。

本项目研究四人日式立直麻将的单局期望净得点，计划在相同条件下比较 ACH 与 PPO。当前实现了 NumPy 记账与 GAE 参考、独立单局环境适配器，JAX GAE、固定 BC 推理及真实轨迹/padding 验收；尚无已验收的训练采样器或学习器。适配器不修改 MahJax 源码。

## 项目进度与研究目标

当前以单局期望净得点为主目标，拟比较 ACH 与 PPO。已完成与未完成事项、流局供托约定见 [研究进度](docs/PROGRESS.md)。具体开发顺序、验收标准和依赖安排见 [后续开发计划](docs/ROADMAP.md)。

## 运行测试

在本项目目录运行（本地或超算登录节点都可以，这是小型 CPU 测试）：

```bash
python -m unittest discover -s tests -v
```

依赖只有 NumPy；需要 Python >= 3.10。也可在独立环境里 `python -m pip install -e .` 安装。超算上现有的 mahjax Python 3.11 环境已包含 NumPy。

## 单局收益对账

新增独立单局净得点适配与审核器，详见 [使用与超算验证说明](docs/KYOKU_AUDIT.md)。用户回传的作业 3120837 已确认 39 项测试全部通过，包含 9 项 MahJax 集成测试。构造结算测试不等于完整合法牌谱回放或全规则验证。

## 数据契约：一次记录 = 一次真实环境行动

采用 time-major 数组：T 是采样步数，B 是桌数，P 是玩家数（通常为 4）。

| 输入 | 形状 | 含义 |
|---|---|---|
| players | (T,B) | **行动前**的 current_player |
| values | (T,B) | 行动前，行动玩家的价值预测 |
| rewards | (T,B,P) | 行动后，四人的即时奖励；不能只取行动玩家一项 |
| terminated | (T,B) | 任务真正结束，之后价值为 0 |
| truncated | (T,B) | 外部强制结束并重置，但任务本身未结束 |
| bootstrap_values | (B,P) | 采样尾部未结束的状态，各座位的价值预测 |
| truncation_values | (T,B,P)，按需提供 | 被截断步骤上，**重置前**最终状态的各座位价值 |

输出 advantages / targets / interval_rewards / discounts / durations 均为 (T,B)，每项只对应该步的行动玩家，不凭空生成非行动玩家的动作样本。

### 三种边界必须区分

1. **真正终局**：例如配置的单局任务或半庄任务结束；保留终局奖励，不 bootstrap，不连接新游戏。
2. **强制截断并重置**：例如人为长度限制；保留奖励，使用重置前价值 bootstrap，但不传播下一场的优势。
3. **采样块结束**：游戏还在继续；不重置、不清空记账，使用采样尾状态的价值 bootstrap。

半庄中的普通小局结束不是半庄任务终止。不能仅凭局数变化设置 terminated。MahJax 的 truncated 标记也需先核对其具体原因：不保证所有环境把“截断”都解释为可 bootstrap 的正常状态。

bootstrap_values 只在相应桌最后一步未结束时使用；terminated 优先于 truncated。若最后一步真正终局，传有限的零数组即可。样本内的截断必须提供对应的 truncation_values。

## 奖励记账：RewardLedger

- 每个动作把**全部座位**的奖励加到各自累计回报。
- 真正终局或强制截断时，先返回 EpisodeResult，再清空该桌计数。
- 不会因为采样批次结束或轮到别人行动而清空。
- returns 是原始、未折扣的奖励累计；保持输入单位（MahJax 默认奖励为百点）。
- 不强制零和：立直棒暂存、其他奖励设计可能使单步奖励和不为零。
- 完整恢复训练时，需将 state_dict 与环境状态、随机数等一同存档，单独存模型不够。

```python
from mahjong_zero import RewardLedger

ledger = RewardLedger(num_envs=1, num_players=4)
ledger.append([[0, 0, 0, 0]], [False])
finished = ledger.append([[-10, -10, 30, -10]], [True])
print(finished[0].returns)  # [-10, -10, 30, -10]
```

## 优势：按同一座位的决策序列计算 GAE

若玩家 p 在时刻 t 行动，下一次行动在 u，中间有 d=u-t 个环境动作：

```text
R_t = r_t[p] + gamma*r_(t+1)[p] + ... + gamma^(d-1)*r_(u-1)[p]
delta_t = R_t + gamma^d * V_p(s_u) - V_p(s_t)
A_t = delta_t + gamma^d * lambda * A_u
价值目标 = A_t + V_p(s_t)
```

- gamma 的单位是**每个环境动作**。
- lambda 的单位是**该玩家的一次决策间隔**；不是逐环境动作应用 lambda。
- 在真正终局处，后续折扣为 0；截断和采样边界使用各座位最终价值，但后续优势为 0。
- gamma=1 可避免对“动作步数更多的结果”额外折扣，适合作为未折扣赛制目标的起点。
- 跨采样块不传播 GAE，这是有限 rollout 的估计，不保证更换块长后结果不变。
- 这里没有优势归一化、奖励塑形或顺位积分逻辑；由后续训练层决定。

### 可手算例子

A 行动、B 行动、C 荣和，最后环境奖励为 [-1,-2,+3,0]，之前奖励全为零，价值预测全为零，gamma=1：

```python
import numpy as np
from mahjong_zero import decision_gae

out = decision_gae(
    players=np.array([[0], [1], [2]]),
    values=np.zeros((3, 1)),
    rewards=np.array([[[0, 0, 0, 0]], [[0, 0, 0, 0]], [[-1, -2, 3, 0]]]),
    terminated=np.array([[False], [False], [True]]),
    bootstrap_values=np.zeros((1, 4)),
)
print(out.advantages[:, 0])  # [-1, -2, 3]
```

A/B 虽然没有在最后一步行动，仍然需要得到属于自己的奖励。不能把 B 的价值作为 A 的后续价值。

## 接入采样器的顺序

```text
读取行动玩家、合法观测和动作前价值
→ 抽样合法动作
→ env.step
→ 保存四人即时奖励和终止标记
→ 若外部截断：从重置前状态计算最终价值
→ 奖励记账
→ 若结束：重置（重置本身不是动作，不另存零奖励样本）
→ 采样块完成：计算未结束桌的各座位尾部价值
→ decision_gae
```

**尚未实现的重要接口**：各座位边界价值。MahJax 的 `env.observe(state)` 默认针对当前行动座位；不能把它的标量价值复制给四人，也不能随意修改 current_player 而不检查观测语义。后续需要设计、验证合法的按座位观测/value 接口，或采用不需要该 bootstrap 的完整 episode 采样基线。现在的模块接收显式边界值，不声称已经解决这个环境适配问题。

## 测试覆盖与限制

最初的 16 项记账与优势测试包含：手算奖励、同座位 GAE、非平凡折扣、终局、截断、终局与截断重合、多桌独立性、lambda=1 与独立逐步 Monte Carlo 计算的一致性、检查点恢复和错误输入校验。

这些测试验证数据契约和公式实现；不证明 MahJax 的规则正确，也不证明任何训练算法收敛。已新增 3 项可选 JAX 等价性测试与独立 GPU 脚本，执行状态见 [JAX 验证说明](docs/JAX_GAE.md)；尚无已验收的训练采样器、PPO 或强度评测。默认测试会跳过需要显式启用的 JAX/MahJax 测试，不能将跳过计作通过。



## BC-v2 推理接口（2026-11-08）

固定上游 BC 推理封装和两局结算验收已通过 GPU 实测。源文件修改、全部上传映射、依赖检查和 Slurm 命令见 [BC 首次推理验收](docs/BC_INFERENCE.md)。这不是训练完成或棋力复现声明。

## 2026-12-06 最新验收

BC 推理、真实两局收益/优势及 padding GPU 回归已通过。详见 [今日验收与证明边界](docs/ACCEPTANCE_20261206.md)。尚未进行 critic/PPO/ACH 训练，不声称策略变强。新的完整小局采样器仍待 GPU 验收，不包含在本次发布中。
