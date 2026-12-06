# 上传的 GitHub 快照审查与修订执行计划

审查日期：2026-11-05。

## 依据与边界

已实际解包并阅读用户提供的 `mahjong-AI-main.zip`，重点检查 README、plan.md、plan_new.md、suggest.md，以及 net_lean.py、obs_v2.py、bc_stream.py 的接口。副本保存在本地 work/github-main-review；未覆盖现有代码，也未修改 Git remote 或提交。

ZIP 不含 .git，不能证明远端 HEAD、作者身份或提交时间。本次结论对应上传快照，不声称成功直连 GitHub。压缩包 SHA256：`65822f43ec7d8249de9282c6ed4ae3a48b4e4e15a20e74a148413ee33d883755`。

README 仍将项目描述为只有 CPU 参考模块，但快照已包含 JAX GAE、独立单局适配器及上游参考文件。因此其实现状态描述已滞后。plan_new.md 明确提出 TanyaoDojo 固定基线、BC-v2 共同初始化和独立普通 V critic；后续路线据此修订。该文档提出的设计不代表其全部模块已经实现；其中 16 项测试和“无适配器”等描述属于较早审查背景，不覆盖我们后来收到的 39 项超算测试结果。

## 本次确认的变化

- 新增研究资料 plan.md、plan_new.md、suggest.md。
- 新增上游参考代码 net_lean.py、obs_v2.py、bc_stream.py、ppo_fast.py、ppo_qcritic.py，以及 mahjax_env_773e9e.py。
- 归一化换行后，本快照 mahjong_zero/、tests/、scripts/ 的文本与当前本地副本一致，没有新增可运行的 ACH 学习器或完整训练闭环。
- obs_v2.py 明确导入 obs_lean，但快照不包含 obs_lean.py；网络依赖 Flax，BC 训练参考还依赖 Optax。BC 权重、完整上游许可证和版本历史也未随包提供。不能把这些孤立参考文件直接当作完整上游工程。

## 替代此前随机小网络路线的实施顺序

| 顺序 | 工作 | 产物与完成证据 |
|---|---|---|
| 1 | 取得固定 TanyaoDojo 源码、BC 权重和许可；生成资产清单 | 真实来源、commit/revision、文件字节数和 SHA256；核查依赖；权重验证后才加载 |
| 2 | 整合已验证的独立单局环境与 CPU/JAX 参考 | 保留原有对账证据；补尚缺特殊流局、立直未接受和合法回放覆盖；JAX GAE 仍需远端实测 |
| 3 | 原样接通 BC-v2 actor 与独立普通 V critic | 256×10，34×36 平面、32 标量、87 动作；原推理与 adapter 的观测、logits、mask、分布一致；不泄漏隐藏信息 |
| 4 | 冻结 BC0，建立完整局采样与单局配对评测 | 行动前玩家/观测/行为概率，行动后四人奖励；整局固定策略；原始持分差对账；同模型同随机流配对差为零 |
| 5 | 分别实现 PPO、ACH 纯 loss，并预热 critic | 独立公式/梯度检查；预热不改 actor 参数及优化器；强制动作只排除 actor loss，仍保留奖励链 |
| 6 | 共用训练环、完整 checkpoint 与短程运行 | 两算法从相同 BC0 和 critic 起点分叉；恢复一致；记录有效学习决策、KL、门控、GPU 时间 |
| 7 | 多种子自博弈主实验，随后接入冻结强模型组 | 固定外部对手、同组牌山、四席轮换；按牌山组给净点差与区间；同时比较样本和计算效率 |

第一项实际 GPU 交付是“BC0 能正确打完独立小局并逐席对账”，不是直接启动长训练。此前随机小网络计划只可作为可选工程诊断，不再是主实验默认初始化。第一版采集完整局，避免未经验证的非行动席 bootstrap。

共同条件：独立赤牌四人日麻；等初始持分、零本场/初始供托；收益为结算前后原始持分差；流局残棒不退、不分配、不带到下一独立局；gamma=1。训练入口可按固定常数缩放一次，日志始终保留原始点数。初始场风/庄家分布、规则细项和 lambda 要写入配置，并经真实环境验证。

ACH 与 PPO 是策略更新算法，不能通过更换奖励函数代替。ACH 按 plan_new.md 给出的主公式实现，核对原论文和固定参考版本的差异；不直接改名复用旧 PPO 训练脚本。正式分叉后各自生成 on-policy 数据。

## 现在需要的外部资产

| 资产 | 固定来源 | 时机与用途 |
|---|---|---|
| 完整 TanyaoDojo 源码 | commit 0ea35103c7cb2a17e8775b582488e13a666b4bcb | 现在；补 obs_lean、推理参照、依赖和许可，后续建立 phase1 模块；完整 Git clone 最利于保留历史 |
| bc_v2_g186.pkl | HF revision 67fbc93eb93fbdda5abd2b847bc22073ce7ec59c | 现在；共同 BC actor 初态，不重训人类牌谱 BC |
| MahJax | 已部署的 commit 773e9efaf8f6c3fad5ada1b98b567e28e3cfedee | 复用，暂不升级；本地缓存和超算已有 |
| Flax、Optax 及其必要依赖 | 先检查超算现状和上游依赖，再按 JAX 0.6.2 求兼容组合 | BC 推理需要 Flax，训练再需 Optax；不盲装最新版，不提前宣称已有兼容锁 |
| ACH 原论文及参考源码 | ICLR 2022；ACH_poker commit 2f8613f73749117ee2156aa549773e2fbffca98e | 实现纯 loss 前；只取公式和必要参考，不装扑克框架 |
| tpt408k 候选权重 model.pth 及推理源码 | Space revision 04acc64954837ec5364021ec0fe38b0d063fe297 | 后续冻结强对手实验再取；PyTorch/Mortal 路线，需独立桥接，不能直接加载到 Flax |

现在无需下载人类牌谱全集、重装 GPU 驱动/CUDA，也无需下载 Fan Backward 项目。

固定下载入口：

- [TanyaoDojo 固定源码 ZIP](https://github.com/twu3202/TanyaoDojo/archive/0ea35103c7cb2a17e8775b582488e13a666b4bcb.zip)
- [BC 权重](https://huggingface.co/Twu31/TanyaoDojo/resolve/67fbc93eb93fbdda5abd2b847bc22073ce7ec59c/bc_v2_g186.pkl)
- [ACH 论文](https://openreview.net/forum?id=DTXZqTNV5nW)
- [ACH 参考源码](https://github.com/Liuweiming/ACH_poker/tree/2f8613f73749117ee2156aa549773e2fbffca98e)

plan_new.md 提供 BC 预期大小 **25,015,327 字节**，SHA256：

```text
b94b6768f6dbcc0b92a23faa1173b70936fc5db1413312c0488e293c5d86d512
```

以上大小与 hash 本次来自上传计划，尚未独立访问发布方重新核实。收到文件后先比对，不能把 LFS 指针或下载错误页当权重。当前已尝试固定源码和 HF 权重下载，均被本执行环境 WinError 10013 阻止，实际尚未取得。

## 本次文件修改、作用与运行边界

- 新增本文件：记录快照证据、老师方案与旧计划的差异、依赖和执行顺序；只需阅读，不运行。
- README.md：新增快照审查入口，提示计划和状态描述的版本差异。
- docs/ROADMAP.md：新增优先级声明，旧随机网络/BC 待定安排由本审查替代；保留旧文作过程记录。
- 未修改训练代码和超算环境。本轮无需向超算上传或覆盖文件，也无需提交新 GPU 作业。

本地执行 `python -m unittest discover -s tests -q`：42 项中 30 项通过、12 项因缺少 JAX/MahJax 或未启用集成开关而跳过。这只验证当前 CPU 参考回归，不证明 BC 已加载、GPU 兼容或算法强度。


## 2026-11-05：已收到完整源码与 BC，以及导师 GrillMe 审查补充

本节更新此前“资产尚未取得”的状态。

- TanyaoDojo ZIP：974,954 字节，SHA256 `45b316344fed07a00ff114c3240b56c66574b98a5e9613c608da1602a9ea019e`；ZIP comment 的 commit 为 `0ea35103c7cb2a17e8775b582488e13a666b4bcb`。已解包到本地 `work/upstream/TanyaoDojo-<commit>/`，并与老师快照中的五份上游 Python 参考逐一比较，归一化换行后全部一致。
- BC：25,015,327 字节，SHA256 `b94b6768f6dbcc0b92a23faa1173b70936fc5db1413312c0488e293c5d86d512`，与上传计划的预期值匹配；已保存本地副本到 `work/phase1-assets/`，清单为该目录的 assets.json。未反序列化或运行推理，hash 匹配不等于已验证棋力。
- 已实际阅读上游 LICENSE、LICENSING.md、SETUP.md。观测/网络核心为 MIT；mjai_bot、Space 和指定补丁目录有 AGPL 条款。当前先接观测与网络，无需先构建 Mortal/libriichi。
- SETUP 列出的候选 Flax 0.10.7、Optax 0.2.8 尚未在当前超算环境核验，不把上游自报依赖表直接视为兼容性锁。安装前先查询已安装版本与依赖约束，保留 JAX 0.6.2 基线。

### 导师审查对执行计划的影响

以下记录为导师建议与本轮分析，不把用户转述自动当作已批准的实验协议。

1. **S/F 的解释范围。**S 和 F 同时改变对手更新、身份和学习席数量。主阶段可以比较“这两套训练设置下算法的相对收益”，但差值之差不能单独解释为对手非平稳性的因果效应。若要解释这一机制，另设始终单席学习、同源对手冻结或按固定周期同步的对照，并控制数据、评测与预算；不能只凭现有四组得出机制结论。
2. **避免重复开发。**WP01 的九种九牌终止和三家和 rollback 适配已实现，作业 3120837 的 39 项通过是历史实测证据。当前缺口是特定特殊流局的完整合法事件链、真实轨迹与参考一致性。WP04 已有 JAX GAE，接下去验证 GPU 数值对照及含 padding 采样，而非再写一个 GAE。
3. **区分试跑与正式计分。**现在可以接 BC-v2 并提交已有 verify_gae.slurm；首个学习批次先验证真实轨迹回放及 CPU 数值一致性。正式评测前列明三类特殊流局事件链的覆盖与未验证路径；影响适用规则的缺口须解决或明确限制结论。
4. **两种效率分别报告。**建议研究样本效率按相同新有效学习决策数比较，追加学校算力按相同 GPU 小时的外部净得点及不确定性决定。二者排序可能相反，不能事后选横轴。正式协议在看结果前确认；本轮不替用户认定其已批准。
5. **第二段是另一个项目。**L0/L2/L3、语言复盘记忆、完整半庄平均顺位属于 teach-mahjong-with-language；不将其主终点或实验组混入当前独立单局净得点 ACH/PPO 项目。

GrillMe 的转述路径显示来源包名 `engineering-suite-grill-me`、版本 2.0.0、skill 路径 `skills/grilling/SKILL.md`，但它是导师 Mac 的插件缓存路径，不是公共下载地址。本机未发现对应 skill；未安装、也未声称执行了它的分轮审查流程。

本次只更新规划记录与本地忽略目录中的资产。无需覆盖超算文件；尚未加载 BC、安装依赖或运行训练。
