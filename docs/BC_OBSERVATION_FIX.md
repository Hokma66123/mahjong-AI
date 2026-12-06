# BC观测兼容补丁：2026-11-22

## 原因和范围

交互作业3219661：7项BC、6项日志核验测试通过；3项GPU GAE含27组随机对照通过。BC首次编码因RoundState.shanten_current_player缺失失败，未完成前向/对战，没有summary。checker_exit=1由缺少summary引起，不是实际结算对账失败。

固定MahJax773e9e的observation.py以Shanten.number(state.players.hand[current_player]).astype(int8)生成shanten_count。本补丁用相同计算（返回原整数，之后由原编码器转float32/6），不调用完整原生观测以避免不必要的逐弃牌向听/等待表计算。它是明确版本化的“当前手牌重算”约定，不能证明与旧版本可能过期的缓存逐值一致，也不能声称复现原BC的外部强度。

通过trace内部代理提供旧字段；所有其他字段委托原状态。代理只供编码器读取，不进入env.step/observe，不写回真实状态。保留原vendor源码及其hash。参考编码器也显式使用该视图，因此差分检验是同代码/同兼容语义封装对照，不是独立引擎或历史缓存等价性证明。

## 修改文件（全部运行增量）

| 本地绝对路径 | 超算目标 | 改什么/作用 |
|---|---|---|
| C:/Users/25153/Documents/ChatGPT/mahjax/mahjong_zero/bc_observation.py | ~/mahjong-zero/training/mahjong_zero/bc_observation.py | 新增惰性导入的向听计算及编码只读代理视图；compatibility id为mahjax773e9e-current-hand-shanten-v1 |
| C:/Users/25153/Documents/ChatGPT/mahjax/mahjong_zero/bc_policy.py | ~/mahjong-zero/training/mahjong_zero/bc_policy.py | encode入口改为兼容编码；权重/网络/动作分布不变 |
| C:/Users/25153/Documents/ChatGPT/mahjax/mahjong_zero/verify_bc.py | ~/mahjong-zero/training/mahjong_zero/verify_bc.py | 原上游对照显式使用同一兼容约定；summary记录兼容版本 |
| C:/Users/25153/Documents/ChatGPT/mahjax/tests/test_bc_observation.py | ~/mahjong-zero/training/tests/test_bc_observation.py | 3项CPU代理测试、3项可选设备测试：已知牌形/四席/JIT-vmap、原生观测向听对照、特征槽位和归一化、对手暗手数组扰动 |
| C:/Users/25153/Documents/ChatGPT/mahjax/scripts/verify_bc.slurm | ~/mahjong-zero/training/scripts/verify_bc.slurm | 新增观测测试；BC_RUN_NAME允许新结果目录，避免覆盖失败证据 |

新增本说明无须上传执行。字段存在性静态审查：obs_lean/obs_v2读取的state/players/round_state字段中，只有旧向听字段缺失；报告C:/Users/25153/Documents/ChatGPT/mahjax/work/deploy/bc-observation-field-audit.json。字段存在不等于语义全部验证，方法/API行为还需实际运行。

## 本地测试与局限

61项：46通过，15项可选设备测试跳过；Python编译检查、diff空白检查通过。vendor hash测试仍通过。打包五文件hash逐项验证，清单强制LF，无CR。GPU3项新观测测试没有在本地执行，未宣布补丁已经在GPU通过。

手算样例（都是结构测试，不是完整可打的环境状态）：112233m445566p77s和牌=-1；去掉一张7s听牌=0；1122m3344p55s东南西为五对三散张，一向听=1；一组明副露对应的暗手111222333m5p为单骑听牌=0。期望原始值[-1,0,1,0]，编码槽scalars[8]除以6。合成状态测试不验证副露合法事件链。

## 上传与运行

本地work/deploy/bc-obs-fix-20261122.zip → ~/mahjong-zero/bc-obs-fix-20261122.zip。逐项manifest为work/deploy/bc-obs-fix-manifest.tsv（完整绝对路径）。以前全量包不含本修复；不要再解压旧包覆盖补丁。原来的255项清单中两个Python文件及Slurm文件的hash将不再适用，这是有意版本更新；本次以补丁清单校验五个文件。

补丁ZIP SHA256：4497a9273c0b74d18d894c183d6fd5ccd07915a15dd2cc4a43a3a80abe18bf4e。

```bash
(
set -e
cd "$HOME/mahjong-zero"
module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$HOME/mahjong-zero/envs/mahjax"
echo '4497a9273c0b74d18d894c183d6fd5ccd07915a15dd2cc4a43a3a80abe18bf4e  bc-obs-fix-20261122.zip' | sha256sum -c -
tar -czf "bc-obs-before-$(date +%Y%m%d-%H%M%S).tar.gz" training/mahjong_zero training/tests training/scripts
python -m zipfile -e bc-obs-fix-20261122.zip .
sha256sum -c bc-obs-fix-files.sha256
cd training
python -m unittest discover -s tests -p 'test_bc_observation.py' -v
)
```

CPU应3通过3跳过（GPU项稍后显式开启），跳过不得算通过。如果旧会话设置了MAHJONG_RUN_BC_OBS_TESTS=1，CPU前先unset该变量，避免在登录节点执行设备测试。

仍在分配的GPU节点时（先hostname、echo "$SLURM_JOB_ID"确认，不能仅凭有变量判断）：

```bash
cd "$HOME/mahjong-zero/training"
export SLURM_SUBMIT_DIR="$PWD"
export SLURM_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-1}"
export TMPDIR="$HOME/mahjong-zero/tmp/bc-$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
export BC_RUN_NAME="bc-obsfix-${SLURM_JOB_ID}-$(date +%Y%m%d-%H%M%S)"
printf '%s\n' "$BC_RUN_NAME" > bc-last-obsfix-run.txt
bash scripts/verify_bc.slurm > "$BC_RUN_NAME.log" 2> "$BC_RUN_NAME.err"
BC_EXIT=$?
echo "BC_SCRIPT_EXIT=$BC_EXIT"
```

没有可用GPU分配时，不在登录节点运行bash脚本，直接sbatch scripts/verify_bc.slurm，由新作业号产生新输出目录。

```bash
cat "$BC_RUN_NAME.log"
cat "$BC_RUN_NAME.err"
python -m json.tool "runs/$BC_RUN_NAME/summary.json"
python scripts/check_bc_artifacts.py "runs/$BC_RUN_NAME"
echo "checker_exit=$?"
```

换终端后BC_RUN_NAME可用cat bc-last-obsfix-run.txt找回；它只是路径记录，不是运行成功证明。

## 用户核验门槛

7BC+6核验器+6观测+3GAE测试全部OK且无skip；BC_SHANTEN_ORACLE_OK: [-1, 0, 1, 0]；两条BC_HAND_OK；BC主入口PASS与独立ARTIFACT_CHECK_PASS；脚本退出0；summary兼容版本为mahjax773e9e-current-hand-shanten-v1。原始持分/供托继续按先前说明手算。不达到条件不进入下一里程碑。

对手暗手扰动只检查所改数组不影响编码，不是全面隐私证明；原生向听对照共用同一个MahJax向听引擎，独立手算牌形用于补充验证。全部通过也只支持首次兼容推理/对账，不支持棋力或全规则正确性结论。

## 2026-12-06：首次观测补丁GPU失败与JIT导入修复

用户回传3299243日志：7项BC与6项日志核验通过。6项观测测试5通过1 ERROR；已知向听[-1,0,1,0]、四席/更新测试通过；原生对照测试遇UnexpectedTracerError，泄漏点为obs_v2模块级DORA_NEXT初始化。原因：兼容入口在JIT追踪中首次惰性导入该模块，模块级数组捕获tracer。流程在观测测试停止，未执行本轮后续GAE或BC两局；不得宣称观测全部通过。

修复：bc_observation新增make_bc_encoder主机端工厂，在jax.jit之前导入Shanten和obs_v2并捕获函数；返回的encode无导入。bc_policy调用工厂后再jit。test_bc_observation在首次编译外准备工厂，检查DORA_NEXT不是Tracer，并以jax.checking_leaks检查首次编译。没有修改vendor、向听语义、奖励或容差。本地61项46通过15跳过；编译、包内三文件hash、LF清单检查通过。GPU修复待复测。

增量包C:/Users/25153/Documents/ChatGPT/mahjax/work/deploy/bc-jit-fix-20261206.zip → ~/mahjong-zero/bc-jit-fix-20261206.zip。SHA256 a8ad3392e350318ca13de39478fcf556c835830216852d1f8fe7771969c7ab62。含bc_observation.py、bc_policy.py、tests/test_bc_observation.py三文件，同名覆盖至training下；清单bc-jit-fix-files.sha256。以前全量/观测包不含此修复，勿重新覆盖。保留失败输出，以新的BC_RUN_NAME完整重跑verify_bc.slurm。参照对照仍是同源代码兼容性，不是独立规则验证。
