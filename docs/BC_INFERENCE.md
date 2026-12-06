# BC-v2 首次 GPU 推理与独立单局验收

日期：2026-11-08。尚未取得本次 GPU 执行结果。

## 修改内容和证明范围

| 文件 | 修改与作用 | 最终执行/检查 |
|---|---|---|
| mahjong_zero/bc_policy.py | 新增固定权重大小/hash 校验；校验成功后才反序列化；惰性导入 JAX/Flax；封装原版 v2 观测、256×10 网络和合法分布 | BCPolicy.infer；不使用 BC 附带 value 头作为 RL critic |
| mahjong_zero/verify_bc.py | 新增两局 BC 四席推理；逐动作对照独立加载的固定上游源码；记录动作、实际行为概率、四席奖励和持分 | python -m mahjong_zero.verify_bc；用原有审核器逐步对账，超过 2000 步明确失败，不伪造终局 |
| mahjong_zero/vendor/__init__.py | 新增第三方包命名空间，不在导入时加载 GPU 包 | Python 包解析 |
| mahjong_zero/vendor/tanyaodojo/__init__.py | 新增固定上游组件包入口 | Python 包解析 |
| mahjong_zero/vendor/tanyaodojo/net_lean.py | 复制固定版原网络，不改结构和默认行为；实例化时显式 256×10 | 前向推理 |
| mahjong_zero/vendor/tanyaodojo/obs_lean.py | 复制原基础特征，不改语义 | v2 观测内部调用 |
| mahjong_zero/vendor/tanyaodojo/obs_v2.py | 复制原 v2 特征；只将 obs_lean 导入改成相对导入 | 输出 34×36 平面、32 标量 |
| mahjong_zero/vendor/tanyaodojo/LICENSE、LICENSING.md | 保留上游授权说明 | 阅读和随源码分发 |
| mahjong_zero/vendor/tanyaodojo/SOURCE.json | 保存上游提交及原文件/纳入文件 SHA256 | 防止引用错文件；不是对第三方恶意篡改的安全证明 |
| tests/test_bc_policy.py | 新增 5 项 CPU 测试：合法分布、强制动作、非法输入、错误权重不反序列化、源码校验 | unittest |
| scripts/verify_bc.slurm | 新增单 GPU 作业，检查固定 MahJax；运行 5 项 BC CPU 测试、3 项 JAX GAE、两局 BC 验收 | sbatch；不安装依赖、不训练 |
| pyproject.toml | 将许可和来源 JSON 加入包数据，避免 pip 安装后缺文件 | 本轮直接在源码目录运行，无需重新 pip install |
| .gitignore | 忽略 runs/ 中轨迹和 GPU 结果 | 防止误提交运行产物 |

完整原始上游作为差分参照，不从原 PPO 训练脚本 import。对照的是同一观测/网络算法的两种封装，不是独立麻将引擎，也不证明隐藏信息不泄漏、全部动作语义正确、BC 强度或完整规则覆盖。两局可能没有涵盖全部动作类别。下一阶段仍须补特征/动作/隐藏信息的独立检查，真实轨迹 GAE 对照、padding、配对评测和采样器。

本地结果：47 项测试，35 通过，12 项 GPU/JAX/MahJax 测试跳过。Python 编译检查和 diff 空白检查通过。本地没有 JAX/Flax，不能声称推理成功。

## 上传方法：一个准备好的 ZIP

本地：`C:/Users/25153/Documents/ChatGPT/mahjax/work/deploy/bc-v2-upload.zip`
超算：`~/mahjong-zero/bc-v2-upload.zip`

ZIP 内含本次运行所需文件（已有 training 项目为前提）、已验证权重和完整固定版上游源码。解压会新增本次 BC 文件，并覆盖已有的三份 GAE 文件为当前本地版本；不覆盖原有记账/单局环境文件，不包含 .git，不更改 Git 历史。

全部本地来源 → 远端位置在同目录的 `bc-v2-upload-manifest.tsv` 逐项列出；包括上游每个文件。不要上传 work 整个目录。文档、.gitignore、pyproject 的工程修改不需上传即可运行本次作业。

在超算登录节点执行（解压和依赖元数据检查不是 GPU 计算）：

```bash
cd ~/mahjong-zero
python -m zipfile -e bc-v2-upload.zip .
cd ~/mahjong-zero/training
module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$HOME/mahjong-zero/envs/mahjax"
python -m pip check
python -m pip show jax jaxlib flax
```

先 module/conda 激活再执行解压也可以；系统 python 不支持 -m zipfile 时用 `unzip -o bc-v2-upload.zip`。本轮不需要 Optax。Flax 已安装时先保留现有版本，用真实推理验证，不盲目升级。缺少 Flax 时先执行下面的保守安装；这会锁住已有发行包，尤其 JAX/CUDA 插件，不允许安装器擅自升级它们。若 dry-run 冲突则停止，把错误发回，不要去掉约束。

```bash
python -c 'import importlib.metadata as m; from pathlib import Path; Path("bc-existing-constraints.txt").write_text(chr(10).join(sorted({d.metadata["Name"]+"=="+d.version for d in m.distributions() if d.metadata.get("Name")}))+chr(10))'
python -m pip install --dry-run -c bc-existing-constraints.txt flax==0.10.7
# 仅在 dry-run 成功且报告不改变原有包时执行：
python -m pip install -c bc-existing-constraints.txt flax==0.10.7
python -m pip check
```

若超算不能连接软件源，回传完整错误；需要按目标 Linux/Python 版本准备 wheel，不能上传 Windows wheel。不要运行原上游 cloud_setup.sh 覆盖已有环境。

提交：

```bash
cd ~/mahjong-zero/training
ls -l scripts/verify_bc.slurm mahjong_zero/bc_policy.py mahjong_zero/verify_bc.py
ls -l ~/mahjong-zero/assets/bc_v2_g186.pkl
sbatch scripts/verify_bc.slurm
```

将 JOB_ID 换成 sbatch 返回的实际数字：

```bash
squeue -j JOB_ID
cat bc-check-JOB_ID.log
cat bc-check-JOB_ID.err
sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed
cat runs/bc-check-JOB_ID/summary.json
```

## 通过条件

- 5 项 CPU BC 测试、3 项 GPU GAE 测试通过且无跳过；GAE 显示 27 组随机对照通过。
- 设备为 GPU，版本为 JAX 0.6.2 / MahJax 0.1.6；两局均输出 BC_HAND_OK。
- 输出 PASS: BC_V2_INFERENCE_AND_KYOKU_AUDIT；summary 状态 PASS，四个行动席均覆盖。
- 日志无 traceback，Slurm COMPLETED，ExitCode 0:0。unittest 的正常进度输出到 .err 不代表失败；已有 XLA autotuning 警告也应结合最终结果判断。

summary.json 包含参数量、依赖、源码hash、差分误差、原始点数及残棒；hand-0.jsonl/hand-1.jsonl 保留决策记录用于诊断。尚未保存完整观测或完整环境状态，不能把这些日志称为任意状态的完整检查点恢复或独立牌谱回放。


## 作业 3155106 后的最小修复

GPU GAE 已通过（3 项、27 组随机对照），Flax 为 0.10.7。BC 在上游动态模块导入阶段失败：原加载器未先登记 sys.modules，造成 Flax/dataclasses 解析异常。修复后 CPU BC 测试现在为 7 项；全套 49 项中 37 通过、12 跳过。尚未确认 BC GPU 前向和两局结算通过。

本次只覆盖以下两个文件，其余文件不需重新上传：

| 本地绝对路径 | 超算目标 | 修改作用 |
|---|---|---|
| C:/Users/25153/Documents/ChatGPT/mahjax/mahjong_zero/verify_bc.py | ~/mahjong-zero/training/mahjong_zero/verify_bc.py | 动态加载前登记模块，失败回滚登记 |
| C:/Users/25153/Documents/ChatGPT/mahjax/tests/test_bc_policy.py | ~/mahjong-zero/training/tests/test_bc_policy.py | 新增 2 项 CPU 加载回归测试 |

先在 training 下运行 `python -m unittest discover -s tests -p test_bc_policy.py -v`，应为 7 项 OK。然后运行原命令 `sbatch scripts/verify_bc.slurm`。按新作业号查看 bc-check-JOB_ID.log、bc-check-JOB_ID.err、sacct 和 runs/bc-check-JOB_ID/summary.json。不要使用 3155106 的旧结果目录判断新作业。原全量上传包也已同步本修复，避免未来重传旧文件。
