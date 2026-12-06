# 并行完整局回报的padding验收

目的：完整局cohort中不同桌异步结束，结束桌仅填充，不增加奖励、折扣、duration或优势。当前只实现returns层，非collector、softmax安全、actor mask、环境RNG调度。

文件：mahjong_zero/jax_advantages.py修改可选valid_steps；mahjong_zero/cohort_returns.py新增主机完整局校验和去padding oracle；tests/test_cohort_returns.py新增3CPU2设备测试。全部映射见C:/Users/25153/Documents/ChatGPT/mahjax/work/deploy/padding-check-manifest.tsv。

本地71项54通过17跳过；编译/zip/hash/LF通过；GPU部分待执行。每桌真实行必须非空前缀，最后真实行恰好终局，无局内reset。padding garbage先安全替换（NaN不能靠末尾乘0清掉），反向scan保持五carry原值，五输出为0。gamma按真实事件计算。

人工样例：并行3桌分别2/4/6步；第1桌0席行动后1席行动并支付[-8,+8,0,0]，lambda=gamma=1，target应[-8,+8]，首步duration=2。随后4行padding即使NaN、player=-999、terminal=true，输出仍0，真实两步结果不变。GPU oracle抽出真实前缀分别调用原NumPy GAE，不把padding交给原参考。

上传包work/deploy/padding-check-20261206.zip至~/mahjong-zero同名，SHA256 236748d1033c67387afa1d36bd55a11b8c1b9100ae66fbc542b2014c8193ecc0。先备份现有jax_advantages.py，解压后sha256sum -c padding-check-files.sha256。CPU：unset MAHJONG_RUN_PADDING_TESTS; python -m unittest discover -s tests -p test_cohort_returns.py -v，3通过2跳过。GPU：export MAHJONG_RUN_PADDING_TESTS=1 JAX_PLATFORMS=cuda; python -m unittest discover -s tests -p test_cohort_returns.py -v，5通过无跳过及PADDING_EQUIVALENCE_OK。随后MAHJONG_RUN_JAX_TESTS=1运行test_jax_advantages.py，3通过，验证旧无mask路径不退化。再对旧真实两局运行check_bc_returns.py --jax --output新目录，证明修改未破坏已验收路径；不要覆盖原输出。

设备测试只证明合成异步/污染padding与参考匹配，不证明实际环境collector正确；通过后再接多桌环境状态、行为版本与RNG，仍须真实采样集成测试。
