# API baseline completion recovery — 2026-11-15

本轮只补跑原 baseline 的15个超时及2个连接错误场景；17/17均正常结束并返回非空答案。与原来47个已完成场景合计64/64有完整答案。所有64份选用trajectory均调用finish。

## 配置与改动

- 保持原始 code-enabled Stirrup、Qwen API模型、prompt、工具、数据及30轮限制。
- 单场景外层超时从600秒提高到1800秒；并发仍为1。
- 新增独立调度脚本 experiment-tools/run_completion_recovery.py；优先跑连接失败29/30，逐场景检查开盖、电源，使用caffeinate防空闲休眠。
- 校验源commit、Docker镜像、全部输入hash和原始选用结果hash；原agent仓库没有修改。
- 每个失败ID只补跑一次；不因答案错误继续尝试，不覆盖原600秒baseline。

## 结果

- 本轮17/17正常完成，0超时、0agent_error；系统电源审计0受休眠影响。
- 平均544.3秒，中位数495.4秒，最长1114.8秒。
- 本轮超过600秒的场景：[6, 47, 56, 60]。
- 本轮static_json通过1/17；stripped-text exact match通过1/17。
- 合并完成记录static_json通过6/64（9.38%）；stripped-text exact match通过5/64（7.81%）。

| Scenario | 之前状态 | 本轮秒数 | 轮数 | finish | static_json通过 |
|---|---|---:|---:|---|---|
| 6 | timeout | 666.0 | 16 | yes | true |
| 13 | timeout | 383.1 | 13 | yes | false |
| 29 | connection error | 228.4 | 11 | yes | false |
| 30 | connection error | 521.7 | 18 | yes | false |
| 31 | timeout | 497.3 | 15 | yes | false |
| 32 | timeout | 388.9 | 14 | yes | false |
| 39 | timeout | 594.7 | 24 | yes | false |
| 40 | timeout | 584.3 | 13 | yes | false |
| 41 | timeout | 451.3 | 17 | yes | false |
| 42 | timeout | 376.0 | 16 | yes | false |
| 47 | timeout | 718.7 | 26 | yes | false |
| 49 | timeout | 436.1 | 19 | yes | false |
| 56 | timeout | 1114.8 | 26 | yes | false |
| 57 | timeout | 315.7 | 9 | yes | false |
| 59 | timeout | 438.6 | 10 | yes | false |
| 60 | timeout | 1041.2 | 25 | yes | false |
| 65 | timeout | 495.4 | 20 | yes | false |

## 排查结论与限制

原15个超时均只执行到第9–20轮，未到30轮上限。本轮其中4个确实使用超过600秒才完成；其余本次在600秒内完成，说明运行路径及API等待存在波动，不能把所有恢复归因于增加超时。原超时只有控制台日志，没有终态trajectory，因此无法精确还原原运行的逐调用耗时。

29/30原先在首个模型响应前报Connection error，本次均恢复并正常完成。原CLI未保存底层网络异常链，无法确定当时是本机网络、代理还是服务端连接故障。未修改网络库或假称修复根因。

49原有生成脚本str.join() takes no keyword arguments错误，本次未复现；本轮代码执行返回均为0，无需对agent代码或prompt打补丁。

完成率不等于正确率。合并结果是原47个完成记录加17个定向补跑，不是统一1800秒预算的一次性64场景独立评测，也不能当作prompt优化收益。原600秒baseline保持47完成、15超时、2连接错误、static_json 5/64、stripped-text 4/64。

远端API的硬件、dtype、服务端batch未知；temperature使用provider default，未固定seed。模型推理发生在API端，本机caffeinate只能防空闲休眠，不能阻止合盖休眠。

## 证据

- summary.json：原始/补跑/合并统计。
- scenario-metrics.csv：64场景选用记录和耗时。
- combined-selection.json：每个选用结果、trajectory及评分文件的SHA256。
- 原始补跑证据：local-workspace/private-data/runs/api-baseline64-completion-20261115。
