# 中期报告：AssetOpsBench Agent Harness 与 Prompt Optimization

日期：2026-11-15。中文 review 稿；成员分工、评阅权限和在线 dashboard 链接仍待补全。

范围说明：本文记录 Yifan 的 Qwen API baseline、补跑和 GPU profiling；文中的“尚未运行 GEPA”仅指这条实验线。队友另有 Opus H1/H2 实验，见 [团队结果](../../results-2026-11-13.md)，不能据本文推断团队未做过 GEPA。后续 Qwen H1/GEPA 协议见 。

## 1. Title & Team

**项目标题：** Improving AssetOpsBench Agents with Auditable Harnesses and Prompt Optimization

| 姓名 | UNI | 角色 |
|---|---|---|
| Yifan Jiang | yj2996 | 待团队确定 |
| Zixin Wan | zw3258 | 待团队确定 |
| Zhangcheng Kang | zk2329 | 待团队确定 |
| Zixuan Kang | zk2325 | 待团队确定 |

## 2. Project Summary

### Project Goal

在不修改原始问题、源数据和参考答案的条件下，研究可审核的 agent harness 与 GEPA prompt optimization 能否在相同执行预算下提高 AssetOpsBench 的场景通过率，并衡量延迟、token 使用量和推理开销。

中期已完成原始 Stirrup 的全量固定预算 API baseline、17 个执行失败场景的独立补跑，以及小型 Qwen 的 GPU profiling 与推理配置消融。全部 64 个可用场景现已有完整答案。当前已有 GPU 组件测速改善；尚无 harness 或 GEPA 带来 agent 准确率提升的实验结果。

### Background Context

数据集包含 64 个可用场景：编号 1–65，其中 scenario 62 缺失。任务涉及工业维护工单的故障识别、动作分类、设备归属与计数。所有场景 manifest 对应的源数据均包含 1,076 个唯一工单和 118 个唯一资产。

任务 baseline 使用原始 **Stirrup code-enabled agent**，模型请求 ID 为 `tokenrouter/qwen/qwen3.8-max`。Agent 通过 MCP 获取数据文件，并在 Docker 中生成和执行脚本。本地 Apple M4 运行编排、数据库和代码容器；LLM 推理由远程 API 服务完成，其 GPU、dtype、量化和服务端 batch 设置未披露。

GPU 子实验在 Google Colab 的 Tesla T4 上运行 `Qwen/Qwen2.5-3B-Instruct`，用于可控的推理组件测量。它与远程 API baseline 使用不同模型版本和工作负载，分别报告。

### Optimization / Technical Methodology

1. **B0：原始 agent baseline。** 保持 Stirrup 源码、prompt 和工具不变，固定模型请求 ID、最大轮数与超时预算，保存轨迹、工作区、评分和配置。
2. **H1：可审核 harness，尚未完成比较实验。** 计划保留 record ID、纳入/排除判断及证据，检查覆盖，并用代码进行确定性汇总。
3. **H2：GEPA 指令优化，尚未运行。** 计划使用训练反馈提出指令候选，通过验证集选择，再在冻结的评估集合上比较。
4. **GPU 推理配置实验，已完成。** 比较 eager/no-cache、eager/cache 和 SDPA/cache，分别观察缓存、attention backend、上下文长度及 batch 的影响。主要 backend 对比固定 KV cache 开启。

GEPA 通过执行轨迹的自然语言反思提出和测试 prompt 更新，是后续方法参考；本次没有复现其论文中的收益。[GEPA 论文](https://arxiv.org/abs/2507.19457)

### Profiling, Benchmarking & Evaluation Tools

| 工具 | 本次用途 |
|---|---|
| Stirrup CLI、native trajectory | 执行 agent，记录答案、模型请求和工具调用 |
| Docker、CouchDB、MCP | 隔离脚本执行、重置场景数据库并访问数据 |
| SHA-256、数据库记录数、电源状态日志 | 核实输入、证据来源和环境中断 |
| 上游 `static_json` evaluator | 对返回答案进行结构化评分 |
| 去首尾空白的严格文本比较 | 单独记录字符串 exact match |
| GPU synchronize + `perf_counter` | 测量固定工作量的生成耗时 |
| PyTorch Profiler | 导出真实 CPU/CUDA trace 和算子表 |
| `nvidia-smi` | 独立采样 GPU 利用率、显存和功耗 |
| CSV、JSON、本地报告和图表 | 保存逐场景结果及配置；在线 dashboard 待补 |

### Project Links

- [团队主仓库](https://github.com/HPML-Team-36-AssetOpsBench-Harness/HPML-project-36)
- [团队 AssetOpsBench fork](https://github.com/HPML-Team-36-AssetOpsBench-Harness/AssetOpsBench)
- [研究计划与团队讨论](https://docs.google.com/document/d/1Ir6VaqJVZzohHQycc_mux8zrANZsuCIdYoms67okOUs/edit)
- [已执行的 Colab notebook](https://colab.research.google.com/drive/12Vy4KeIn7waI-ABVvskVz35Quht_Fvpf)
- **Experiment Tracking Dashboard：待补充评阅可访问的在线链接。** 本次已保存本地 CSV、配置、报告和图表；提交前需确认仓库、文档及 Colab 的评阅权限。

## 3. Current Progress

### 3.1 Baseline & Experimental Setup

已对全部 64 个可用场景建立固定预算 baseline。每个场景采用第一次未受已识别电源状态中断影响的已终止尝试；正常环境下的超时和连接错误保留为失败。

#### API baseline 配置

| 字段 | 实际配置 |
|---|---|
| 本地硬件 / OS | Apple M4，16 GiB 统一内存，macOS 26.6.2 arm64 |
| Agent / 源码 | 原始 Stirrup code-enabled；commit `566b9296a02fee21817665933ea1e5332f1371cd` |
| Python / 依赖 | Python 3.12.13；stirrup 0.2.0、mcp 1.26.0、openai 2.31.0、litellm 1.94.0 |
| 模型 / backend | `tokenrouter/qwen/qwen3.8-max`；OpenAI-compatible ChatCompletionsClient |
| 推理硬件 / dtype | 服务端未披露；不以本地 M4 代替远程推理硬件 |
| 工具与数据 | Docker 代码执行；每题加载 1,076 工单、118 资产，场景间重置数据库 |
| 代码镜像 | `sha256:e49557445306c1218823e869e1758f643fc5a445d0c7ad2ceba8c2c1eac46add` |
| Batch / 并发 | 本地一次执行一个 agent；服务端推理 batch size 未披露 |
| Context / output 预算 | 工作上下文 100,000 tokens，摘要阈值 75%；最大输出 64,000 tokens；预算不等于实际请求长度 |
| Sampling / seed | Provider 默认 temperature，未显式固定 API seed |
| 执行上限 | 最多 30 轮；agent 子进程预算 600 秒；客户端默认传输重试逻辑不变 |
| Warm-up / repetitions | 无独立预热；每场景分析一次未中断尝试，没有多 seed 重复 |
| 计时 | `perf_counter` 记录 agent 子进程耗时，含启动、请求、工具和脚本；不含前置加载、镜像构建及后置评分 |

输入文件、运行器和镜像均保存 hash。71 次已记录的数据加载均核实为完整的 1,076 工单和 118 资产；这证明数据库加载完整，不代表 agent 检索或正确判断了每条记录。

#### 环境中断与补跑处理

原始 600 秒集合共保留 **71 次尝试**，其中 **7 次**因完整休眠、restricted DarkWake 或受控暂停被排除，最终选择 64 次未受这些中断影响的尝试。

补充审查将 DarkWake 纳入标准，并统一检查全部记录；恢复选择依据是系统电源日志，而非答案或得分。第一次未中断的超时或执行错误仍然保留，不挑选较好的答案。没有通过“减去休眠时间”制造修正后的延迟。

最后场景 28 在开盖、98% 电量、低功耗模式关闭及临时防休眠条件下用电池续跑，电源差异单独记录。API 耗时用于描述本次运行，不作为严格控制主机供电条件的性能比较。

### 3.2 API Baseline Results

| 最终结果类别 | 场景数 | 含义 |
|---|---:|---|
| 返回答案且通过上游评分 | 5 | 正常完成并通过 `static_json` evaluator |
| 返回答案但未通过上游评分 | 42 | 正常完成；错误原因仍需结合轨迹和标注复核 |
| 超时 | 15 | 在 600 秒预算内未返回最终答案 |
| 连接错误 | 2 | 未获得模型回复或任务答案 |
| **合计** | **64** | 其中 47 个场景完成评分 |

| 评价指标 | 全部 64 个场景 | 仅 47 个返回答案的场景 |
|---|---:|---:|
| 上游 `static_json` 通过率 | **5/64 = 7.81%** | 5/47 = 10.64% |
| 严格文本 exact match | **4/64 = 6.25%** | 4/47 = 8.51% |

全量指标将超时和连接错误计为失败。47 个返回结果的条件通过率仅作补充，不替代全量结果。两个评分指标的差异来自 scenario 50：解析后的字典完全相同，但原始字符串格式不同；上游判定为严格结构匹配。团队仍需与导师确认最终采用的正式评分协议。

#### 超时：单独说明

15 个超时场景为：**6、13、31、32、39、40、41、42、47、49、56、57、59、60、65**。

这些是有效环境下的预算内未完成，不能当成已经返回但算错的答案。部分已审查日志显示模型进行了多轮回复、脚本正常退出后仍未提交最终答案，例如 31、32 分别出现 15 轮和 9 轮模型回复。因此，超时不等于完全没有服务响应；现有日志不足以把全部超时归因于某一服务、网络或推理原因。原始日志与工作区已保留，本轮已检查停止前阶段并完成独立补跑，结果见下文。

#### 连接错误：单独说明

场景 **29、30** 在首次未中断尝试中均记录 `Connection error`，约 110 秒后退出，没有模型回复、工具结果或最终答案。相关时间窗没有检测到完整休眠或 restricted DarkWake 重叠。

这两题保留为执行/连接失败，不能据此判断模型的语义能力。现有日志无法确定连接错误源于服务端、网络还是客户端；退出后的工具会话清理栈也不足以确定最初根因。

#### 1800 秒定向补跑与完整答案集
原始 600 秒 baseline 保持不变。本轮将单场景外层超时提高至 **1800 秒**，只补跑原先 15 个超时及 29、30 两个连接错误场景，各补跑一次。保持原始 code-enabled Stirrup、`tokenrouter/qwen/qwen3.8-max`、prompt、工具、数据、30 轮限制、并发 1 和 provider-default temperature；未固定 seed。每个场景为一次完整执行，无推理 warm-up；远端硬件、dtype、服务端 batch 仍不可见。

**17/17 均正常调用 `finish`，返回非空答案并完成评分**，没有新增超时或连接错误。每次加载均核对为 1076 条工单、118 条资产；系统电源日志审计未发现任何本轮尝试与 Sleep 或 restricted DarkWake 重叠。原 agent 源码未改动，新增调度脚本只处理失败场景选择、超时及电源检查，使用 `caffeinate` 防空闲休眠。

本轮平均耗时 **544.3 秒**，中位数 **495.4 秒**，最长 **1114.8 秒**。场景 6、47、56、60 分别耗时约 666、719、1115、1041 秒，超过旧的 600 秒上限；其余本次均在 600 秒内完成，因此不能将全部恢复归因于提高超时。29、30 的连接错误本次未复现，原日志不足以确定底层网络根因。49 原生成脚本的 `str.join()` 错误本次未复现。

| 记录集合 | 正常返回答案 | static_json 整题通过 | stripped-text exact match |
|---|---:|---:|---:|
| 原始 600 秒 baseline | 47/64 | 5/64（7.81%） | 4/64（6.25%） |
| 本次 1800 秒定向补跑 | 17/17 | 1/17（5.88%） | 1/17（5.88%） |
| 原 47 份答案 + 本次 17 份答案 | **64/64** | **6/64（9.38%）** | **5/64（7.81%）** |

合并集合是定向补跑后的完整答案集，**不是统一 1800 秒预算的一次性 64 场景评测，也不是 prompt optimization 的收益**。执行覆盖已补全，但正确率仍低，接下来的研究重点仍是语义判断、专家规则及标签一致性。上述 15 个超时与 2 个连接错误均指原始 baseline；当前补跑状态以本节为准。

[完整补跑报告](completion-recovery/report.md)；[64 场景指标](completion-recovery/scenario-metrics.csv)；[选用证据及 SHA256](completion-recovery/combined-selection.json)。

### 3.3 Profiling / Baseline Analysis

#### API 客户端耗时

以下统计基于上述固定配置下 **47 个完成评分的异质场景**：

| 指标 | 结果 |
|---|---:|
| agent 记录耗时均值 | 294.94 秒 |
| 中位数 | 266.36 秒 |
| p95 | 539.53 秒 |
| 每题“请求时长之和 / agent 耗时”比值的中位数 | 91.29% |
| 记录的代码调用时长之和，中位数 | 1.042 秒 |
| 直接 MCP 调用时长之和，中位数 | 1.094 秒 |

这说明在已完成的运行中，客户端记录的主要耗时位于 API 请求阶段。请求时间包含服务端处理、排队和网络等待等因素，不能解释为 GPU 计算占比。上述中位数分别计算，调用也可能嵌套，不能相加作为互斥的阶段分解。

耗时均值和分位数排除了未完成运行，存在完成样本选择偏差；不同场景也不构成同一任务的重复测量。47 份完成轨迹记录了 15,683,787 input tokens 和 399,482 output tokens；失败及被排除尝试的 usage 不完整，因此这些不是完整账单用量，尚不能给出可靠的美元成本。

### 3.4 First Optimization / Implementation Status

#### Qwen GPU profiling 配置

| 字段 | 实际配置 |
|---|---|
| 云环境 / 硬件 | Google Colab，Tesla T4；可见 VRAM 15,637,086,208 bytes |
| 模型 | `Qwen/Qwen2.5-3B-Instruct`，revision `aa8e72537993ba99e69dfaafa59ed015b17504d1` |
| dtype / 放置 | FP16；模型在 GPU，无 CPU offload |
| 软件 | Python 3.13.16；PyTorch 2.14.1+cu130；CUDA 13.0；Transformers 4.57.1；完整依赖已保存 |
| 对比组 | eager/no-cache、eager/cache、SDPA/cache |
| Batch / context | batch 1、4；输入 128、512、2048 tokens |
| 输出 / sampling | 固定生成 32 个新 tokens；greedy decoding |
| Warm-up / repetitions | 每配置预热 2 次、测量 5 次；18 配置共 90 次测量 |
| Seed / 顺序 | seed 20261114；配置顺序随机化一次，每配置独立预热 |
| 计时边界 | GPU 同步后的 `generate` 耗时；不含 tokenization、加载、profiler 和利用率采样 |

18 组配置全部完成，无 OOM。模型加载单次耗时 217.20 秒，单独记录，不计入生成测速。

**主要对比：固定 KV cache 开启，仅改变 attention backend。下表为均值 ± 样本标准差，单位秒，每格 n=5；共同配置见上表。**

| 输入 tokens | Batch | Eager + cache | SDPA + cache | 均值延迟比 |
|---:|---:|---:|---:|---:|
| 128 | 1 | 1.832 ± 0.032 | 1.440 ± 0.183 | 1.27× |
| 128 | 4 | 2.075 ± 0.178 | 1.563 ± 0.030 | 1.33× |
| 512 | 1 | 2.008 ± 0.194 | 1.529 ± 0.179 | 1.31× |
| 512 | 4 | 2.689 ± 0.212 | 2.145 ± 0.169 | 1.25× |
| 2048 | 1 | 2.897 ± 0.222 | 2.150 ± 0.180 | **1.35×** |
| 2048 | 4 | 6.085 ± 0.032 | 4.297 ± 0.123 | **1.42×** |

在相同 T4/FP16、2048 输入、batch 4、32 输出、预热 2 次及测量 5 次的设置下，eager/cache → SDPA/cache 的平均总输出吞吐为 **21.04 → 29.81 tokens/s**；五次测量中的最大 allocated-memory peak 为 **8.263 → 6.673 GiB**。Batch 总吞吐与单请求延迟分别解读。

缓存消融也显示明显差异：相同 T4/FP16、2048 输入、batch 1、32 输出、预热 2 次及测量 5 次时，eager/no-cache 为 **38.822 ± 0.130 秒**，eager/cache 为 **2.897 ± 0.222 秒**，均值延迟比为 **13.40×**。关闭缓存组用于观察重复计算开销，主要 backend 优化结果以上述开启缓存的对比为准。

#### Profiler 证据与质量检查

- 已导出真实 CPU/CUDA trace、算子表和独立的 `nvidia-smi` 采样。Profiler 与采样运行不计入上述测速均值。
- 在同一 T4/FP16 环境，单独以 512 input、batch 1、32 output 做 trace；每组另做 1 次预热和 1 次带 profiler 的生成。eager/no-cache 与 SDPA/cache 的 `aten::mm` CUDA 时间为 4.384 秒与 0.821 秒。两项设置同时改变，不能把全部差异单独归因于 SDPA。
- T4 上实际选用 CUTLASS memory-efficient attention kernel，不将其描述为 FlashAttention-2。
- 另做 prefill forward probe；它不是用户可见 TTFT，也不用于相减构造精确阶段分解。
- 三个配置组在 6 个公开合成维护动作例子上均为 6/6，标签一致。这只支持基本回归检查，不代表 AssetOpsBench 准确率或真实任务上的输出等价。

当前支持的结论是：在本次 T4 分配和固定工作量下，缓存与 SDPA 对推理组件有可测收益。只有一次 GPU 分配、每配置五次串行测量，因此不报告跨硬件泛化的加速保证或显著性结论。

#### Harness / GEPA 实现状态

本次新增了可恢复的 baseline 执行工具、环境审查、结果来源记录、评分汇总和 GPU notebook，15 项离线单元/集成检查通过。

尚未获得 H1/H2 的端到端比较结果，GEPA 尚未运行。先前有 18 个问题家族、32/12/20 的划分草案；新核对的队友分支已有冻结的 32/13/19 划分，保护六组已知近重复题。本次续跑复用该文件；不能把它描述成完整的 18 家族划分或未见测试。

## 4. Future Work

### Remaining Work & Experiments

1. 与导师确认 `static_json`、严格文本匹配及可能的 partial-credit 规则，固定主指标；超时、连接错误与返回答案错误继续分开报告。
2. 团队复核问题家族、划分和 exposure log，冻结训练/验证/评估协议。记录全部历史暴露；家族分组能减少近重复泄漏，但不能恢复未见测试。争取新场景，否则将结论限定为探索性评估。
3. 在训练场景实现最小 H1：逐记录 ID、判断证据、覆盖核验与代码汇总，再与原始 Stirrup 在相同预算下比较。
4. 固定预算后接入 GEPA，仅用训练反馈提出候选、验证集选择；冻结后再评价，不用评估轨迹反复调参。
5. 将 Qwen 3B 接入完整 agent，先验证工具调用与代码执行，再测真实场景质量。当前 GPU 组件数据不能替代小模型 agent baseline。
6. 在多次独立 GPU 分配上复测关键配置，并使用开发任务检查质量。为 API 增加请求级错误和 usage 记录，完善失败尝试的耗时与成本计量。
7. 补充评阅可访问的实验 dashboard、成员分工和项目权限；统一 README、计划与报告中的 Stirrup baseline 描述。

### Scope Adjustments

当前将工作分成两条可验证的实验线：API agent 的任务质量与执行可靠性，以及 Colab 小模型的推理性能。先完成一个固定任务模型下的 B0/H1/H2 比较，暂不同时展开完整模型规模扫描或多个新算法方向。

原始 600 秒 baseline 已建立，并已用独立的 1800 秒配置补跑全部 17 个执行失败场景。合并后 64/64 有完整答案，但该集合不是一次统一预算的全量评测；后续方法比较仍须固定共同预算。

## 5. Blockers & Limitations

| 问题 | 当前影响与处理 |
|---|---|
| 原始 15 个预算超时 | 1800 秒独立补跑均已完成；保留原始 600 秒预算失败记录 |
| 原始 29、30 连接错误 | 本次均已完成；原底层连接错误根因仍未确定 |
| 合盖休眠及 DarkWake | 已统一审查并排除 7 次受影响尝试，完整保留恢复来源；原始 calendar span 与 `perf_counter` 不混用 |
| 主机供电条件不完全一致 | 场景 28 电池续跑已单独记录；API 耗时仅作描述性分析 |
| 问题规则、专家习惯与标签一致性 | 历史诊断发现这些问题；缺少逐记录专家标签，不能将所有未通过题目归因于模型判断 |
| 全部历史轨迹已有团队接触 | 不能声称当前 64 题是对开发者完全未暴露的 held-out test；需要新场景，或明确评估的探索性限制 |
| 小样本与问题家族相关 | 64 题不等于 64 个独立家族；尚无多 seed、多环境重复或显著性证据 |
| 远程硬件与完整 usage 不可见 | 不作 API GPU 加速归因，也不提供不完整的美元成本估计 |
| GPU 子实验范围有限 | 一次 T4 分配、固定合成输入与六例质量检查；还需完整 agent 任务验证 |
| 成员角色、在线 dashboard 和评阅权限待补 | 提交前补全；本地结果文件不等于在线实验 dashboard |

## 6. Reproducibility & Evidence

- [API 完整分析与配置](api-baseline/analysis-report.md)
- [逐场景指标](api-baseline/scenario-metrics.csv)；[选用记录与来源 hash](api-baseline/selection.json)
- [API 验证记录](api-baseline/validation.json)
- [GPU 实测报告](../../../profiling/qwen/results-20261114/analysis-report.md)；[完整环境](../../../profiling/qwen/results-20261114/environment.json)
- [带输出的 notebook](../../../profiling/qwen/results-20261114/HPML_Qwen_GPU_Profiling.executed.ipynb)；大型原始结果 ZIP 与 CUDA trace 保留在 Git 外

原始问题、工单文本和轨迹保留在私有目录；本稿仅列配置与汇总结果。上述本地证据路径需在提交前整理为经授权、评阅可访问的附件或链接。
