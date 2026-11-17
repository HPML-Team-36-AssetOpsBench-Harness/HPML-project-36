# Qwen 最小适配：离线 review 记录

2026-11-17。仅代码与合成测试；未调用真实 API、未启动 Docker/scenario、未读取私有场景或 test19。下文为发布前的离线 review 记录；提交/PR 状态以 Git 记录为准，未授权合并。

## 本次改动

| 文件 | 改动 |
|---|---|
| `experiments/api_config.py` | 无 key 的显式 provider、endpoint、固定模型、批准的响应别名、费率、出处和计费 token 上界 |
| `experiments/gepa_one_round.py` | rollout/反思共用账本配置；controller 新运行及 resume 均要求 `--api-config`；resume 核对配置 |
| `experiments/shared_budget.py` | 每本账本冻结自身配置；按模型费率预留与结算；旧 nano 账本保持原费率；拒绝错误 usage/模型及未结算后的进一步调用 |
| `experiments/qwen-config.example.json` | 故意留空有效价格、endpoint 和计费上界的模板，无法直接运行 |
| `experiments/test_qwen_config.py` / `test_real_worker_synthetic.py` | 假客户端、合成账本、真实 worker 构造路径测试 |

原始 `AssetOpsBench/src` 未改动；原始 seed hash、工具、agent loop、30 turns、600 秒、64k 输出/100k context 和 scorer 不变。旧 `openai_train3.py` 仍为历史 nano 专用入口，没有被改造成 Qwen runner。

## 已验证

- rollout 与 reflection 请求实际使用配置中的 Qwen 模型与 endpoint，SDK retries=0；不是仅修改日志中的模型名。
- 缺少/无效价格、错误模型、带凭据 URL、配置中夹带 key 均被拒绝；没有 nano 价格回落。新 controller 在访问历史记录、私有输入或启动服务前验证配置。
- SDK 对象和映射形式的标准 Chat Completions usage 均可核算；缓存/推理 token 作为 prompt/completion 总数的子集，不重复累加；有 total 时检查加总一致。
- 缺少 usage、布尔/负数/超上界计数、冲突总数或细节、错误响应模型，均保留事前预留并中止；同一本显式配置账本不再放行下一次调用。真实 worker 的合成测试确认这些错误没有走到 scorer 或训练反馈。
- 每次调用先按完整计费上界预留；单轮 $2 或累计 $20 不足时，客户端调用前停止；API/超时错误也不清除预留。
- 混合历史按各自账本费率验证，只累加自身请求；不重复加 prior header，不清零、不重算 nano 历史；重复读取、恢复结转和备份去重通过既有/新增测试。
- 账本配置与重启配置不一致时拒绝；历史无 `api_config` 的 nano 账本仍按旧约定读取。旧费用文件未在测试中重写。
- 网络连接在新增的配置测试及 fake-worker 测试中被阻断；运行场景、答案、SDK 和 session 均使用合成替身。

## 验证证据

- 完整离线回归：`ASSETOPSBENCH_TEST_DIR=/absolute/path/to/AssetOpsBench uv run --with pytest pytest -q --ignore=scripts/experiments`：**161 passed，64.21 秒**。
- 最后针对配置、预算和历史结转回归：**45 passed，0.18 秒**。
- 独立 code-reviewer 检查适配相关文件，未发现需修复的问题；其 review 只认证代码机制，没有认证真实价格或 provider 响应。
- `git diff --check` 通过；原始 AssetOpsBench `git diff --exit-code HEAD -- src` 通过。

## 仍需确认，当前不启动付费调用

1. 新 TokenRouter key、真实 HTTPS endpoint、实际响应模型 ID/批准别名映射。
2. 确认的正数 input/output 费率、出处与硬计费 token 上界；不能用平均 usage 当作上界。未知价格模板必须继续拒绝启动。
3. 真实计费是否可由标准 prompt/completion 总数及所填费率保守覆盖。纯额度但未知单价、额外非 token 收费或其他 usage schema，本次没有提供放行旁路。
4. 新 key 下的真实工具调用兼容性仍待获准后的 smoke 验证；离线通过不代表已通过真实 Qwen 试验。

已有历史费用继续累计；换 provider 不重置 $20 上限。需要 review 的核心是配置字段、usage 语义及账本恢复行为，无须重新讨论或修改工单标答。

## 2026-11-17 再次复核（提交前记录）

重新阅读配置、usage/预算、controller/worker 异常传播及历史聚合路径；未发现本次适配需要修复的阻塞性问题。重点确认 Qwen 请求不调用历史 nano 的 `token_cost`，该函数只用于旧 pilot 历史；Qwen 缺配置时拒绝启动，缺失账本配置且模型为 Qwen 时也会拒绝。usage/模型错误抛出后不会产生可评分的 BoundRollout；fake-worker 用 scorer 未被调用和无 prediction 文件断言这一点。

本次针对配置、预算、历史结转、真实 worker 替身及 GEPA 接口重跑：**64 passed，24.91 秒**。原始 AssetOpsBench `src` 无 diff，`git diff --check` 通过。本次没有改生产代码或运行配置，只补充 review 记录；未提交、付费调用或读取真实场景/test19。

后续只需在 key、模型身份和计费确认后，新跑当前六题的同期 Qwen seed/candidate 对照；PR2 的全量历史结果和 GPU 组件实验保持原样。不必为这个 pilot 重跑全部 64 题。第一条训练 smoke 若配置及 checkpoint 身份完全一致，可纳入六条 seed 记录；否则单列且保留全部费用，不能覆盖失败记录。

## 最初独立发布范围（历史记录）

本次 Qwen PR 以 `codex/stirrup-gepa-pilot-base` 为 base，依赖 PR5 上已 review 的运行器/预算/反馈基础提交。PR diff 只包含 Qwen 配置适配和相关测试/文档；原始源码与历史工单分析不在此 diff。该基础分支尚未合并；不要直接将本 PR 当作可独立合入 main 的改动。此处“离线验证”仅指 Qwen 适配，基础代码曾用于早先的 nano pilot。本次发布没有新模型调用。

发布前在隔离 worktree 重新验证：基础依赖 **131 passed / 57.86 秒**；叠加 Qwen 适配后的完整合成回归 **161 passed / 62.91 秒**。独立 packaging review 的 45 项针对性测试通过；源码差异、私有数据边界及文档检查通过。

## 当前整合范围

按用户要求，PR6 现在直接以 PR2 的 `codex/midpoint-baseline-profiling` 分支为 base，统一承接 PR4、PR5、基础运行器及 Qwen 适配；不再只展示 Qwen 的局部差异。PR4、PR5 由 PR6 替代，不代表其代码已合并到 main。基础分支与旧 PR 分支保留，不删除。

完整性核对：`f349586`（PR4）、`799d149`（PR5）、`017d1e7`（基础运行器）、`5ee6b9e`（Qwen）都在 PR6 历史内；相对每个依赖提交均没有文件删除。调整 base 后预期为 40 个文件的完整实现 diff。整合只增加文档说明、调整 PR 元数据，不修改任何运行时代码、标答或评分。真实 Qwen 仍未验证，不合并、不启动 smoke、付费实验或 test19。

整合前重新运行完整离线合成回归：**161 passed / 65.07 秒**。本次提交仅修改 4 份 Markdown 文档；与 Qwen 提交 `5ee6b9e` 比较，运行时代码逐文件无差异。关闭旧 PR 前须核对远端 PR6 的新 base、全部文件列表和依赖 head 归属。
