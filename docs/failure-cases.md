# Failure cases

Agent failures, labeled by the earliest stage that went wrong: retrieval, planning, tool execution, interpretation, aggregation, formatting. Private scenarios: IDs and abstract descriptions only.

## From the public demo database (plan-execute, gpt-5.4-mini)

| Case | Stage | What happened | Fix type |
| --- | --- | --- | --- |
| Reasoning model (MiniMax-M3) | formatting | `<think>` output broke JSON argument parsing; all args fell back to `{}` | prompt / parser |
| Same query, two runs | planning | Different plans (`asset_ids` vs `asset_detail`) | needs multiple seeds |
| No-arg tool `sites` | tool execution | Hallucinated args (`site_1`, `CWC04013`) | prompt |
| Unknown asset / validation error | tool execution | Tool error still shown as `[OK]`; no replanning | code |
| `list_workorders` | tool execution | `page_size=None` failed validation instead of using the default | prompt / code |
| Chiller 6 work orders | interpretation | IoT says `Chiller 6`, WO says `CHILLER6`; lookup by IoT name finds nothing | prompt |
