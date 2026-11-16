# Offline H1 / GEPA diagnosis — 2026-11-15

User-requested post-pilot inspection, not a new experiment. No new model calls, no test access, no changes to production prompts, tags, data or scoring. Detailed record-level evidence remains outside Git. Validation content has now informed diagnosis; any subsequent method changes must report validation as development evidence.

## Paired comparison

The same9 originally completed scenarios have mean closeness0.5312 baseline vs0.5216 H1 (delta−0.0096);4 improved,5 worsened. Strict passes remain1/9, with different passing IDs. This is one observed pass, not evidence of stable regression.

| Scenario | Baseline | H1 | H1 − baseline |
|---|---:|---:|---:|
| 5 | .3491 | .3302 | −.0189 |
| 12 | .6385 | .7178 | +.0793 |
| 14 | .2125 | .0498 | −.1627 |
| 19 | 1.0000 | .8889 | −.1111 |
| 25 | .0000 | 1.0000 | +1.0000 |
| 27 | .4573 | .4913 | +.0340 |
| 53 | .6667 | .0000 | −.6667 |
| 55 | .8857 | .2835 | −.6022 |
| 63 | .5714 | .9333 | +.3619 |

Source: checksummed CSVs in [the pilot bundle](experiments/2026-11-h1-gepa/README.md). Scenarios53/55 are the largest losses; this is not uniform deterioration. The later GEPA seed evaluation used the same instruction, but some per-scenario scores changed substantially. No run-level confidence interval or significance claim is justified from these selected single-pass comparisons.

## Mechanisms established by code and offline replay

- **53: relation direction/semantics.** The script requires a whole-to-part edge connecting a named assembly to a replaced component. The predicted cache frequently has the opposite direction or no such edge; no required join survives. Direction-only perturbation restores candidates but also admits excluded connections, so it is diagnostic rather than a valid repair.
- **55: grouping granularity.** The script maps component classes directly to broad groups, ranks an expanded group set and permits a record in multiple groups. The original Stirrup script restricted groups to examples in the question and used exclusive assignment. The latter fits the reference better, but the question does not fully specify the grouping vocabulary/granularity. Separate execution mistakes from interpretation disputes; do not hard-code reference groups.
- **14: selection gate and default branch.** A literal-token entity filter excludes related descriptions, followed by an overly broad default category. Removing that default changes outputs but does not resolve the discrepancy because predicted class assignments also differ from the reference convention.
- **19: action-object binding.** A contained substance is mistaken for replacement of its container. The code computes containment evidence but fails to use it as an exclusion. A targeted offline exclusion removes the observed false positive; that is not a universal rule to exclude all containers with substances.
- **5: unknown activity is treated as substantive maintenance.** All records without activity tags go into one category; reference category totals also differ from total retrieved records. Keep the benchmark score and flag the denominator/interpretation dispute rather than inventing a reference record-level partition.
- **13: directly checkable conservation failure.** Selected-record count differs from the sum of the four output counts. The script outputs top categories plus the original other bucket without folding remaining categories into other. Its fixed sensor-class whitelist also omits some classes present in the cache.
- **6/56/57/63: overly broad or incomplete predicates.** Containment is confused with maintenance target; different entity indices are used without a true part-to-whole check; nested mentions and singular-only patterns distort target classification; a person class is treated as a named trade. These are observed code mechanisms, not complete attribution of every reference discrepancy.
- **12/27: category/relation dependence.** Fixed predicted categories can omit valid concepts, while broad proximity fallback may attach defects to unrelated objects. Missing expert record-level decisions prevent a complete false-positive/false-negative audit.

All13 saved counting scripts were replayed against frozen inputs without model inference. Counterfactual variants are validation-informed mechanism probes, not new held-out scores. Long-description source fields are empty in this dataset; projection of that field is not an observed cause of these failures.

## Why the GEPA pilot produced no gain

- Available training pool7, but the single proposal sampled only train44; it did not optimize across all7 or all32 training scenarios.
- That reference is zero. Current ratio closeness gives every nonzero numeric prediction zero credit, so it provides no graded signal among incorrect counts. Training scores were0→0; complete training prediction scripts were not persisted, so whether raw errors became smaller is unknown.
- GEPA requires strict minibatch improvement; the tied proposal was discarded before full validation. Only the seed was fully validated and retained. The96-call cap was not reached (86 used); the one-proposal limit was the relevant search restriction.
- Only code-writer instructions were optimized. The fixed predicted tag cache and tagger could not be changed. The proposed instruction largely reinforced existing tag-first rules, which cannot reliably repair faulty classes/relations.
- No repeated candidate validation was performed. Standalone H1 vs GEPA seed differences are run variation under the same instruction, not optimized-candidate effects.

## Recommended next experiment

Add training-derived/schema-derived invariants first: total conservation, relation orientation, target binding, nested-entity handling and lexical coverage. Inspect/fix predicted annotation consistency separately and account for retagging cost. Use diverse training minibatches and predefine informative zero-case feedback without changing official reported metrics. Freeze repetitions and budget before a larger search; evaluate reserved test only after method freeze, retaining the historical-exposure caveat. Do not infer that GEPA is ineffective from this smoke pilot.
