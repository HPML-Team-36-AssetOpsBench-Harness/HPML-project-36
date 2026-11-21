# Step 1 results, 2026-11-15 (Claude Sonnet 5)

Scenario IDs and scores only.

## Setup

- **Everything ran on Claude Sonnet 5.** That covers tagging (v2: MaintIE guidelines and relations), the term dictionary, and counting (label-once with 2 explore rounds). The idea: if Sonnet plus our method beats Opus stirrup, the method beats a bigger model.
- **Term dictionary:** 916 distinct terms, each classified 3 times by function, blind to how the notes were tagged.
  - 901 got a majority class; 15 stayed as tagged.
  - 213 mentions changed.
  - Terms with more than one class across notes: 40 before, 2 after.
- **Runs:**
  - Validation: 2 runs with the dictionary and 2 without.
  - Training: the 23 usable scenarios (kind B left out), 1 run with the dictionary.
- **Baselines:** the mentor's stirrup runs, one per scenario, with Opus 5 and Sonnet 5.
- **Dry run first on Claude Haiku 5.5** ($0.31): it confirmed the pipeline and prompt caching end to end.

## Results (mean closeness)

| Method | Val 13 | Val 11 (no unclear) | Val 7 clean | Val 4 kind A | Train 23 usable |
|---|---|---|---|---|---|
| Stirrup, Opus 5 | 0.577 | 0.604 | 0.682 | 0.467 | 0.481 |
| Stirrup, Sonnet 5 | 0.403 | 0.434 | 0.446 | 0.413 | 0.492 |
| Ours, Opus 5 (v1 tags, explore; earlier) | 0.655 | 0.675 | 0.637 | 0.740 | not run |
| Ours, Sonnet 5 | 0.500 | 0.537 | 0.555 | 0.505 | not run |
| Ours, Sonnet 5 + dictionary | 0.491 | 0.532 | 0.553 | 0.495 | 0.586 |

**Variation and exact matches:**
- Run-to-run spread on validation is about ±0.02. Without the dictionary the two runs scored 0.489 and 0.510; with it, 0.470 and 0.511.
- Exact matches: 1 per run, on both validation and training.

## Findings

1. **Same model, our method beats stirrup by about 0.1.** Validation 11: 0.532 against 0.434. Clean 7: 0.553 against 0.446. Training 23: 0.586 against 0.492.
2. **Sonnet with our method against Opus stirrup is mixed.** It wins on training (0.586 against 0.481) and loses on validation (0.532 against 0.604).
   - The single baseline runs swing a lot between splits. Opus stirrup scores 0.481 on training but 0.604 on validation; Sonnet stirrup goes the other way (0.492 against 0.434).
   - A second stirrup run would settle how much of this is noise.
3. **The term dictionary made tags consistent but did not change scores.**
   - It took the terms with more than one class from 40 to 2, but scored 0.491 against 0.500, inside the run-to-run spread.
   - It does no harm. Step 2 can still use it as the place where learned class rules live.
4. **Sonnet scores well below our Opus version on validation** (0.500 against 0.655). Both stirrups show a similar gap on validation, so most of it is the model.

## Cost (list price)

| Item | Cost |
|---|---|
| Tagging, Sonnet 5 | $3.91 |
| Dictionary, Sonnet 5 | $3.03 |
| Validation, no dictionary (26 runs) | $3.96 |
| Validation, dictionary (26 runs) | $3.74 |
| Training, dictionary (23 runs) | $2.80 |
| Haiku dry run | $0.31 |
| **Total** | **$17.73** |

Prompt caching served about 60% of the input tokens in the counting runs and 72–80% in tagging and the dictionary.
