# Step 2 results, 2026-11-15

Scenario IDs and scores only. Follows [results-2026-11-15-step1.md](results-2026-11-15-step1.md). The test split has **not** been run.

## Summary

- **The win is the scheme examples, and it needs no answers.**
  - The public MaintIE scheme lists example terms for each class: 350 terms appear under exactly one class, such as "oil" as WearProtectingObject. `--scheme-examples` gives every such term that class in every note.
  - With Claude Sonnet 5 it raised validation from 0.500 to 0.581, and training (23 usable scenarios) from 0.586 to 0.694.
- **Sonnet with our method now beats Opus stirrup**, on all 13 validation scenarios (0.581 against 0.577), on the 11 without the unclear pair (0.629 against 0.604), and on training (0.694 against 0.481). The exception is the 7 clean validation scenarios, where Opus stirrup's single run scores 0.682.
- **Everything learned from training answers failed to transfer, so it was dropped:** term edits learned with GEPA, counting rules learned with GEPA, and the term dictionary.
- **Final setup, chosen on validation:** Sonnet 5 tags and answers, scheme examples, code writer given the guidelines and the term report, exact-key check, 2 explore rounds. All of it is answer-free.

## Validation and training (mean closeness)

| Setup | Val 13 | Val 11 | Val 7 clean | Val 4 kind A | Train 23 | Runs |
|---|---|---|---|---|---|---|
| Stirrup, Opus 5 | 0.577 | 0.604 | 0.682 | 0.467 | 0.481 | 1 |
| Stirrup, Sonnet 5 | 0.403 | 0.434 | 0.446 | 0.413 | 0.492 | 1 |
| Opus 5, first tags, program of 2026-11-13 | 0.655 | 0.675 | 0.637 | 0.740 | not run | 2 |
| Opus 5, first tags, current program | 0.586 | 0.614 | 0.579 | 0.675 | 0.633 | 2 |
| Sonnet 5, own tags (step 1) | 0.500 | 0.537 | 0.555 | 0.505 | not run | 2 |
| Sonnet 5, own tags + dictionary (step 1) | 0.491 | 0.532 | 0.553 | 0.495 | 0.586 | 2 (train 1) |
| **Sonnet 5, own tags + scheme examples (final)** | **0.581** | **0.629** | 0.601 | 0.677 | **0.694** | 2 (train 1) |
| Sonnet 5, + scheme + learned counting rules | 0.566 | 0.615 | 0.603 | 0.636 | not run | 2 |
| Opus 5, first tags + scheme + learned counting rules | 0.594 | 0.605 | 0.562 | 0.681 | not run | 2 |

"Current program" means the program after 2026-11-14:
- The code writer also gets the annotation guidelines and a term report.
- It has a format check that re-asks once.
- Prompt caching is on.
- The exact-key check is in.

## What each piece did

| Piece | Uses training answers? | Result |
|---|---|---|
| Scheme examples (`--scheme-examples`) | No | Big gain: validation +0.08, training +0.11 |
| Exact-key check (re-ask when keys differ from the question's quoted names only in case) | No | Fixed a training scenario that had scored 0 (30: 0 to 0.92 with Opus) |
| Guidelines given to the code writer | No | Turning it off dropped training from 0.694 to 0.637 (Sonnet + scheme) |
| Term report given to the code writer | No | Turning it off dropped training from 0.694 to 0.636 |
| Term dictionary (each term classified once, by majority vote of 3) | No | No gain (validation 0.491 against 0.500) |
| GEPA on term edits (`optimize/knowledge_gepa.py`) | Yes | Leave-one-out gain +0.001 on training; stopped by the 0.02 rule |
| GEPA on counting rules (`optimize/rules_gepa.py`) | Yes | +0.08 on training, where it learned, but none on validation (Sonnet 0.566 against 0.581; Opus 0.594 against 0.586); dropped |
| Voting (pick the run that agrees most with the others) | No | No gain (0.644 against 0.655) |

## Notes

- **Why Opus's first tags did better on substances.** Those tags already follow the scheme examples: applying them changes 8 mentions, against 60 in Sonnet's tags. A free check confirmed it. Re-running Opus's saved validation code on Sonnet's tags scored 0.579; with the scheme examples applied it scored 0.644, close to the 0.655 on Opus's own tags.
- **Validation is noisy.**
  - One Opus setup scored 0.636 and 0.552 on its two runs.
  - Two scenarios score all or nothing: 25 has an answer key of 0 and 0, so any non-zero answer scores 0.
  - Most of the gap between the 2026-11-13 program and the current program on Opus comes from one scenario plus such flips. On training, both inputs added on 2026-11-14 help.
- **The learned rules overfit.** Both learning loops worked as designed: GEPA improved training, and the guards and validation caught that the gains did not transfer. With 21 usable training scenarios there is too little signal to learn conventions that generalize.

## Cost (list price, step 2 only)

| Item | Cost |
|---|---|
| Opus 5 runs, first tags (training and validation) | $14.91 |
| Opus 5 validation, scheme + rules | $8.94 |
| GEPA, counting rules (Sonnet) | $5.91 |
| GEPA, term edits (Sonnet, stopped early) | about $0.40 |
| Sonnet 5 scheme runs (validation, training, 2 ablations) | $12.98 |
| Sonnet 5 validation, scheme + rules | $4.13 |
| **Step 2 total** | **about $47** |

Total for steps 1 and 2 is about $65.

## Next

**Final test, once** (plan step 5): run the final setup and the same setup without scheme examples on the 19 test scenarios, 2 runs each, about $12. Use `evaluation/run_final.py`, the only path that opens the test split. It waits on an explicit go-ahead.
