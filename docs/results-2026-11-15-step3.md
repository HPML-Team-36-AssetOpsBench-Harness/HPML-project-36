# Step 3 results, 2026-11-15: what is left to gain

Scenario IDs and scores only. Follows [results-2026-11-15-step2.md](results-2026-11-15-step2.md). The test split has **not** been run.

## Summary

- **One more label-free gain: the tags check (`--tag-check`).**
  - Sometimes the counting code ignores the tags and only matches words in the note text, even though the code writer is told to count by tag classes. The tags check catches that code and asks once more.
  - Over the 9 runs where it fired, the mean score rose from 0.48 to 0.67: 4 runs went up, 1 went down, and 4 were unchanged.
  - It fires in about 1 run in 12, so expect about +0.02 on a whole split.
- **Review-and-repair (`--review-rounds 1`) hurts, so it stays off.** On training it changed 5 answers: 1 went up and 3 went down (mean 0.665 → 0.648).
- **Learning tag conventions from training answers is used up.** Free checks of about 450 tag edits, nested spans and voting found no gain worth keeping.
- **The final setup is now:** Sonnet 5 tags and answers, scheme examples, guidelines and term report in the code writer, exact-key check, tags check, 2 explore rounds, no review. All of it is answer-free.

## Paid checks, measured within each run

Each run saves the answer before and after the re-ask (`first_answer` and `reasks` in the per-scenario JSON). The effect is then measured on the same run, free of run-to-run noise. That noise is large: one setup scored 0.636 and 0.552 on two identical validation runs.

| Check | Runs | Fired | Score before → after (all runs) | Cost |
|---|---|---|---|---|
| Tags check, training 11 and 51, 3 runs each | 6 | 5 (new code kept in 3) | 0.495 → 0.652 | $1.25 |
| Tags check, validation 14 and 57, 3 runs each | 6 | 2 (new code kept in 2) | 0.544 → 0.638 | $1.41 |
| Tags check plus review, all 23 usable training scenarios | 23 | 2 | first code 0.658 → after tags check 0.665 → after review 0.648 | $5.60 |

- **Scenario choice:** these four scenarios were picked because their earlier code read no tag at all.
- **Validation:** results there are used only to accept or reject.
- **Fallback:** if the re-asked code still reads no tags, the first code is kept.

## Free checks (saved code re-run on modified tags, no model calls)

| Idea | Result | Decision |
|---|---|---|
| Move condition terms between failed, degraded, undesirable state, process and property, with each term seen 3 or more times and scheme example terms left alone (84 candidates) | Best single edit +0.017 on training. Most edits only move the failed-state total that scenarios 1 and 49 share, so the 2-scenario guard is weaker than it looks. | Rejected: too little signal, and some top edits contradict the scheme |
| Change activity classes of terms seen 3 or more times (352 candidates) | Best +0.007; the top edits make no sense | Rejected |
| Nested object spans as in guideline 2.3.6 (both "centrifugal pump" and "pump") | Adds 258 spans; training +0.0005, or −0.005 when relations are copied too | Rejected |
| Voting: pick the answer that agrees most with the others | Training (3 samples) 0.656 → 0.673; validation (4 samples) 0.573 → 0.560 | Rejected |

- **Tag density:** our tags have 2.8 entities and 1.7 relations per note. The MaintIE paper reports 3.2 and 2.2 for the expert corpus. Most of the gap is nested spans, and adding them changed nothing, as the table shows.
- **Conclusion:** the remaining errors are mostly in how each question is read, plus expert choices that only one scenario reveals. No learning method from 23 training answers can tell those apart from noise.

## Cost

| Item | Cost |
|---|---|
| Tags check (2 small runs) | $2.66 |
| Review-and-repair run (training) | $5.60 |
| A run stopped after a few seconds (wrong scenario list) | under $0.50 |
| **Step 3 total** | **about $8.50** |

Total for steps 1 to 3 is about $74.

## Next

**Final test, once** (plan step 5): run the final setup and the same setup without scheme examples on the 19 test scenarios, 2 runs each, about $11. Use `evaluation/run_final.py`, the only path that opens the test split. It still needs an explicit go-ahead.

```
uv run python -m evaluation.run_final --program label_once --explore-rounds 2 --repeats 2 \
    --task-model anthropic/claude-sonnet-5 --scheme-examples --tag-check --baseline-model claude-opus-5 \
    --name final_sonnet_scheme --threads 4 --max-tokens 32000
uv run python -m evaluation.run_final --program label_once --explore-rounds 2 --repeats 2 \
    --task-model anthropic/claude-sonnet-5 --tag-check --baseline-model claude-opus-5 \
    --name final_sonnet_noscheme --threads 4 --max-tokens 32000
```
