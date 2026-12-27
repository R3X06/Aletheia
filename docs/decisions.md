# Decisions

## Milestone M0 (2026-12-26)

- Config files are TOML, read with the standard library, so no YAML dependency is needed.
- Libraries from PLAN.md section 3 are added to `pyproject.toml` in the milestone that first uses them.
- The model is pinned by repository revision and SHA-256 in `configs/model.toml`. The choice of publisher is awaiting the owner's confirmation.
- `prompt_hints` is off, because llama-server otherwise may append text to the prompt.
- `cache_prompt` is off for the smoke check, because reuse can change logits slightly. Revisit for bulk generation, where it costs speed.
- With thinking off, llama-server echoes the template's empty `<think>` block into the answer text. The client removes exactly that prefix and rejects any other thinking text. Raw responses are saved unchanged.

## Milestone M1 (2026-12-26)

Approved by the owner, and written into PLAN.md:

- Section 6: added the `fixed_test` baseline, so H2 can separate the benefit of source domains from that of sampling only above the threshold.
- Section 5: source scores will be cross-fitted. To be implemented with the score in milestone M2.
- Section 7: `m1_global` reports violation as yes or no per domain, with its interval across domains.

Implementation choices:

- A question is accepted when its score is at or above the threshold, so tied scores are accepted or refused together.
- The labels a method draws come from the evaluator's oracle, which enforces the budget and counts every draw.

## Milestone M2 (2026-12-26)

Approved by the owner:

- Pilot questions never enter the main experiment. FinQA's come from its dev split; PubMedQA keeps 800 of 1,000. Prompts and graders were still tuned on these two domains, which is a limitation when they are held out.
- Sampled answers use temperature 0.7 with every other sampler off. llama-server's defaults are not neutral, and include a repeat penalty of 1.1 that also affects greedy answers.
- The end-of-answer token counts in the mean and minimum log probability features.

Implementation choices:

- Prompt caching is on. On three questions (nine calls) with one slot on the laptop CPU, caching left every answer and total log probability unchanged to five decimals. This has not been checked with parallel slots on a GPU.
- Retrieval is BM25 over chunks of about 120 words, keeping the best five in document order. It needs no extra model or dependency.
- The prompt has one format instruction per domain. It never depends on a question's gold answer or gold answer type.
- The self-check feature is the total probability of "yes" as the first token, not rescaled by the probability of "no".
- A run can only be resumed with identical settings, model, llama.cpp build and backend.
- The hand-check sheet leaves out our own grade, so it cannot sway the owner.

### GO / NO-GO (2026-12-27): NO-GO

Source: run `20261226T122958Z-pilot-d6a179`, report `20261227T134416361872-1baf`, grader `g1`, prompt `qa-v1`.

**The grades were checked by Claude, not the owner.** PLAN.md section 4 asks for the owner's own check; the owner chose to have Claude do it. Claude wrote the grader and had already seen its grades, so this check is not independent and must not be reported as a human check.

- Agreement: FinQA 57 of 60 (exact 95% interval 86% to 99%), PubMedQA 60 of 60 (94% to 100%). Marks and notes are in `claude_check.csv` beside the grades.
- Two FinQA grades looked too strict: "0.2%" for a fall of 0.2 percentage points, and "37.4%" for a gold of -0.374 (a judgement call about the sign). One looked too lenient: "60.01%" for 60.40%, inside the 0.5% tolerance because the second gold value is 60.3%.
- Reversing all three leaves the result unchanged. The grader has not been changed or frozen.

The test: is there a threshold with at most 5% error at 20% coverage or more?

| Domain | Accuracy | Passes | Lowest error at 20% coverage or more |
|---|---|---|---|
| FinQA | 29% | No | 45.0% (18 of 40 accepted) |
| PubMedQA | 69% | Barely | 4.8% (3 of 63 accepted) |

- FinQA would pass at 40 accepted only if at least 16 of those 18 errors were grading mistakes.
- PubMedQA passes only when 60 to 63 answers are accepted. The threshold was picked on the same questions, and the exact 95% interval at 63 is 1.0% to 13.3%, so this is weak evidence.
- Each domain's score was fitted on the other domain alone. The main experiment will have more source domains.
- All needed evidence was retrieved for 177 of 200 FinQA questions, and only 56 of those were answered correctly, so retrieval is not the main cause.
- Estimated generation time for 12,000 questions on Kaggle: 5.0 hours at this prompt's speed, assuming the other domains take as long on average. Letting the model show its working would take longer.
- Next fix, in the order PLAN.md gives: settle the disputed grading cases, then improve the prompt on development data. Both are drafted below.

### After the NO-GO: grader `g2` and prompt `qa-v2` (2026-12-28)

These do not change the verdict above. A new pilot run is needed for that.

**Grader `g2`.** Applied to the pilot's 400 answers, it changes 3 FinQA grades: `7301` and `0.2%` become correct, `60.01%` becomes wrong.

- "0.2%" is accepted for 0.2 percentage points, unless the question asks for a percentage or a ratio.
- A left-out "thousand" or "million" is accepted when the gold value is at least 1,000,000.
- When one gold value is a rounded copy of the other, the rounded one gets no extra tolerance.
- A wrong or missing sign is still wrong.

**Prompt `qa-v2`.** FinQA answers now show brief working, then a last line `Answer: ...`; only that line is graded and compared between samples. The PubMedQA prompt is unchanged. `max_tokens` rises from 64 to 512. The mean and minimum log-probability still cover the whole output, so for FinQA they now include the working.

**Laptop trial.** Run `20261227T134840Z-prompt-trial-5a574f`, `summary.json`: 24 FinQA development questions outside the pilot, main answer only, both prompts graded with `g2`.

| Prompt | Correct | "No answer" | Mean output tokens | Median time, first 12 questions (CPU) |
|---|---|---|---|---|
| `qa-v1` | 9 of 24 | 4 | 5 | 19 s |
| `qa-v2` | 16 of 24 | 3 | 96 | 38 s |

- `qa-v2` gained 8 questions and lost 1 (exact McNemar p = 0.039). The sample is small: the exact 95% interval for 16 of 24 is 45% to 84%.
- No answer was cut off and every reply had its `Answer:` line.
- This measures accuracy only. It does not show whether the score can now pick out answers with at most 5% error.
- Later timings are left out because the laptop ran low on battery and slept during the trial.
- These 24 questions have now been used to judge the prompt, so they should not be used in the next pilot check.

**Second pilot.** `configs/pilot2.toml`: 200 new FinQA development questions, skipping the 224 already used, and the same 200 PubMedQA questions as before. The new `skip` setting counts along the same seeded order. None of these questions enter the main experiment.
