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
