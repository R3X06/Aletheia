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

## Open questions for the owner

Before milestone M2:

1. Tuning prompts or graders on the pilot domains conflicts with rule 3 when they are held out later. Excluding pilot questions leaves PubMedQA with 800.
2. Top-k, top-p, min-p and prompt caching for sampled answers need fixed values.
3. The end-of-answer token has a log probability too. Include it in the mean and minimum features?
