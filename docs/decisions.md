# Decisions

## Milestone M0 (2026-12-26)

- Config files are TOML, read with the standard library, so no YAML dependency is needed.
- Libraries from PLAN.md section 3 are added to `pyproject.toml` in the milestone that first uses them.
- The model is pinned by repository revision and SHA-256 in `configs/model.toml`. The choice of publisher is awaiting the owner's confirmation.
- `prompt_hints` is off, because llama-server otherwise may append text to the prompt.
- `cache_prompt` is off for the smoke check, because reuse can change logits slightly. Revisit for bulk generation, where it costs speed.
- With thinking off, llama-server echoes the template's empty `<think>` block into the answer text. The client removes exactly that prefix and rejects any other thinking text. Raw responses are saved unchanged.

## Open questions for the owner

Before milestone M1:

1. `m2_domain` needs at least 90 error-free accepted labels for its first Holm rejection, about 450 random draws at 20% coverage. `m3_transfer` also samples only above its threshold, so H2 mixes the benefit of transfer with that of targeted sampling. Add a comparison that separates them?
2. The score is fitted on the same source domains that the methods use to choose thresholds, so source risk may look too low. Cross-fit source scores?
3. `m1_global` uses no target labels, so its violation is 0 or 1 per domain. Report its uncertainty across domains instead of across draws?

Before milestone M2:

4. Tuning prompts or graders on the pilot domains conflicts with rule 3 when they are held out later. Excluding pilot questions leaves PubMedQA with 800.
5. Top-k, top-p, min-p and prompt caching for sampled answers need fixed values.
