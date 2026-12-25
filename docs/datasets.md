# Datasets

Checked on 2026-12-26 against the repositories and files themselves. Raw files are pinned by commit and SHA-256 in `configs/`, and are never committed.

| | FinQA | PubMedQA (human-labelled set) |
|---|---|---|
| Source | github.com/czyssrs/FinQA at `0f16e286` | github.com/pubmedqa/pubmedqa at `1cbae8e9` |
| Licence | MIT | MIT |
| Access | Public files in the repository | Public file in the repository |
| File used in the pilot | `dataset/dev.json`, 883 questions | `data/ori_pqal.json`, 1,000 questions |
| Gold field | `qa.exe_ans` (computed) and `qa.answer` (annotator's text) | `final_decision` |
| Answer type | Number; 10 of 883 are yes or no | Yes 552, no 338, maybe 110 |
| Gold evidence | `qa.gold_inds`: sentences and table rows | None used |
| Family | finance | biomedical |
| Median context | About 690 words | About 200 words |

## Notes

**FinQA**
- The two gold fields disagree by more than 5%, after allowing for percent scaling, on 58 of the 883 dev questions. Some are sign differences and some are errors in one field, such as "73.7%" against 5929.17. The grader accepts either, which can accept a few wrong answers.
- The annotator's text is empty for 12 questions, so only the computed value is used there.
- All 442 text evidence ids in the dev split point to the sentence they quote.
- The pilot uses the dev split, so the test split is untouched for the main experiment.

**PubMedQA**
- `LONG_ANSWER` is the paper's conclusion and gives the answer away. The loader never reads it into the schema.
- Pilot questions are excluded from the main experiment, which leaves 800.

## Grading

| Type | Rule (`src/labelbudget/grade`, version `g1`) |
|---|---|
| Number | The answer must contain exactly one number. It matches within 0.5% of the gold value, or if correct rounding explains a gap of at most 5%. The sign must match. |
| Percent | "12.6%" means 0.126. If the question or a gold answer mentions a percentage, a bare "12.6" also counts. |
| Scale words | "9.1 billion" also matches 9100, because tables are often in millions. |
| Class | Exact match after removing case and punctuation. |
| Anything else | Unparseable, which counts as an error. This includes answers cut off by the token limit. |
