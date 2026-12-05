# Risk annotation v2: scoring with AI models

The v2 reference scores come from **several AI models, not people**. Each model scores the same clauses blind,
and the consensus (median) sets the rules v2 weights (`docs/rule_recalibration_plan.md`, section 4).
Agreement between models shows a consistent reading of the clauses, not legal correctness, and models can
share blind spots. Label the results as AI scores everywhere.

## What each model sees

Only the prompt files, nothing else from the repository:

| Set | Prompts | Clauses |
|---|---|---|
| Tune | `data/annotations_v2/tune/prompt_part1.md`, `prompt_part2.md` | 72 tune clauses + 8 repeats |
| Overlap | `data/annotations_v2/overlap/prompt_part1.md` | 26 of the 76 #36 validation clauses, renumbered |

Each prompt is self-contained (under 45,000 characters): the instructions (`data/annotations_v2/prompt_header.md`),
15 worked examples from **train** contracts (`data/annotations_v2/worked_examples.csv`), and the clauses. No
rule scores, weights, signals or old annotations appear in them. Rebuild with
`python notebooks/rule_recalibration.py prompt`.

## Which models

- **At least 3 different models**, ideally from different companies, so they don't share one training recipe.
- **Not the model that chose the worked examples.** It would be scoring against its own answer key.
- The model that scored the first tune reference (`results/rule_validation/llm_reference/`) may take part,
  but only with these new prompts, so every model gets the same instructions and examples.
- Use each model once per set. A second run of the same model is a consistency check, not another annotator:
  save it as `ai_<name>_run2.csv` outside the set folder, or leave it out entirely.

## How to run each model

1. Start a **fresh chat**. Turn off memory, custom instructions and web search if the tool has them. Don't
   attach files.
2. Paste the prompt parts in order (same chat, or a fresh one each; every clause is scored on its own).
3. Save the CSV the model returns **exactly as returned** as `data/annotations_v2/<set>/ai_<name>.csv`, one
   file per set. If the answer came in two parts, put them in one file with a single header row; don't change
   anything else. If a row is missing or malformed, ask the same chat to re-send the whole CSV; don't fix it
   by hand.
4. Add a row to `data/annotations_v2/models.csv`: `name` (as in the file name), `model`, `version` (as shown by
   the tool), `run_date`, and optional `notes` (tool used, anything unusual).

## Then

`python notebooks/rule_recalibration.py agreement` (and `--set overlap`) checks every file and measures how
well the models agree with each other and with themselves on the repeats, **before** anything is compared
with the rules. `apply` comes after that.
