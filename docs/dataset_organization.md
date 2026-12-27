# Dataset organization and answer sheets

`scripts/datasets.py organize` scans verified parts and writes a versioned tree under
`runtime/datasets/`:

```
runtime/datasets/
  manifest.json
  answer_sheets/
    success/<scenario_id>.json
    recovery/<scenario_id>.json
    truthful_failure/<scenario_id>.json
    unverified/<scenario_id>.json
    failed/<scenario_id>.json
  scenario_configs/<scenario_id>.json
  sft/
    sft.jsonl                 # all verified training rows (success + recovery + truthful failure)
    success.jsonl
    recovery.jsonl
    truthful_failure.jsonl
    provenance.json
    media/
  rtpo/
    preferences.jsonl  train.jsonl  eval_heldout.jsonl  chosen.jsonl  rejected.jsonl  manifest.json
```

Each verified answer sheet contains all 16 required fields: scenario ID, task family, environment
configuration, initial public observations, user instruction, expected inspection steps, complete
tool calls, tool arguments, expected tool results, recovery steps, final verification, correct
final response, physical success criteria, replay-verification result, difficulty and failure
modes addressed. Verified answer sheets are not overwritten in place.

Categories are never mixed: unverified and failed attempts have no SFT rows, and truthful
failure/clarification rows are kept separate from successful and recovery rows (while remaining
in the verified training file with their own metadata category/outcome).

Datasets can be published to a private Hugging Face dataset repository or zip archive and loaded
in Colab (`DATA_SOURCE = "hf"` / `"url"` / `"local"` / `"rebuild"`). `scenario_configs/` allows
`scripts/datasets.py regenerate` to recreate cases from saved seeds and scenarios.
