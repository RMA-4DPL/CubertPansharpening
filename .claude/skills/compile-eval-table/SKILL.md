---
name: compile-eval-table
description: Compiles model evaluation .txt output files (e.g. model_results_regression.txt, model_results.txt, model_results_noqnr.txt written by scripts/evaluate_model.py) in this cubert_pansharp repo into a copy-pastable markdown comparison table. Use this whenever the user asks to build, compile, generate, or "give me" a results table, markdown table, or comparison table of model evaluation metrics (PSNR, SSIM, SAM, QNR, D_s, D_lambda, inference time) for one or more models/datasets/scenarios (e.g. "800", "800_ba", "wald", "wald_full", "wald_x2") — even if they don't mention the script by name. Also use it to refresh/regenerate a table after rerunning an evaluation, or to add a newly-finished model's results to an existing table. Never hand-transcribe numbers from result files or from your own context into a table — always run the script, since eyeballing many decimal values is unreliable and this script exists specifically to avoid that.
---

# Compile eval table

Wraps `scripts/compile_table.py`, which parses the tab-separated header + trailing
`mean` row of `evaluate_model.py` output files and renders a markdown table. Column
values are matched by name, not position, so it's robust to whichever columns a
given result file happens to have.

**Always run the script rather than reading the numbers yourself and writing the
table by hand.** These files have 7-10 decimal columns per row; transcribing them
from context is exactly the kind of repetitive, easy-to-transpose-a-digit task this
script was written to eliminate.

## 1. Locate the result files

Result files live at:
```
~/ssd/UniBwM/<dataset_root>/outputs/<model>_<dataset>_<variant>/<result_filename>.txt
```

- `<dataset_root>` is `cubert_scenario_30m` (UniBwM) or `scene_1_storkow_2026` (Storkow).
- `<dataset>` in the directory name is `cubert30m` or `storkow` respectively.
- `<model>` is one of `bicubic`, `gs`, `hysure`, `daem`, `mossfuse`, `rcam`, `snlsr`, `inr`
  (there can be extra variants like `rcam_fusion_cubert30m_800_v2_heavy` — if a plain
  `rcam_<dataset>_<variant>` directory exists, prefer that one unless the user says otherwise).
- `<variant>` matches what the user asked for, e.g. `800`, `800_ba`, `wald`, `wald_full`,
  `wald_x2`, `wald_full_x2`.
- `<result_filename>` is usually `model_results_regression.txt` (the QNR-regression
  variant used in this repo's recent work) — use that unless the user names a different
  one (`model_results.txt`, `model_results_filtered.txt`, `model_results_noqnr.txt`, or a
  cross-dataset file like `model_results_regression_storkow.txt`).

If you're not sure a directory/file exists, check first (`ls`/`find`/Glob) rather than
guessing — result files are missing or still headers-only right after a fresh eval run
crashes partway through, and compile_table.py will raise a clear error if the `mean` row
isn't there.

## 2. Run the script

From the repo root:

```bash
python3 scripts/compile_table.py \
  "Bicubic=~/ssd/UniBwM/cubert_scenario_30m/outputs/bicubic_cubert30m_800/model_results_regression.txt" \
  "GS=~/ssd/UniBwM/cubert_scenario_30m/outputs/gs_cubert30m_800/model_results_regression.txt" \
  "HySure=~/ssd/UniBwM/cubert_scenario_30m/outputs/hysure_cubert30m_800/model_results_regression.txt" \
  "DAEM=~/ssd/UniBwM/cubert_scenario_30m/outputs/daem_cubert30m_800/model_results_regression.txt" \
  "MossFuse=~/ssd/UniBwM/cubert_scenario_30m/outputs/mossfuse_cubert30m_800/model_results_regression.txt" \
  "RCAM=~/ssd/UniBwM/cubert_scenario_30m/outputs/rcam_cubert30m_800/model_results_regression.txt" \
  "SNLSR=~/ssd/UniBwM/cubert_scenario_30m/outputs/snlsr_cubert30m_800/model_results_regression.txt" \
  --title "UniBwM (cubert_scenario_30m) - Genuine SR 400->800"
```

Each positional argument is `"Label=path"`. Only include the models the user actually
asked for, in the order they should appear as rows — a consistent, human-friendly label
convention already used in this repo is `Bicubic, GS, HySure, DAEM, MossFuse, RCAM,
SNLSR, INR`.

Build one invocation **per dataset** (UniBwM and Storkow don't belong in the same table
unless the user explicitly asks for a combined one) and, if comparing multiple scenarios
(e.g. `800` vs `800_ba`), one invocation per scenario too — that matches how these tables
have been produced and read so far in this project.

Flags:
- `--wald`: pass this when the result files come from the Wald protocol (`wald`,
  `wald_full`, `wald_x2`, `wald_full_x2` variants) — those were produced by a version of
  `evaluate_model.py` that never records an `Inference(ms)` column, so this flag omits
  that column instead of filling every row with `N/A`. Omit `--wald` for `800`/`800_ba`
  (genuine super-resolution, no ground truth) and any other variant that does have
  inference timing.
- `--title "..."`: optional markdown heading printed above the table; good default is
  `"<Dataset name> (<dataset_root>) - <scenario description>"`.
- `--output <path>`: optional, also writes the markdown to a file. Only use this if the
  user wants a saved file — otherwise the table in chat is the deliverable.

Run `python3 scripts/compile_table.py --help` if you need the exact current CLI contract
(argument names, defaults) rather than assuming it matches what's written here.

## 3. Present the result

The script prints a ` ```markdown ` fenced block (optionally preceded by a `### title`
line). Relay that fenced block to the user as-is — don't reformat, re-round, or
re-transcribe its contents. If you ran it for multiple datasets/scenarios, show each
table under its own heading, in the order the user cares about.
