# Poetic Constraints on LLM Reasoning

A completed study of how poetic constraints on an LLM's **visible**
reasoning affect answer accuracy on GSM8K and LogiQA v2. The repository
contains the data-preparation, generation, scoring, adherence-evaluation,
analysis, and regression-test code used for the final experiment.

The public, self-contained methods/results summary is
[`docs/methods_and_experiments.md`](docs/methods_and_experiments.md).
Raw model outputs and generated reports are intentionally not tracked.

## Results at a glance

On 100 held-out test questions (50 per dataset, identical across models):

- Fixed-phrase devices were the easiest to follow. Anaphora reached 96–100%
  adherence in every model × dataset cell; epistrophe was near-ceiling except
  on LogiQA for the smaller local models.
- Form/sound constraints hurt the local models most on GSM8K. Relative to
  prose reasoning, Qwen fell from 96% accuracy to 10% under alliteration and
  26% under rhyme or corrected meter; Llama fell from 80% to 54%, 76%, and
  30%, respectively. GPT-4o was much more robust.
- Four of 30 poetry-vs-prose paired McNemar comparisons remained significant
  after Holm correction, all negative GSM8K effects: Qwen alliteration,
  Qwen rhyme, Qwen meter, and Llama meter.
- Joint success (correct **and** adherent) was the bottleneck: meter had no
  joint successes for Llama/Qwen, while rhyme and alliteration were low on
  the local models.
- A post-hoc prose→rhyme rewrite substantially improved Qwen GSM8K accuracy
  over direct rhyme generation (+64 percentage points), while matched
  two-shot demonstrations had mixed effects.
- The original meter prompt was corrected and re-run. Main analyses use the
  corrected prompt; original rows are retained only as the supplementary
  `meter_v1` comparison.

## Study design

| dataset | task | splits used | license |
|---|---|---|---|
| GSM8K (`openai/grade-school-math`) | grade-school math word problems | train / test | MIT |
| LogiQA v2 (`csitfun/LogiQA2.0`) | multiple-choice logical reading comprehension | train / validation / test | CC BY-NC-SA 4.0 |

| model | backend | decoding | output cap |
|---|---|---|---:|
| Qwen2.5-7B-Instruct-4bit (pinned revision) | MLX local | greedy | 1,024 tokens |
| Llama-3.1-8B-Instruct-4bit (pinned revision) | MLX local | greedy | 1,024 tokens |
| GPT-4o `gpt-4o-2024-08-06` | OpenAI API | `temperature=0` | 1,024 tokens |

Final conditions: `answer_only`, `prose_reasoning`, `line_breaks`,
`anaphora`, `epistrophe`, `alliteration`, `rhyme_scheme`, and `meter`.
The five devices were selected from an eight-device screening study.
`prompts/meter_v1.txt` preserves the original meter prompt used before the
post-hoc prompt correction.

| phase | workload |
|---|---:|
| zero-shot main study | 2,400 generations |
| corrected-meter re-run | 300 generations |
| post-hoc prose→rhyme rewrite | 300 cells (295 generated; 5 blocked sources) |
| matched two-shot rhyme/prose extension | 600 generations |

## Documentation

| file | contents |
|---|---|
| `docs/methods_and_experiments.md` | authoritative public summary of methods, experiments, findings, and limitations |
| `docs/data_prep.md` | dataset schemas, pinned sources, validation, licensing, and caveats |
| `docs/conditions.md` | device rules, grouping requirements, and known overlaps |
| `docs/adherence_rubric.md` | deterministic/judged adherence rules and routing policy |
| `docs/two_stage_design.md` | historical screening → freeze → evaluation methodology |
| `docs/final_execution_plan.md` | execution runbook and post-execution status notes |
| `docs/final_experiment_preparation.md` | superseded planning handoff, retained for provenance |
| `docs/blank_line_audit.md` | whitespace-preservation audit of the response path |

## Setup

Requires Python 3.10+.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

For local generation on Apple silicon, create a separate environment:

```bash
python3 -m venv .venv-mlx
.venv-mlx/bin/pip install -r requirements-generation.txt
```

`.venv` covers the stdlib pipeline, tests, and offline evaluators.
`.venv-mlx` adds `mlx-lm`, model-loading dependencies, and the OpenAI SDK.

## Reproduce the data

```bash
python3 scripts/prepare_data.py --download
python3 -m pytest tests/ -q
```

Raw downloads are checksum-verified against
`data/manifests/sources.json` and written to `data/processed/` locally.
Tracked stage manifests are ID/hash artifacts rather than raw dataset dumps;
the small demonstration bank contains the validated demonstration text needed
to reconstruct few-shot prompts.

## Core commands

```bash
# Generate one run (paid OpenAI calls require OPENAI_API_KEY in the environment)
.venv-mlx/bin/python scripts/run_generation.py \
  --manifest data/manifests/final_eval_n50_seed20261204.json \
  --conditions answer_only prose_reasoning line_breaks anaphora epistrophe alliteration rhyme_scheme meter \
  --model-config configs/model_qwen2.5-7b-instruct-4bit.json \
  --output-dir outputs/<run_name> --stage evaluation --max-new-tokens 1024

# Score strict FINAL_ANSWER correctness
python3 scripts/score_answers.py --run-dir outputs/<run_name>

# Deterministic adherence checks, status, and paid LLM judging
python3 scripts/eval_adherence.py run --run-dirs outputs/<run_name>
python3 scripts/eval_adherence.py status --run-dirs outputs/<run_name>
python3 scripts/eval_adherence.py judge-preview --run-dirs outputs/<run_name>
python3 scripts/eval_adherence.py judge-run --run-dirs outputs/<run_name>

# Build the final tables/figures after the run directories exist
.venv-mlx/bin/python scripts/final_report.py --out-dir reports/final
```

`run_generation.py` supports `--dry-run`, resume-compatible reruns,
`--input-mode rewrite_rhyme`, and `--input-mode two_shot`. OpenAI calls are
ledger-guarded by `configs/budget.json`; the ledger tracks only this
pipeline, not the account balance.

## Repository and artifact policy

These local/generated directories are intentionally ignored:

```text
data/raw/ data/processed/ outputs/ exports/ reviews/ reports/ appendices/
```

They may contain raw benchmark data, model responses, review sheets, spending
ledger entries, generated figures, or other large/reproducible artifacts.
The tracked repository preserves the code, prompts, configs, manifests,
rubrics, tests, and public results summary needed to audit or rerun the
study. `OPENAI_API_KEY` is read only from the environment and must never be
committed.

## License and notices

Repository code is released under the MIT License; see [`LICENSE`](LICENSE).
Third-party dataset/model licenses and required notices are documented in
[`NOTICE`](NOTICE) and `docs/data_prep.md`. LogiQA v2 is CC BY-NC-SA 4.0, so
reuse of its content is restricted accordingly.
