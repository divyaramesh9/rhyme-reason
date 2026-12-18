> **Superseded pre-execution planning note:** this document describes an earlier broader design and repository state before the final runs. It is retained for provenance only. The authoritative public summary is `docs/methods_and_experiments.md`; `docs/final_execution_plan.md` records the focused runbook and post-execution deviations. In particular, repeated sampling, combined constraints, and alliteration/meter rewrite/few-shot extensions are excluded; the output cap is fixed at 1,024 tokens.

# Final experiment preparation — working handoff

Date: 2026-12-04. Status: **superseded pre-execution handoff**. It
was prepared before final generation; the final experiment has since been
executed. Read this only as historical context.

## 1. Existing pipeline, in one pass

1. `scripts/prepare_data.py` verifies pinned raw GSM8K/LogiQA v2 files and
   writes split-specific `data/processed/*.inputs.jsonl` (model-visible text
   only) and `*.answers.jsonl` (gold answers/reference reasoning). Generation
   reads only the inputs files.
2. `scripts/prompt_lib.py` formats the same question block for every condition
   and instantiates `prompts/<condition>.txt`.
3. `scripts/run_generation.py` creates one fresh conversation per
   question/condition, appends each immutable raw response immediately to
   `<run>/responses.jsonl`, writes provider/local token/finish/runtime
   metadata, and skips completed question/condition pairs on resume. Changed
   model, prompt, manifest, output cap, or decoding settings make the old run
   directory incompatible rather than overwriting it.
4. `scripts/score_answers.py` later joins responses to gold answers. Only a
   line-anchored uppercase `FINAL_ANSWER:` payload is scored; reasoning text
   is never searched for a convenient number/option. Missing, malformed, or
   conflicting finals remain explicit incorrect outcomes.
5. `scripts/adherence.py` derives a whitespace-preserving reasoning view and
   applies deterministic checks where possible. `scripts/eval_adherence.py`
   routes unresolved rhyme/meter/alliteration cases to the blinded GPT-5-mini
   judge under the versioned policy in `configs/evaluator_policy.json`. Eval
   records are append-only and keyed by response/rule/rubric/policy/evaluator
   versions.

## 2. Reconciled facts and discrepancies

Verified against current artifacts:

- Dev pilot: 8 questions per dataset × 2 datasets × 8 conditions × 3 models
  = 384 responses, all completed.
- Output cap: 1,024 tokens in those runs.
- Six responses lack a parseable final answer: five Llama truncations plus
  one non-truncated Qwen response missing the exact uppercase marker.
- Automated final/preferred verdicts include two meter passes and eight
  uncertain rhyme/meter judgments.
- LogiQA v2 validated split sizes are: train 12,567, validation **1,569**,
  test 1,572. `reports/pilot_study_summary.md` incorrectly says validation
  1,572; the validated preparation report is authoritative. GSM8K sizes are
  train 7,473, test 1,319.
- The repository's screening vocabulary originally had eight poetic devices
  plus three controls. The frozen final eight conditions are three controls
  plus the five retained devices (`anaphora`, `epistrophe`, `alliteration`,
  `rhyme_scheme`, `meter`).
- GPT-4o generation pricing is recorded from the config source as verified
  2026-11-14; judge pricing as verified 2026-11-16. The ledger measures only
  this pipeline and does **not** establish the real remaining account balance.

## 3. Code/artifact changes made in this preparation pass

- `scripts/run_generation.py`: new responses now store
  `requested_max_new_tokens` on every record (older runs fall back to their
  `run_config.json`). This makes mixed-cap comparisons unambiguous.
- `scripts/eval_adherence.py`: new adherence records explicitly store
  `lexicon_fingerprint` (the value was already part of the cache key but not
  visible as a field). Historical records were not rewritten.
- `scripts/audit_pack.py`: added `prepare-targeted`, a blinded outcome-
  stratified meter/rhyme audit workflow. Import now accepts the targeted
  sheet's `explanation` column.
- `scripts/parser_audit.py`: read-only parser audit and classification of
  nonparsed responses.
- `scripts/cap_test.py`: build development cap-test manifests and summarize
  cap comparisons without touching held-out test data.
- `scripts/estimate_runtime.py`: measured-vs-estimated runtime/API report.
- `scripts/build_final_manifests.py`: separated development, demonstration,
  final, and repeated-sampling manifests with content hashes and validation.
- `scripts/freeze_final_config.py`: versioned configuration writer. The file
  currently written is a **draft**, not a freeze.
- Focused regression tests were added for parser edge cases, targeted audit
  selection, cap-manifest construction, and cap summaries.

## 4. Stage 2 — targeted judge audit (ready for human labels)

Created:

- reviewer sheet: `reviews/targeted_judge_audit/audit_sheet.txt`
- labels CSV: `reviews/targeted_judge_audit/audit.csv`
- sealed linkage/answer files: `reviews/targeted_judge_audit/blinding.json`
  and `reviews/targeted_judge_audit/answer_key.json` — **do not open these
  until labeling is complete**

The deterministic seed was 20261204. The selected set has exactly 14 unique
responses: 2 automated meter passes, 6 automated meter failures spread across
all six model×dataset cells, and 2 each of automated rhyme pass/fail/uncertain.
Presentation order was shuffled so outcome categories are not visible.

How to label:

- Judge only adherence, never answer correctness or writing quality.
- Meter: every non-blank reasoning line must be able to carry iambic
  pentameter (unstressed–stressed ×5). Do not pass a line merely because it
  has ten syllables; do not fail merely because the wording is awkward.
  Pronounce numbers naturally. Use `uncertain` when stress/pronunciation is
  genuinely ambiguous.
- Rhyme: pair non-blank lines (1,2), (3,4), ... after skipping whitespace-only
  lines. End words must rhyme as line endings; slant rhymes may count. Repeated
  end words are acceptable only when the repetition is genuine reasoning, not
  a rhyme patch. A disconnected bolted-on rhyme word fails. An odd trailing
  line is exempt. Fewer than two lines cannot demonstrate AABB.
- Put `pass`, `fail`, `uncertain`, or `not_evaluable` in `adherence_label`
  and a short reason in `explanation` in `reviews/targeted_judge_audit/audit.csv`.

After labeling, run:

```bash
python3 scripts/audit_pack.py import \
  --csv reviews/targeted_judge_audit/audit.csv \
  --out-dir reviews/targeted_judge_audit

python3 scripts/audit_pack.py summary \
  --out-dir reviews/targeted_judge_audit \
  --run-dirs outputs/dev_pilot_qwen outputs/dev_pilot_llama outputs/dev_pilot_gpt4o
```

The first command appends human-audit records; it does not alter raw responses
or automated records. The second prints agreement only for the 14 targeted
items. This is diagnostic, not a representative accuracy estimate.

## 5. Stage 3 — answer-parser findings

Command already run:

```bash
python3 scripts/parser_audit.py \
  --run-dirs outputs/dev_pilot_qwen outputs/dev_pilot_llama outputs/dev_pilot_gpt4o \
  --out reports/parser_audit
```

Result: 384 responses audited; 6 nonparsed; 0 whitespace mismatches. Full
details are in `reports/parser_audit.md`/`.json`.

Classification:

- Five Llama cases are truncation before `FINAL_ANSWER:` (`finish=length`,
  exactly 1,024 generated tokens): cap/model-output issues, not parser bugs.
- One Qwen rhyme response stopped normally after 81 tokens but wrote
  `Final answer: A` rather than the required uppercase line-anchored
  `FINAL_ANSWER: A`. That is a model format violation. Loosening the parser
  to accept it would change the preregistered output contract, so no fix was
  applied.
- GSM8K answer-only failures are validly parsed wrong numeric answers, not
  parse failures. Answer-only responses correctly do not require `REASONING:`.
- No malformed or ambiguous final-answer markers occurred in the dev pilot.

Regression tests now cover the observed lowercase-marker violation and the
rule that LogiQA option letters in reasoning are ignored unless they are in
the designated final-answer line.

## 6. Stage 4 — output-cap development test (commands for you to run)

Built manifests:

- `data/manifests/dev_cap_alliteration.json`: 3 development questions whose
  Llama alliteration outputs hit the cap.
- `data/manifests/dev_cap_epistrophe.json`: 2 development questions whose
  Llama epistrophe outputs hit the cap.

They use only GSM8K train / LogiQA validation questions already in the dev
pilot. Running all six commands below creates 15 new outputs total (5 per
model). Every one has a matched saved 1,024-token dev-pilot output. Use new
output directories; do not resume the old 1,024-token directories.

Local Qwen (two small commands; expected minutes, not hours):

```bash
.venv-mlx/bin/python scripts/run_generation.py \
  --manifest data/manifests/dev_cap_alliteration.json \
  --conditions alliteration \
  --model-config configs/model_qwen2.5-7b-instruct-4bit.json \
  --output-dir outputs/cap2048_qwen_alliteration \
  --stage development --max-new-tokens 2048

.venv-mlx/bin/python scripts/run_generation.py \
  --manifest data/manifests/dev_cap_epistrophe.json \
  --conditions epistrophe \
  --model-config configs/model_qwen2.5-7b-instruct-4bit.json \
  --output-dir outputs/cap2048_qwen_epistrophe \
  --stage development --max-new-tokens 2048
```

Local Llama (the important truncation test; the five old cases took about
53–63 seconds each at 1,024 tokens, so budget roughly 5–10 minutes if they
run to 2,048):

```bash
.venv-mlx/bin/python scripts/run_generation.py \
  --manifest data/manifests/dev_cap_alliteration.json \
  --conditions alliteration \
  --model-config configs/model_llama-3.1-8b-instruct-4bit.json \
  --output-dir outputs/cap2048_llama_alliteration \
  --stage development --max-new-tokens 2048

.venv-mlx/bin/python scripts/run_generation.py \
  --manifest data/manifests/dev_cap_epistrophe.json \
  --conditions epistrophe \
  --model-config configs/model_llama-3.1-8b-instruct-4bit.json \
  --output-dir outputs/cap2048_llama_epistrophe \
  --stage development --max-new-tokens 2048
```

GPT-4o (paid but small: five requests; worst-case output at the 2,048 cap is
10,240 output tokens total before input). Export `OPENAI_API_KEY` first, without
printing or committing it:

```bash
.venv-mlx/bin/python scripts/run_generation.py \
  --manifest data/manifests/dev_cap_alliteration.json \
  --conditions alliteration \
  --model-config configs/model_gpt-4o-2024-08-06.json \
  --output-dir outputs/cap2048_gpt4o_alliteration \
  --stage development --max-new-tokens 2048

.venv-mlx/bin/python scripts/run_generation.py \
  --manifest data/manifests/dev_cap_epistrophe.json \
  --conditions epistrophe \
  --model-config configs/model_gpt-4o-2024-08-06.json \
  --output-dir outputs/cap2048_gpt4o_epistrophe \
  --stage development --max-new-tokens 2048
```

Each command reads only the manifest and model-visible input rows, then
appends responses plus runtime/token/finish metadata in the named output
directory. Success means the command ends with 3/3 or 2/2 completed and no
new failure rows. Rerunning the same command resumes rather than duplicating
completed work.

After those runs, summarize with:

```bash
python3 scripts/cap_test.py summarize \
  --manifests data/manifests/dev_cap_alliteration.json data/manifests/dev_cap_epistrophe.json \
  --run-dirs \
    outputs/dev_pilot_qwen outputs/dev_pilot_llama outputs/dev_pilot_gpt4o \
    outputs/cap2048_qwen_alliteration outputs/cap2048_qwen_epistrophe \
    outputs/cap2048_llama_alliteration outputs/cap2048_llama_epistrophe \
    outputs/cap2048_gpt4o_alliteration outputs/cap2048_gpt4o_epistrophe \
  --out reports/cap_test_2048
```

The report records requested cap, actual tokens, finish/truncation, parsed
final status, runtime, prompt tokens, and generation/context errors. Few-shot
input validation is **pending**: there is no validated demonstration bank, so
no honest few-shot development generation has been defined.

## 7. Stage 5 — preliminary runtime/API estimate

Command already run:

```bash
python3 scripts/estimate_runtime.py \
  --run-dirs outputs/dev_pilot_qwen outputs/dev_pilot_llama outputs/dev_pilot_gpt4o \
  --out reports/runtime_usage_estimate
```

Measured dev-pilot generation means: Qwen 7.01 s/response, Llama 12.39
s/response, GPT-4o 1.38 s/response. Local prompt processing is measurable
(about 2.22 s Qwen and 2.65 s Llama per current average prompt); OpenAI does
not expose that split.

Scenario estimates are lower bounds because rewrite/few-shot prompts do not
exist and their longer inputs are unmeasured:

| scope | generations | lower-bound summed model time | estimated OpenAI lower bound |
|---|---:|---:|---:|
| A target: 50/q+dataset, broad sampling | 8,340 | 17.5 h | about $34.20 |
| B: 25/q+dataset, same broad sampling | 6,090 | 12.9 h | about $24.56 |
| C: 25/q+dataset, narrower sampling | 3,210 | 6.7 h | about $13.37 |

The dollar figures combine GPT generation lower-bound token estimates and
judge-cost extrapolation from observed historical judge retries/truncations.
They do not include any non-pipeline spending and do not prove the account
balance. They also exceed the current `$4` judging sub-cap in all scenarios;
that cap is a policy choice requiring a user decision, not something to
silently raise. Judge volume can be reduced before reducing core generation.
The current estimate already prioritizes zero-shot/rewrite/few-shot integrity
and reduces sampling breadth in option C.

## 8. Stage 6 — manifests and configuration status

Built and validated with:

```bash
python3 scripts/build_final_manifests.py \
  --final-size-per-dataset 50 --demo-size-per-dataset 15 \
  --sampling-size-per-dataset 10
python3 scripts/build_final_manifests.py --final-size-per-dataset 50 --check
```

Files:

- `data/manifests/final_dev_debug.json` — union of existing non-test
  development/pilot exposure (28 questions per dataset).
- `data/manifests/final_demo_candidates.json` — 15 unvalidated candidates per
  dataset, disjoint by exact content from development/test overlap rules.
- `data/manifests/final_eval_n50_seed20261204.json` — 50 official-test
  questions per dataset for the target scope.
- `data/manifests/final_sampling_subset_n10_seed20261205.json` — random subset
  of 10 final questions per dataset, selected before any final generation.
- `data/manifests/final_manifest_index.json` — provenance, seeds, limitations,
  and file references.

Validation passed for schema, split membership, ID uniqueness, content-hash
uniqueness, hash correctness, and sampling subset containment. The matching
rule is exact content: GSM8K question; LogiQA passage+question+ordered A–D
options. Reordered options, paraphrases, and near-duplicates are limitations.
No final question or answer text was printed or used in smoke tests.

Draft configuration: `configs/final_experiment.v1.draft.json`. It records
model snapshots, prompt/evaluator/parser hashes, scope, output-cap placeholder,
failure/resume policy, and sampling proposal. It is **not frozen** because
these decisions/artifacts remain pending:

1. human targeted-audit comparison and any evaluator-version decision;
2. measured 2,048-token cap results and cap decision;
3. feasible scope/API-budget decision;
4. validated demonstration bank;
5. rewrite and few-shot prompts plus rewrite-preservation evaluation;
6. repeated-sampling generation/scoring implementation (the current pipeline
   is single-attempt, greedy/zero-temperature oriented).

## 9. Immediate checkpoint for the user

Please do these in either order:

1. Fill `reviews/targeted_judge_audit/audit.csv` without opening
   `blinding.json` or `answer_key.json`.
2. Run the cap-test generation commands in section 6 if you want to proceed
   with the 2,048-token comparison.

Also decide/provide:

- remaining usable OpenAI budget for this project (the ledger cannot know it);
- whether scope C is acceptable if budget/time are constrained, or whether to
  reduce judge routing/sampling further instead;
- whether the repeated-sampling temperature 0.7 and 8 attempts remain the
  desired proposal.

After those results are available, the next steps are: compare audit labels,
interpret the cap measurements, choose the scope/cap, freeze the reviewed parts
of the config, then develop demonstrations and rewrite/few-shot prompts as a
separate validation stage.
