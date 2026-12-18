# Final execution plan and handoff

Date: 2026-12-08. Status: **historical runbook — execution now complete**.
When written, implementation was prepared but not frozen and no final
held-out generation/judging had launched. The runbook is retained because it
documents the intended workflow and safeguards; `docs/methods_and_experiments.md`
is the authoritative public summary of what actually ran.

Post-execution deviations/corrections to keep in mind while reading:

- the corrected meter prompt was re-run (`outputs/final_meterv2_*`) and the
  original meter rows are analyzed as `meter_v1` only;
- the replacement judge `gpt-5.4-mini-2026-03-17` covered unresolved records
  and the deliberate meter-version rejudge after the primary judge snapshot
  was deprecated;
- `configs/budget.json` ends with a $12 judging sub-cap within the unchanged
  $20 total cap (the $8 value below was the 2026-12-08 handoff cap);
- no formal `configs/final_experiment.v2.frozen.json` was produced, so
  `configs/final_experiment.v2.draft.json` remains a planning artifact;
- generated `outputs/`, `reports/`, `reviews/`, and `appendices/` are not
  tracked in the public repository.

## 1. Final matrix and frozen direction

Target final set: 50 held-out questions per dataset × 2 datasets × 3 models.
The same questions are used across models and matched conditions.

| phase | conditions/input mode | generations |
|---|---|---:|
| zero-shot main study | 8 conditions: answer-only, prose, line breaks, anaphora, epistrophe, alliteration, AABB rhyme, iambic pentameter | 2,400 |
| post-hoc rhyme rewriting | saved prose response → AABB rhyme, at most one per model/question | ≤300 |
| two-shot rhyme | 2 shared rhymed demonstrations + fresh question | 300 |
| two-shot prose control | same 2 demonstration questions with original prose solutions + fresh question | 300 |
| **planned final total** | excluding demonstration construction and judging | **≤3,300** |

Actual execution later added the 300-cell corrected-meter re-run, producing
3,600 tidy response rows in the final report.

Repeated sampling, combined constraints, new constraints, and alliteration/meter
rewriting or few-shot extensions are excluded. The output cap remains **1,024
tokens**. Llama remains in the study; truncated repetitive outputs remain
failures/outcomes and are reported separately from completed incorrect answers.

Data manifests already validated offline:

- development/debug: `data/manifests/final_dev_debug.json`
- demonstration candidates: `data/manifests/final_demo_candidates.json`
- final held-out: `data/manifests/final_eval_n50_seed20261204.json`
- provenance/index: `data/manifests/final_manifest_index.json`

`python3 scripts/build_final_manifests.py --final-size-per-dataset 50 --check`
currently passes schema, split, hash, uniqueness, and subset checks. Exact-content
separation is enforced; paraphrases/reordered options are documented limitations.

## 2. Current repository state

Complete:

- final manifests and validation;
- strict answer parser/scorer and parser audit;
- cap test at 2,048 tokens: Llama still truncates all five matched cases, so the
  1,024-token decision is empirically supported; Qwen/GPT outputs were unchanged
  or nearly unchanged;
- extended generation implementation for direct, rewrite, and two-shot input modes;
- rhyme rewrite prompt: `prompts/rewrite/rhyme_scheme.txt`;
- preservation judge templates/rubric:
  `judge/preservation_system.txt`, `judge/preservation_user.txt`,
  `judge/rubrics/rewrite_preservation.txt`;
- preservation evaluator: `scripts/eval_preservation.py`;
- demonstration-bank builder/validator: `scripts/demo_bank.py`;
- focused budget estimator: `scripts/final_budget_estimate.py`;
- analysis pipeline: `scripts/analyze_final.py`;
- smoke checkpoint: `scripts/smoke_check.py`;
- completeness checker: `scripts/final_completeness.py`;
- the hardware-independent offline test suite passes (`python3 -m pytest tests/ -q`).

State at the 2026-12-08 handoff:

- alliteration policy decision is now recorded: letter-primary evaluator and letter-worded prompt remain frozen;
- demonstration bank is built and validated: `data/manifests/final_demo_bank.v1.json`, sha256 `1f3295431479485c0b8d2a322e91712eb057da5f7112300efbf0ec9b7a1797bf`;
- at this handoff, no real rewrite or two-shot generation had been run;
- preservation judging had not been validated on development examples;
- the final config was still draft: `configs/final_experiment.v2.draft.json`;
- the judging sub-cap was approved at **$8.00** within the unchanged $20
  total cap (later recorded as $12 in `configs/budget.json`).

## 3. Budget and runtime feasibility

Regenerate the offline estimate after any evaluator/routing change:

```bash
python3 scripts/final_budget_estimate.py \
  --run-dirs outputs/dev_pilot_qwen outputs/dev_pilot_llama outputs/dev_pilot_gpt4o \
  --out reports/final_budget_estimate
```

Current report: `reports/final_budget_estimate.md`. Key values:

| item | expected | conservative planning |
|---|---:|---:|
| Qwen local generation | 2.78 h | 4.09 h |
| Llama local generation | 4.46 h | 8.51 h |
| GPT-4o final generation | $2.61 | $3.34 |
| demonstration generation, ≤60 calls | $0.15 | $0.20 |
| main-study adherence judging | $2.64 | $4.67 |
| rewrite + two-shot rhyme adherence | $1.36 | $2.36 |
| rewrite-preservation judging | $1.10 | $1.99 |
| demonstration adherence/preservation judging | $0.19 | $0.34 |
| explicit retry/failed-billable-call allowance | $0.53 | $2.34 |
| existing committed spending | $0.94 | $0.94 |
| **projected cumulative spending** | **$9.52** | **$16.17** |
| **headroom under $20** | **$10.48** | **$3.83** |

These are not spending authorization. The ledger only measures this repository's
pipeline; it cannot detect OpenAI spending outside the pipeline. There are
currently no open reservations. Rewrite/few-shot input lengths are extrapolations
until the smoke test measures them. Billed judge output includes reasoning tokens
as reported in the API completion-token usage.

### Provisional-estimate cross-check

Your provisional arithmetic is essentially correct under its stated assumptions:

- alliteration: 300 responses × 0.6042 routing × $0.003657 ≈ $0.663;
- rhyme: 300 × 0.8125 × $0.002793 ≈ $0.681;
- meter: 300 × 1.0 × $0.004307 ≈ $1.292;
- main-study adherence ≈ **$2.64** rather than exactly $2.67;
- rewrite-rhyme adherence ≈ **$0.681**;
- two-shot-rhyme adherence ≈ **$0.681**;
- preservation proxy ≈ **$1.10**;
- sum ≈ **$5.09** rather than $5.20.

The small differences come from using the exact resolved-call costs in the saved
records. More importantly, these figures assume one successful judge call per
routed response and exclude demonstration validation and retry allowance. The
alliteration routing rate reflects the **current letter-primary implementation**,
not the clarified phonetic policy.

### Budget decision recorded at handoff

Current ledger after completed demonstration construction: committed
**$1.1756**, open **$0.0000**. Demonstration generation/adherence/preservation
cost about **$0.2382**, within the bounded validation allowance. Existing judging
committed includes both pilot judging and demonstration judging. A revised cumulative judging sub-cap of **$8.00** was approved within the
unchanged $20 total cap on 2026-12-08. The tracked config was later raised
to **$12.00** for the final judging work; caps are limits, not targets. The
ledger measures only this repository's pipeline, not the account's real
remaining balance.

The 50-question-per-dataset design fits expected cost/runtime with reasonable
headroom, so preparation continues at that scope. The 25-question fallback is
not needed unless smoke measurements or outside spending change the picture.

## 4. Alliteration policy decision

**Decision recorded 2026-12-08: keep the current letter-primary evaluator and
keep the letter-worded generation prompt.** No evaluator or prompt behavior is
changed, no development outputs need rescoring, and the existing cost/routing
estimate remains the correct estimate for the final evaluator.

This means the final study operationalizes **orthographic initial-letter
alliteration**, not purely phonemic alliteration. That limitation must be
stated in the final report rather than describing the method as sound-based
assessment.

Current frozen behavior:

- applicable unit: every non-blank reasoning line;
- line rule: at least 3 whitespace word tokens share one initial consonant letter;
- function words count; numbers do not count as consonant-initial words;
- `y` counts as a consonant; case-insensitive;
- response passes only if every applicable line passes;
- any failed line fails the response;
- pronunciation evidence is advisory and is computed only for the largest
  same-letter group;
- if a line letter-passes but the matched words share no initial phoneme, the
  routing policy sends it to the judge;
- a letter-rule failure is never rescued phonetically;
- unknown pronunciation does not overturn/rescue a letter result and does not
  itself trigger review;
- judge uncertainty becomes `uncertain`, never forced pass/fail.

Constructed offline examples in `reports/alliteration_policy_probe.md`:

| constructed example | current result | interpretation |
|---|---|---|
| `cat cent cello` | letter pass + no common initial phoneme → routed for conflict review | advisory sound evidence can expose a spelling/sound conflict in a letter pass |
| `cat kite quick` | letter fail, despite shared /k/ sound | cross-letter phonetic rescue is intentionally not part of the frozen evaluator |
| `silent snakes slide` | pass | clear letter+sound alliteration |
| `cat carefully cxyzzy` | letter pass, pronunciation unknown | unknown pronunciation is recorded but does not adjudicate the result |

Accurate final-report wording:

> Alliteration adherence was operationalized as repetition of initial consonant
> letters in the visible reasoning lines. Pronunciation evidence was retained
> as advisory diagnostic evidence and could trigger adjudication of some
> spelling/sound conflicts in letter-passing lines, but it did not rescue
> letter-rule failures or make the evaluator purely phonetic.

This differs from a purely sound-based definition and should be acknowledged as
a construct-validity limitation. The implementation is internally consistent
with the frozen prompt, which explicitly asks for the same consonant letter.

## 5. Demonstration construction (bounded, GPT-4o provenance)

Purpose: create two validated rhyme demonstrations and their matched original
prose versions per dataset. This is demonstration construction, not final data.
The candidate budget is fixed at 15 candidates/dataset, at most one prose
generation and one rewrite per candidate, with no iterative regeneration.

### 5.1 Generate candidate prose solutions — paid, you run

Reads `final_demo_candidates.json` and model-visible inputs only. Writes raw
responses incrementally in `outputs/demo_gpt4o_prose`. Expected at most 30
GPT-4o calls; roughly $0.05–0.10 based on measured prose costs.

```bash
.venv-mlx/bin/python scripts/run_generation.py \
  --manifest data/manifests/final_demo_candidates.json \
  --conditions prose_reasoning \
  --model-config configs/model_gpt-4o-2024-08-06.json \
  --output-dir outputs/demo_gpt4o_prose \
  --stage development --max-new-tokens 1024

python3 scripts/score_answers.py --run-dir outputs/demo_gpt4o_prose
```

Success: 30/30 attempted pairs or explicit failure rows; `responses.jsonl` is
append-only. Rerunning resumes rather than duplicating completed responses.

### 5.2 Rewrite candidate prose into rhyme — paid, you run

Reads the original candidate questions plus the saved GPT prose responses. It
does not read gold answers and does not correct the prose. Writes at most 30
rewrite responses in `outputs/demo_gpt4o_rhyme_rewrite`. Expected roughly
$0.08–0.15.

```bash
.venv-mlx/bin/python scripts/run_generation.py \
  --manifest data/manifests/final_demo_candidates.json \
  --conditions rhyme_scheme \
  --input-mode rewrite_rhyme \
  --source-run-dir outputs/demo_gpt4o_prose \
  --model-config configs/model_gpt-4o-2024-08-06.json \
  --output-dir outputs/demo_gpt4o_rhyme_rewrite \
  --stage development --max-new-tokens 1024

python3 scripts/score_answers.py --run-dir outputs/demo_gpt4o_rhyme_rewrite
```

Missing/unusable sources are written as `UnusableRewriteSource` failure rows;
they are not silently dropped.

### 5.3 Judge candidate rhyme adherence — paid, you run

First run offline deterministic evaluation and preview. Then judge. The preview
prints exact call count and conservative reservation; actual successful calls
have recently been much cheaper than reservations.

```bash
.venv/bin/python scripts/eval_adherence.py run \
  --run-dirs outputs/demo_gpt4o_rhyme_rewrite

.venv/bin/python scripts/eval_adherence.py judge-preview \
  --run-dirs outputs/demo_gpt4o_rhyme_rewrite

.venv/bin/python scripts/eval_adherence.py judge-run \
  --run-dirs outputs/demo_gpt4o_rhyme_rewrite \
  --judge-config configs/judge_gpt-5-mini-2025-08-07.json
```

### 5.4 Judge rewrite preservation — paid, you run

Preview first. The judge sees only source and rewrite, never gold answers,
correctness, or model identity.

```bash
.venv/bin/python scripts/eval_preservation.py preview \
  --run-dirs outputs/demo_gpt4o_rhyme_rewrite

.venv/bin/python scripts/eval_preservation.py judge-run \
  --run-dirs outputs/demo_gpt4o_rhyme_rewrite \
  --judge-config configs/judge_gpt-5-mini-2025-08-07.json
```

### 5.5 Manual review and bank build — offline except your review

```bash
python3 scripts/demo_bank.py prepare-review \
  --prose-run-dir outputs/demo_gpt4o_prose \
  --rewrite-run-dir outputs/demo_gpt4o_rhyme_rewrite \
  --out-dir reviews/demo_bank
```

Read `reviews/demo_bank/files/*.txt` and fill `reviews/demo_bank/review.csv`.
Approve exactly two GSM8K and exactly two LogiQA candidates. Automated checks
must pass unless you consciously amend the stated method.

```bash
python3 scripts/demo_bank.py build \
  --prose-run-dir outputs/demo_gpt4o_prose \
  --rewrite-run-dir outputs/demo_gpt4o_rhyme_rewrite \
  --review-csv reviews/demo_bank/review.csv \
  --out data/manifests/final_demo_bank.v1.json

python3 scripts/demo_bank.py validate \
  --bank data/manifests/final_demo_bank.v1.json
```

Success: validator prints both datasets and exactly two IDs each. The bank stores
no gold-answer fields. Its sha256 becomes part of every few-shot run cache
identity.

## 6. Bounded development smoke checkpoint

Purpose: validate implementation on existing development data only. It is not
powered to detect experimental effects and must not be used to tune until
few-shot “works.” Uses the existing dev-pilot manifest, first 2 questions per
dataset (4 questions/model), all three models.

Workload per model: up to 4 rewrites + 8 two-shot generations. GPT cost should
be small (roughly cents, not dollars); local work is minutes, except a repetitive
Llama truncation can take about a minute per affected output.

### 6.1 Rewrite smoke — local models first, then GPT

Qwen:

```bash
.venv-mlx/bin/python scripts/run_generation.py \
  --manifest data/manifests/dev_pilot.json \
  --limit-per-dataset 2 \
  --conditions rhyme_scheme \
  --input-mode rewrite_rhyme \
  --source-run-dir outputs/dev_pilot_qwen \
  --model-config configs/model_qwen2.5-7b-instruct-4bit.json \
  --output-dir outputs/smoke_rewrite_qwen \
  --stage development --max-new-tokens 1024
```

Llama:

```bash
.venv-mlx/bin/python scripts/run_generation.py \
  --manifest data/manifests/dev_pilot.json \
  --limit-per-dataset 2 \
  --conditions rhyme_scheme \
  --input-mode rewrite_rhyme \
  --source-run-dir outputs/dev_pilot_llama \
  --model-config configs/model_llama-3.1-8b-instruct-4bit.json \
  --output-dir outputs/smoke_rewrite_llama \
  --stage development --max-new-tokens 1024
```

GPT-4o, paid:

```bash
.venv-mlx/bin/python scripts/run_generation.py \
  --manifest data/manifests/dev_pilot.json \
  --limit-per-dataset 2 \
  --conditions rhyme_scheme \
  --input-mode rewrite_rhyme \
  --source-run-dir outputs/dev_pilot_gpt4o \
  --model-config configs/model_gpt-4o-2024-08-06.json \
  --output-dir outputs/smoke_rewrite_gpt4o \
  --stage development --max-new-tokens 1024
```

### 6.2 Two-shot smoke — after the validated bank exists

Qwen:

```bash
.venv-mlx/bin/python scripts/run_generation.py \
  --manifest data/manifests/dev_pilot.json \
  --limit-per-dataset 2 \
  --conditions rhyme_scheme prose_reasoning \
  --input-mode two_shot \
  --demo-bank data/manifests/final_demo_bank.v1.json \
  --model-config configs/model_qwen2.5-7b-instruct-4bit.json \
  --output-dir outputs/smoke_twoshot_qwen \
  --stage development --max-new-tokens 1024
```

Llama:

```bash
.venv-mlx/bin/python scripts/run_generation.py \
  --manifest data/manifests/dev_pilot.json \
  --limit-per-dataset 2 \
  --conditions rhyme_scheme prose_reasoning \
  --input-mode two_shot \
  --demo-bank data/manifests/final_demo_bank.v1.json \
  --model-config configs/model_llama-3.1-8b-instruct-4bit.json \
  --output-dir outputs/smoke_twoshot_llama \
  --stage development --max-new-tokens 1024
```

GPT-4o, paid:

```bash
.venv-mlx/bin/python scripts/run_generation.py \
  --manifest data/manifests/dev_pilot.json \
  --limit-per-dataset 2 \
  --conditions rhyme_scheme prose_reasoning \
  --input-mode two_shot \
  --demo-bank data/manifests/final_demo_bank.v1.json \
  --model-config configs/model_gpt-4o-2024-08-06.json \
  --output-dir outputs/smoke_twoshot_gpt4o \
  --stage development --max-new-tokens 1024
```

### 6.3 Smoke scoring/evaluation

```bash
for d in outputs/smoke_rewrite_qwen outputs/smoke_rewrite_llama outputs/smoke_rewrite_gpt4o outputs/smoke_twoshot_qwen outputs/smoke_twoshot_llama outputs/smoke_twoshot_gpt4o; do
  python3 scripts/score_answers.py --run-dir "$d"
done

.venv/bin/python scripts/eval_adherence.py run \
  --run-dirs outputs/smoke_rewrite_qwen outputs/smoke_rewrite_llama outputs/smoke_rewrite_gpt4o \
             outputs/smoke_twoshot_qwen outputs/smoke_twoshot_llama outputs/smoke_twoshot_gpt4o

.venv/bin/python scripts/eval_adherence.py judge-preview \
  --run-dirs outputs/smoke_rewrite_qwen outputs/smoke_rewrite_llama outputs/smoke_rewrite_gpt4o \
             outputs/smoke_twoshot_qwen outputs/smoke_twoshot_llama outputs/smoke_twoshot_gpt4o

.venv/bin/python scripts/eval_preservation.py preview \
  --run-dirs outputs/smoke_rewrite_qwen outputs/smoke_rewrite_llama outputs/smoke_rewrite_gpt4o
```

Only after inspecting previews and costs, run the two paid judging commands:

```bash
.venv/bin/python scripts/eval_adherence.py judge-run \
  --run-dirs outputs/smoke_rewrite_qwen outputs/smoke_rewrite_llama outputs/smoke_rewrite_gpt4o \
             outputs/smoke_twoshot_qwen outputs/smoke_twoshot_llama outputs/smoke_twoshot_gpt4o \
  --judge-config configs/judge_gpt-5-mini-2025-08-07.json

.venv/bin/python scripts/eval_preservation.py judge-run \
  --run-dirs outputs/smoke_rewrite_qwen outputs/smoke_rewrite_llama outputs/smoke_rewrite_gpt4o \
  --judge-config configs/judge_gpt-5-mini-2025-08-07.json
```

### 6.3a Constructed preservation-judge validation

Before relying on preservation judgments, validate the rubric on deliberately
constructed cases (not model outputs). The fixture set is already written at
`data/validation/preservation_constructed/`; inspect/edit
`human_review.csv` first. Then preview, run the small paid validation judging,
and compare labels:

```bash
.venv/bin/python scripts/eval_preservation.py preview   --run-dirs data/validation/preservation_constructed/rewrite

.venv/bin/python scripts/eval_preservation.py judge-run   --run-dirs data/validation/preservation_constructed/rewrite   --judge-config configs/judge_gpt-5-mini-2025-08-07.json

python3 scripts/eval_preservation.py validate   --run-dirs data/validation/preservation_constructed/rewrite   --csv data/validation/preservation_constructed/human_review.csv
```

Five cases cover a clear preservation, final-answer alteration, operation
alteration with unchanged final answer, poetic filler replacing reasoning, and
one intentionally uncertain compression. Agreement here is only an
implementation check, not an evaluator reliability estimate.

### 6.4 Smoke report

```bash
python3 scripts/smoke_check.py \
  --zero-shot-runs qwen=outputs/dev_pilot_qwen llama=outputs/dev_pilot_llama gpt4o=outputs/dev_pilot_gpt4o \
  --rewrite-runs qwen=outputs/smoke_rewrite_qwen llama=outputs/smoke_rewrite_llama gpt4o=outputs/smoke_rewrite_gpt4o \
  --two-shot-runs qwen=outputs/smoke_twoshot_qwen llama=outputs/smoke_twoshot_llama gpt4o=outputs/smoke_twoshot_gpt4o \
  --out reports/smoke_extension
```

Success means: no source-link mismatches, no whitespace mismatches, no
context-limit-shaped failures, expected coverage or explicit failure rows,
parse/scoring works, and actual prompt/output lengths are recorded. Negative or
null few-shot effects are not implementation failures. If valid demonstrations
or a functioning pipeline cannot be obtained within this bounded allowance, we
should document the blocker and consider completing the main study without the
extension rather than silently omitting it.

## 7. Final execution runbook

Do not start until the demonstration bank is validated and the smoke checkpoint
has been inspected. The alliteration policy/prompt and judging sub-cap decisions
are already recorded.

### 7.1 Zero-shot generation

Each command reads `final_eval_n50_seed20261204.json` and writes one append-only
run directory. Local expected times are measured/extrapolated totals, not hard
deadlines. GPT final zero-shot expected cost is about $1.44.

Qwen (800 generations):

```bash
.venv-mlx/bin/python scripts/run_generation.py \
  --manifest data/manifests/final_eval_n50_seed20261204.json \
  --conditions answer_only prose_reasoning line_breaks anaphora epistrophe alliteration rhyme_scheme meter \
  --model-config configs/model_qwen2.5-7b-instruct-4bit.json \
  --output-dir outputs/final_zero_qwen \
  --stage evaluation --max-new-tokens 1024
```

Llama (800 generations):

```bash
.venv-mlx/bin/python scripts/run_generation.py \
  --manifest data/manifests/final_eval_n50_seed20261204.json \
  --conditions answer_only prose_reasoning line_breaks anaphora epistrophe alliteration rhyme_scheme meter \
  --model-config configs/model_llama-3.1-8b-instruct-4bit.json \
  --output-dir outputs/final_zero_llama \
  --stage evaluation --max-new-tokens 1024
```

GPT-4o (800 paid generations):

```bash
.venv-mlx/bin/python scripts/run_generation.py \
  --manifest data/manifests/final_eval_n50_seed20261204.json \
  --conditions answer_only prose_reasoning line_breaks anaphora epistrophe alliteration rhyme_scheme meter \
  --model-config configs/model_gpt-4o-2024-08-06.json \
  --output-dir outputs/final_zero_gpt4o \
  --stage evaluation --max-new-tokens 1024
```

Then score and check completeness:

```bash
for d in outputs/final_zero_qwen outputs/final_zero_llama outputs/final_zero_gpt4o; do
  python3 scripts/score_answers.py --run-dir "$d"
done

python3 scripts/final_completeness.py \
  qwen=outputs/final_zero_qwen llama=outputs/final_zero_llama gpt4o=outputs/final_zero_gpt4o \
  --out reports/final_zero_completeness.json
```

### 7.2 Zero-shot adherence

Offline deterministic pass first:

```bash
.venv/bin/python scripts/eval_adherence.py run \
  --run-dirs outputs/final_zero_qwen outputs/final_zero_llama outputs/final_zero_gpt4o

.venv/bin/python scripts/eval_adherence.py status \
  --run-dirs outputs/final_zero_qwen outputs/final_zero_llama outputs/final_zero_gpt4o

.venv/bin/python scripts/eval_adherence.py judge-preview \
  --run-dirs outputs/final_zero_qwen outputs/final_zero_llama outputs/final_zero_gpt4o
```

Paid judging after preview approval:

```bash
.venv/bin/python scripts/eval_adherence.py judge-run \
  --run-dirs outputs/final_zero_qwen outputs/final_zero_llama outputs/final_zero_gpt4o \
  --judge-config configs/judge_gpt-5-mini-2025-08-07.json
```

### 7.3 Rhyme rewriting

Depends on the zero-shot prose responses. Do not regenerate prose merely because
it is incorrect or nonadherent; incorrect but structurally usable prose is still
rewritten. A source is unusable only when absent, duplicated ambiguously, empty
before the final marker, or lacking one unambiguous `FINAL_ANSWER` marker. Those
cases become explicit pipeline failures and remain in overall denominators;
evaluable-source analyses are reported separately.

Qwen:

```bash
.venv-mlx/bin/python scripts/run_generation.py \
  --manifest data/manifests/final_eval_n50_seed20261204.json \
  --conditions rhyme_scheme \
  --input-mode rewrite_rhyme \
  --source-run-dir outputs/final_zero_qwen \
  --model-config configs/model_qwen2.5-7b-instruct-4bit.json \
  --output-dir outputs/final_rewrite_qwen \
  --stage evaluation --max-new-tokens 1024
```

Llama:

```bash
.venv-mlx/bin/python scripts/run_generation.py \
  --manifest data/manifests/final_eval_n50_seed20261204.json \
  --conditions rhyme_scheme \
  --input-mode rewrite_rhyme \
  --source-run-dir outputs/final_zero_llama \
  --model-config configs/model_llama-3.1-8b-instruct-4bit.json \
  --output-dir outputs/final_rewrite_llama \
  --stage evaluation --max-new-tokens 1024
```

GPT-4o:

```bash
.venv-mlx/bin/python scripts/run_generation.py \
  --manifest data/manifests/final_eval_n50_seed20261204.json \
  --conditions rhyme_scheme \
  --input-mode rewrite_rhyme \
  --source-run-dir outputs/final_zero_gpt4o \
  --model-config configs/model_gpt-4o-2024-08-06.json \
  --output-dir outputs/final_rewrite_gpt4o \
  --stage evaluation --max-new-tokens 1024
```

Score all three, run deterministic adherence, preview/run adherence judging,
then preview/run preservation judging:

```bash
for d in outputs/final_rewrite_qwen outputs/final_rewrite_llama outputs/final_rewrite_gpt4o; do
  python3 scripts/score_answers.py --run-dir "$d"
done

.venv/bin/python scripts/eval_adherence.py run \
  --run-dirs outputs/final_rewrite_qwen outputs/final_rewrite_llama outputs/final_rewrite_gpt4o

.venv/bin/python scripts/eval_adherence.py judge-preview \
  --run-dirs outputs/final_rewrite_qwen outputs/final_rewrite_llama outputs/final_rewrite_gpt4o

.venv/bin/python scripts/eval_adherence.py judge-run \
  --run-dirs outputs/final_rewrite_qwen outputs/final_rewrite_llama outputs/final_rewrite_gpt4o \
  --judge-config configs/judge_gpt-5-mini-2025-08-07.json

.venv/bin/python scripts/eval_preservation.py preview \
  --run-dirs outputs/final_rewrite_qwen outputs/final_rewrite_llama outputs/final_rewrite_gpt4o

.venv/bin/python scripts/eval_preservation.py judge-run \
  --run-dirs outputs/final_rewrite_qwen outputs/final_rewrite_llama outputs/final_rewrite_gpt4o \
  --judge-config configs/judge_gpt-5-mini-2025-08-07.json
```

### 7.4 Two-shot generation

Depends on the validated shared demonstration bank. Each run has 200 generations
(100 questions × rhyme/prose).

Qwen:

```bash
.venv-mlx/bin/python scripts/run_generation.py \
  --manifest data/manifests/final_eval_n50_seed20261204.json \
  --conditions rhyme_scheme prose_reasoning \
  --input-mode two_shot \
  --demo-bank data/manifests/final_demo_bank.v1.json \
  --model-config configs/model_qwen2.5-7b-instruct-4bit.json \
  --output-dir outputs/final_twoshot_qwen \
  --stage evaluation --max-new-tokens 1024
```

Llama:

```bash
.venv-mlx/bin/python scripts/run_generation.py \
  --manifest data/manifests/final_eval_n50_seed20261204.json \
  --conditions rhyme_scheme prose_reasoning \
  --input-mode two_shot \
  --demo-bank data/manifests/final_demo_bank.v1.json \
  --model-config configs/model_llama-3.1-8b-instruct-4bit.json \
  --output-dir outputs/final_twoshot_llama \
  --stage evaluation --max-new-tokens 1024
```

GPT-4o:

```bash
.venv-mlx/bin/python scripts/run_generation.py \
  --manifest data/manifests/final_eval_n50_seed20261204.json \
  --conditions rhyme_scheme prose_reasoning \
  --input-mode two_shot \
  --demo-bank data/manifests/final_demo_bank.v1.json \
  --model-config configs/model_gpt-4o-2024-08-06.json \
  --output-dir outputs/final_twoshot_gpt4o \
  --stage evaluation --max-new-tokens 1024
```

Then score/evaluate:

```bash
for d in outputs/final_twoshot_qwen outputs/final_twoshot_llama outputs/final_twoshot_gpt4o; do
  python3 scripts/score_answers.py --run-dir "$d"
done

.venv/bin/python scripts/eval_adherence.py run \
  --run-dirs outputs/final_twoshot_qwen outputs/final_twoshot_llama outputs/final_twoshot_gpt4o

.venv/bin/python scripts/eval_adherence.py judge-preview \
  --run-dirs outputs/final_twoshot_qwen outputs/final_twoshot_llama outputs/final_twoshot_gpt4o

.venv/bin/python scripts/eval_adherence.py judge-run \
  --run-dirs outputs/final_twoshot_qwen outputs/final_twoshot_llama outputs/final_twoshot_gpt4o \
  --judge-config configs/judge_gpt-5-mini-2025-08-07.json
```

Dependencies can overlap in principle (for example scoring a finished run while
another local model generates), but the safe simple plan is sequential execution.
Do not run two paid writers concurrently.

## 8. Final analysis

```bash
python3 scripts/final_completeness.py \
  zero_qwen=outputs/final_zero_qwen zero_llama=outputs/final_zero_llama zero_gpt=outputs/final_zero_gpt4o \
  rewrite_qwen=outputs/final_rewrite_qwen rewrite_llama=outputs/final_rewrite_llama rewrite_gpt=outputs/final_rewrite_gpt4o \
  two_qwen=outputs/final_twoshot_qwen two_llama=outputs/final_twoshot_llama two_gpt=outputs/final_twoshot_gpt4o \
  --out reports/final_completeness.json

python3 scripts/analyze_final.py \
  --zero-shot-runs qwen=outputs/final_zero_qwen llama=outputs/final_zero_llama gpt4o=outputs/final_zero_gpt4o \
  --rewrite-runs qwen=outputs/final_rewrite_qwen llama=outputs/final_rewrite_llama gpt4o=outputs/final_rewrite_gpt4o \
  --two-shot-runs qwen=outputs/final_twoshot_qwen llama=outputs/final_twoshot_llama gpt4o=outputs/final_twoshot_gpt4o \
  --out reports/final_analysis
```

Outputs: `reports/final_analysis.json` and `.md`. Inventory:

- accuracy by model/dataset/condition, counts and percentages;
- adherence and joint success, including unresolved/not-evaluable counts;
- correctness × adherence four-outcome table;
- prose→poetry paired transitions;
- line-break-control comparisons;
- formatting/truncation/generation failures;
- zero-rhyme vs two-shot-rhyme;
- zero-prose vs two-shot-prose;
- direct-rhyme vs rewrite-rhyme;
- rewrite preservation and answer-change rates;
- overall rewriting success and success conditional on correct usable sources;
- question-level paired bootstrap uncertainty intervals.

A small qualitative error section should be added manually after inspecting
representative outputs, especially Llama truncation/repetition. Do not treat it
as a quantitative validation.

## 9. Resume/paid-work guarantees

- Completed responses are never regenerated merely because wrong, malformed,
  nonadherent, repetitive, or truncated.
- Generation output append order is immediate; rerunning the same compatible
  command skips completed pairs.
- Changed prompt/model/manifest/bank/rewrite-source settings require a new output
  directory rather than silently mixing versions.
- Paid calls are sequential and ledger-guarded. Ambiguous provider failures stay
  reserved for manual review. Definitive errors are voided.
- Preservation judging permits at most two automatic attempts only for definitive
  request errors. Invalid/truncated/ambiguous judge outcomes remain explicit.
- If budget is exhausted, generation/judging stops with completed artifacts saved.
  Pending work must be reported, not silently dropped or evaluated with a cheaper
  substitute.

## 10. Post-execution status of the pre-freeze checklist

1. The demonstration bank was built and manually approved.
2. The bounded smoke checkpoint was run and inspected.
3. A formal `configs/final_experiment.v2.frozen.json` was **not** produced;
   the draft config plus run configs/report provenance are the execution
   record. Any future rerun should perform a new explicit freeze before
   generation.
