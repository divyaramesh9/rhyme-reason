# Methods and Experiments — Poetic Constraints on LLM Reasoning

This document summarizes the methods and experiments implemented in this
repository, which studies how **poetic constraints on an LLM's visible
reasoning** affect answer accuracy on two benchmarks.

Primary sources: `README.md`, `docs/two_stage_design.md`,
`docs/conditions.md`, `docs/adherence_rubric.md`, and
`docs/final_execution_plan.md`.

**Artifact availability.** `outputs/`, `reports/`, `exports/`, `reviews/`,
and `appendices/` are intentionally not tracked in the public repository.
References to those paths identify the generated artifacts used for the
study and can be reproduced locally; this document is the self-contained
public summary.

## Research question

Does forcing a model's chain-of-thought into poetic forms (rhyme, meter,
alliteration, repeated phrases) change its accuracy on math and logic
problems — and can models adhere to those forms at all?

## Data

| Dataset | Task | Splits used |
|---|---|---|
| GSM8K (`openai/grade-school-math`) | grade-school math word problems | train 7,473 / test 1,319 |
| LogiQA v2 (`csitfun/LogiQA2.0`) | logical multiple-choice reading comprehension | train 12,567 / validation 1,569 / test 1,572 |

- `scripts/prepare_data.py` downloads raw files from pinned commits,
  verifies SHA-256 against `data/manifests/sources.json`, and writes
  standardized `*.inputs.jsonl` (model-visible text only) and
  `*.answers.jsonl` (gold answers) per split under `data/processed/`.
- Evaluation manifests are **content-disjoint** from dev pools (GSM8K by
  question text; LogiQA by passage + question + ordered options), not just
  ID-disjoint, because LogiQA duplicates span official splits.
- Final held-out manifest: `data/manifests/final_eval_n50_seed20261204.json`
  (50 questions per dataset drawn from the **test** splits, same questions
  across all models/conditions; per-question content hashes recorded).
  The manifest documents 30 LogiQA test items excluded because their
  content already occurred in the development pool — content-disjointness
  is enforced in the artifact, not just claimed.

## Models

| model | backend | decoding |
|---|---|---|
| Qwen2.5-7B-Instruct-4bit (pinned) | `mlx_local` | greedy |
| Llama-3.1-8B-Instruct-4bit (pinned revision) | `mlx_local` | greedy |
| GPT-4o snapshot `gpt-4o-2024-08-06` | `openai` | `temperature=0` |

- Output cap: **1,024 tokens** for every model (a 2,048-token cap test
  showed Llama still truncated, supporting the cap decision).
- Semantic prompt content is identical across models; only serialization
  differs (local chat template vs API messages).
- The primary adherence judge was GPT-5-mini (`gpt-5-mini-2025-08-07`),
  deliberately a different family from the GPT-4o generator; a
  replacement judge (`gpt-5.4-mini-2026-03-17`) covered 19 records after
  the original snapshot was deprecated — see *Judge replacement* below.

## Conditions

All conditions share the same neutral system message, the same
`$question_block`, and the `REASONING:` … `FINAL_ANSWER:` output
contract. The reasoning instructions differ — this is the experimental
manipulation (verbatim from `prompts/`):

- `prose_reasoning`: *"Think through the problem step by step, then give
  your final answer… \<your reasoning in ordinary prose\>"* — **no line
  or length constraint.**
- `line_breaks` and the current device prompts share the instruction:
  *"Think through the problem step by step, putting each reasoning step
  on a separate line. Do not enumerate the lines. Keep the reasoning
  concise, with each line contributing to the solution."* plus *"Only the
  reasoning lines need to follow this rule; the REASONING and
  FINAL_ANSWER labels stay plain."*
- Each device prompt = that `line_breaks` scaffolding **plus one device
  rule** applied to the reasoning lines only. `prompts/meter_v1.txt`
  preserves the original terser meter template; it lacked the shared
  scaffolding and is kept only for the supplementary version comparison.

So `line_breaks − prose_reasoning` measures the effect of forcing one
step per line (plus conciseness wording), and `device − line_breaks`
measures the marginal effect of each poetic constraint. Generation is
zero-shot in the main study — no few-shot examples, no rewriting, no
output repair.

Controls:

- `answer_only` — no visible reasoning.
- `prose_reasoning` — ordinary prose chain-of-thought.
- `line_breaks` — one reasoning step per line, nothing else; isolates the
  effect of line segmentation so that `condition − line_breaks` estimates
  the marginal effect of each device.

Poetic devices (8 screened; 5 frozen for the final study):

| device | rule on reasoning lines |
|---|---|
| `anaphora` * | every line begins with the fixed phrase "We know " |
| `epistrophe` * | every line ends with the fixed phrase "as we see" |
| `alliteration` * | ≥3 words per line start with the same consonant letter |
| `rhyme_scheme` * | consecutive line pairs (1&2, 3&4, …) rhyme, different words per pair, rhyming words must be part of the reasoning sentences (no appended padding); odd trailing line exempt |
| `meter` * | iambic pentameter pattern per line |
| `syllable_counts` | exactly 10 syllables per line (excluded after screening) |
| `couplets` | paired steps separated by two blank lines (excluded — structural overlap) |
| `stanza_structures` | complete 4-line stanzas separated by two blank lines (excluded) |

`*` = frozen retained set (frozen 2026-11-16 in
`configs/device_selection.frozen.json`, selected on observed adherence,
not answer scores).

## Generation and scoring pipeline

- `scripts/run_generation.py` — one command for all backends/stages;
  renders `prompts/system.txt` + `prompts/<condition>.txt`; appends each
  immutable raw response to `responses.jsonl`; resume skips completed
  (example, condition) pairs and refuses incompatible reruns.
- `scripts/score_answers.py` — strict line-anchored `FINAL_ANSWER:`
  parsing; missing/malformed/ambiguous finals and truncations stay in the
  denominator. Nothing is retried or repaired.
- Every record keeps `raw_response` verbatim plus a whitespace-preserving
  `reasoning_text` slice, full message history, token/finish metadata, and
  provider cost info.

## Experiments run

### Stage 1 — Screening (feasibility, not a population estimate)

- Manifest `screening4.json`: 4 questions (2 GSM8K train + 2 LogiQA
  validation) × 8 devices × 3 models = **96 poetic responses** (+36
  controls).
- Adherence labeled **manually** (`prepare_review.py` → blinded review
  files + CSV; labels `pass | fail | uncertain | not_evaluable`; no gold
  answers shown).
- Outcome: froze the 5-device retained set; excluded `syllable_counts`,
  `couplets`, `stanza_structures`.

### Development pilot + automated adherence evaluator

- Manifest `dev_pilot.json`: 8 questions/dataset × 2 datasets × 8
  conditions (5 devices + 3 controls) × 3 models = **384 responses**; all
  completed (`outputs/dev_pilot_{qwen,llama,gpt4o}`).
- Purpose: support and audit the automated adherence evaluator
  (`scripts/adherence.py`, versioned):
  - **Deterministic:** anaphora (literal `We know ` prefix, case-sensitive,
    phrase-only lines fail) and epistrophe (literal `as we see` suffix,
    punctuation tolerated).
  - **Letter-primary + phonetic evidence:** alliteration enforces the
    orthographic ≥3-same-consonant-letter rule; pronunciation evidence is
    advisory and routes letter-pass/sound-conflict cases to the judge
    (frozen policy decision 2026-12-08 — reported as a construct-validity
    limitation).
  - **Lexicon + judge:** rhyme confirmed only for clear rhyme-tail matches
    (CMUdict); identical end words, slant rhymes, OOV → judge.
  - **Judge-decided:** meter (code supplies syllable-range evidence only).
- LLM judge inputs are blinded: rule + rubric + reasoning text only — no
  model identity, gold answers, correctness, or human labels.
- Pilot accuracy report: `reports/pilot_report.md` (evaluator-assessed
  adherence, not verified ground truth).

**Judge replacement mid-evaluation.** The primary adherence judge was
`gpt-5-mini-2025-08-07`. OpenAI deprecated that snapshot mid-evaluation,
so a replacement pinned judge `gpt-5.4-mini-2026-03-17` (config added
2026-12-11) was used **only for records still unresolved** — 19 total:
18 `judge_skipped_too_long` (7 in `final_zero_qwen`, 11 in
`final_zero_llama`) plus 1 `judge_output_truncated` (in
`final_twoshot_qwen`). At that stage, no already-resolved verdict was
re-judged; the later meter-version correction is the only deliberate
exception, described below. Per-run counts are in the generated
`reports/final/tables/md/judge_provenance.md`. The judge model is stored
in every eval record, so verdicts are attributable per judge.

**Meter prompt correction (post-hoc).** After the final runs we found
that `prompts/meter.txt` — added in a later commit than the other device
prompts — lacked three boilerplate lines shared by every other per-line
device prompt (`Do not enumerate the lines.`, `Keep the reasoning
concise, with each line contributing to the solution.`, `Only the
reasoning lines need to follow this rule; the REASONING and FINAL_ANSWER
labels stay plain.`) and contained a grammatical error (`a iambic` →
`an iambic`). The prompt was corrected and the meter condition was
re-run in full (300 responses, same 100 questions, models, and
generation settings; run dirs `outputs/final_meterv2_*`). Corrected
meter is the main-paper `meter` condition everywhere; original-prompt
rows are retained as `meter_v1` for a paired supplementary comparison
(`meter_versions` table) and are never pooled. To make the version
comparison judge-consistent, **both** meter versions were (re)judged
under `gpt-5.4-mini-2026-03-17` with the unchanged meter rubric —
this is the one place already-resolved records were deliberately
re-judged (`--rejudge`, `--conditions meter`); the later verdict wins
for `meter_v1` adherence, and every eval record retains its judge
model. Cross-version adherence differences therefore carry both a
prompt difference and a judge-model difference; accuracy comparisons
are unaffected because answer scoring uses no judge.

### Final experiment (n=50/dataset)

All work used the same 100 held-out questions and a 1,024-token cap:

| phase | conditions | cells/generations |
|---|---|---:|
| zero-shot main study | 8 conditions (3 controls + 5 devices) × 3 models | 2,400 |
| corrected-meter re-run | corrected `meter` prompt × 3 models | 300 |
| post-hoc rhyme rewriting | saved prose response → AABB rhyme, ≤1 per model/question | 300 cells (295 generated) |
| two-shot rhyme | 2 shared validated rhymed demonstrations + fresh question | 300 |
| two-shot prose control | same 2 demonstrations with original prose solutions | 300 |

- Demonstration bank (`data/manifests/final_demo_bank.v1.json`, sha256
  pinned): GPT-4o generated candidate prose solutions (≤15 per dataset)
  and rewrote them into rhyme; candidates passed adherence + preservation
  judging plus manual review; exactly 2 per dataset retained. The bank
  stores no gold answers.
- A bounded smoke checkpoint validated rewrite/two-shot input modes on
  dev data before final runs.
- Preservation judging (`scripts/eval_preservation.py` +
  `judge/preservation_*.txt` rubric) checks whether a rhyme rewrite
  preserves the reasoning of its prose source; validated on 5 constructed
  cases in `data/validation/preservation_constructed/`.
- **Status: executed.** All final run directories exist and are complete:
  `final_zero_*` = 800 responses each (2,400), `final_meterv2_*` = 100
  responses each (300), `final_rewrite_*` = 295 responses + 5 recorded
  Llama source-block failures, and `final_twoshot_*` = 200 each (600). One
  GPT-4o zero-shot request hit an ambiguous 503 and is retained in
  `failures.jsonl` (its reservation stayed `unresolved` until released;
  the cell was completed on retry — all cells validate at n=50). The
  generated analysis/report artifacts live under the untracked `reports/`
  directory.

### Supporting experiments/audits

- **Cap test** (`reports/cap_test_2048.md`): Llama truncated all 5 matched
  cases even at 2,048 tokens → 1,024 cap retained.
- **Parser audit** (`reports/parser_audit*.md`): strict-final-answer
  policy verified; Llama follow-up audit run.
- **Blank-line / whitespace audit** (`docs/blank_line_audit.md`,
  `inspect_response.py --scan`): verifies whitespace preservation through
  the response path.
- **Evaluator validation**: `validate_evaluator.py` vs the 96 screening
  labels (implementation fidelity); blinded 30-cell human audit pack
  (`audit_pack.py`) for the pilot.
- **Hardware-independent offline tests** (`pytest tests/`).

## Final results

Authoritative report: `reports/final/final_report.md` (built by
`scripts/final_report.py`; 3,600 tidy rows = 2,400 original zero-shot +
300 corrected-meter + 300 rewrite + 600 two-shot; the `meter` column in
main analyses is the corrected-prompt re-run, original meter is
`meter_v1`). Detailed tables:
`reports/final_analysis.md` + `reports/final/tables/`.

Accuracy over all responses (n=50 per cell), strict FINAL_ANSWER policy:

- **Fixed-phrase devices are the cheapest.** Anaphora achieves 96–100%
  adherence in every cell. Epistrophe is near-ceiling except on LogiQA,
  where pass rates drop (llama 82%, qwen 40% + the study's single
  `not_evaluable` case) — a reminder that even literal checks interact
  with task text. Accuracy under both stays close to
  `prose_reasoning`/`line_breaks` in all cells (|Δ| ≤ ~6pp, all McNemar
  Holm p=1.0).
- **Form/sound-based devices hurt the small local models.** On GSM8K,
  Qwen drops from 96% (prose) to 10% (alliteration), 26% (rhyme), and 26%
  (corrected meter); Llama drops from 80% to 54%, 76%, and 30%,
  respectively. GPT-4o is much more robust (98% → 82% alliteration, 94%
  rhyme, 80% corrected meter).
- **Adherence is the bottleneck.** Joint success (correct AND adherent)
  is near zero for meter on Llama/Qwen (0 passes in 100 cells) and low
  for rhyme/alliteration on the local models; GPT-4o reaches 54% joint on
  GSM8K rhyme.
- **Significance (poetry vs prose, exact McNemar, Holm-corrected over 30
  comparisons):** only 4 remain significant at α=0.05, all on GSM8K and
  all negative — Qwen alliteration (b=43, c=0), Qwen rhyme (b=35, c=0),
  Qwen meter (b=35, c=0), and Llama meter (b=25, c=0). No LogiQA
  comparison and no GPT-4o comparison survives correction.
- **Matched paired comparisons vs `line_breaks`** (question-level
  bootstrap CIs, exploratory): anaphora/epistrophe deltas ≈ 0 everywhere;
  alliteration and meter show large negative deltas on GSM8K (Qwen
  alliteration −0.76, rhyme −0.60, meter −0.60; Llama meter −0.50);
  GPT-4o deltas are small negative.
- **Extension: prose→rhyme rewriting helps where direct rhyme fails.**
  The rewrite prompt (`prompts/rewrite/rhyme_scheme.txt`) instructs the
  model to preserve the source's substantive reasoning and conclusion,
  reuse its final answer, and explicitly *not* correct errors or use any
  gold answer (none is provided). Rewriting a saved prose solution into
  AABB rhyme improves accuracy over
  direct rhymed generation dramatically for Qwen GSM8K (+0.64 paired
  mean) and modestly elsewhere — the constraint hurts *generation*, not
  transcription. Five Llama rewrites were blocked by unusable sources
  (4 GSM8K, 1 LogiQA) and stay in denominators. Rewrites were judged to
  preserve the source reasoning (`preserved` = judge verdict that the
  rewrite kept the source's substantive reasoning and conclusion, over
  present responses): GPT-4o 50/50 on both datasets; Llama 45/46 and
  46/49; Qwen 35/50 and 40/50. Caveat: rewriting is a second generation
  stage,
  not a like-for-like compute comparison.
- **Extension: two-shot rhymed demonstrations** give mixed effects —
  direct accuracy diffs: Qwen GSM8K +0.20, Llama GSM8K −0.34, others ≈ 0;
  difference-in-differences vs the matched two-shot prose control: Qwen
  GSM8K +0.28, Llama GSM8K −0.38, Llama LogiQA +0.22, rest ≈ 0. Joint
  success does not consistently improve.
- The report also tabulates correctness × adherence cross-outcomes,
  prose→poetry correctness transitions, and formatting/truncation
  failures (Llama LogiQA shows the most `hit_output_limit` cases, e.g.
  15/50 alliteration).

## Budget and reproducibility safeguards

- OpenAI spending is ledger-guarded (`outputs/openai_ledger.jsonl`):
  conservative reservation before each request, actual usage committed
  after; $5 preliminary cap, **$20 total cap**, and a final **$12.00
  judging sub-cap**; ambiguous failures stay reserved as `unresolved`
  until manually
  released. A request that would exceed a cap halts the run before sending.
- Every artifact is hash-keyed: frozen device selection, evaluator policy
  (sha256 in every eval record), rubric texts, demonstration bank — so any
  change creates a new evaluation version rather than overwriting.
- Incomplete runs are reported as incomplete; pipeline failures remain in
  denominators; unresolved judgments are never forced into pass/fail.

## Known documented limitations

- Screening (n=4) is feasibility-only; pilot (n=8/dataset) is
  evaluator-development data, not independent validation.
- Alliteration is operationalized orthographically (letters), not
  phonetically.
- The original `meter_v1` prompt used an older, terser template than the
  other devices. The corrected `meter` prompt is the main-analysis
  condition; cross-version adherence comparisons also carry a judge-model
  difference, so they are supplementary rather than causal evidence about
  wording alone.
- `temperature=0` for GPT-4o does not guarantee identical repeated outputs.
- Truncated/repetitive Llama outputs are kept and reported as outcomes.
