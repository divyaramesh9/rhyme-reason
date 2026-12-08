#!/usr/bin/env python3
"""Resumable generation over manifest examples.

Reads a manifest (data/manifests/*.json) and the processed
*.inputs.jsonl files -- model-input records only; gold answers, reference
reasoning, and source annotations are never loaded here.

One question at a time, fresh conversation per (example, condition),
explicit greedy decoding for local models / temperature 0 for OpenAI,
max 1024 new tokens. Each completed response is appended to
<run>/responses.jsonl immediately; failures go to <run>/failures.jsonl
and are retried on the next resume.

Resuming into an existing run directory is refused when the model,
revision, backend, prompts, settings, or manifest contents differ.

Backends (selected by the model config, configs/model_*.json):
  mlx_local -- local MLX-LM (Qwen, Llama); pinned snapshot revision.
  openai    -- OpenAI Chat Completions; sequential requests, no SDK
               retries, persistent budget ledger with caps
               (scripts/budget.py, configs/budget.json).

Usage:
    python3 scripts/run_generation.py \
        --manifest data/manifests/screening4.json \
        --conditions rhyme_scheme couplets \
        --model-config configs/model_llama-3.1-8b-instruct-4bit.json \
        --output-dir outputs/screening_llama \
        --stage screening --max-new-tokens 1024
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import backends
import budget as budget_mod
import common
import prompt_lib
import response_parsing as rp
import study_defs

REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
DEFAULT_MODEL_CONFIG = (
    REPO_ROOT / "configs" / "model_qwen2.5-7b-instruct-4bit.json"
)
DEFAULT_BUDGET_CONFIG = REPO_ROOT / "configs" / "budget.json"

RESPONSES_FILE = "responses.jsonl"
FAILURES_FILE = "failures.jsonl"
CONFIG_FILE = "run_config.json"
INVOCATIONS_FILE = "invocations.jsonl"

MEMORY_FIELD_DOC = {
    "mlx_peak_memory_bytes": (
        "mx.get_peak_memory() (mx.metal.get_peak_memory() on older mlx) -- "
        "peak MLX Metal-allocator memory since reset_peak_memory() was "
        "called immediately before this generation (per-response peak, "
        "bytes)."
    ),
    "mlx_active_memory_bytes": (
        "mx.get_active_memory() -- MLX memory in use right after this "
        "generation (bytes)."
    ),
    "mlx_cache_memory_bytes": (
        "mx.get_cache_memory() -- MLX Metal cache retained after this "
        "generation (bytes)."
    ),
    "generation_response_peak_gib": (
        "peak_memory field of the final mlx_lm GenerationResponse; MLX "
        "reports it in GiB."
    ),
    "process_maxrss_bytes": (
        "resource.getrusage(RUSAGE_SELF).ru_maxrss -- peak resident set of "
        "the whole process; on macOS this is bytes (monotonic, not "
        "per-response)."
    ),
}

# Keys absent from older run_config.json files get these implied values
# when checking resume compatibility, so pre-backend runs can still
# resume under the new code.
IMPLIED_COMPAT_DEFAULTS = {"backend": "mlx_local", "input_mode": "direct"}
INPUT_MODES = ("direct", "rewrite_rhyme", "two_shot")


# --------------------------------------------------------------------------
# Work items
# --------------------------------------------------------------------------

def load_manifest_examples(manifest_path: Path,
                           limit_per_dataset: int | None,
                           processed_dir: Path = PROCESSED_DIR) -> list[dict]:
    """Expand a pilot manifest into ordered input records (model-visible
    fields only -- answers are never read here).

    --limit-per-dataset takes the first N manifest IDs per dataset, so the
    same example set is used for every requested condition.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    examples = []
    for dataset, pool in manifest["pools"].items():
        split = pool["split"]
        inputs_path = processed_dir / f"{dataset}_{split}.inputs.jsonl"
        by_id = {r["example_id"]: r for r in common.read_jsonl(inputs_path)}
        ids = pool["example_ids"]
        if limit_per_dataset is not None:
            ids = ids[:limit_per_dataset]
        for eid in ids:
            try:
                examples.append(by_id[eid])
            except KeyError:
                raise SystemExit(
                    f"error: manifest id {eid!r} not found in {inputs_path}"
                )
    return examples


# --------------------------------------------------------------------------
# Run configuration / resume
# --------------------------------------------------------------------------

def build_compatibility(model_cfg: dict, manifest_path: Path,
                        prompt_dir: Path, conditions: list[str],
                        max_new_tokens: int, chat_template_sha: str,
                        input_mode: str = "direct",
                        source_run_dir: Path | None = None,
                        demo_bank_path: Path | None = None) -> dict:
    """Fields whose change makes resuming into this run invalid."""
    try:
        manifest_display = str(manifest_path.relative_to(REPO_ROOT))
    except ValueError:
        manifest_display = str(manifest_path)
    ident = backends.model_identity(model_cfg)
    compat = {
        "backend": ident["backend"],
        "model_repo": ident["repo"],
        "model_revision": ident["revision"],
        "manifest_path": manifest_display,
        "manifest_sha256": common.sha256_file(manifest_path),
        "prompt_template_sha256": {
            "system": common.sha256_file(prompt_dir / "system.txt"),
            **{
                c: common.sha256_file(prompt_dir / f"{c}.txt")
                for c in conditions
            },
        },
        "chat_template_sha256": chat_template_sha,
        "max_new_tokens": max_new_tokens,
        "sampler": backends.decoding_spec(model_cfg, max_new_tokens),
        "conditions": sorted(conditions),
        "input_mode": input_mode,
    }
    if input_mode == "rewrite_rhyme":
        rewrite_path = prompt_dir / "rewrite" / "rhyme_scheme.txt"
        compat["rewrite_prompt_template_sha256"] = common.sha256_file(
            rewrite_path)
        compat["source_run_dir"] = str(source_run_dir)
        compat["source_run_config_sha256"] = common.sha256_file(
            source_run_dir / CONFIG_FILE)
    elif input_mode == "two_shot":
        compat["demo_bank_path"] = str(demo_bank_path)
        compat["demo_bank_sha256"] = common.sha256_file(demo_bank_path)
    return compat


def check_resume_compat(stored: dict, current: dict) -> list[str]:
    """Return a list of human-readable mismatches (empty = compatible)."""
    problems = []
    for key, cur in current.items():
        if key == "conditions":
            extra = set(cur) - set(stored.get(key, []))
            if extra:
                problems.append(
                    f"conditions {sorted(extra)} were not part of this run "
                    f"({stored.get(key)}); start a new output directory"
                )
            continue
        if key == "prompt_template_sha256":
            for name, sha in cur.items():
                old = stored.get(key, {}).get(name)
                if old != sha:
                    problems.append(
                        f"prompt template {name!r} changed "
                        f"({old} -> {sha})"
                    )
            continue
        old = stored.get(key, IMPLIED_COMPAT_DEFAULTS.get(key))
        if old != cur:
            problems.append(f"{key}: {old!r} -> {cur!r}")
    return problems


# --------------------------------------------------------------------------
# Extension inputs: saved prose sources and demonstration banks
# --------------------------------------------------------------------------

def load_source_prose_responses(source_run_dir: Path) -> tuple[dict, dict]:
    """Load saved zero-shot prose responses keyed by example id.

    Returns (unique_sources, duplicates). No gold data are read: the saved
    response record already contains only model-visible messages and output.
    """
    responses = common.read_jsonl(source_run_dir / RESPONSES_FILE)
    grouped: dict[str, list[dict]] = {}
    for rec in responses:
        if rec.get("condition") == "prose_reasoning":
            grouped.setdefault(rec["example_id"], []).append(rec)
    unique = {eid: rs[0] for eid, rs in grouped.items() if len(rs) == 1}
    duplicates = {eid: rs for eid, rs in grouped.items() if len(rs) > 1}
    return unique, duplicates


def check_source_model_compat(source_run_dir: Path, model_cfg: dict) -> list[str]:
    """Human-readable mismatches between a rewrite run and its source run."""
    cfg_path = source_run_dir / CONFIG_FILE
    if not cfg_path.exists():
        return [f"source run config does not exist: {cfg_path}"]
    stored = json.loads(cfg_path.read_text(encoding="utf-8"))["compatibility"]
    ident = backends.model_identity(model_cfg)
    problems = []
    for key, current in (("backend", ident["backend"]),
                         ("model_repo", ident["repo"]),
                         ("model_revision", ident["revision"])):
        old = stored.get(key, IMPLIED_COMPAT_DEFAULTS.get(key))
        if old != current:
            problems.append(f"source model {key}: {old!r} != {current!r}")
    return problems


def rewrite_source_status(source: dict | None) -> tuple[str, str]:
    """Eligibility of one saved zero-shot prose response for rewriting.

    Correctness is deliberately irrelevant. A response is eligible when it
    has one unambiguous FINAL_ANSWER marker and non-empty visible text before
    that marker. Missing/truncated and conflicting-final cases are unusable
    because there is no complete source conclusion to preserve.
    """
    if source is None:
        return "missing_source_response", \
            "no saved prose response exists for this example/model"
    raw = rp.record_raw_text(source)
    fa_status, values = rp.extract_final_answer(raw)
    if fa_status != "ok":
        return "missing_or_ambiguous_final_answer", \
            f"source final-answer status is {fa_status}"
    m = rp.FINAL_ANSWER_LINE_RE.search(raw)
    visible_before_final = raw[:m.start()] if m else ""
    if not visible_before_final.strip():
        return "empty_visible_reasoning", \
            "source has no visible reasoning text before FINAL_ANSWER"
    if not values or not values[0].strip():
        return "empty_final_answer", "source final-answer payload is empty"
    return "eligible", "eligible"


def rewrite_source_plan(examples: list[dict], sources: dict,
                        duplicates: dict) -> tuple[dict, list[dict]]:
    """Split examples into eligible rewrite inputs and predefined failures."""
    eligible, unavailable = {}, []
    for rec in examples:
        eid = rec["example_id"]
        if eid in duplicates:
            status, reason = "duplicate_source_responses", \
                f"{len(duplicates[eid])} saved prose responses; ambiguous source"
            source = None
        else:
            source = sources.get(eid)
            status, reason = rewrite_source_status(source)
        if status == "eligible":
            eligible[eid] = source
        else:
            unavailable.append({
                "example_id": eid,
                "dataset": rec["dataset"],
                "source_status": status,
                "reason": reason,
                "source_response_sha256": (
                    common.sha256_text(rp.record_raw_text(source))
                    if source is not None else None),
            })
    return eligible, unavailable


def validate_demo_bank(demo_bank: dict) -> list[str]:
    """Structural checks for the shared two-shot demonstration bank."""
    problems = []
    if demo_bank.get("bank_version") != "final_demo_bank.v1":
        problems.append("bank_version is not final_demo_bank.v1")
    datasets = demo_bank.get("datasets")
    if not isinstance(datasets, dict):
        return problems + ["missing datasets object"]
    forbidden = {"gold_answer", "source_answer", "reference_reasoning", "answer"}
    for dataset, payload in sorted(datasets.items()):
        examples = payload.get("examples", [])
        if len(examples) != 2:
            problems.append(f"{dataset}: expected exactly 2 demonstrations, "
                            f"found {len(examples)}")
        orders = sorted(e.get("order") for e in examples)
        if orders != [1, 2]:
            problems.append(f"{dataset}: demonstration orders are {orders}, "
                            "expected [1, 2]")
        for e in examples:
            inp = e.get("input") or {}
            leaked = forbidden & set(inp)
            if leaked:
                problems.append(f"{dataset}/{e.get('example_id')}: answer "
                                f"fields in input: {sorted(leaked)}")
            for key in ("prose_response", "rhyme_response"):
                if not isinstance(e.get(key), str) or not e[key].strip():
                    problems.append(f"{dataset}/{e.get('example_id')}: "
                                    f"missing non-empty {key}")
            if not (e.get("manual_review") or {}).get("approved"):
                problems.append(f"{dataset}/{e.get('example_id')}: manual "
                                "review is not approved")
    return problems


def load_demo_bank(path: Path) -> dict:
    bank = json.loads(path.read_text(encoding="utf-8"))
    problems = validate_demo_bank(bank)
    if problems:
        raise SystemExit("invalid demonstration bank:\n- " + "\n- ".join(problems))
    return bank


def build_work_messages(rec: dict, cond: str, templates: dict,
                        input_mode: str, rewrite_template=None,
                        source: dict | None = None,
                        demo_bank: dict | None = None) -> list[dict]:
    """Build messages for the selected generation input mode."""
    if input_mode == "direct":
        return prompt_lib.build_messages(rec, cond, templates)
    if input_mode == "rewrite_rhyme":
        return prompt_lib.build_rewrite_messages(
            rec, rp.record_raw_text(source), templates, rewrite_template)
    if input_mode == "two_shot":
        return prompt_lib.build_fewshot_messages(rec, cond, templates,
                                                 demo_bank)
    raise ValueError(f"unknown input mode {input_mode!r}")


# --------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------

def dry_run_report(examples: list[dict], conditions: list[str],
                   templates: dict, model_cfg: dict,
                   manifest_path: Path, done: set,
                   stage: str, input_mode: str = "direct",
                   messages_by_pair: dict | None = None,
                   unavailable_sources: list[dict] | None = None) -> str:
    """Render planned prompts + counts without touching a model."""
    ident = backends.model_identity(model_cfg)
    lines = [
        "DRY RUN -- no model loaded or downloaded; nothing written.",
        f"stage: {stage}",
        f"input mode: {input_mode}",
        f"manifest: {manifest_path} (sha256 {common.sha256_file(manifest_path)[:12]}...)",
        f"backend: {ident['backend']}",
        f"model (not loaded): {ident['repo']}@{ident['revision']}",
        f"system message: {templates['system'].strip()!r}",
        "",
    ]
    work = [
        (rec, cond) for rec in examples for cond in conditions
        if (rec["example_id"], cond) not in done
    ]
    n_pairs = len(examples) * len(conditions)
    lines.append(
        f"planned responses: {n_pairs} "
        f"({len(examples)} examples x {len(conditions)} conditions"
        + (f"; {len(done)} already completed" if done else "")
        + f"; {len(work)} would be generated now)"
    )
    if unavailable_sources:
        lines.append(
            f"unusable/missing rewrite sources: {len(unavailable_sources)} "
            "(these are predefined pipeline failures, not silent omissions)"
        )
    if ident["backend"] == "openai" and messages_by_pair:
        est_in = sum(
            backends.estimate_input_tokens(messages_by_pair[(rec["example_id"], c)])
            for rec in examples for c in conditions
            if (rec["example_id"], c) in messages_by_pair)
        lines.append(
            "note: OpenAI run -- requests are sequential with a "
            "per-request budget reservation; run estimate_cost.py for a "
            "full offline cost preview."
        )
        lines.append(
            f"approx input tokens over all planned requests: ~{est_in} "
            f"(conservative estimate; see backends.estimate_input_tokens)"
        )
    lines.append("")
    for i, (rec, cond) in enumerate(
            [(r, c) for r in examples for c in conditions], 1):
        skipped = (rec["example_id"], cond) in done
        lines.append(
            f"=== [{i}/{n_pairs}] {rec['example_id']} | {rec['dataset']} "
            f"| {cond}{' [already done]' if skipped else ''} ==="
        )
        msgs = (messages_by_pair or {}).get((rec["example_id"], cond))
        if msgs is None:
            lines.append(prompt_lib.build_user_message(rec, cond, templates))
        else:
            for m in msgs:
                lines.append(f"--- {m['role']} ---")
                lines.append(m["content"])
        lines.append("")
    return "\n".join(lines)


def record_failure(path: Path, rec: dict, cond: str, exc: BaseException,
                   extra: dict | None = None) -> None:
    common.append_jsonl(path, {
        "example_id": rec["example_id"],
        "dataset": rec["dataset"],
        "condition": cond,
        "error_type": type(exc).__name__,
        "error": str(exc),
        **(extra or {}),
        "recorded_at": common.utc_now(),
    })


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--manifest", type=Path, required=True,
                    help="example manifest (e.g. data/manifests/screening4.json)")
    ap.add_argument("--conditions", nargs="+", required=True,
                    help="condition names = template files in --prompts-dir")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--stage", choices=study_defs.STAGES, default=None,
                    help="run stage recorded in the run config and each "
                         "record (default: manifest's 'stage' field, else "
                         "'development')")
    ap.add_argument("--max-new-tokens", type=int,
                    default=study_defs.DEFAULT_MAX_NEW_TOKENS)
    ap.add_argument("--limit-per-dataset", type=int, default=None,
                    help="cap examples per dataset (first N in manifest order)")
    ap.add_argument("--model-config", type=Path, default=DEFAULT_MODEL_CONFIG,
                    help="JSON model config; 'backend' selects mlx_local "
                         "or openai")
    ap.add_argument("--prompts-dir", type=Path, default=prompt_lib.PROMPT_DIR)
    ap.add_argument("--input-mode", choices=INPUT_MODES, default="direct",
                    help="direct zero-shot generation, post-hoc rhyme "
                         "rewriting from a saved prose run, or matched "
                         "two-shot generation")
    ap.add_argument("--source-run-dir", type=Path, default=None,
                    help="required for --input-mode rewrite_rhyme: run "
                         "containing this model's zero-shot prose responses")
    ap.add_argument("--demo-bank", type=Path, default=None,
                    help="required for --input-mode two_shot: validated "
                         "shared demonstration bank JSON")
    ap.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR,
                    help="directory holding *.inputs.jsonl (default: "
                         "data/processed)")
    ap.add_argument("--budget-config", type=Path,
                    default=DEFAULT_BUDGET_CONFIG,
                    help="cap/ledger config used when backend=openai")
    ap.add_argument("--ledger", type=Path, default=None,
                    help="override ledger path from the budget config")
    ap.add_argument("--dry-run", action="store_true",
                    help="render prompts + planned counts and exit; no "
                         "model load/download, nothing written")
    args = ap.parse_args()

    available = prompt_lib.available_conditions(args.prompts_dir)
    bad = [c for c in args.conditions if c not in available]
    if bad:
        raise SystemExit(
            f"error: unknown condition(s) {bad}; available: {available}"
        )
    templates = prompt_lib.load_templates(args.prompts_dir)
    model_cfg = backends.load_model_config(args.model_config)
    examples = load_manifest_examples(
        args.manifest, args.limit_per_dataset, args.processed_dir)

    input_mode = args.input_mode
    rewrite_template = None
    source_by_id: dict[str, dict] = {}
    unavailable_sources: list[dict] = []
    demo_bank = None
    if input_mode == "rewrite_rhyme":
        if args.conditions != ["rhyme_scheme"]:
            raise SystemExit(
                "error: rewrite_rhyme requires exactly --conditions rhyme_scheme")
        if args.source_run_dir is None:
            raise SystemExit("error: rewrite_rhyme requires --source-run-dir")
        if args.demo_bank is not None:
            raise SystemExit("error: --demo-bank is only valid with two_shot")
        problems = check_source_model_compat(args.source_run_dir, model_cfg)
        if problems:
            raise SystemExit("error: rewrite source/model mismatch:\n- "
                             + "\n- ".join(problems))
        sources, duplicates = load_source_prose_responses(args.source_run_dir)
        source_by_id, unavailable_sources = rewrite_source_plan(
            examples, sources, duplicates)
        rewrite_template = prompt_lib.load_rewrite_template(
            "rhyme_scheme", args.prompts_dir)
    elif input_mode == "two_shot":
        if args.demo_bank is None:
            raise SystemExit("error: two_shot requires --demo-bank")
        if args.source_run_dir is not None:
            raise SystemExit("error: --source-run-dir is only valid with "
                             "rewrite_rhyme")
        bad_fewshot = [c for c in args.conditions if c not in
                       ("prose_reasoning", "rhyme_scheme")]
        if bad_fewshot:
            raise SystemExit(
                f"error: two_shot supports only prose_reasoning and "
                f"rhyme_scheme, not {bad_fewshot}")
        demo_bank = load_demo_bank(args.demo_bank)
    elif args.source_run_dir is not None or args.demo_bank is not None:
        raise SystemExit("error: --source-run-dir/--demo-bank require the "
                         "corresponding non-direct input mode")

    generation_examples = [
        rec for rec in examples
        if input_mode != "rewrite_rhyme" or rec["example_id"] in source_by_id
    ]
    messages_by_pair = {
        (rec["example_id"], cond): build_work_messages(
            rec, cond, templates, input_mode, rewrite_template,
            source_by_id.get(rec["example_id"]), demo_bank)
        for rec in generation_examples for cond in args.conditions
    }

    manifest_json = json.loads(args.manifest.read_text(encoding="utf-8"))
    stage = args.stage or manifest_json.get("stage") or "development"

    out_dir: Path = args.output_dir
    responses_path = out_dir / RESPONSES_FILE
    failures_path = out_dir / FAILURES_FILE
    config_path = out_dir / CONFIG_FILE

    # Completed (example_id, condition) pairs already on disk -> skip.
    done = {
        (r["example_id"], r["condition"]) for r in common.read_jsonl(responses_path)
    }

    # ---- dry run: render and exit before any model/provider import ----
    if args.dry_run:
        print(dry_run_report(generation_examples, args.conditions, templates,
                             model_cfg, args.manifest, done, stage,
                             input_mode=input_mode,
                             messages_by_pair=messages_by_pair,
                             unavailable_sources=unavailable_sources))
        return 0

    # ---- prepare backend (local snapshot load or provider client) -----
    backend = backends.make_backend(model_cfg)
    t0 = time.perf_counter()
    backend.prepare()
    prepare_seconds = time.perf_counter() - t0

    ident = backends.model_identity(model_cfg)
    ident["revision"] = backend.resolved_revision() or ident["revision"]
    ident["quantization"] = backend.quantization()
    model_meta = ident
    chat_sha = backend.chat_template_sha()

    compat = build_compatibility(model_cfg, args.manifest, args.prompts_dir,
                                 args.conditions, args.max_new_tokens,
                                 chat_sha, input_mode=input_mode,
                                 source_run_dir=args.source_run_dir,
                                 demo_bank_path=args.demo_bank)
    compat["model_revision"] = ident["revision"]

    # ---- create or validate the run directory ----
    if config_path.exists():
        stored = json.loads(config_path.read_text(encoding="utf-8"))
        problems = check_resume_compat(stored["compatibility"], compat)
        if problems:
            for p in problems:
                print(f"error: resume config mismatch: {p}", file=sys.stderr)
            return 1
        resumed = True
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        config = {
            "run_name": out_dir.name,
            "stage": stage,
            "created_at": common.utc_now(),
            "compatibility": compat,
            "environment": backend.environment_info(MEMORY_FIELD_DOC),
        }
        if getattr(backend, "snapshot_dir", None) is not None:
            config["model_snapshot_dir"] = str(backend.snapshot_dir)
        config_path.write_text(json.dumps(config, indent=2,
                                          ensure_ascii=False) + "\n")
        resumed = False

    if input_mode == "rewrite_rhyme" and unavailable_sources:
        already_recorded = {
            (f["example_id"], f["condition"], f.get("source_status"))
            for f in common.read_jsonl(failures_path)
            if f.get("error_type") == "UnusableRewriteSource"
        }
        newly_recorded = 0
        by_example = {rec["example_id"]: rec for rec in examples}
        for item in unavailable_sources:
            rec = by_example[item["example_id"]]
            for cond in args.conditions:
                marker = (rec["example_id"], cond, item["source_status"])
                if marker in already_recorded:
                    continue
                exc = RuntimeError(item["reason"])
                record_failure(failures_path, rec, cond, exc, {
                    "error_type": "UnusableRewriteSource",
                    "retryable": False,
                    "source_status": item["source_status"],
                    "source_run_dir": str(args.source_run_dir),
                    "source_response_sha256": item["source_response_sha256"],
                    "input_mode": input_mode,
                })
                newly_recorded += 1
        if newly_recorded:
            print(f"  recorded {newly_recorded} non-retryable rewrite-source "
                  "failure row(s); these questions remain in scoring "
                  "denominators")

    work = [
        (rec, cond)
        for rec in generation_examples
        for cond in args.conditions
        if (rec["example_id"], cond) not in done
    ]
    is_openai = ident["backend"] == "openai"
    print(
        f"{'resuming' if resumed else 'new run'}: {out_dir}  (stage: {stage})\n"
        f"  backend: {ident['backend']}\n"
        f"  model: {ident['repo']}@{str(ident['revision'])[:12]}\n"
        f"  prepared in {prepare_seconds:.1f}s\n"
        f"  {len(examples)} manifest examples x {len(args.conditions)} conditions; "
        f"{len(generation_examples)} generable examples; "
        f"{len(done)} already completed, {len(work)} to generate"
    )
    if not work:
        print("nothing to do")
        return 0

    ledger = None
    if is_openai:
        ledger = budget_mod.BudgetLedger(args.budget_config, args.ledger)
        st = ledger.state()
        print(f"  budget ledger: {ledger.path} "
              f"(committed ${st['committed_usd']:.4f}, open "
              f"${st['open_reserved_usd']:.4f})")

    invocation = {
        "started_at": common.utc_now(),
        "stage": stage,
        "backend": ident["backend"],
        "resumed": resumed,
        "prepare_seconds": round(prepare_seconds, 3),
        "limit_per_dataset": args.limit_per_dataset,
        "input_mode": input_mode,
        "conditions": args.conditions,
        "planned": len(work),
        "completed": 0,
        "failed": 0,
    }

    n_done = n_fail = 0
    budget_stop = False
    try:
        for i, (rec, cond) in enumerate(work, 1):
            eid = rec["example_id"]
            reservation = None
            try:
                messages = messages_by_pair[(eid, cond)]
                if is_openai:
                    est_in = backends.estimate_input_tokens(messages)
                    est_cost = budget_mod.conservative_cost(
                        model_cfg, est_in, args.max_new_tokens)
                    reservation = ledger.reserve(
                        stage=stage, run_id=out_dir.name,
                        model=model_cfg["model"], example_id=eid,
                        condition=cond, est_cost_usd=est_cost,
                        est_input_tokens=est_in,
                        max_output_tokens=args.max_new_tokens)
                result = backend.generate(messages, args.max_new_tokens)
            except budget_mod.BudgetExceeded as e:
                print(f"\nBUDGET STOP before [{i}/{len(work)}] {eid} "
                      f"{cond}: {e}\ncompleted work is saved; rerun to "
                      f"resume after reviewing the ledger.")
                budget_stop = True
                break
            except Exception as e:
                if reservation is not None:
                    kind = backends.classify_provider_error(e)
                    if kind == "ambiguous":
                        ledger.mark_unresolved(
                            reservation["reservation_id"],
                            run_id=out_dir.name, example_id=eid,
                            condition=cond, error=str(e))
                    else:
                        ledger.void(reservation["reservation_id"],
                                    reason="definitive_provider_error")
                record_failure(failures_path, rec, cond, e, {
                    "budget_reservation_id":
                        reservation["reservation_id"]
                        if reservation else None,
                    "provider_error_class":
                        backends.classify_provider_error(e)
                        if reservation else None,
                })
                n_fail += 1
                print(f"  [{i}/{len(work)}] {eid} {cond}: FAILED "
                      f"({type(e).__name__}: {e})")
                continue

            if reservation is not None and result["provider"]:
                usage = result["provider"]["usage"]
                cost = budget_mod.actual_cost(model_cfg, usage)
                ledger.commit(reservation["reservation_id"],
                              cost_usd=cost, usage=usage,
                              request_id=result["provider"]["request_id"])
                result["provider"]["reservation_id"] = \
                    reservation["reservation_id"]
                result["provider"]["cost_usd"] = cost

            parsed = rp.extract_reasoning_fields(
                result["raw_response"],
                prompt_lib.expects_reasoning(cond, templates))
            extension_meta = {"input_mode": input_mode}
            if input_mode == "rewrite_rhyme":
                source = source_by_id[eid]
                source_raw = rp.record_raw_text(source)
                extension_meta["rewrite"] = {
                    "source_run_dir": str(args.source_run_dir),
                    "source_run_id": source.get("run_id"),
                    "source_example_id": source["example_id"],
                    "source_condition": source["condition"],
                    "source_response_sha256": common.sha256_text(source_raw),
                    "source_recorded_at": source.get("recorded_at"),
                    "source_final_answer_text": source.get("final_answer_text"),
                    "source_final_answer_status": source.get("final_answer_status"),
                    "source_reasoning_parse_status": source.get(
                        "reasoning_parse_status"),
                    "source_hit_output_limit": source.get("hit_output_limit"),
                }
            elif input_mode == "two_shot":
                bank_examples = sorted(
                    demo_bank["datasets"][rec["dataset"]]["examples"],
                    key=lambda e: e["order"])
                extension_meta["few_shot"] = {
                    "demo_bank_path": str(args.demo_bank),
                    "demo_bank_sha256": common.sha256_file(args.demo_bank),
                    "shots": 2,
                    "demonstration_ids": [e["example_id"] for e in bank_examples],
                    "demonstration_response_field":
                        prompt_lib.demonstration_response_key(cond),
                }
            record = {
                "example_id": eid,
                "dataset": rec["dataset"],
                "condition": cond,
                "run_id": out_dir.name,
                "stage": stage,
                "model": model_meta,
                "messages": messages,
                **extension_meta,
                # Store the requested cap on every record, not only in
                # run_config: cap comparisons can then mix run dirs in one
                # table without losing which limit produced which output.
                "requested_max_new_tokens": args.max_new_tokens,
                **result,
                **parsed,
                "recorded_at": common.utc_now(),
            }
            common.append_jsonl(responses_path, record)
            n_done += 1
            print(
                f"  [{i}/{len(work)}] {eid} {cond}: "
                f"{result['generated_tokens']} tok, "
                f"{result['elapsed_seconds']}s, "
                f"finish={result['finish_reason']}"
            )
    except KeyboardInterrupt:
        print("\ninterrupted; completed responses are saved -- "
              "rerun the same command to resume")

    invocation.update(
        finished_at=common.utc_now(), completed=n_done, failed=n_fail,
        budget_stopped=budget_stop,
    )
    common.append_jsonl(out_dir / INVOCATIONS_FILE, invocation)
    print(f"done: {n_done} completed, {n_fail} failed -> {out_dir}")
    if budget_stop:
        return 3
    return 0 if n_fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
