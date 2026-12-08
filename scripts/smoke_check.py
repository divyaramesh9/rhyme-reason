#!/usr/bin/env python3
"""Offline development smoke-test checkpoint for the focused rhyme extension.

Reads completed smoke run directories and reports implementation health:
workload coverage, prompt/context sizes, rewrite-source linkage, whitespace
preservation, parse/scoring behavior, output-cap use, preservation/adherence
coverage, runtime, and OpenAI usage attributable to the named runs. It does
not require positive experimental results; a pipeline that runs cleanly while
few-shot performance is unchanged or worse is still a successful checkpoint.

Example:
  python3 scripts/smoke_check.py \
    --zero-shot-runs qwen=outputs/smoke_zero_qwen llama=outputs/smoke_zero_llama gpt4o=outputs/smoke_zero_gpt4o \
    --rewrite-runs qwen=outputs/smoke_rewrite_qwen llama=outputs/smoke_rewrite_llama gpt4o=outputs/smoke_rewrite_gpt4o \
    --two-shot-runs qwen=outputs/smoke_twoshot_qwen llama=outputs/smoke_twoshot_llama gpt4o=outputs/smoke_twoshot_gpt4o \
    --out reports/smoke_extension
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import common
import eval_preservation as ep
import response_parsing as rp

BUDGET_LEDGER = Path("outputs/openai_ledger.jsonl")


def parse_spec(text):
    if "=" in text:
        label, path = text.split("=", 1)
        return label, Path(path)
    p = Path(text)
    return p.name, p


def load_run(label, path, phase):
    rows = common.read_jsonl(path / "responses.jsonl")
    failures = common.read_jsonl(path / "failures.jsonl")
    adherence = common.read_jsonl(path / "adherence_evals.jsonl")
    preservation = common.read_jsonl(path / "preservation_evals.jsonl")
    return {"label": label, "path": path, "phase": phase, "rows": rows,
            "failures": failures, "adherence": adherence,
            "preservation": preservation}


def whitespace_mismatch(rec):
    rt = rec.get("reasoning_text")
    if rt is None:
        return False
    return rt not in rp.record_raw_text(rec)


def summarize_run(run):
    rows, failures = run["rows"], run["failures"]
    out = {
        "label": run["label"], "phase": run["phase"], "run_dir": str(run["path"]),
        "responses": len(rows), "failures": len(failures),
        "failure_types": sorted({f.get("error_type", "unknown") for f in failures}),
        "finish_reasons": dict(Counter(r.get("finish_reason") for r in rows)),
        "final_answer_status": dict(Counter(r.get("final_answer_status") for r in rows)),
        "reasoning_parse_status": dict(Counter(r.get("reasoning_parse_status") for r in rows)),
        "hit_output_limit": sum(bool(r.get("hit_output_limit")) for r in rows),
        "max_generated_tokens": max([r.get("generated_tokens") or 0 for r in rows] or [0]),
        "max_prompt_tokens": max([r.get("prompt_tokens") or 0 for r in rows] or [0]),
        "mean_prompt_tokens": (sum(r.get("prompt_tokens") or 0 for r in rows) / len(rows)) if rows else 0,
        "total_runtime_seconds": sum(r.get("elapsed_seconds") or 0 for r in rows),
        "whitespace_mismatches": sum(whitespace_mismatch(r) for r in rows),
        "adherence_records": len(run["adherence"]),
        "preservation_records": len(run["preservation"]),
        "context_limit_errors": sum("context" in (f.get("error", "").lower()) and
                                    "token" in (f.get("error", "").lower())
                                    for f in failures),
    }
    if run["phase"] == "rewrite":
        missing = bad = 0
        for r in rows:
            source, err = ep.load_source_record(r)
            if source is None:
                missing += 1
            else:
                want = (r.get("rewrite") or {}).get("source_response_sha256")
                got = common.sha256_text(rp.record_raw_text(source))
                if want != got:
                    bad += 1
        out["rewrite_source_missing"] = missing
        out["rewrite_source_hash_mismatches"] = bad
    if run["phase"] == "two_shot":
        out["fewshot_ids_missing"] = sum(not (r.get("few_shot") or {}).get("demonstration_ids") for r in rows)
        out["fewshot_response_field_missing"] = sum(not (r.get("few_shot") or {}).get("demonstration_response_field") for r in rows)
    return out


def ledger_cost_for_runs(run_names):
    entries = common.read_jsonl(BUDGET_LEDGER)
    reserves = {e["reservation_id"]: e for e in entries if e.get("type") == "reserve"}
    total = 0.0
    usage = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}
    for e in entries:
        if e.get("type") != "commit":
            continue
        r = reserves.get(e["reservation_id"], {})
        if r.get("run_id") not in run_names:
            continue
        total += e.get("cost_usd", 0.0)
        usage["requests"] += 1
        u = e.get("usage") or {}
        usage["prompt_tokens"] += u.get("prompt_tokens") or 0
        usage["completion_tokens"] += u.get("completion_tokens") or 0
    usage["cost_usd"] = total
    return usage


def render(report):
    lines = ["# Focused rhyme-extension smoke checkpoint", "",
             "This is an implementation validation report, not an experimental-result requirement. A functioning pipeline with null or negative few-shot effects is acceptable.", "",
             "| phase | run | responses | failures | max prompt tok | max output tok | hit cap | whitespace mismatches | adherence evals | preservation evals | runtime min |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in report["runs"]:
        lines.append(
            f"| {s['phase']} | {s['label']} | {s['responses']} | {s['failures']} | "
            f"{s['max_prompt_tokens']} | {s['max_generated_tokens']} | {s['hit_output_limit']} | "
            f"{s['whitespace_mismatches']} | {s['adherence_records']} | {s['preservation_records']} | "
            f"{s['total_runtime_seconds']/60:.1f} |")
    lines += ["", "## Detailed checks", ""]
    for s in report["runs"]:
        lines.append(f"### {s['phase']} / {s['label']}")
        lines.append(f"- finish reasons: `{s['finish_reasons']}`")
        lines.append(f"- final answer statuses: `{s['final_answer_status']}`")
        lines.append(f"- reasoning parse statuses: `{s['reasoning_parse_status']}`")
        lines.append(f"- failure types: `{s['failure_types']}`; context-limit-shaped errors: {s['context_limit_errors']}")
        if s["phase"] == "rewrite":
            lines.append(f"- source links missing: {s['rewrite_source_missing']}; source hash mismatches: {s['rewrite_source_hash_mismatches']}")
        if s["phase"] == "two_shot":
            lines.append(f"- missing demonstration ids: {s['fewshot_ids_missing']}; missing response-field metadata: {s['fewshot_response_field_missing']}")
        lines.append("")
    u = report["openai_usage"]
    lines += ["## OpenAI usage attributed to smoke generation run ids", "",
              f"- requests: {u['requests']}",
              f"- prompt tokens: {u['prompt_tokens']}",
              f"- completion tokens (including billed output tokens): {u['completion_tokens']}",
              f"- committed cost: ${u['cost_usd']:.4f}", "",
              "Judging costs are not included unless a judging run id happens to match a generation run id; inspect the ledger for judge-specific spending.", ""]
    lines += ["## Pass/fail interpretation", "",
              "Implementation red flags are nonzero whitespace mismatches, source-link mismatches, context-limit-shaped errors, absent response records without failure rows, or systematic oversized few-shot prompts. Invalid or incorrect outputs are valid experimental outcomes and must remain preserved.", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zero-shot-runs", nargs="*", default=[])
    ap.add_argument("--rewrite-runs", nargs="*", default=[])
    ap.add_argument("--two-shot-runs", nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    runs = []
    for phase, specs in (("zero", args.zero_shot_runs),
                         ("rewrite", args.rewrite_runs),
                         ("two_shot", args.two_shot_runs)):
        for spec in specs:
            label, path = parse_spec(spec)
            runs.append(load_run(label, path, phase))
    summaries = [summarize_run(r) for r in runs]
    usage = ledger_cost_for_runs({str(r["path"].name) for r in runs})
    report = {"created_at": common.utc_now(), "runs": summaries,
              "openai_usage": usage}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.out.with_suffix(".md").write_text(render(report), encoding="utf-8")
    print(f"wrote {args.out.with_suffix('.json')} and {args.out.with_suffix('.md')}")
    red = sum(s["whitespace_mismatches"] + s.get("rewrite_source_hash_mismatches", 0)
              + s["context_limit_errors"] for s in summaries)
    print(f"implementation red flags: {red}")
    return 0 if red == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
