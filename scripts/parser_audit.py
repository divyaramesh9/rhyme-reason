#!/usr/bin/env python3
"""Audit answer parsing on saved runs without changing scores.

This is a diagnostic reader, not a scorer rewrite: it joins immutable
``responses.jsonl`` records with the already-written ``scores.json`` and
classifies every non-parsed final answer as truncation, a model format
violation, an ambiguous/malformed final, or a validly parsed incorrect
answer. It also re-runs the pure parser in memory and verifies that the
stored whitespace-preserving reasoning slice still matches the raw response.

Usage:
    python3 scripts/parser_audit.py \
        --run-dirs outputs/dev_pilot_qwen outputs/dev_pilot_llama \
            outputs/dev_pilot_gpt4o \
        --out reports/parser_audit
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import common
import prompt_lib
import response_parsing as rp

PARSE_STATUSES = ("parsed", "missing", "malformed", "ambiguous", "no_gold")


def classify(rec: dict, scored: dict) -> str:
    """Methodological classification of one scored response.

    The important distinction is *why* no answer was scored: hitting the
    generation cap is not a parser bug; stopping normally without the exact
    required marker is a model format violation; a marker with unusable or
    conflicting content is a malformed/ambiguous final. None of these is
    silently repaired.
    """
    parse_status = scored.get("parse_status")
    if parse_status == "parsed":
        return "valid_correct" if scored.get("correct") else "valid_incorrect"
    if parse_status == "ambiguous":
        return "ambiguous_conflicting_final_markers"
    if parse_status == "malformed":
        return "malformed_final_answer_payload"
    if parse_status == "missing":
        if rec.get("hit_output_limit") or rec.get("finish_reason") == "length":
            return "truncated_before_final_answer"
        return "model_missing_required_final_answer_marker"
    return f"other_{parse_status}"


def audit_run(run_dir: Path) -> dict:
    responses = common.read_jsonl(run_dir / "responses.jsonl")
    scores_path = run_dir / "scores.json"
    if not scores_path.exists():
        raise FileNotFoundError(
            f"{scores_path} not found; run score_answers.py first")
    scores = json.loads(scores_path.read_text(encoding="utf-8"))
    scored = {
        (r["example_id"], r["condition"]): r
        for r in scores.get("per_response", [])
    }

    rows = []
    whitespace_mismatches = []
    missing_reasoning_field = []
    answer_only_contract_violations = []
    for rec in responses:
        key = (rec["example_id"], rec["condition"])
        sc = scored.get(key, {"parse_status": "no_gold", "correct": False})
        cls = classify(rec, sc)
        rows.append({
            "example_id": rec["example_id"],
            "dataset": rec["dataset"],
            "condition": rec["condition"],
            "classification": cls,
            "parse_status": sc.get("parse_status"),
            "correct": sc.get("correct"),
            "normalized_prediction": sc.get("normalized_prediction"),
            "finish_reason": rec.get("finish_reason"),
            "hit_output_limit": rec.get("hit_output_limit"),
            "generated_tokens": rec.get("generated_tokens"),
            "requested_max_new_tokens": rec.get("requested_max_new_tokens"),
            "reasoning_parse_status": rec.get("reasoning_parse_status"),
            "final_answer_status": rec.get("final_answer_status"),
            "raw_sha256": common.sha256_text(rp.record_raw_text(rec)),
        })

        raw = rp.record_raw_text(rec)
        expects = prompt_lib.expects_reasoning(rec["condition"])
        reparsed = rp.extract_reasoning_fields(raw, expects)
        if "reasoning_text" not in rec:
            missing_reasoning_field.append(key)
        elif rec.get("reasoning_text") != reparsed.get("reasoning_text"):
            whitespace_mismatches.append(key)
        if rec["condition"] == "answer_only" and rec.get(
                "reasoning_parse_status") != rp.STATUS_NOT_APPLICABLE:
            answer_only_contract_violations.append(key)

    parse_counts = Counter(r["parse_status"] for r in rows)
    class_counts = Counter(r["classification"] for r in rows)
    answer_only = [r for r in rows if r["condition"] == "answer_only"]
    answer_only_gsm8k = [r for r in answer_only if r["dataset"] == "gsm8k"]

    return {
        "run_dir": str(run_dir),
        "responses": len(rows),
        "parse_status_counts": {s: parse_counts.get(s, 0)
                                for s in PARSE_STATUSES},
        "classification_counts": dict(sorted(class_counts.items())),
        "hit_output_limit": sum(bool(r["hit_output_limit"]) for r in rows),
        "nonparsed_cases": [r for r in rows if r["parse_status"] != "parsed"],
        "answer_only": {
            "responses": len(answer_only),
            "gsm8k_valid_correct": sum(
                r["classification"] == "valid_correct"
                for r in answer_only_gsm8k),
            "gsm8k_valid_incorrect": sum(
                r["classification"] == "valid_incorrect"
                for r in answer_only_gsm8k),
            "gsm8k_nonparsed": sum(
                r["parse_status"] != "parsed" for r in answer_only_gsm8k),
            "reasoning_contract_violations":
                answer_only_contract_violations,
        },
        "whitespace_preservation": {
            "checked": len(rows) - len(missing_reasoning_field),
            "mismatches": whitespace_mismatches,
            "missing_reasoning_field": missing_reasoning_field,
        },
        "per_response": rows,
    }


def render_markdown(report: dict) -> str:
    lines = [
        "# Answer-parser audit",
        "",
        "This audit re-reads saved dev-pilot responses and scores. It does "
        "not modify raw responses or overwrite score files.",
        "",
        "Policy checks represented here: only line-anchored uppercase "
        "`FINAL_ANSWER:` markers count; numbers/options inside reasoning "
        "are ignored; missing, malformed, or conflicting finals remain "
        "explicit failures; answer-only responses do not require a "
        "`REASONING:` section.",
        "",
    ]
    for run in report["runs"]:
        lines += [
            f"## {run['run_dir']}",
            "",
            f"- responses: {run['responses']}",
            f"- parse statuses: {run['parse_status_counts']}",
            f"- classifications: {run['classification_counts']}",
            f"- hit output limit: {run['hit_output_limit']}",
            "- whitespace preservation: "
            f"{len(run['whitespace_preservation']['mismatches'])} mismatches "
            f"across {run['whitespace_preservation']['checked']} checked",
            "- answer-only GSM8K: "
            f"{run['answer_only']['gsm8k_valid_correct']} correct, "
            f"{run['answer_only']['gsm8k_valid_incorrect']} validly parsed "
            "but incorrect, "
            f"{run['answer_only']['gsm8k_nonparsed']} nonparsed",
            "",
        ]
        if run["nonparsed_cases"]:
            lines += [
                "| example | condition | classification | finish | tokens |",
                "|---|---|---|---|---|",
            ]
            for r in run["nonparsed_cases"]:
                lines.append(
                    f"| {r['example_id']} | {r['condition']} | "
                    f"{r['classification']} | {r['finish_reason']} | "
                    f"{r['generated_tokens']} |")
            lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True,
                    help="output prefix; writes <out>.json and <out>.md")
    args = ap.parse_args()

    try:
        runs = [audit_run(p) for p in args.run_dirs]
    except (FileNotFoundError, KeyError, json.JSONDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    report = {
        "generated_at": common.utc_now(),
        "scope": "read-only parser audit over saved development runs",
        "runs": runs,
    }
    json_out = args.out.with_suffix(".json")
    md_out = args.out.with_suffix(".md")
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False)
                        + "\n", encoding="utf-8")
    md_out.write_text(render_markdown(report), encoding="utf-8")
    total_nonparsed = sum(len(r["nonparsed_cases"]) for r in runs)
    total_ws = sum(len(r["whitespace_preservation"]["mismatches"])
                   for r in runs)
    print(f"audited {sum(r['responses'] for r in runs)} responses; "
          f"{total_nonparsed} nonparsed, {total_ws} whitespace mismatches")
    print(f"wrote {json_out} and {md_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
