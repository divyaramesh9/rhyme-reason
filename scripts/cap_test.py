#!/usr/bin/env python3
"""Prepare and summarize development-only output-cap comparisons.

``build`` derives small manifests from the saved Llama dev-pilot
truncations. The manifests contain only development-split question IDs;
they contain no answers or question text. ``summarize`` is a read-only
comparison of already-generated run directories at different requested
output caps.

Usage:
    python3 scripts/cap_test.py build \
        --source-run outputs/dev_pilot_llama \
        --source-manifest data/manifests/dev_pilot.json

    python3 scripts/cap_test.py summarize \
        --manifests data/manifests/dev_cap_alliteration.json \
            data/manifests/dev_cap_epistrophe.json \
        --run-dirs outputs/dev_pilot_qwen outputs/dev_pilot_llama \
            outputs/dev_pilot_gpt4o <new 2048 run dirs...> \
        --out reports/cap_test_summary
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import common
import response_parsing as rp

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_DIR = REPO_ROOT / "data" / "manifests"


def _display(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


# --------------------------------------------------------------------------
# Build cap-test manifests from observed development truncations
# --------------------------------------------------------------------------

def truncation_cases(source_run: Path) -> list[dict]:
    scores_path = source_run / "scores.json"
    if not scores_path.exists():
        raise FileNotFoundError(f"{scores_path} not found")
    scores = json.loads(scores_path.read_text(encoding="utf-8"))
    return [r for r in scores.get("per_response", [])
            if r.get("hit_output_limit")]


def build_manifests(source_run: Path, source_manifest: Path,
                    out_dir: Path) -> list[Path]:
    """Write one compatible manifest per condition that hit the cap.

    Generation manifests are question lists, not question/condition pair
    lists. Splitting by condition therefore avoids unintended cross-products:
    each manifest is run with exactly its recorded condition.
    """
    cases = truncation_cases(source_run)
    if not cases:
        raise ValueError(f"no hit_output_limit cases in {source_run}")
    source = json.loads(source_manifest.read_text(encoding="utf-8"))
    source_ids = {
        eid for pool in source["pools"].values()
        for eid in pool["example_ids"]
    }
    by_condition = sorted({r["condition"] for r in cases})
    written = []
    for condition in by_condition:
        cond_cases = [r for r in cases if r["condition"] == condition]
        wanted = {r["example_id"] for r in cond_cases}
        missing = wanted - source_ids
        if missing:
            raise ValueError(
                f"{sorted(missing)} from truncation cases not found in "
                f"{source_manifest}")
        pools = {}
        for dataset, pool in source["pools"].items():
            # Preserve the source manifest's matched question order.
            ids = [eid for eid in pool["example_ids"] if eid in wanted]
            if ids:
                pools[dataset] = {
                    "split": pool["split"],
                    "example_ids": ids,
                    "selected_count": len(ids),
                    "source_pool": dataset,
                }
        if not pools:
            raise ValueError(f"no source questions found for {condition}")
        manifest = {
            "name": f"dev_cap_{condition}",
            "stage": "development",
            "purpose": (
                "Development-only output-cap comparison. Contains the "
                "questions associated with observed Llama 1,024-token "
                "truncations for this condition, plus no test-split items. "
                "Run with exactly the condition named in 'conditions' so "
                "new 2,048-token outputs can be compared with the saved "
                "1,024-token dev-pilot outputs."),
            "selection_rule": (
                "Deterministic extraction: every hit_output_limit case in "
                "the source run's scores.json for this condition; source "
                "manifest order preserved within each dataset."),
            "source_run": str(source_run),
            "source_manifest": str(source_manifest),
            "conditions": [condition],
            "pools": pools,
            "problems": [],
        }
        out = out_dir / f"dev_cap_{condition}.json"
        out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False)
                       + "\n", encoding="utf-8")
        written.append(out)
    return written


def cmd_build(args) -> int:
    try:
        written = build_manifests(args.source_run, args.source_manifest,
                                  args.out_dir)
    except (FileNotFoundError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for path in written:
        m = json.loads(path.read_text(encoding="utf-8"))
        n = sum(len(p["example_ids"]) for p in m["pools"].values())
        print(f"wrote {_display(path)}: {n} development questions, "
              f"condition {m['conditions'][0]}")
    print("these manifests are inputs for NEW output directories; do not "
          "resume the original 1,024-token dev-pilot directories")
    return 0


# --------------------------------------------------------------------------
# Summarize cap-comparison runs
# --------------------------------------------------------------------------

def manifest_pairs(paths: list[Path] | None) -> set[tuple[str, str]] | None:
    if not paths:
        return None
    pairs = set()
    for path in paths:
        m = json.loads(path.read_text(encoding="utf-8"))
        conds = m.get("conditions") or []
        for pool in m.get("pools", {}).values():
            for eid in pool.get("example_ids", []):
                for cond in conds:
                    pairs.add((eid, cond))
    return pairs


def _run_meta(run_dir: Path) -> dict:
    cfg = json.loads((run_dir / "run_config.json").read_text(
        encoding="utf-8"))
    return cfg.get("compatibility", {})


def _model_label(rec: dict, compat: dict) -> str:
    model = rec.get("model") or {}
    repo = model.get("repo") or compat.get("model_repo") or "unknown"
    rev = model.get("revision") or compat.get("model_revision") or ""
    return f"{repo}@{rev[:12]}" if rev else repo


def _context_error(text: str) -> bool:
    low = text.lower()
    return "context" in low and any(
        w in low for w in ("length", "limit", "window", "token"))


def response_row(run_dir: Path, rec: dict, compat: dict) -> dict:
    cap = rec.get("requested_max_new_tokens")
    if cap is None:
        cap = compat.get("max_new_tokens")
    return {
        "run_id": rec.get("run_id") or run_dir.name,
        "run_dir": str(run_dir),
        "model": _model_label(rec, compat),
        "backend": (rec.get("model") or {}).get("backend") or compat.get(
            "backend"),
        "dataset": rec["dataset"],
        "example_id": rec["example_id"],
        "condition": rec["condition"],
        "requested_output_cap": cap,
        "prompt_tokens": rec.get("prompt_tokens"),
        "generated_tokens": rec.get("generated_tokens"),
        "elapsed_seconds": rec.get("elapsed_seconds"),
        "prompt_tps": rec.get("prompt_tps"),
        "generation_tps": rec.get("generation_tps"),
        "finish_reason": rec.get("finish_reason"),
        "hit_output_limit": rec.get("hit_output_limit"),
        "final_answer_parsed": rec.get("final_answer_status") == "ok",
        "final_answer_status": rec.get("final_answer_status"),
        "reasoning_parse_status": rec.get("reasoning_parse_status"),
        "context_limit_issue": False,
        "error": None,
    }


def failure_row(run_dir: Path, rec: dict, compat: dict) -> dict:
    err = rec.get("error") or ""
    return {
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "model": _model_label(rec, compat),
        "backend": compat.get("backend"),
        "dataset": rec["dataset"],
        "example_id": rec["example_id"],
        "condition": rec["condition"],
        "requested_output_cap": compat.get("max_new_tokens"),
        "prompt_tokens": None,
        "generated_tokens": None,
        "elapsed_seconds": None,
        "prompt_tps": None,
        "generation_tps": None,
        "finish_reason": "generation_failure",
        "hit_output_limit": None,
        "final_answer_parsed": False,
        "final_answer_status": "missing",
        "reasoning_parse_status": None,
        "context_limit_issue": _context_error(err),
        "error": err,
    }


def collect_rows(run_dirs: list[Path],
                 pairs: set[tuple[str, str]] | None) -> list[dict]:
    rows = []
    for run_dir in run_dirs:
        compat = _run_meta(run_dir)
        for rec in common.read_jsonl(run_dir / "responses.jsonl"):
            if pairs is not None and (
                    rec["example_id"], rec["condition"]) not in pairs:
                continue
            rows.append(response_row(run_dir, rec, compat))
        for rec in common.read_jsonl(run_dir / "failures.jsonl"):
            if pairs is not None and (
                    rec["example_id"], rec["condition"]) not in pairs:
                continue
            rows.append(failure_row(run_dir, rec, compat))
    return rows


def compare_caps(rows: list[dict]) -> list[dict]:
    """Pivot rows sharing model/question/condition across requested caps."""
    grouped = defaultdict(dict)
    for row in rows:
        key = (row["model"], row["dataset"], row["example_id"],
               row["condition"])
        grouped[key][row["requested_output_cap"]] = row
    comparisons = []
    for (model, dataset, eid, cond), by_cap in sorted(grouped.items()):
        caps = sorted(c for c in by_cap if c is not None)
        comparisons.append({
            "model": model,
            "dataset": dataset,
            "example_id": eid,
            "condition": cond,
            "caps": caps,
            "by_cap": {str(c): by_cap[c] for c in caps},
            "truncated_by_cap": {
                str(c): bool(by_cap[c].get("hit_output_limit"))
                for c in caps},
            "parsed_by_cap": {
                str(c): bool(by_cap[c].get("final_answer_parsed"))
                for c in caps},
            "tokens_by_cap": {
                str(c): by_cap[c].get("generated_tokens")
                for c in caps},
            "runtime_by_cap": {
                str(c): by_cap[c].get("elapsed_seconds")
                for c in caps},
        })
    return comparisons


def _cap_cell(row: dict | None) -> str:
    if row is None:
        return "—"
    return (f"{row.get('generated_tokens')} tok / "
            f"{row.get('finish_reason')} / "
            f"{'parsed' if row.get('final_answer_parsed') else 'no final'}")


def render_markdown(rows: list[dict], comparisons: list[dict]) -> str:
    lines = [
        "# Output-cap comparison summary",
        "",
        "Read-only summary of saved development runs. Caps below are the "
        "requested maximum new/output tokens recorded in each run; actual "
        "generated tokens and provider finish reasons are separate.",
        "",
        "## Run rows",
        "",
        "| run | model | example | condition | cap | prompt tok | output tok | finish | final parsed | runtime s |",
        "|---|---|---|---|---:|---:|---:|---|---|---:|",
    ]
    for r in sorted(rows, key=lambda x: (
            x["run_id"], x["dataset"], x["example_id"], x["condition"])):
        lines.append(
            f"| {r['run_id']} | {r['model']} | {r['example_id']} | "
            f"{r['condition']} | {r['requested_output_cap']} | "
            f"{r['prompt_tokens']} | {r['generated_tokens']} | "
            f"{r['finish_reason']} | {r['final_answer_parsed']} | "
            f"{r['elapsed_seconds']} |")
    lines += ["", "## Paired cap comparisons", "",
              "| model | example | condition | caps compared | outcome by cap |",
              "|---|---|---|---|---|"]
    for c in comparisons:
        cells = []
        for cap in c["caps"]:
            cells.append(f"**{cap}**: "
                         + _cap_cell(c["by_cap"][str(cap)]))
        lines.append(
            f"| {c['model']} | {c['example_id']} | {c['condition']} | "
            f"{', '.join(map(str, c['caps']))} | "
            + "<br>".join(cells) + " |")
    context_errors = [r for r in rows if r["context_limit_issue"]]
    failures = [r for r in rows if r["finish_reason"] == "generation_failure"]
    lines += [
        "",
        f"Generation failure rows: {len(failures)}; context-limit-shaped "
        f"errors: {len(context_errors)}.",
        "",
    ]
    return "\n".join(lines)


def cmd_summarize(args) -> int:
    pairs = manifest_pairs(args.manifests)
    rows = collect_rows(args.run_dirs, pairs)
    comparisons = compare_caps(rows)
    report = {
        "generated_at": common.utc_now(),
        "scope": "development cap comparison only; no test-split items",
        "manifests": [str(p) for p in args.manifests or []],
        "run_dirs": [str(p) for p in args.run_dirs],
        "row_count": len(rows),
        "context_limit_errors": sum(bool(r["context_limit_issue"])
                                    for r in rows),
        "rows": rows,
        "comparisons": comparisons,
    }
    json_out = args.out.with_suffix(".json")
    md_out = args.out.with_suffix(".md")
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False)
                        + "\n", encoding="utf-8")
    md_out.write_text(render_markdown(rows, comparisons), encoding="utf-8")
    caps = sorted({r["requested_output_cap"] for r in rows
                   if r["requested_output_cap"] is not None})
    trunc = sum(bool(r["hit_output_limit"]) for r in rows)
    parsed = sum(bool(r["final_answer_parsed"]) for r in rows)
    print(f"summarized {len(rows)} row(s); caps {caps}; "
          f"{trunc} hit-limit row(s); {parsed} row(s) with parsed final")
    print(f"wrote {json_out} and {md_out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build")
    b.add_argument("--source-run", type=Path,
                   default=REPO_ROOT / "outputs" / "dev_pilot_llama")
    b.add_argument("--source-manifest", type=Path,
                   default=MANIFEST_DIR / "dev_pilot.json")
    b.add_argument("--out-dir", type=Path, default=MANIFEST_DIR)
    b.set_defaults(fn=cmd_build)

    s = sub.add_parser("summarize")
    s.add_argument("--manifests", type=Path, nargs="*", default=None)
    s.add_argument("--run-dirs", type=Path, nargs="+", required=True)
    s.add_argument("--out", type=Path, required=True)
    s.set_defaults(fn=cmd_summarize)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
