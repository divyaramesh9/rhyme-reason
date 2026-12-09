#!/usr/bin/env python3
"""Build and validate the shared two-shot demonstration bank.

The workflow is deliberately bounded: one zero-shot prose response and at
most one post-hoc rhyme rewrite per candidate in the prebuilt demonstration
manifest. This script does not generate anything. It joins completed GPT-4o
candidate runs with answer scores, rhyme adherence, rewrite preservation,
and the user's manual review, then writes a versioned bank containing only
model-visible demonstration inputs plus the exact saved assistant responses.

Typical workflow:
  python3 scripts/demo_bank.py prepare-review \
    --prose-run-dir outputs/demo_gpt4o_prose \
    --rewrite-run-dir outputs/demo_gpt4o_rhyme_rewrite \
    --out-dir reviews/demo_bank
  # fill reviews/demo_bank/review.csv after reading files/*.txt
  python3 scripts/demo_bank.py build \
    --prose-run-dir outputs/demo_gpt4o_prose \
    --rewrite-run-dir outputs/demo_gpt4o_rhyme_rewrite \
    --review-csv reviews/demo_bank/review.csv \
    --out data/manifests/final_demo_bank.v1.json
  python3 scripts/demo_bank.py validate --bank data/manifests/final_demo_bank.v1.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import common
import response_parsing as rp
import run_generation as rg
import score_answers as sa

REPO_ROOT = Path(__file__).resolve().parent.parent
BANK_VERSION = "final_demo_bank.v1"
APPROVED_VALUES = {"1", "true", "yes", "y", "approved"}


def manifest_path_for_run(run_dir: Path) -> Path:
    cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    path = Path(cfg["compatibility"]["manifest_path"])
    return path if path.is_absolute() else REPO_ROOT / path


def input_records_for_run(run_dir: Path) -> dict[str, dict]:
    manifest_path = manifest_path_for_run(run_dir)
    recs = rg.load_manifest_examples(manifest_path, None)
    return {r["example_id"]: r for r in recs}


def responses_by_key(run_dir: Path) -> dict[tuple[str, str], dict]:
    return {(r["example_id"], r["condition"]): r
            for r in common.read_jsonl(run_dir / "responses.jsonl")}


def score_map(run_dir: Path) -> dict[tuple[str, str], dict]:
    report = sa.score_run(run_dir)
    return {(r["example_id"], r["condition"]): r
            for r in report["per_response"]}


def best_adherence(run_dir: Path, example_id: str) -> tuple[str, str]:
    """Best available adherence verdict for one rewrite response.

    A resolved judge verdict outranks the heuristic record. Otherwise the
    heuristic verdict is reported with its routing status; unresolved paid
    judging remains explicit rather than becoming pass/fail.
    """
    evals = [e for e in common.read_jsonl(run_dir / "adherence_evals.jsonl")
             if e.get("example_id") == example_id
             and e.get("condition") == "rhyme_scheme"]
    resolved = [e for e in evals if e.get("source") == "llm_judge"
                and e.get("processing_status") == "resolved"]
    if resolved:
        e = resolved[-1]
        return e["verdict"], "llm_judge"
    heur = [e for e in evals if e.get("source") == "heuristic"]
    if heur:
        e = heur[-1]
        pending = "judge_unresolved" if e.get("needs_judge") else "heuristic_final"
        return e["verdict"], pending
    return "not_evaluated", "missing"


def best_preservation(run_dir: Path, example_id: str) -> tuple[str, str]:
    evals = [e for e in common.read_jsonl(run_dir / "preservation_evals.jsonl")
             if e.get("example_id") == example_id]
    resolved = [e for e in evals if e.get("processing_status") == "resolved"]
    if resolved:
        e = resolved[-1]
        return e["verdict"], "llm_judge"
    if evals:
        e = evals[-1]
        return e.get("verdict", "uncertain"), e.get("processing_status", "unknown")
    return "not_evaluated", "missing"


def candidate_rows(prose_run_dir: Path, rewrite_run_dir: Path) -> list[dict]:
    inputs = input_records_for_run(prose_run_dir)
    prose = responses_by_key(prose_run_dir)
    rewrites = responses_by_key(rewrite_run_dir)
    prose_scores = score_map(prose_run_dir)
    rewrite_scores = score_map(rewrite_run_dir)
    manifest = json.loads(manifest_path_for_run(prose_run_dir).read_text(
        encoding="utf-8"))
    rows = []
    for dataset, pool in manifest["pools"].items():
        for order, eid in enumerate(pool["example_ids"], 1):
            p = prose.get((eid, "prose_reasoning"))
            r = rewrites.get((eid, "rhyme_scheme"))
            ps = prose_scores.get((eid, "prose_reasoning"), {})
            rs = rewrite_scores.get((eid, "rhyme_scheme"), {})
            adherence, adherence_status = best_adherence(rewrite_run_dir, eid)
            preservation, preservation_status = best_preservation(
                rewrite_run_dir, eid)
            rows.append({
                "dataset": dataset,
                "example_id": eid,
                "candidate_order": order,
                "prose_present": bool(p),
                "rewrite_present": bool(r),
                "prose_correct": bool(ps.get("correct")),
                "rewrite_correct": bool(rs.get("correct")),
                "rewrite_parse_status": rs.get("parse_status", ""),
                "rewrite_adherence": adherence,
                "rewrite_adherence_status": adherence_status,
                "preservation": preservation,
                "preservation_status": preservation_status,
                "input_present": eid in inputs,
            })
    return rows


def automated_ok(row: dict) -> bool:
    return bool(
        row["prose_present"] and row["rewrite_present"]
        and row["input_present"]
        and row["prose_correct"] and row["rewrite_correct"]
        and row["rewrite_parse_status"] == "parsed"
        and row["rewrite_adherence"] == "pass"
        and row["preservation"] == "preserved")


def write_review_files(rows: list[dict], prose_run_dir: Path,
                       rewrite_run_dir: Path, out_dir: Path) -> None:
    files_dir = out_dir / "files"
    files_dir.mkdir(parents=True, exist_ok=True)
    prose = responses_by_key(prose_run_dir)
    rewrites = responses_by_key(rewrite_run_dir)
    inputs = input_records_for_run(prose_run_dir)
    for row in rows:
        eid = row["example_id"]
        p = prose.get((eid, "prose_reasoning"))
        r = rewrites.get((eid, "rhyme_scheme"))
        inp = inputs.get(eid, {})
        input_lines = [inp.get("question", "<missing question>")]
        if inp.get("context"):
            input_lines.insert(0, "Context:\n" + inp["context"])
        if inp.get("options"):
            input_lines.append("Options:")
            input_lines.extend(f"{k}. {v}" for k, v in inp["options"].items())
        text = [
            f"example_id: {eid}",
            f"dataset: {row['dataset']}",
            "",
            "=== MODEL-VISIBLE PROBLEM INPUT (no gold answer) ===",
            "\n".join(input_lines),
            "",
            "=== ZERO-SHOT PROSE RESPONSE (verbatim) ===",
            rp.record_raw_text(p) if p else "<missing>",
            "",
            "=== POST-HOC RHYME REWRITE (verbatim) ===",
            rp.record_raw_text(r) if r else "<missing>",
            "",
            "Review for substantive reasoning preservation, rhyme quality, "
            "and suitability as a demonstration. Automated correctness/"
            "adherence/preservation columns are in review.csv, but manual "
            "approval is your decision.",
        ]
        (files_dir / f"{common.safe_tag(eid)}.txt").write_text(
            "\n".join(text), encoding="utf-8")


def cmd_prepare_review(args) -> int:
    rows = candidate_rows(args.prose_run_dir, args.rewrite_run_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_review_files(rows, args.prose_run_dir, args.rewrite_run_dir,
                       args.out_dir)
    path = args.out_dir / "review.csv"
    fields = ["dataset", "example_id", "candidate_order", "prose_correct",
              "rewrite_correct", "rewrite_parse_status", "rewrite_adherence",
              "rewrite_adherence_status", "preservation", "preservation_status",
              "automated_checks_pass", "manual_approved", "manual_notes"]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({
                **{k: row.get(k) for k in fields if k in row},
                "automated_checks_pass": automated_ok(row),
                "manual_approved": "",
                "manual_notes": "",
            })
    print(f"wrote {path} and per-candidate files in {args.out_dir / 'files'}")
    print(f"candidates: {len(rows)}; automated checks pass: "
          f"{sum(automated_ok(r) for r in rows)}")
    print("Fill manual_approved for exactly 2 GSM8K and 2 LogiQA candidates. "
          "Do not approve a row whose automated checks fail without recording "
          "a explicit methodological reason.")
    return 0


def load_review(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as f:
        return {r["example_id"]: r for r in csv.DictReader(f)}


def bank_input_record(rec: dict) -> dict:
    """Keep only model-visible input fields in the bank."""
    return {
        "example_id": rec["example_id"],
        "dataset": rec["dataset"],
        "split": rec["split"],
        "question": rec["question"],
        "context": rec.get("context"),
        "options": rec.get("options"),
    }


def cmd_build(args) -> int:
    rows = candidate_rows(args.prose_run_dir, args.rewrite_run_dir)
    by_id = {r["example_id"]: r for r in rows}
    review = load_review(args.review_csv)
    inputs = input_records_for_run(args.prose_run_dir)
    prose = responses_by_key(args.prose_run_dir)
    rewrites = responses_by_key(args.rewrite_run_dir)
    selected = [r for r in rows
                if (review.get(r["example_id"], {}).get("manual_approved")
                    or "").strip().lower() in APPROVED_VALUES]
    problems = []
    for dataset in sorted({r["dataset"] for r in rows}):
        ds = [r for r in selected if r["dataset"] == dataset]
        if len(ds) != 2:
            problems.append(f"{dataset}: exactly 2 approved demonstrations "
                            f"required, found {len(ds)}")
    for row in selected:
        eid = row["example_id"]
        if not automated_ok(row):
            problems.append(f"{eid}: automated correctness/adherence/"
                            "preservation/input checks do not all pass")
        if eid not in inputs:
            problems.append(f"{eid}: input record missing")
    if problems:
        print("cannot build demonstration bank:\n- " + "\n- ".join(problems),
              file=sys.stderr)
        return 1

    datasets = {}
    for dataset in sorted({r["dataset"] for r in rows}):
        ds = sorted([r for r in selected if r["dataset"] == dataset],
                    key=lambda r: r["candidate_order"])
        examples = []
        for order, row in enumerate(ds, 1):
            eid = row["example_id"]
            p = prose[(eid, "prose_reasoning")]
            r = rewrites[(eid, "rhyme_scheme")]
            examples.append({
                "example_id": eid,
                "order": order,
                "input": bank_input_record(inputs[eid]),
                "prose_response": rp.record_raw_text(p),
                "rhyme_response": rp.record_raw_text(r),
                "provenance": {
                    "generator": "gpt-4o-2024-08-06",
                    "prose_run_id": p.get("run_id"),
                    "rewrite_run_id": r.get("run_id"),
                    "prose_response_sha256": common.sha256_text(rp.record_raw_text(p)),
                    "rhyme_response_sha256": common.sha256_text(rp.record_raw_text(r)),
                    "rewrite_source_response_sha256":
                        (r.get("rewrite") or {}).get("source_response_sha256"),
                },
                "validation": {
                    "prose_correct": True,
                    "rewrite_correct": True,
                    "rewrite_adherence": row["rewrite_adherence"],
                    "rewrite_adherence_status": row["rewrite_adherence_status"],
                    "preservation": row["preservation"],
                    "preservation_status": row["preservation_status"],
                },
                "manual_review": {
                    "approved": True,
                    "review_csv": str(args.review_csv),
                    "notes": review.get(eid, {}).get("manual_notes", ""),
                },
            })
        datasets[dataset] = {"examples": examples}

    bank = {
        "bank_version": BANK_VERSION,
        "created_at": common.utc_now(),
        "description": "Two manually reviewed demonstrations per dataset for "
                       "matched two-shot rhyme and prose generation. Inputs "
                       "are model-visible only; no gold fields are stored.",
        "candidate_generation_bound": {
            "candidates_per_dataset": 15,
            "max_prose_generations_per_candidate": 1,
            "max_rhyme_rewrites_per_candidate": 1,
            "note": "No iterative regeneration is part of this bank-building design.",
        },
        "datasets": datasets,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(bank, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    print(f"wrote {args.out}")
    print(f"sha256 {common.sha256_file(args.out)}")
    return 0


def cmd_validate(args) -> int:
    bank = json.loads(args.bank.read_text(encoding="utf-8"))
    problems = rg.validate_demo_bank(bank)
    if problems:
        print("invalid demonstration bank:\n- " + "\n- ".join(problems),
              file=sys.stderr)
        return 1
    print(f"demonstration bank OK: {args.bank}")
    print(f"sha256 {common.sha256_file(args.bank)}")
    for dataset, payload in sorted(bank["datasets"].items()):
        ids = [e["example_id"] for e in payload["examples"]]
        print(f"  {dataset}: {ids}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def pair_args(p):
        p.add_argument("--prose-run-dir", type=Path, required=True)
        p.add_argument("--rewrite-run-dir", type=Path, required=True)

    pr = sub.add_parser("prepare-review", help="write manual-review CSV/files")
    pair_args(pr)
    pr.add_argument("--out-dir", type=Path, required=True)
    pr.set_defaults(fn=cmd_prepare_review)

    b = sub.add_parser("build", help="build validated bank from approved rows")
    pair_args(b)
    b.add_argument("--review-csv", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.set_defaults(fn=cmd_build)

    v = sub.add_parser("validate", help="validate an existing bank")
    v.add_argument("--bank", type=Path, required=True)
    v.set_defaults(fn=cmd_validate)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
