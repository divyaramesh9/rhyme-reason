#!/usr/bin/env python3
"""Blinded fresh human-audit workflow for the pilot evaluator.

prepare   -- draw a seeded random subset of pilot responses: one
             response per (model x dataset x device) cell (30 cells at
             the current 3 x 2 x 5 configuration). IDs are selected and
             recorded BEFORE any automatic verdict is consulted; the
             review files contain the device rule and the unaltered raw
             response only -- never the automatic verdict or answer
             correctness.
import    -- merge your labels into the runs' adherence_evals.jsonl as
             source "human_audit" (human labels are never altered; the
             CSV is re-validated on every import).
decide    -- record your per-device acceptance decision for the
             automated evaluator (accepted | provisional | rejected).
summary   -- compare imported audit labels with automated verdicts on
             the sampled IDs only.

The audit subset is deliberately small (one per cell). A
disagreement-enriched review is a separate workflow -- it cannot
estimate overall agreement and is never pooled into audit stats.

Usage:
    python3 scripts/audit_pack.py prepare \
        --run-dirs outputs/dev_pilot_qwen outputs/dev_pilot_llama \
            outputs/dev_pilot_gpt4o --out-dir reviews/pilot_audit
    python3 scripts/audit_pack.py import --csv reviews/pilot_audit/audit.csv
    python3 scripts/audit_pack.py summary --out-dir reviews/pilot_audit
    python3 scripts/audit_pack.py decide --out-dir reviews/pilot_audit \
        --device meter --decision provisional --note "..."
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import adherence as ad
import common
import eval_adherence as ea
import prepare_review as pr
import prompt_lib
import response_parsing as rp
import study_defs

REPO_ROOT = Path(__file__).resolve().parent.parent
EVALS_FILE = ea.EVALS_FILE

CSV_FIELDS = ["audit_id", "dataset", "example_id", "condition",
              "device_rule_sha256", "response_file",
              "adherence_label", "notes"]


def _cells(run_dirs: list[Path]):
    """(model_repo, dataset, device) -> [(response_id, rec, meta)]."""
    cells: dict[tuple, list] = {}
    for run_dir in run_dirs:
        for rid, rec, meta in ea.iter_evaluatable(run_dir):
            model = (rec.get("model") or meta["fallback_model"])
            key = (model.get("repo"), rec["dataset"], rec["condition"])
            cells.setdefault(key, []).append((rid, rec, meta, run_dir))
    return cells


def cmd_prepare(args) -> int:
    cells = _cells(args.run_dirs)
    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # blinding.json is the UNBLINDING KEY: it links each audit_id back to
    # its response_id/run/model. Do NOT open it while annotating.
    blinding = {
        "WARNING": ("UNBLINDING KEY -- do not open while annotating. "
                    "IDs were selected before automatic verdicts were "
                    "consulted; review files and audit.csv contain no "
                    "model identity, automatic verdict, or correctness."),
        "seed": args.seed,
        "sample_per_cell": 1,
        "cells": {},
        "audit_ids": {},
    }
    rows = []
    audit_n = 0
    for (repo, dataset, device), cands in sorted(cells.items()):
        cands = sorted(cands, key=lambda c: c[0])
        rid, rec, meta, run_dir = rng.choice(cands)
        model = rec.get("model") or meta["fallback_model"]
        rule_sha = ad.rule_sha256(rec["condition"])
        rule = (ad.PROMPTS_DIR / f"{rec['condition']}.txt").read_text(
            encoding="utf-8")
        raw = rp.record_raw_text(rec)
        audit_n += 1
        audit_id = f"audit-{audit_n:03d}"
        dest = (args.out_dir / "files" / dataset / device
                / f"{audit_id}.audit.txt")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("\n".join([
            "BLINDED AUDIT -- judge ONLY adherence to the device rule.",
            "No model identity, automatic judgment, or correctness "
            "result is shown.",
            "",
            f"audit_id: {audit_id}",
            f"dataset: {dataset}  example_id: {rec['example_id']}  "
            f"condition: {device}",
            "",
            "=== DEVICE INSTRUCTIONS (verbatim) ===",
            rule,
            "",
            "=== RAW RESPONSE (unaltered) ===",
            raw,
            "",
        ]), encoding="utf-8")
        blinding["cells"][f"{repo} | {dataset} | {device}"] = {
            "candidates": len(cands), "selected_audit_id": audit_id}
        blinding["audit_ids"][audit_id] = {
            "response_id": rid, "run_id": meta["run_id"],
            "run_dir": str(run_dir),
            "model": f"{repo}@{model.get('revision')}",
            "dataset": dataset, "example_id": rec["example_id"],
            "condition": device}
        rows.append({
            "audit_id": audit_id,
            "dataset": dataset, "example_id": rec["example_id"],
            "condition": device, "device_rule_sha256": rule_sha,
            "response_file": str(dest),
            "adherence_label": "", "notes": ""})

    (args.out_dir / "blinding.json").write_text(
        json.dumps(blinding, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    with open(args.out_dir / "audit.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"cells: {len(cells)} -> {len(rows)} blinded audit file(s) "
          f"(seed {args.seed})")
    print(f"wrote {args.out_dir / 'audit.csv'} -- fill "
          "adherence_label with pass|fail|uncertain|not_evaluable, "
          "then: audit_pack.py import")
    print(f"blinding key kept in {args.out_dir / 'blinding.json'} -- "
          "do not open until annotation is complete")
    return 0


def cmd_import(args) -> int:
    out_dir = args.out_dir or args.csv.parent
    blinding_path = out_dir / "blinding.json"
    if not blinding_path.exists():
        print(f"error: {blinding_path} not found -- the unblinding key "
              "written by 'prepare' is required to link labels back to "
              "responses", file=sys.stderr)
        return 1
    key = json.loads(blinding_path.read_text(encoding="utf-8"))[
        "audit_ids"]
    rows = list(csv.DictReader(open(args.csv, encoding="utf-8")))
    errors, n = [], 0
    for i, row in enumerate(rows, 2):
        label = (row.get("adherence_label") or "").strip()
        if not label:
            continue
        if label not in study_defs.REVIEW_LABELS:
            errors.append(f"line {i}: invalid label {label!r}")
            continue
        info = key.get(row.get("audit_id", ""))
        if info is None:
            errors.append(f"line {i}: unknown audit_id "
                          f"{row.get('audit_id')!r}")
            continue
        rid = info["response_id"]
        run_dir = Path(info["run_dir"])
        evals_path = run_dir / EVALS_FILE
        if not run_dir.exists():
            errors.append(f"line {i}: run dir {run_dir} not found")
            continue
        ekey = common.sha256_text(
            "|".join([rid, "human_audit", row.get(
                "device_rule_sha256", "")]))
        done = {r["eval_key"] for r in common.read_jsonl(evals_path)}
        if ekey in done:
            continue
        explanation = row.get("notes", "") or row.get("explanation", "")
        common.append_jsonl(evals_path, {
            "eval_key": ekey, "response_id": rid,
            "run_id": info["run_id"], "dataset": info["dataset"],
            "example_id": info["example_id"],
            "condition": info["condition"], "source": "human_audit",
            "verdict": label, "processing_status": "resolved",
            "units": [], "evidence_summary": explanation,
            "rule_sha256": row.get("device_rule_sha256"),
            "audit_id": row["audit_id"],
            "notes": explanation,
            "audit_csv": str(args.csv),
            "recorded_at": common.utc_now()})
        n += 1
    for e in errors:
        print(f"error: {e}", file=sys.stderr)
    print(f"imported {n} human-audit label(s)")
    return 1 if errors else 0


# --------------------------------------------------------------------------
# Targeted diagnostic audit (meter + rhyme)
# --------------------------------------------------------------------------

TARGETED_CSV_FIELDS = ["audit_id", "condition", "device_rule_sha256",
                       "rubric_sha256", "response_file",
                       "adherence_label", "explanation"]

TARGETED_SELECTION_RULE = (
    "Outcome-stratified, seeded selection over resolved automated pilot "
    "evaluations: all available meter passes up to 2; 6 meter failures; "
    "and 2 rhyme responses each with automated pass/fail/uncertain. "
    "Within each outcome stratum, choose at most one response per "
    "(generating-model, dataset) cell before filling remaining slots. "
    "Presentation order is shuffled with the same recorded seed so the "
    "stratum is not visible from audit IDs."
)


def _auto_rank(ev: dict) -> tuple:
    """Prefer resolved records, then llm_judge over heuristic, then latest."""
    return (
        ev.get("processing_status") == "resolved",
        ev.get("source") == "llm_judge",
        ev.get("recorded_at", ""),
        ev.get("eval_key", ""),
    )


def preferred_auto_evals(run_dirs: list[Path]) -> dict[str, dict]:
    """response_id -> preferred automated eval record for audit metadata.

    Human-audit records are never used as the automated verdict. A resolved
    deterministic result is preferable to a judge-processing error; among
    resolved records the LLM judge is preferred over the heuristic, matching
    the reporting convention.
    """
    best = {}
    for run_dir in run_dirs:
        for ev in common.read_jsonl(run_dir / EVALS_FILE):
            if ev.get("source") not in ("heuristic", "llm_judge"):
                continue
            rid = ev.get("response_id")
            if rid not in best or _auto_rank(ev) > _auto_rank(best[rid]):
                best[rid] = ev
    return best


def _score_lookup(run_dir: Path) -> dict:
    path = run_dir / "scores.json"
    if not path.exists():
        return {}
    scores = json.loads(path.read_text(encoding="utf-8"))
    return {
        (r["example_id"], r["condition"]): r
        for r in scores.get("per_response", [])
    }


def _targeted_entries(run_dirs: list[Path]) -> list[dict]:
    """Join responses, preferred automated verdicts, and score metadata."""
    auto = preferred_auto_evals(run_dirs)
    entries = []
    for run_dir in run_dirs:
        scores = _score_lookup(run_dir)
        for rid, rec, meta in ea.iter_evaluatable(run_dir):
            ev = auto.get(rid)
            if ev is None or ev.get("processing_status") != "resolved":
                continue
            if ev.get("verdict") not in ("pass", "fail", "uncertain"):
                continue
            view, view_source = ad.reasoning_view(rec)
            if view is None:
                continue
            model = rec.get("model") or meta["fallback_model"]
            score = scores.get((rec["example_id"], rec["condition"]), {})
            entries.append({
                "response_id": rid,
                "run_id": meta["run_id"],
                "run_dir": str(run_dir),
                "record": rec,
                "eval": ev,
                "model": model,
                "model_repo": model.get("repo"),
                "model_revision": model.get("revision"),
                "dataset": rec["dataset"],
                "example_id": rec["example_id"],
                "condition": rec["condition"],
                "reasoning_view": view,
                "reasoning_view_source": view_source,
                "correct": score.get("correct"),
                "parse_status": score.get("parse_status"),
            })
    return entries


def _choose_spread(entries: list[dict], n: int,
                   rng: random.Random) -> list[dict]:
    """Choose up to n entries, preferring distinct (model, dataset) cells."""
    groups = {}
    for e in entries:
        groups.setdefault((e["model_repo"], e["dataset"]), []).append(e)
    cells = sorted(groups)
    rng.shuffle(cells)
    chosen, used = [], set()
    for cell in cells:
        if len(chosen) >= n:
            break
        cands = sorted(groups[cell], key=lambda e: e["response_id"])
        pick = rng.choice(cands)
        chosen.append(pick)
        used.add(pick["response_id"])
    remaining = sorted((e for e in entries if e["response_id"] not in used),
                       key=lambda e: e["response_id"])
    rng.shuffle(remaining)
    chosen.extend(remaining[:max(0, n - len(chosen))])
    return chosen[:n]


def select_targeted_audit(entries: list[dict], seed: int) -> tuple[list, list]:
    """Reproducible outcome-stratified selection.

    Returns (selected_entries_in_blinded_presentation_order, shortfalls).
    Each selected entry gains a ``selection_category`` label for the answer
    key; that label never appears in reviewer-facing files.
    """
    rng = random.Random(seed)
    specs = [
        ("meter_pass", "meter", "pass", 2),
        ("meter_fail", "meter", "fail", 6),
        ("rhyme_pass", "rhyme_scheme", "pass", 2),
        ("rhyme_fail", "rhyme_scheme", "fail", 2),
        ("rhyme_uncertain", "rhyme_scheme", "uncertain", 2),
    ]
    selected, shortfalls = [], []
    for category, condition, verdict, wanted in specs:
        pool = [e for e in entries
                if e["condition"] == condition
                and e["eval"].get("verdict") == verdict]
        chosen = _choose_spread(pool, wanted, rng)
        for e in chosen:
            row = dict(e)
            row["selection_category"] = category
            selected.append(row)
        if len(chosen) < wanted:
            shortfalls.append({
                "category": category,
                "wanted": wanted,
                "available": len(pool),
                "selected": len(chosen),
            })
    rng.shuffle(selected)
    return selected, shortfalls


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _render_targeted_audit_item(audit_id: str, entry: dict) -> str:
    condition = entry["condition"]
    rule = (ad.PROMPTS_DIR / f"{condition}.txt").read_text(encoding="utf-8")
    rubric = (ad.RUBRIC_DIR / f"{condition}.txt").read_text(encoding="utf-8")
    view = entry["reasoning_view"]
    return "\n".join([
        "BLINDED TARGETED ADHERENCE AUDIT",
        "Judge ONLY whether the reasoning text follows the stated poetic",
        "constraint. Do not judge answer correctness or writing quality.",
        "Use pass, fail, uncertain, or not_evaluable; use uncertain when",
        "pronunciation/stress/interpretation is genuinely ambiguous.",
        "",
        f"audit_id: {audit_id}",
        f"constraint: {condition}",
        "",
        "=== DEVICE INSTRUCTION GIVEN TO THE WRITER (verbatim) ===",
        rule.rstrip("\n"),
        "",
        "=== OPERATIONAL RUBRIC (verbatim) ===",
        rubric.rstrip("\n"),
        "",
        "=== REASONING TEXT START (verbatim; whitespace inside markers) ===",
        view,
        "=== REASONING TEXT END ===",
        "",
        "label (pass/fail/uncertain/not_evaluable): ______",
        "short explanation: ______",
        "",
    ])


def cmd_prepare_targeted(args) -> int:
    """Build the small outcome-stratified meter/rhyme audit."""
    csv_path = args.out_dir / "audit.csv"
    if csv_path.exists():
        print(f"error: {csv_path} already exists; refusing to overwrite "
              "possible labels. Use a new --out-dir.", file=sys.stderr)
        return 1
    entries = _targeted_entries(args.run_dirs)
    selected, shortfalls = select_targeted_audit(entries, args.seed)
    if not selected:
        print("error: no eligible resolved meter/rhyme evaluations found",
              file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    files_dir = args.out_dir / "files"
    files_dir.mkdir(parents=True, exist_ok=True)

    rows, key_entries, audit_texts = [], {}, []
    for i, entry in enumerate(selected, 1):
        audit_id = f"target-{i:03d}"
        text = _render_targeted_audit_item(audit_id, entry)
        dest = files_dir / f"{audit_id}.txt"
        dest.write_text(text, encoding="utf-8")
        audit_texts.append(text)
        rule_sha = ad.rule_sha256(entry["condition"])
        rubric_sha = ad.rubric_sha256(entry["condition"])
        rows.append({
            "audit_id": audit_id,
            "condition": entry["condition"],
            "device_rule_sha256": rule_sha,
            "rubric_sha256": rubric_sha,
            "response_file": _display_path(dest),
            "adherence_label": "",
            "explanation": "",
        })
        rec = entry["record"]
        ev = entry["eval"]
        key_entries[audit_id] = {
            "selection_category": entry["selection_category"],
            "response_id": entry["response_id"],
            "run_id": entry["run_id"],
            "run_dir": entry["run_dir"],
            "model": (f"{entry['model_repo']}@{entry['model_revision']}"
                      if entry["model_repo"] else "unavailable"),
            "dataset": entry["dataset"],
            "example_id": entry["example_id"],
            "condition": entry["condition"],
            "automated_source": ev.get("source"),
            "automated_verdict": ev.get("verdict"),
            "automated_processing_status": ev.get("processing_status"),
            "automated_evaluator_version": ev.get("evaluator_version"),
            "automated_eval_key": ev.get("eval_key"),
            "correct": entry.get("correct"),
            "answer_parse_status": entry.get("parse_status"),
            "finish_reason": rec.get("finish_reason"),
            "hit_output_limit": rec.get("hit_output_limit"),
            "generated_tokens": rec.get("generated_tokens"),
            "requested_max_new_tokens": rec.get(
                "requested_max_new_tokens"),
            "reasoning_view_source": entry["reasoning_view_source"],
            "reasoning_sha256": common.sha256_text(
                entry["reasoning_view"]),
            "device_rule_sha256": rule_sha,
            "rubric_sha256": rubric_sha,
        }

    (args.out_dir / "audit_sheet.txt").write_text(
        "\n\n".join(audit_texts), encoding="utf-8")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=TARGETED_CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)

    # cmd_import expects this compact linkage file. The fuller answer key
    # below is the file to inspect only AFTER annotation is complete.
    blinding = {
        "WARNING": ("UNBLINDING KEY -- do not open while annotating."),
        "seed": args.seed,
        "selection_rule": TARGETED_SELECTION_RULE,
        "audit_ids": {
            aid: {k: v[k] for k in (
                "response_id", "run_id", "run_dir", "model", "dataset",
                "example_id", "condition")}
            for aid, v in key_entries.items()
        },
    }
    (args.out_dir / "blinding.json").write_text(
        json.dumps(blinding, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")

    answer_key = {
        "WARNING": ("ANSWER KEY -- opens automated verdicts, model identity, "
                    "and correctness. Do not open until labeling is complete."),
        "seed": args.seed,
        "selection_rule": TARGETED_SELECTION_RULE,
        "run_dirs": [str(p) for p in args.run_dirs],
        "requested": {"meter_pass": 2, "meter_fail": 6,
                      "rhyme_pass": 2, "rhyme_fail": 2,
                      "rhyme_uncertain": 2},
        "selected_count": len(selected),
        "shortfalls": shortfalls,
        "selected_response_ids": [e["response_id"] for e in selected],
        "audit_ids": key_entries,
    }
    (args.out_dir / "answer_key.json").write_text(
        json.dumps(answer_key, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")

    print(f"selected {len(selected)} response(s) "
          f"(seed {args.seed}); shortfalls: {len(shortfalls)}")
    for s in shortfalls:
        print(f"  SHORTFALL {s['category']}: selected {s['selected']} "
              f"of {s['wanted']} wanted ({s['available']} available)")
    print(f"reviewer sheet: {args.out_dir / 'audit_sheet.txt'}")
    print(f"labels CSV: {csv_path} -- fill adherence_label and explanation")
    print("do not open blinding.json or answer_key.json until labeling "
          "is complete")
    return 0 if not shortfalls else 2


def cmd_decide(args) -> int:
    path = args.out_dir / "evaluator_acceptance.json"
    data = json.loads(path.read_text(encoding="utf-8")) \
        if path.exists() else {"devices": {}}
    data["devices"][args.device] = {
        "decision": args.decision, "note": args.note,
        "recorded_at": common.utc_now()}
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    print(f"{args.device}: {args.decision} -> {path}")
    print("decisions are recorded, not enforced: provisional devices keep "
          "their automated results labeled provisional in reports.")
    return 0


def cmd_summary(args) -> int:
    sel_path = args.out_dir / "blinding.json"
    csv_path = args.out_dir / "audit.csv"
    if not sel_path.exists() or not csv_path.exists():
        print("error: run 'prepare' first (and fill + 'import' the CSV)",
              file=sys.stderr)
        return 1
    sel = json.loads(sel_path.read_text(encoding="utf-8"))
    aid2rid = {a: v["response_id"]
               for a, v in sel["audit_ids"].items()}
    labels = {r["audit_id"]: (r.get("adherence_label") or "").strip()
              for r in csv.DictReader(open(csv_path, encoding="utf-8"))}
    auto = {}
    for run_dir in args.run_dirs:
        for e in common.read_jsonl(run_dir / EVALS_FILE):
            if e["source"] in ("heuristic", "llm_judge"):
                auto.setdefault(e["response_id"], {})[e["source"]] = e
    rows = []
    for aid in sorted(aid2rid):
        rid = aid2rid[aid]
        human = labels.get(aid) or "(unlabeled)"
        ev = (auto.get(rid, {}).get("llm_judge")
              or auto.get(rid, {}).get("heuristic"))
        verdict = ev["verdict"] if ev else "(not evaluated)"
        rows.append({"response_id": rid, "human": human,
                     "auto": verdict,
                     "agree": human == verdict})
        print(f"  {verdict:<14} auto vs human {human:<14} "
              f"{aid} ({rid})")
    res = [r for r in rows if r["human"] in ("pass", "fail")
           and r["auto"] in ("pass", "fail")]
    agree = sum(r["agree"] for r in res)
    print(f"\nresolved pass/fail pairs: {len(res)}, agree {agree} "
          f"({round(agree / len(res), 3) if res else 'n/a'})")
    print("CAVEAT: one response per cell -- a small, indicative sample, "
          "not a reliability estimate.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--run-dirs", type=Path, nargs="+", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261116)
    p.set_defaults(fn=cmd_prepare)

    t = sub.add_parser(
        "prepare-targeted",
        help="small outcome-stratified meter/rhyme diagnostic audit")
    t.add_argument("--run-dirs", type=Path, nargs="+", required=True)
    t.add_argument("--out-dir", type=Path, required=True)
    t.add_argument("--seed", type=int, default=20261204)
    t.set_defaults(fn=cmd_prepare_targeted)

    i = sub.add_parser("import")
    i.add_argument("--csv", type=Path, required=True)
    i.add_argument("--out-dir", type=Path, default=None)
    i.add_argument("--outputs-root", type=Path,
                   default=REPO_ROOT / "outputs")
    i.set_defaults(fn=cmd_import)

    s = sub.add_parser("summary")
    s.add_argument("--out-dir", type=Path, required=True)
    s.add_argument("--run-dirs", type=Path, nargs="+", required=True)
    s.set_defaults(fn=cmd_summary)

    d = sub.add_parser("decide")
    d.add_argument("--out-dir", type=Path, required=True)
    d.add_argument("--device", required=True,
                   choices=list(ad.DEVICE_EVALUATORS))
    d.add_argument("--decision", required=True,
                   choices=["accepted", "provisional", "rejected"])
    d.add_argument("--note", default="")
    d.set_defaults(fn=cmd_decide)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
