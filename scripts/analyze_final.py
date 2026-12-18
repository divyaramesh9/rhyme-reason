#!/usr/bin/env python3
"""Analysis for the final main study and focused rhyme extension.

The code is intentionally data-driven and works on development smoke-test
runs as well as final runs, so the analysis does not need redesign after
final execution. It never regenerates or repairs outputs. Correctness uses
the strict FINAL_ANSWER policy; adherence remains separate from correctness;
unresolved judge outcomes are reported explicitly rather than forced into
pass/fail.

Usage:
  python3 scripts/analyze_final.py \
    --zero-shot-runs qwen=outputs/final_zero_qwen llama=outputs/final_zero_llama gpt4o=outputs/final_zero_gpt4o \
    --rewrite-runs qwen=outputs/final_rewrite_qwen llama=outputs/final_rewrite_llama gpt4o=outputs/final_rewrite_gpt4o \
    --two-shot-runs qwen=outputs/final_twoshot_qwen llama=outputs/final_twoshot_llama gpt4o=outputs/final_twoshot_gpt4o \
    --out reports/final_analysis
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import common
import response_parsing as rp
import score_answers as sa

POETIC = ["anaphora", "epistrophe", "alliteration", "rhyme_scheme", "meter"]
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261208


def parse_run_spec(text: str) -> tuple[str, Path, dict]:
    """`label=path` optionally followed by `|old=new,...` condition renames
    applied to that run's rows after loading (e.g. `meter=meter_v1`)."""
    renames = {}
    if "|" in text:
        text, spec = text.split("|", 1)
        for item in spec.split(","):
            old, new = item.split("=", 1)
            renames[old] = new
    if "=" in text:
        label, path = text.split("=", 1)
        return label, Path(path), renames
    path = Path(text)
    return path.name, path, renames


def short_model(model: dict | None, fallback: str) -> str:
    repo = ((model or {}).get("repo") or fallback).lower()
    if "qwen" in repo:
        return "qwen"
    if "llama" in repo:
        return "llama"
    if "openai" in repo or "gpt-4o" in repo:
        return "gpt4o"
    return fallback


def percent(x, n):
    return round(100 * x / n, 1) if n else None


# --------------------------------------------------------------------------
# Load and normalize runs
# --------------------------------------------------------------------------

def best_adherence_by_pair(run_dir: Path) -> dict[tuple[str, str], dict]:
    evals = common.read_jsonl(run_dir / "adherence_evals.jsonl")
    grouped = defaultdict(list)
    for e in evals:
        grouped[(e.get("example_id"), e.get("condition"))].append(e)
    out = {}
    for key, es in grouped.items():
        heur = [e for e in es if e.get("source") == "heuristic"]
        llm = [e for e in es if e.get("source") == "llm_judge"]
        resolved = [e for e in llm if e.get("processing_status") == "resolved"]
        if resolved:
            e = resolved[-1]
            status = "resolved_llm_judge"
            verdict = e["verdict"]
        elif llm:
            e = llm[-1]
            status = "unresolved_" + e.get("processing_status", "judge")
            verdict = None
        elif heur:
            e = heur[-1]
            if e.get("needs_judge"):
                status = "unresolved_pending_judge"
                verdict = None
            else:
                status = "resolved_heuristic"
                verdict = e["verdict"]
        else:
            continue
        out[key] = {
            "adherence_verdict": verdict,
            "adherence_status": status,
            "adherence_needs_judge": bool((heur or [{}])[-1].get("needs_judge")),
            "adherence_record_count": len(es),
        }
    return out


def best_preservation_by_example(run_dir: Path) -> dict[str, dict]:
    evals = common.read_jsonl(run_dir / "preservation_evals.jsonl")
    grouped = defaultdict(list)
    for e in evals:
        grouped[e.get("example_id")].append(e)
    out = {}
    for eid, es in grouped.items():
        resolved = [e for e in es if e.get("processing_status") == "resolved"]
        if resolved:
            e = resolved[-1]
            out[eid] = {"preservation_verdict": e["verdict"],
                        "preservation_status": "resolved_llm_judge",
                        "preservation_details": e.get("judge", {}).get("parsed_verdict")}
        else:
            e = es[-1]
            out[eid] = {"preservation_verdict": None,
                        "preservation_status": "unresolved_" + e.get(
                            "processing_status", "missing"),
                        "preservation_details": None}
    return out


def load_run(label: str, run_dir: Path, phase: str) -> tuple[list[dict], dict]:
    cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    compat = cfg["compatibility"]
    conditions = compat["conditions"]
    report = sa.score_run(run_dir)
    score = {(r["example_id"], r["condition"]): r
             for r in report["per_response"]}
    responses = {}
    for r in common.read_jsonl(run_dir / "responses.jsonl"):
        responses[(r["example_id"], r["condition"])] = r
    failures = {}
    for f in common.read_jsonl(run_dir / "failures.jsonl"):
        failures.setdefault((f["example_id"], f["condition"]), []).append(f)
    manifest_path = Path(compat["manifest_path"])
    if not manifest_path.is_absolute():
        manifest_path = Path.cwd().parent.parent / manifest_path
    if not manifest_path.exists():
        # Normal repository execution: path is relative to repo root.
        manifest_path = Path(__file__).resolve().parent.parent / compat["manifest_path"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    adherence = best_adherence_by_pair(run_dir)
    preservation = best_preservation_by_example(run_dir)

    rows = []
    for dataset, pool in manifest["pools"].items():
        for eid in pool["example_ids"]:
            for cond in conditions:
                key = (eid, cond)
                sc = score.get(key)
                rec = responses.get(key)
                fl = failures.get(key, [])
                model = short_model((rec or {}).get("model"), label)
                response_present = rec is not None
                input_pipeline_failure = (not response_present) and any(
                    f.get("error_type") == "UnusableRewriteSource" for f in fl)
                generation_failure = (not response_present) and any(
                    f.get("error_type") != "UnusableRewriteSource" for f in fl)
                pipeline_missing = (not response_present) and not fl
                default_parse = (
                    "unusable_rewrite_source" if input_pipeline_failure
                    else "generation_failure" if generation_failure
                    else "pipeline_missing")
                parse_status = (sc or {}).get("parse_status", default_parse)
                correct = bool((sc or {}).get("correct", False))
                row = {
                    "phase": phase,
                    "run_label": label,
                    "model": model,
                    "run_id": (rec or {}).get("run_id", run_dir.name),
                    "dataset": dataset,
                    "example_id": eid,
                    "condition": cond,
                    "response_present": response_present,
                    "generation_failure": generation_failure,
                    "input_pipeline_failure": input_pipeline_failure,
                    "pipeline_missing": pipeline_missing,
                    "failure_types": sorted({f.get("error_type", "unknown") for f in fl}),
                    "correct": correct,
                    "parse_status": parse_status,
                    "hit_output_limit": bool((sc or {}).get("hit_output_limit")),
                    "generated_tokens": (sc or {}).get("generated_tokens"),
                    "elapsed_seconds": (sc or {}).get("elapsed_seconds"),
                    "final_answer_status": (rec or {}).get("final_answer_status"),
                    "final_answer_text": (rec or {}).get("final_answer_text"),
                    "reasoning_parse_status": (sc or {}).get("reasoning_parse_status"),
                    "input_mode": (rec or {}).get("input_mode", "direct"),
                    "raw_response_sha256": common.sha256_text(rp.record_raw_text(rec)) if rec else None,
                    "rewrite": (rec or {}).get("rewrite"),
                    "few_shot": (rec or {}).get("few_shot"),
                }
                row.update(adherence.get(key, {
                    "adherence_verdict": None,
                    "adherence_status": "not_applicable" if cond not in POETIC else "missing_eval",
                    "adherence_needs_judge": False,
                    "adherence_record_count": 0,
                }))
                if row["adherence_verdict"] == "pass":
                    row["adherent"] = True
                elif row["adherence_verdict"] == "fail":
                    row["adherent"] = False
                else:
                    row["adherent"] = None
                row["joint_success"] = bool(row["correct"] and row["adherent"] is True)
                if phase == "rewrite":
                    row.update(preservation.get(eid, {
                        "preservation_verdict": None,
                        "preservation_status": "not_evaluated",
                        "preservation_details": None,
                    }))
                    meta = row.get("rewrite") or {}
                    sf = meta.get("source_final_answer_text")
                    rf = row.get("final_answer_text")
                    if sf is None or rf is None:
                        row["rewrite_answer_relation"] = "missing"
                    elif sf == rf:
                        row["rewrite_answer_relation"] = "same"
                    else:
                        row["rewrite_answer_relation"] = "different"
                rows.append(row)
    meta = {"run_dir": str(run_dir), "phase": phase, "label": label,
            "expected_rows": len(rows), "conditions": conditions}
    return rows, meta


# --------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------

def group_rows(rows, keys):
    grouped = defaultdict(list)
    for r in rows:
        grouped[tuple(r[k] for k in keys)].append(r)
    return grouped


def accuracy_table(rows: list[dict]) -> list[dict]:
    out = []
    for key, rs in sorted(group_rows(rows, ["model", "dataset", "condition"]).items()):
        n = len(rs)
        correct = sum(r["correct"] for r in rs)
        out.append({"model": key[0], "dataset": key[1], "condition": key[2],
                    "n": n, "correct": correct,
                    "accuracy_percent": percent(correct, n),
                    "generation_failures": sum(r["generation_failure"] for r in rs),
                    "pipeline_missing": sum(r["pipeline_missing"] for r in rs)})
    return out


def adherence_table(rows: list[dict]) -> list[dict]:
    out = []
    poetic = [r for r in rows if r["condition"] in POETIC]
    for key, rs in sorted(group_rows(poetic, ["model", "dataset", "condition"]).items()):
        n = len(rs)
        counts = Counter()
        for r in rs:
            if r["adherence_verdict"] in ("pass", "fail", "not_evaluable"):
                counts[r["adherence_verdict"]] += 1
            elif r["adherence_verdict"] == "uncertain":
                counts["uncertain"] += 1
            else:
                counts["unresolved"] += 1
        joint = sum(r["joint_success"] for r in rs)
        correct = sum(r["correct"] for r in rs)
        out.append({"model": key[0], "dataset": key[1], "condition": key[2],
                    "n": n, **{k: counts[k] for k in
                               ("pass", "fail", "uncertain", "not_evaluable", "unresolved")},
                    "correct": correct, "joint_success": joint,
                    "joint_success_percent": percent(joint, n)})
    return out


def four_outcome_table(rows: list[dict]) -> list[dict]:
    out = []
    poetic = [r for r in rows if r["condition"] in POETIC]
    for key, rs in sorted(group_rows(poetic, ["model", "dataset", "condition"]).items()):
        c = Counter()
        for r in rs:
            if r["adherent"] is True:
                c["correct_adherent" if r["correct"] else "incorrect_adherent"] += 1
            elif r["adherent"] is False:
                c["correct_nonadherent" if r["correct"] else "incorrect_nonadherent"] += 1
            else:
                c["unresolved_or_uncertain_correct" if r["correct"]
                  else "unresolved_or_uncertain_incorrect"] += 1
        out.append({"model": key[0], "dataset": key[1], "condition": key[2],
                    "n": len(rs), **dict(c)})
    return out


def transition_table(rows: list[dict]) -> list[dict]:
    out = []
    by_cell = group_rows(rows, ["model", "dataset", "example_id"])
    for device in POETIC:
        totals = defaultdict(Counter)
        for (model, dataset, eid), rs in by_cell.items():
            mp = {r["condition"]: r for r in rs if r["phase"] == "zero"}
            if "prose_reasoning" not in mp or device not in mp:
                continue
            a, b = mp["prose_reasoning"], mp[device]
            if a["pipeline_missing"] or b["pipeline_missing"]:
                totals[(model, dataset)]["missing"] += 1
                continue
            name = ("correct" if a["correct"] else "incorrect") + "_to_" + \
                   ("correct" if b["correct"] else "incorrect")
            totals[(model, dataset)][name] += 1
        for (model, dataset), c in sorted(totals.items()):
            out.append({"model": model, "dataset": dataset, "device": device,
                        **dict(c)})
    return out


def failure_table(rows: list[dict]) -> list[dict]:
    out = []
    for key, rs in sorted(group_rows(rows, ["phase", "model", "dataset", "condition"]).items()):
        n = len(rs)
        parse = Counter(r["parse_status"] for r in rs)
        out.append({
            "phase": key[0], "model": key[1], "dataset": key[2],
            "condition": key[3], "n": n,
            "generation_failures": sum(r["generation_failure"] for r in rs),
            "input_pipeline_failures": sum(r.get("input_pipeline_failure", False) for r in rs),
            "pipeline_missing": sum(r["pipeline_missing"] for r in rs),
            "hit_output_limit": sum(r["hit_output_limit"] for r in rs),
            "missing_final": parse.get("missing", 0),
            "malformed_final": parse.get("malformed", 0),
            "ambiguous_final": parse.get("ambiguous", 0),
            "failure_types": sorted({x for r in rs for x in r["failure_types"]}),
        })
    return out


# --------------------------------------------------------------------------
# Paired comparisons and uncertainty
# --------------------------------------------------------------------------

def bootstrap_mean_diff(diffs: list[float], draws=BOOTSTRAP_DRAWS,
                        seed=BOOTSTRAP_SEED) -> dict:
    if not diffs:
        return {"n": 0, "mean_diff": None, "ci95": [None, None]}
    rng = random.Random(seed)
    means = []
    for _ in range(draws):
        means.append(statistics.mean(rng.choice(diffs) for _ in diffs))
    means.sort()
    lo = means[int(0.025 * (draws - 1))]
    hi = means[int(0.975 * (draws - 1))]
    return {"n": len(diffs), "mean_diff": statistics.mean(diffs),
            "ci95": [lo, hi], "bootstrap": "question-level paired percentile bootstrap"}


def metric_value(row: dict, metric: str):
    if metric == "correct":
        return int(row["correct"])
    if metric == "joint_success":
        return int(row["joint_success"])
    if metric == "adherent":
        return None if row["adherent"] is None else int(row["adherent"])
    raise KeyError(metric)


def paired_comparison(rows: list[dict], phase_a: str, cond_a: str,
                      phase_b: str, cond_b: str, metric: str) -> list[dict]:
    index = {(r["phase"], r["model"], r["dataset"], r["example_id"], r["condition"]): r
             for r in rows}
    keys = sorted({(r["model"], r["dataset"], r["example_id"]) for r in rows})
    grouped = defaultdict(list)
    for model, dataset, eid in keys:
        a = index.get((phase_a, model, dataset, eid, cond_a))
        b = index.get((phase_b, model, dataset, eid, cond_b))
        if not a or not b or a["pipeline_missing"] or b["pipeline_missing"]:
            continue
        va, vb = metric_value(a, metric), metric_value(b, metric)
        if va is None or vb is None:
            continue
        grouped[(model, dataset)].append(vb - va)
    out = []
    for (model, dataset), diffs in sorted(grouped.items()):
        row = {"model": model, "dataset": dataset, "metric": metric,
               "comparison": f"{phase_b}/{cond_b} minus {phase_a}/{cond_a}"}
        row.update(bootstrap_mean_diff(diffs))
        out.append(row)
    return out


def extension_tables(rows: list[dict]) -> dict:
    tables = {}
    specs = [
        ("zero", "rhyme_scheme", "two_shot", "rhyme_scheme", "zero_vs_two_shot_rhyme"),
        ("zero", "prose_reasoning", "two_shot", "prose_reasoning", "zero_vs_two_shot_prose"),
        ("zero", "rhyme_scheme", "rewrite", "rhyme_scheme", "direct_vs_rewrite_rhyme"),
    ]
    for pa, ca, pb, cb, name in specs:
        tables[name] = {
            "correct": paired_comparison(rows, pa, ca, pb, cb, "correct"),
            "joint_success": paired_comparison(rows, pa, ca, pb, cb, "joint_success"),
        }
    rewrite = [r for r in rows if r["phase"] == "rewrite"]
    out = []
    for key, rs in sorted(group_rows(rewrite, ["model", "dataset"]).items()):
        n = len(rs)
        pres = Counter(r.get("preservation_verdict") or "unresolved_or_missing"
                       for r in rs)
        ans = Counter(r.get("rewrite_answer_relation", "missing") for r in rs)
        source_correct = sum(1 for r in rs if source_correct_lookup(rows, r))
        source_correct_and_present = [r for r in rs
                                      if source_correct_lookup(rows, r)
                                      and r["response_present"]]
        out.append({
            "model": key[0], "dataset": key[1], "n": n,
            "responses": sum(r["response_present"] for r in rs),
            "pipeline_failures": sum(not r["response_present"] for r in rs),
            "parsed": sum(r["parse_status"] == "parsed" for r in rs),
            "correct": sum(r["correct"] for r in rs),
            "joint_success": sum(r["joint_success"] for r in rs),
            "preservation_counts": dict(pres),
            "answer_relation_counts": dict(ans),
            "source_correct_rewrites": source_correct,
            "correct_usable_source_n": len(source_correct_and_present),
            "correct_usable_source_rewrite_correct": sum(
                r["correct"] for r in source_correct_and_present),
            "correct_usable_source_preserved": sum(
                r.get("preservation_verdict") == "preserved"
                for r in source_correct_and_present),
        })
    tables["rewrite_summary"] = out
    return tables


def source_correct_lookup(rows: list[dict], rewrite_row: dict) -> bool:
    # This linear lookup is acceptable at the study scale and keeps the row
    # structure simple. It uses the strict zero-shot prose correctness bit;
    # incorrect sources are retained, not discarded.
    for r in rows:
        if (r["phase"] == "zero" and r["model"] == rewrite_row["model"]
                and r["dataset"] == rewrite_row["dataset"]
                and r["example_id"] == rewrite_row["example_id"]
                and r["condition"] == "prose_reasoning"):
            return bool(r["correct"])
    return False


def line_break_control_comparisons(rows: list[dict]) -> dict:
    """Paired accuracy differences against the line-break formatting control.

    Positive values favor the second condition in each comparison label.
    These are correctness comparisons only: line_breaks is a formatting
    control and has no poetic adherence verdict.
    """
    out = {"prose_minus_line_breaks": paired_comparison(
        rows, "zero", "line_breaks", "zero", "prose_reasoning", "correct")}
    for device in POETIC:
        out[f"{device}_minus_line_breaks"] = paired_comparison(
            rows, "zero", "line_breaks", "zero", device, "correct")
    return out


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

def md_table(rows: list[dict], fields: list[str]) -> str:
    lines = ["| " + " | ".join(fields) + " |",
             "|" + "|".join("---" for _ in fields) + "|"]
    for r in rows:
        vals = []
        for f in fields:
            v = r.get(f, "")
            if isinstance(v, float):
                v = f"{v:.3f}"
            vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def render(report: dict) -> str:
    lines = ["# Final experiment analysis", "",
             "Counts are shown alongside percentages. `unresolved` means the routing pipeline has no resolved adherence verdict; such rows are never forced into pass or fail. Correctness always uses the strict FINAL_ANSWER policy. Pipeline-missing rows are completeness problems and are listed in failure tables rather than silently removed.", ""]
    lines += ["## Accuracy by model, dataset, and condition", "",
              md_table(report["accuracy"], ["model", "dataset", "condition", "n",
                                            "correct", "accuracy_percent",
                                            "generation_failures", "pipeline_missing"]), ""]
    lines += ["## Adherence and joint success (poetic conditions)", "",
              md_table(report["adherence"], ["model", "dataset", "condition", "n",
                                             "pass", "fail", "uncertain", "not_evaluable",
                                             "unresolved", "correct", "joint_success",
                                             "joint_success_percent"]), ""]
    lines += ["## Correctness × adherence outcomes", "",
              md_table(report["four_outcome"], ["model", "dataset", "condition", "n",
                                                "correct_adherent", "correct_nonadherent",
                                                "incorrect_adherent", "incorrect_nonadherent",
                                                "unresolved_or_uncertain_correct",
                                                "unresolved_or_uncertain_incorrect"]), ""]
    lines += ["## Prose-to-poetry correctness transitions", "",
              md_table(report["transitions"], ["model", "dataset", "device",
                                               "correct_to_correct", "correct_to_incorrect",
                                               "incorrect_to_correct", "incorrect_to_incorrect",
                                               "missing"]), ""]
    lines += ["## Line-break-control paired accuracy comparisons", "",
              "Positive mean differences favor the poetic/prose condition over line-broken formatting control. Intervals are question-level paired bootstrap intervals.", ""]
    lb_rows = []
    for name, rows in report["line_break_controls"].items():
        for r in rows:
            lb_rows.append({**r, "comparison": name,
                            "ci95": "[" + ", ".join("NA" if x is None else f"{x:.3f}" for x in r["ci95"]) + "]"})
    lines += [md_table(lb_rows, ["model", "dataset", "comparison", "n", "mean_diff", "ci95"]), ""]
    lines += ["## Formatting, truncation, and generation failures", "",
              md_table(report["failures"], ["phase", "model", "dataset", "condition", "n",
                                            "generation_failures", "input_pipeline_failures",
                                            "pipeline_missing", "hit_output_limit", "missing_final",
                                            "malformed_final", "ambiguous_final"]), ""]
    ext = report["extension"]
    lines += ["## Extension: paired differences", "",
              "Positive mean differences favor the second-listed condition. Uncertainty intervals are question-level paired bootstrap intervals; multiple conditions on the same question are not treated as independent.", ""]
    for name, payload in ext.items():
        if not isinstance(payload, dict) or "correct" not in payload:
            continue
        lines += [f"### {name}", ""]
        rows = []
        for metric in ("correct", "joint_success"):
            for r in payload[metric]:
                rows.append({**r, "ci95": "[" + ", ".join(
                    "NA" if x is None else f"{x:.3f}" for x in r["ci95"]) + "]"})
        lines += [md_table(rows, ["model", "dataset", "metric", "n", "mean_diff", "ci95"]), ""]
    lines += ["## Rewrite preservation and answer changes", "",
              md_table(report["extension"]["rewrite_summary"],
                       ["model", "dataset", "n", "responses", "pipeline_failures",
                        "parsed", "correct", "joint_success",
                        "correct_usable_source_n", "correct_usable_source_rewrite_correct",
                        "correct_usable_source_preserved"]), ""]
    lines += [
        "## Interpretation limits", "",
        "- Rewriting receives an existing solution and uses an additional generation stage; it is not a like-for-like reasoning-length or compute comparison with direct generation.",
        "- Few-shot prompts are longer than zero-shot prompts. Demonstration identities/order/output format are matched, but token lengths are recorded rather than claimed to be perfectly matched.",
        "- The extension concerns rhyme only and does not estimate effects of alliteration, meter, or other devices.",
        "- Observable reasoning text is visible output text; it does not reveal internal model reasoning.",
        "- Llama truncations/repetitive failures are experimental outcomes and remain separate from completed incorrect answers.",
    ]
    return "\n".join(lines) + "\n"


def build_report(zero_specs, rewrite_specs, twoshot_specs) -> dict:
    all_rows, metas = [], []
    for phase, specs in (("zero", zero_specs), ("rewrite", rewrite_specs),
                         ("two_shot", twoshot_specs)):
        for label, path, renames in specs:
            rows, meta = load_run(label, path, phase)
            for r in rows:
                if r["condition"] in renames:
                    r["condition"] = renames[r["condition"]]
            all_rows.extend(rows)
            metas.append(meta)
    zero_rows = [r for r in all_rows if r["phase"] == "zero"]
    report = {
        "created_at": common.utc_now(),
        "runs": metas,
        "accuracy": accuracy_table(zero_rows),
        "adherence": adherence_table(zero_rows),
        "four_outcome": four_outcome_table(zero_rows),
        "transitions": transition_table(zero_rows),
        "line_break_controls": line_break_control_comparisons(zero_rows),
        "failures": failure_table(all_rows),
        "extension": extension_tables(all_rows),
        "rows": all_rows,
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED,
                      "unit": "question within model x dataset"},
    }
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zero-shot-runs", nargs="+", required=True)
    ap.add_argument("--rewrite-runs", nargs="*", default=[])
    ap.add_argument("--two-shot-runs", nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True,
                    help="output prefix; writes .json and .md")
    args = ap.parse_args()
    zero = [parse_run_spec(x) for x in args.zero_shot_runs]
    rewrite = [parse_run_spec(x) for x in args.rewrite_runs]
    two = [parse_run_spec(x) for x in args.two_shot_runs]
    report = build_report(zero, rewrite, two)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    jp = args.out.with_suffix(".json")
    mp = args.out.with_suffix(".md")
    jp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                  encoding="utf-8")
    mp.write_text(render(report), encoding="utf-8")
    print(f"wrote {jp} and {mp}")
    print(f"rows analyzed: {len(report['rows'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
