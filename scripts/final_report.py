#!/usr/bin/env python3
"""Reproducible offline report pipeline for the final poetic-constraint study.

Builds one tidy response-level dataset from the saved final runs, validates it,
computes all count/percentage tables and uncertainty intervals, renders
figures (Set2 qualitative colormap throughout), and writes a provenance
manifest plus a short
results report. It never regenerates responses, re-judges anything, or calls
any API.

Regenerate everything (from the repository root):

  .venv-mlx/bin/python scripts/final_report.py --out-dir reports/final

Statistics:
  - Wilson 95% intervals for marginal rates.
  - Question-level paired percentile bootstrap for differences
    (>=10,000 resamples, fixed seed), fit independently per model x dataset.
  - Exact McNemar tests with Holm correction for the 30 zero-shot
    poetry-versus-prose accuracy comparisons.
  - Unknown-adherence sensitivity bounds are reported separately from CIs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

import analyze_final as af
import common

POETIC = af.POETIC
CONTROLS = ["prose_reasoning", "answer_only", "line_breaks"]
ALL_CONDS = ["prose_reasoning", "answer_only", "line_breaks"] + POETIC
MODEL_ORDER = ["gpt4o", "qwen", "llama"]
DATASET_ORDER = ["gsm8k", "logiqa_v2"]
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 20261211
PRIMARY_JUDGE = "gpt-5-mini-2025-08-07"
REPLACEMENT_JUDGE = "gpt-5.4-mini-2026-03-17"

# All figure colors come from the matplotlib Set2 qualitative colormap.
SET2 = [matplotlib.colors.to_hex(c)
        for c in matplotlib.colormaps["Set2"].colors]

# Semantic color slots; each key maps to a distinct Set2 color.
OI = {
    "orange": SET2[4], "sky": SET2[2], "green": SET2[0],
    "yellow": SET2[5], "blue": SET2[6], "vermillion": SET2[1],
    "purple": SET2[3], "black": "#000000", "grey": SET2[7],
}

# Per-condition colors for the eight ordered conditions.
COND_COLORS = {c: SET2[i] for i, c in enumerate(ALL_CONDS)}

MODEL_LABEL = {"gpt4o": "GPT-4o", "qwen": "Qwen", "llama": "Llama"}
DATASET_LABEL = {"gsm8k": "GSM8K", "logiqa_v2": "LogiQA"}
COND_LABEL = {"prose_reasoning": "Prose", "answer_only": "Answer-only",
              "line_breaks": "Line breaks", "anaphora": "Anaphora",
              "epistrophe": "Epistrophe", "alliteration": "Alliteration",
              "rhyme_scheme": "Rhyme scheme", "meter": "Meter"}
JOINT_COLORS = {
    "correct_adherent": OI["green"],
    "correct_nonadherent": OI["sky"],
    "incorrect_adherent": OI["yellow"],
    "incorrect_nonadherent": OI["vermillion"],
    "unknown_correct": OI["blue"],
    "unknown_incorrect": OI["purple"],
    "blocked_or_missing": OI["grey"],
}
JOINT_LABEL = {
    "correct_adherent": "Correct + adherent",
    "correct_nonadherent": "Correct, not adherent",
    "incorrect_adherent": "Incorrect + adherent",
    "incorrect_nonadherent": "Incorrect, not adherent",
    "unknown_correct": "Unknown (correct)",
    "unknown_incorrect": "Unknown (incorrect)",
    "blocked_or_missing": "Blocked / missing",
}



RUN_DIRS = {
    "zero": {m: f"outputs/final_zero_{m}" for m in MODEL_ORDER},
    "rewrite": {m: f"outputs/final_rewrite_{m}" for m in MODEL_ORDER},
    "two_shot": {m: f"outputs/final_twoshot_{m}" for m in MODEL_ORDER},
    # Corrected meter prompt re-runs. These rows carry condition "meter"
    # and become the main-analysis meter cells; the original meter rows
    # from the "zero" dirs are relabeled "meter_v1" below and are kept
    # only for the supplementary version comparison (never pooled).
    "zero_meterv2": {m: f"outputs/final_meterv2_{m}" for m in MODEL_ORDER},
}


# ----------------------------------------------------------------------
# Statistics helpers (stdlib only)
# ----------------------------------------------------------------------

def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def paired_bootstrap(diffs: list[float], draws: int = BOOTSTRAP_DRAWS,
                     seed: int = BOOTSTRAP_SEED) -> dict:
    if not diffs:
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(
        sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(draws))
    return {"n": n, "mean": statistics.mean(diffs),
            "lo": means[int(0.025 * draws)], "hi": means[int(0.975 * draws)]}


def joint_bootstrap_stat(get, keys, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """Resample question keys once and evaluate `get(sample)` per draw."""
    rng = random.Random(seed)
    n = len(keys)
    vals = sorted(get([keys[rng.randrange(n)] for _ in range(n)])
                  for _ in range(draws))
    return {"n": n, "mean": get(list(keys)),
            "lo": vals[int(0.025 * draws)], "hi": vals[int(0.975 * draws)]}


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value (binomial, p=0.5 on discordants)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    cdf = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * cdf)


def holm(pvals: list[float]) -> list[float]:
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj = [0.0] * len(pvals)
    running = 0.0
    m = len(pvals)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


# ----------------------------------------------------------------------
# Data build
# ----------------------------------------------------------------------

def judge_models_by_pair(run_dir: Path) -> dict[tuple[str, str], str]:
    """Judge model of the resolved adherence record used for each pair."""
    out = {}
    evals = common.read_jsonl(run_dir / "adherence_evals.jsonl")
    grouped = defaultdict(list)
    for e in evals:
        grouped[(e.get("example_id"), e.get("condition"))].append(e)
    for key, es in grouped.items():
        resolved = [e for e in es
                    if e.get("source") == "llm_judge"
                    and e.get("processing_status") == "resolved"]
        if resolved:
            out[key] = (resolved[-1].get("judge") or {}).get("model")
        else:
            out[key] = None
    return out


def load_all_rows(root: Path):
    all_rows, metas, judge_map = [], [], {}
    for phase, per_model in RUN_DIRS.items():
        for model, rel in per_model.items():
            run_dir = root / rel
            # The meterv2 runs are zero-shot rows for main analysis; the
            # original meter rows in the "zero" dirs are demoted to
            # "meter_v1" so corrected meter is the main condition.
            eff_phase = "zero" if phase == "zero_meterv2" else phase
            rows, meta = af.load_run(model, run_dir, eff_phase)
            jm = judge_models_by_pair(run_dir)
            for r in rows:
                r["adherence_judge_model"] = jm.get(
                    (r["example_id"], r["condition"]))
                if phase == "zero_meterv2":
                    r["meter_prompt_version"] = "v2"
                elif phase == "zero" and r["condition"] == "meter":
                    r["condition"] = "meter_v1"
                    r["meter_prompt_version"] = "v1"
                else:
                    r["meter_prompt_version"] = None
            all_rows.extend(rows)
            metas.append(meta)
    return all_rows, metas


def tidy_csv(rows, path: Path):
    fields = ["phase", "model", "dataset", "example_id", "condition",
              "response_present", "generation_failure", "input_pipeline_failure",
              "pipeline_missing", "failure_types", "correct", "parse_status",
              "hit_output_limit", "generated_tokens", "final_answer_status",
              "final_answer_text", "reasoning_parse_status", "input_mode",
              "adherence_verdict", "adherence_status", "adherent",
              "adherence_judge_model", "adherence_needs_judge",
              "joint_success", "preservation_verdict", "preservation_status",
              "rewrite_answer_relation", "raw_response_sha256",
              "meter_prompt_version"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            r2 = dict(r)
            r2["failure_types"] = ";".join(r["failure_types"])
            w.writerow(r2)


# ----------------------------------------------------------------------
# Validation checks
# ----------------------------------------------------------------------

def run_checks(rows, metas):
    checks = []
    def check(name, ok, detail=""):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    ids = [(r["phase"], r["model"], r["dataset"], r["example_id"], r["condition"])
           for r in rows]
    check("unique_row_ids", len(ids) == len(set(ids)),
          f"{len(ids)} rows, {len(set(ids))} unique")

    zero = [r for r in rows if r["phase"] == "zero"]
    for model in MODEL_ORDER:
        for ds in DATASET_ORDER:
            for cond in ALL_CONDS:
                n = sum(1 for r in zero if r["model"] == model
                        and r["dataset"] == ds and r["condition"] == cond)
                if n != 50:
                    check(f"n50_{model}_{ds}_{cond}", False, f"n={n}")
    check("all_zero_cells_n50",
          all(c["ok"] for c in checks if c["check"].startswith("n50_"))
          or not any(c["check"].startswith("n50_") for c in checks),
          "every model x dataset x condition cell has 50 questions")

    # paired question matching: same example_ids in every condition of a cell
    ok = True
    for model in MODEL_ORDER:
        for ds in DATASET_ORDER:
            per_cond = {c: {r["example_id"] for r in zero
                            if r["model"] == model and r["dataset"] == ds
                            and r["condition"] == c} for c in ALL_CONDS}
            if len({frozenset(v) for v in per_cond.values()}) != 1:
                ok = False
    check("paired_question_sets_identical", ok)

    # meter version cells: original (meter_v1) and corrected (meter)
    # must each have 50 per model x dataset with identical question ids
    for model in MODEL_ORDER:
        for ds in DATASET_ORDER:
            v1 = {r["example_id"] for r in zero
                  if r["model"] == model and r["dataset"] == ds
                  and r["condition"] == "meter_v1"}
            v2 = {r["example_id"] for r in zero
                  if r["model"] == model and r["dataset"] == ds
                  and r["condition"] == "meter"}
            check(f"meter_versions_{model}_{ds}",
                  len(v1) == 50 and len(v2) == 50 and v1 == v2,
                  f"v1={len(v1)} v2={len(v2)} shared={len(v1 & v2)}")

    # adherence categories sum to n
    poetic = [r for r in zero if r["condition"] in POETIC]
    for key, rs in af.group_rows(poetic, ["model", "dataset", "condition"]).items():
        c = Counter(r["adherence_verdict"] if r["adherence_verdict"]
                    in ("pass", "fail", "uncertain", "not_evaluable")
                    else "unresolved" for r in rs)
        check(f"adherence_sums_{'_'.join(key)}",
              sum(c.values()) == len(rs), f"{dict(c)} n={len(rs)}")

    # joint <= correct and <= adherent
    bad = [r for r in poetic if r["joint_success"] and not r["correct"]]
    bad += [r for r in poetic if r["joint_success"] and r["adherent"] is not True]
    check("joint_bounded_by_correct_and_adherent", not bad, f"{len(bad)} violations")

    # transition marginals reproduce accuracies
    ok, detail = True, []
    idx = {(r["model"], r["dataset"], r["example_id"], r["condition"]): r
           for r in zero}
    for model in MODEL_ORDER:
        for ds in DATASET_ORDER:
            for dev in POETIC:
                tt = Counter()
                eids = {r["example_id"] for r in zero if r["model"] == model
                        and r["dataset"] == ds}
                for eid in eids:
                    a = idx.get((model, ds, eid, "prose_reasoning"))
                    b = idx.get((model, ds, eid, dev))
                    if not a or not b:
                        continue
                    if a["pipeline_missing"] or b["pipeline_missing"]:
                        tt["missing"] += 1
                        continue
                    tt[("c" if a["correct"] else "i")
                       + ("c" if b["correct"] else "i")] += 1
                acc_p = tt["cc"] + tt["ci"]
                acc_t = tt["cc"] + tt["ic"]
                real_p = sum(r["correct"] for r in zero if r["model"] == model
                             and r["dataset"] == ds
                             and r["condition"] == "prose_reasoning")
                real_t = sum(r["correct"] for r in zero if r["model"] == model
                             and r["dataset"] == ds and r["condition"] == dev)
                if acc_p + tt["missing"] != real_p or acc_t + tt["missing"] != real_t:
                    ok = False
                    detail.append(f"{model}/{ds}/{dev}")
    check("transition_marginals_reproduce_accuracy", ok, ";".join(detail))

    # blocked rewrites retained
    rw = [r for r in rows if r["phase"] == "rewrite"]
    blocked = [r for r in rw if r["input_pipeline_failure"]]
    check("blocked_rewrites_count", len(blocked) == 5,
          f"{len(blocked)} blocked: "
          + str(sorted((r['model'], r['dataset'], r['example_id']) for r in blocked)))

    # unresolved/uncertain/not_evaluable counts in zero-shot
    zc = Counter()
    for r in poetic:
        v = r["adherence_verdict"]
        zc[v if v in ("pass", "fail", "uncertain", "not_evaluable")
          else "unresolved"] += 1
    check("zero_shot_unresolved_zero", zc["unresolved"] == 0,
          f"unresolved={zc['unresolved']}")
    checks.append({"check": "zero_shot_uncertain_count_observed",
                   "ok": True,
                   "detail": f"uncertain={zc['uncertain']} (expected 34 per updated summary): "
                             f"{'MATCH' if zc['uncertain'] == 34 else 'MISMATCH'}",
                   "observed": zc["uncertain"]})
    checks.append({"check": "zero_shot_not_evaluable_count_observed",
                   "ok": True,
                   "detail": f"not_evaluable={zc['not_evaluable']} (expected 1): "
                             f"{'MATCH' if zc['not_evaluable'] == 1 else 'MISMATCH'}",
                   "observed": zc["not_evaluable"]})

    # usable source coverage for rewrites (llama specifically)
    for model in MODEL_ORDER:
        for ds in DATASET_ORDER:
            rs = [r for r in rw if r["model"] == model and r["dataset"] == ds]
            usable = sum(r["response_present"] for r in rs)
            checks.append({"check": f"rewrite_usable_{model}_{ds}", "ok": True,
                           "detail": f"{usable}/50 usable sources",
                           "observed": usable})
    return checks


# ----------------------------------------------------------------------
# Table builders
# ----------------------------------------------------------------------

def rate_row(k, n):
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "pct": round(100 * k / n, 1) if n else None,
            "lo": round(100 * lo, 1), "hi": round(100 * hi, 1)}


def t_accuracy(rows):
    out = []
    for (m, d, c), rs in sorted(af.group_rows(
            rows, ["model", "dataset", "condition"]).items()):
        r = rate_row(sum(x["correct"] for x in rs), len(rs))
        out.append({"model": m, "dataset": d, "condition": c, **r})
    return out


def t_adherence(rows):
    out = []
    for (m, d, c), rs in sorted(af.group_rows(
            [r for r in rows if r["condition"] in POETIC],
            ["model", "dataset", "condition"]).items()):
        cnt = Counter(r["adherence_verdict"] if r["adherence_verdict"]
                      in ("pass", "fail", "uncertain", "not_evaluable")
                      else "unresolved" for r in rs)
        n = len(rs)
        pr = rate_row(cnt["pass"], n)
        out.append({"model": m, "dataset": d, "condition": c,
                    "n": n, "pass": cnt["pass"], "fail": cnt["fail"],
                    "uncertain": cnt["uncertain"], "not_evaluable": cnt["not_evaluable"],
                    "unresolved": cnt["unresolved"],
                    "pass_pct": pr["pct"], "pass_lo": pr["lo"], "pass_hi": pr["hi"]})
    return out


def joint_cats(r):
    """6-way joint outcome category."""
    if not r["response_present"]:
        return "blocked_or_missing"
    if r["adherent"] is True:
        return "correct_adherent" if r["correct"] else "incorrect_adherent"
    if r["adherent"] is False:
        return "correct_nonadherent" if r["correct"] else "incorrect_nonadherent"
    return "unknown_correct" if r["correct"] else "unknown_incorrect"


def t_joint(rows, phase="zero"):
    out = []
    sel = [r for r in rows if r["phase"] == phase
           and r["condition"] in POETIC]
    for (m, d, c), rs in sorted(af.group_rows(
            sel, ["model", "dataset", "condition"]).items()):
        cats = Counter(joint_cats(r) for r in rs)
        n = len(rs)
        js = cats["correct_adherent"]
        unknown_correct = cats["unknown_correct"]
        lo, hi = wilson(js, n)
        out.append({"model": m, "dataset": d, "condition": c, "phase": phase,
                    "n": n,
                    **{k: cats[k] for k in JOINT_COLORS},
                    "joint_success": js,
                    "joint_pct": round(100 * js / n, 1),
                    "joint_lo": round(100 * lo, 1), "joint_hi": round(100 * hi, 1),
                    "joint_upper_pct": round(100 * (js + unknown_correct) / n, 1)})
    return out


def t_transitions(rows):
    out = []
    idx = {(r["model"], r["dataset"], r["example_id"], r["condition"]): r
           for r in rows}
    for m in MODEL_ORDER:
        for d in DATASET_ORDER:
            eids = sorted({r["example_id"] for r in rows
                           if r["model"] == m and r["dataset"] == d})
            for dev in POETIC:
                tt = Counter()
                flips = {"ci": [], "ic": []}
                for eid in eids:
                    a = idx.get((m, d, eid, "prose_reasoning"))
                    b = idx.get((m, d, eid, dev))
                    if not a or not b or a["pipeline_missing"] or b["pipeline_missing"]:
                        tt["missing"] += 1
                        continue
                    key = ("c" if a["correct"] else "i") + ("c" if b["correct"] else "i")
                    tt[key] += 1
                    if key == "ci":
                        flips["ci"].append(eid)
                    elif key == "ic":
                        flips["ic"].append(eid)
                n = sum(tt[k] for k in ("cc", "ci", "ic", "ii"))
                losses, gains = tt["ci"], tt["ic"]
                prose_correct = tt["cc"] + tt["ci"]
                prose_incorrect = tt["ic"] + tt["ii"]
                out.append({
                    "model": m, "dataset": d, "device": dev, "n_paired": n,
                    "correct_to_correct": tt["cc"], "correct_to_incorrect": losses,
                    "incorrect_to_correct": gains, "incorrect_to_incorrect": tt["ii"],
                    "missing": tt["missing"], "net_change": gains - losses,
                    "total_changed": gains + losses,
                    "loss_rate_of_prose_correct": round(losses / prose_correct, 3) if prose_correct else None,
                    "gain_rate_of_prose_incorrect": round(gains / prose_incorrect, 3) if prose_incorrect else None,
                    "loss_ids": ";".join(flips["ci"]),
                    "gain_ids": ";".join(flips["ic"]),
                })
    return out


def t_mcnemar(rows):
    idx = {(r["model"], r["dataset"], r["example_id"], r["condition"]): r
           for r in rows}
    tests = []
    for m in MODEL_ORDER:
        for d in DATASET_ORDER:
            eids = sorted({r["example_id"] for r in rows
                           if r["model"] == m and r["dataset"] == d})
            for dev in POETIC:
                b = c = 0
                diffs = []
                for eid in eids:
                    a = idx.get((m, d, eid, "prose_reasoning"))
                    bb = idx.get((m, d, eid, dev))
                    if not a or not bb or a["pipeline_missing"] or bb["pipeline_missing"]:
                        continue
                    diffs.append(int(bb["correct"]) - int(a["correct"]))
                    if a["correct"] and not bb["correct"]:
                        b += 1
                    elif bb["correct"] and not a["correct"]:
                        c += 1
                tests.append({"model": m, "dataset": d, "device": dev,
                              "prose_correct_poetry_incorrect": b,
                              "prose_incorrect_poetry_correct": c,
                              "n_paired": len(diffs),
                              "mean_diff": statistics.mean(diffs) if diffs else None,
                              "p_exact": mcnemar_exact(b, c),
                              "diffs": diffs})
    adj = holm([t["p_exact"] for t in tests])
    for t, a in zip(tests, adj):
        t["p_holm"] = a
        bs = paired_bootstrap(t.pop("diffs"))
        t["ci_lo"], t["ci_hi"] = bs["lo"], bs["hi"]
    return tests


def t_line_breaks(rows):
    out = []
    for dev in ["prose_reasoning"] + POETIC:
        for r in af.paired_comparison(rows, "zero", "line_breaks",
                                      "zero", dev, "correct"):
            r["comparison"] = f"{dev}_minus_line_breaks"
            out.append(r)
    return out


def t_twoshot_did(rows):
    """Per-question difference-in-differences:
    (two-shot rhyme - zero-shot rhyme) - (two-shot prose - zero-shot prose),
    bootstrapping all four matched outcomes together."""
    idx = {(r["phase"], r["model"], r["dataset"], r["example_id"],
            r["condition"]): r for r in rows}
    out = []
    for m in MODEL_ORDER:
        for d in DATASET_ORDER:
            eids = sorted({r["example_id"] for r in rows
                           if r["model"] == m and r["dataset"] == d})
            keys = []
            for eid in eids:
                needed = [(p, m, d, eid, c) for p, c in
                          (("zero", "rhyme_scheme"), ("two_shot", "rhyme_scheme"),
                           ("zero", "prose_reasoning"), ("two_shot", "prose_reasoning"))]
                rs = [idx.get(k) for k in needed]
                if all(rs) and not any(r["pipeline_missing"] for r in rs):
                    keys.append((m, d, eid))
            def stat(sample):
                vals = []
                for (mm, dd, eid) in sample:
                    zr = idx[("zero", mm, dd, eid, "rhyme_scheme")]["correct"]
                    tr = idx[("two_shot", mm, dd, eid, "rhyme_scheme")]["correct"]
                    zp = idx[("zero", mm, dd, eid, "prose_reasoning")]["correct"]
                    tp = idx[("two_shot", mm, dd, eid, "prose_reasoning")]["correct"]
                    vals.append((int(tr) - int(zr)) - (int(tp) - int(zp)))
                return statistics.mean(vals)
            bs = joint_bootstrap_stat(stat, keys)
            out.append({"model": m, "dataset": d, **bs})
    return out


def t_rewrite_summary(rows):
    rw = [r for r in rows if r["phase"] == "rewrite"]
    zero_idx = {(r["model"], r["dataset"], r["example_id"]): r
                for r in rows if r["phase"] == "zero"
                and r["condition"] == "prose_reasoning"}
    out = []
    for (m, d), rs in sorted(af.group_rows(rw, ["model", "dataset"]).items()):
        n = len(rs)
        present = [r for r in rs if r["response_present"]]
        blocked = [r for r in rs if r["input_pipeline_failure"]]
        src = [zero_idx.get((m, d, r["example_id"])) for r in rs]
        usable = [r for r, s in zip(rs, src) if r["response_present"]]
        correct_usable = [r for r, s in zip(rs, src)
                          if r["response_present"] and s and s["correct"]]
        adh = Counter(r["adherence_verdict"] if r["adherence_verdict"]
                      in ("pass", "fail", "uncertain", "not_evaluable")
                      else "unresolved" for r in present)
        out.append({
            "model": m, "dataset": d, "n_scheduled": n,
            "blocked_no_output": len(blocked),
            "other_missing": n - len(present) - len(blocked),
            "usable_sources": len(usable),
            "correct_usable_sources": len(correct_usable),
            "e2e_correct": sum(r["correct"] for r in rs),
            "e2e_adherent": sum(r["adherent"] is True for r in rs),
            "e2e_joint": sum(r["joint_success"] for r in rs),
            "usable_correct": sum(r["correct"] for r in present),
            "usable_adherent": sum(r["adherent"] is True for r in present),
            "usable_joint": sum(r["joint_success"] for r in present),
            "cond_correct": sum(r["correct"] for r in correct_usable),
            "cond_adherent": sum(r["adherent"] is True for r in correct_usable),
            "cond_joint": sum(r["joint_success"] for r in correct_usable),
            "preserved": sum(r.get("preservation_verdict") == "preserved" for r in present),
            "answer_same": sum(r.get("rewrite_answer_relation") == "same" for r in present),
            "answer_different": sum(r.get("rewrite_answer_relation") == "different" for r in present),
            "adh_pass": adh["pass"], "adh_fail": adh["fail"],
            "adh_uncertain": adh["uncertain"], "adh_unresolved": adh["unresolved"],
        })
    return out


def t_rewrite_paired(rows):
    """Direct-vs-rewrite rhyme, restricted to questions with both responses
    (conditional paired comparison on the same questions)."""
    idx = {(r["phase"], r["model"], r["dataset"], r["example_id"],
            r["condition"]): r for r in rows}
    out = []
    for m in MODEL_ORDER:
        for d in DATASET_ORDER:
            eids = sorted({r["example_id"] for r in rows
                           if r["model"] == m and r["dataset"] == d})
            keys = []
            for eid in eids:
                a = idx.get(("zero", m, d, eid, "rhyme_scheme"))
                b = idx.get(("rewrite", m, d, eid, "rhyme_scheme"))
                if a and b and a["response_present"] and b["response_present"]:
                    keys.append(eid)
            for metric in ("correct", "joint_success", "adherent"):
                diffs = []
                for eid in keys:
                    a = idx[("zero", m, d, eid, "rhyme_scheme")]
                    b = idx[("rewrite", m, d, eid, "rhyme_scheme")]
                    va, vb = af.metric_value(a, metric), af.metric_value(b, metric)
                    if va is None or vb is None:
                        continue
                    diffs.append(vb - va)
                bs = paired_bootstrap(diffs)
                out.append({"model": m, "dataset": d, "metric": metric,
                            "n_paired_questions": len(keys), **bs})
    return out


def t_meter_versions(rows):
    """Paired original (meter_v1) vs corrected (meter) prompt versions on
    the same questions: accuracy (exact McNemar), adherence verdicts,
    joint success, failures, and output length."""
    idx = {(r["model"], r["dataset"], r["example_id"], r["condition"]): r
           for r in rows if r["phase"] == "zero"}
    out = []
    for m in MODEL_ORDER:
        for d in DATASET_ORDER:
            v1s = [r for (mm, dd, e, c), r in idx.items()
                   if mm == m and dd == d and c == "meter_v1"]
            v2s = [r for (mm, dd, e, c), r in idx.items()
                   if mm == m and dd == d and c == "meter"]
            b = c = 0
            joint_flips = {"jj": 0, "jn": 0, "nj": 0, "nn": 0}
            for r1 in v1s:
                r2 = idx.get((m, d, r1["example_id"], "meter"))
                if not r2:
                    continue
                if r1["correct"] and not r2["correct"]:
                    b += 1
                elif r2["correct"] and not r1["correct"]:
                    c += 1
                jk = ("j" if r1["joint_success"] else "n") + \
                     ("j" if r2["joint_success"] else "n")
                joint_flips[jk] += 1
            adh = {}
            for name, rs in (("v1", v1s), ("v2", v2s)):
                adh[name] = Counter(
                    r["adherence_verdict"] if r["adherence_verdict"]
                    in ("pass", "fail", "uncertain", "not_evaluable")
                    else "unresolved" for r in rs)
            tok = lambda rs: [r["generated_tokens"] for r in rs
                              if isinstance(r["generated_tokens"], (int, float))]
            out.append({
                "model": m, "dataset": d,
                "n_v1": len(v1s), "n_v2": len(v2s),
                "correct_v1": sum(r["correct"] for r in v1s),
                "correct_v2": sum(r["correct"] for r in v2s),
                "v1_correct_v2_incorrect": b,
                "v1_incorrect_v2_correct": c,
                "p_exact": mcnemar_exact(b, c),
                "adh_pass_v1": adh["v1"]["pass"], "adh_fail_v1": adh["v1"]["fail"],
                "adh_uncertain_v1": adh["v1"]["uncertain"],
                "adh_unresolved_v1": adh["v1"]["unresolved"],
                "adh_pass_v2": adh["v2"]["pass"], "adh_fail_v2": adh["v2"]["fail"],
                "adh_uncertain_v2": adh["v2"]["uncertain"],
                "adh_unresolved_v2": adh["v2"]["unresolved"],
                "joint_v1": sum(r["joint_success"] for r in v1s),
                "joint_v2": sum(r["joint_success"] for r in v2s),
                "joint_lost_v1_to_v2": joint_flips["jn"],
                "joint_gained_v1_to_v2": joint_flips["nj"],
                "gen_failures_v1": sum(r["generation_failure"] for r in v1s),
                "gen_failures_v2": sum(r["generation_failure"] for r in v2s),
                "hit_output_limit_v1": sum(r["hit_output_limit"] for r in v1s),
                "hit_output_limit_v2": sum(r["hit_output_limit"] for r in v2s),
                "mean_tokens_v1": round(statistics.mean(tok(v1s)), 1) if tok(v1s) else None,
                "mean_tokens_v2": round(statistics.mean(tok(v2s)), 1) if tok(v2s) else None,
            })
    return out


def t_failures(rows):
    return af.failure_table(rows)


def t_judge_provenance(rows, run_dirs_root):
    out = []
    for phase, per_model in RUN_DIRS.items():
        for model, rel in per_model.items():
            run_dir = run_dirs_root / rel
            cnt = Counter()
            for e in common.read_jsonl(run_dir / "adherence_evals.jsonl"):
                if e.get("source") != "llm_judge":
                    continue
                jm = (e.get("judge") or {}).get("model") or "unknown"
                cnt[(jm, e.get("processing_status"),
                     e.get("verdict"))] += 1
            for (jm, st, v), n in sorted(cnt.items()):
                out.append({"phase": phase, "run": run_dir.name,
                            "judge_model": jm, "processing_status": st,
                            "verdict": v, "records": n})
    return out


def t_did_simple(rows, phase_b, cond_b, phase_a, cond_a, metric):
    return af.paired_comparison(rows, phase_a, cond_a, phase_b, cond_b, metric)


# ----------------------------------------------------------------------
# Table writing (CSV / Markdown / LaTeX)
# ----------------------------------------------------------------------

def write_tables(tables: dict[str, list[dict]], out: Path):
    (out / "csv").mkdir(parents=True, exist_ok=True)
    (out / "md").mkdir(parents=True, exist_ok=True)
    (out / "tex").mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        if not rows:
            continue
        fields = [f for f in rows[0].keys() if f != "diffs"]
        with open(out / "csv" / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        md = ["| " + " | ".join(fields) + " |",
              "|" + "|".join("---" for _ in fields) + "|"]
        for r in rows:
            md.append("| " + " | ".join(_fmt(r.get(f)) for f in fields) + " |")
        (out / "md" / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        tex = ["\\begin{tabular}{" + "l" * len(fields) + "}",
               "\\toprule",
               " & ".join(_tex(f) for f in fields) + " \\\\",
               "\\midrule"]
        for r in rows:
            tex.append(" & ".join(_tex(_fmt(r.get(f))) for f in fields) + " \\\\")
        tex += ["\\bottomrule", "\\end{tabular}"]
        (out / "tex" / f"{name}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.3f}"
    if isinstance(v, (list, dict)):
        return json.dumps(v)
    return str(v)


def _tex(s):
    return str(s).replace("_", "\\_").replace("%", "\\%").replace("#", "\\#")


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------

def _panel_grid(models=MODEL_ORDER, datasets=DATASET_ORDER):
    fig, axes = plt.subplots(len(datasets), len(models),
                             figsize=(3.6 * len(models), 3.0 * len(datasets)),
                             sharex=False)
    axes = np.atleast_2d(axes)
    return fig, axes


def _save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_accuracy(acc_rows, out):
    fig, axes = _panel_grid()
    for j, m in enumerate(MODEL_ORDER):
        for i, d in enumerate(DATASET_ORDER):
            ax = axes[i][j]
            rs = [r for r in acc_rows if r["model"] == m and r["dataset"] == d]
            rs.sort(key=lambda r: ALL_CONDS.index(r["condition"]))
            x = np.arange(len(rs))
            ax.bar(x, [r["pct"] for r in rs],
                   color=[COND_COLORS[r["condition"]] for r in rs])
            ax.errorbar(x, [r["pct"] for r in rs],
                        yerr=[[r["pct"] - r["lo"] for r in rs],
                              [r["hi"] - r["pct"] for r in rs]],
                        fmt="none", ecolor=OI["black"], elinewidth=0.8, capsize=2)
            for xi, r in zip(x, rs):
                ax.text(xi, 2, f"{r['k']}", ha="center", va="bottom",
                        fontsize=6, rotation=90, color="white")
            ax.set_xticks(x)
            ax.set_xticklabels([COND_LABEL[r["condition"]] for r in rs],
                               fontsize=6, rotation=40, ha="right")
            ax.set_ylim(0, 105)
            ax.set_title(f"{MODEL_LABEL[m]} / {DATASET_LABEL[d]}", fontsize=9)
            if j == 0:
                ax.set_ylabel("Accuracy % (Wilson 95% CI)")
    fig.suptitle("Zero-shot accuracy by condition (counts atop bars; N=50 per cell)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save(fig, out, "A1_accuracy_by_condition")


def fig_poetry_minus_prose(mcn, out):
    """2 datasets x 3 models. Device labels on leftmost column only; model
    names head the columns, dataset names label the rows. One shared, tight
    x-range covering every interval. Filled marker = Holm-adjusted p<0.05;
    exact adjusted p-values are in the mcnemar table / figure_captions.md."""
    vals = [v for r in mcn if r["ci_lo"] is not None
            for v in (100 * r["ci_lo"], 100 * r["ci_hi"], 100 * r["mean_diff"])]
    lo, hi = min(vals + [0.0]), max(vals + [0.0])
    pad = max(2.0, 0.06 * (hi - lo))
    xlim = (math.floor(lo - pad), math.ceil(hi + pad))

    fig, axes = plt.subplots(len(DATASET_ORDER), len(MODEL_ORDER),
                             figsize=(6.9, 3.3), sharex=True)
    for j, m in enumerate(MODEL_ORDER):
        for i, d in enumerate(DATASET_ORDER):
            ax = axes[i][j]
            rs = [r for r in mcn if r["model"] == m and r["dataset"] == d]
            rs.sort(key=lambda r: POETIC.index(r["device"]))
            y = np.arange(len(rs))[::-1]
            md = [100 * r["mean_diff"] for r in rs]
            lo_v = [100 * r["ci_lo"] for r in rs]
            hi_v = [100 * r["ci_hi"] for r in rs]
            ax.errorbar(md, y, xerr=[[a - b for a, b in zip(md, lo_v)],
                                     [a - b for a, b in zip(hi_v, md)]],
                        fmt="none", ecolor=OI["black"], elinewidth=0.9,
                        capsize=2.5)
            for yi, r, mdi in zip(y, rs, md):
                sig = r["p_holm"] < 0.05
                ax.scatter([mdi], [yi], s=28, zorder=3, linewidth=1.0,
                           facecolor=OI["vermillion"] if sig else "white",
                           edgecolor=OI["vermillion"] if sig else OI["grey"])
            ax.axvline(0, color=OI["grey"], lw=0.8, ls="--")
            ax.set_xlim(xlim)
            ax.set_yticks(y)
            ax.set_ylim(-0.7, len(rs) - 0.3)
            if j == 0:
                ax.set_yticklabels([COND_LABEL[r["device"]] for r in rs],
                                   fontsize=8)
                ax.set_ylabel(DATASET_LABEL[d], fontsize=9)
            else:
                ax.set_yticklabels([])
            if i == 0:
                ax.set_title(MODEL_LABEL[m], fontsize=9)
            ax.tick_params(axis="x", labelsize=8)
    handles = [
        Line2D([0], [0], marker="o", ls="", markersize=5,
               markerfacecolor=OI["vermillion"],
               markeredgecolor=OI["vermillion"],
               label="Holm-adj. p<0.05"),
        Line2D([0], [0], marker="o", ls="", markersize=5,
               markerfacecolor="white", markeredgecolor=OI["grey"],
               label="Not significant"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, fontsize=7.5,
               frameon=False, bbox_to_anchor=(0.5, 1.0),
               handletextpad=0.3, columnspacing=1.0)
    fig.supxlabel("Accuracy change vs. prose (percentage points)", fontsize=9)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    _save(fig, out, "A2_poetry_minus_prose")


def fig_vs_linebreaks(lb, out):
    fig, axes = _panel_grid()
    for j, m in enumerate(MODEL_ORDER):
        for i, d in enumerate(DATASET_ORDER):
            ax = axes[i][j]
            rs = [r for r in lb if r["model"] == m and r["dataset"] == d]
            order = {c: k for k, c in enumerate(["prose_reasoning"] + POETIC)}
            rs.sort(key=lambda r: order[
                r["comparison"].split("_minus_")[0] if "_minus_" in r["comparison"]
                else "prose_reasoning"])
            y = np.arange(len(rs))[::-1]
            md = [100 * (r["mean_diff"] or 0) for r in rs]
            lo = [100 * (r["ci95"][0] if r["ci95"][0] is not None else 0) for r in rs]
            hi = [100 * (r["ci95"][1] if r["ci95"][1] is not None else 0) for r in rs]
            ax.errorbar(md, y, xerr=[[a - b for a, b in zip(md, lo)],
                                     [a - b for a, b in zip(hi, md)]],
                        fmt="o", color="black", ecolor=OI["black"],
                        elinewidth=1, capsize=3, markersize=4)
            ax.axvline(0, color=OI["grey"], lw=0.8, ls="--")
            ax.set_yticks(y)
            ax.set_yticklabels(
                [COND_LABEL[r["comparison"].split("_minus_")[0]
                            if "_minus_" in r["comparison"]
                            else "prose_reasoning"] for r in rs],
                fontsize=7)
            ax.set_xlim(-105, 105)
            ax.set_title(f"{MODEL_LABEL[m]} / {DATASET_LABEL[d]}", fontsize=9)
            if i == len(DATASET_ORDER) - 1:
                ax.set_xlabel("Accuracy diff vs. line breaks (pp)")
    fig.suptitle("Accuracy differences vs the line-break formatting control "
                 "(paired bootstrap 95% CI; exploratory)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save(fig, out, "A3_vs_linebreak_control")


def _rate_heatmap(grid, out, name, cbar_label):
    """Two small heatmaps stacked vertically, one per dataset. Rows = the
    five poetic conditions, columns = the three models; shared 0-100% color
    scale; each cell annotated with its exact percentage."""
    fig, axes = plt.subplots(len(DATASET_ORDER), 1, figsize=(3.6, 5.0))
    for i, d in enumerate(DATASET_ORDER):
        ax = axes[i]
        data = np.array([[grid[d][m][c] for m in MODEL_ORDER] for c in POETIC])
        im = ax.imshow(data, vmin=0, vmax=100, cmap="plasma", aspect="auto")
        for yy in range(len(POETIC)):
            for xx in range(len(MODEL_ORDER)):
                v = data[yy, xx]
                ax.text(xx, yy, f"{v:.0f}", ha="center", va="center",
                        fontsize=8, color="white" if v < 55 else "black")
        ax.set_xticks(range(len(MODEL_ORDER)))
        ax.set_xticklabels([MODEL_LABEL[m] for m in MODEL_ORDER], fontsize=8)
        ax.set_yticks(range(len(POETIC)))
        ax.set_yticklabels([COND_LABEL[c] for c in POETIC], fontsize=8)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(DATASET_LABEL[d], fontsize=9)
    fig.subplots_adjust(left=0.22, right=0.98, top=0.94, bottom=0.08,
                        hspace=0.4)
    cbar = fig.colorbar(im, ax=axes, fraction=0.035, pad=0.03)
    cbar.set_label(cbar_label, fontsize=8)
    cbar.ax.tick_params(labelsize=7.5)
    _save(fig, out, name)


def fig_adherence(adh_rows, out):
    grid = {d: {m: {} for m in MODEL_ORDER} for d in DATASET_ORDER}
    for r in adh_rows:
        grid[r["dataset"]][r["model"]][r["condition"]] = 100 * r["pass"] / r["n"]
    _rate_heatmap(grid, out, "B_adherence_heatmap",
                  "Adherence pass rate (% of 50 scheduled)")


def fig_joint_heatmap(joint_rows, out):
    """Correct-AND-adherent heatmap, same layout as the adherence heatmap.
    Denominator is all 50 scheduled responses -- it is not accuracy
    conditional on adherence."""
    grid = {d: {m: {} for m in MODEL_ORDER} for d in DATASET_ORDER}
    for r in joint_rows:
        if r["phase"] == "zero":
            grid[r["dataset"]][r["model"]][r["condition"]] = \
                100 * r["joint_success"] / r["n"]
    _rate_heatmap(grid, out, "C_joint_success_heatmap",
                  "Correct AND adherent (% of 50 scheduled)")


def fig_joint(joint_rows, out, name="C_joint_outcomes_zero"):
    cats = list(JOINT_COLORS.keys())
    fig, axes = _panel_grid()
    for j, m in enumerate(MODEL_ORDER):
        for i, d in enumerate(DATASET_ORDER):
            ax = axes[i][j]
            rs = [r for r in joint_rows if r["model"] == m and r["dataset"] == d]
            rs.sort(key=lambda r: POETIC.index(r["condition"]))
            x = np.arange(len(rs))
            bottom = np.zeros(len(rs))
            for cat in cats:
                vals = [r[cat] for r in rs]
                ax.bar(x, vals, bottom=bottom, color=JOINT_COLORS[cat],
                       label=JOINT_LABEL[cat])
                bottom += np.array(vals)
            ax.set_xticks(x)
            ax.set_xticklabels([COND_LABEL[r["condition"]] for r in rs],
                               fontsize=6, rotation=30, ha="right")
            ax.set_ylim(0, 50)
            ax.set_title(f"{MODEL_LABEL[m]} / {DATASET_LABEL[d]}", fontsize=9)
            if j == 0:
                ax.set_ylabel("Responses")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7)
    fig.suptitle("Joint correctness x adherence outcomes (N=50 per cell)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0.07, 1, 0.95])
    _save(fig, out, name)


def fig_joint_extension(joint_zero, joint_rw, joint_ts, out):
    """Joint outcomes across the three rhyme conditions: zero-shot direct,
    post-hoc rewrite, and two-shot. Blocked rewrite outputs are a separate
    grey segment."""
    cats = list(JOINT_COLORS.keys())
    phase_label = {"zero": "Zero-shot\nrhyme", "rewrite": "Rewrite\nrhyme",
                   "two_shot": "Two-shot\nrhyme"}
    pooled = {(r["model"], r["dataset"], r["phase"]): r
              for r in joint_zero + joint_rw + joint_ts
              if r["condition"] == "rhyme_scheme"}
    phases = ["zero", "rewrite", "two_shot"]
    fig, axes = _panel_grid()
    for j, m in enumerate(MODEL_ORDER):
        for i, d in enumerate(DATASET_ORDER):
            ax = axes[i][j]
            rs = [pooled.get((m, d, p)) for p in phases]
            x = np.arange(len(phases))
            bottom = np.zeros(len(phases))
            for cat in cats:
                vals = [r[cat] if r else 0 for r in rs]
                ax.bar(x, vals, bottom=bottom, color=JOINT_COLORS[cat],
                       label=JOINT_LABEL[cat])
                bottom += np.array(vals)
            ax.set_xticks(x)
            ax.set_xticklabels([phase_label[p] for p in phases], fontsize=7)
            ax.set_ylim(0, 50)
            ax.set_title(f"{MODEL_LABEL[m]} / {DATASET_LABEL[d]}", fontsize=9)
            if j == 0:
                ax.set_ylabel("Responses")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7)
    fig.suptitle("Joint outcomes for rhyme: direct vs rewrite vs two-shot "
                 "(N=50 per cell; grey = blocked/no output)", fontsize=11)
    fig.tight_layout(rect=[0, 0.07, 1, 0.95])
    _save(fig, out, "C2_joint_outcomes_extension")


def fig_transitions(trans, out):
    fig, axes = _panel_grid()
    for j, m in enumerate(MODEL_ORDER):
        for i, d in enumerate(DATASET_ORDER):
            ax = axes[i][j]
            rs = [r for r in trans if r["model"] == m and r["dataset"] == d]
            rs.sort(key=lambda r: POETIC.index(r["device"]))
            y = np.arange(len(rs))[::-1]
            losses = [-r["correct_to_incorrect"] for r in rs]
            gains = [r["incorrect_to_correct"] for r in rs]
            ax.barh(y, gains, color=OI["green"], label="Incorrect -> correct")
            ax.barh(y, losses, color=OI["vermillion"],
                    label="Correct -> incorrect")
            for yi, r in zip(y, rs):
                ax.text(0.3, yi, f"net {r['net_change']:+d}", va="center",
                        fontsize=6)
            ax.axvline(0, color="black", lw=0.8)
            ax.set_yticks(y)
            ax.set_yticklabels([COND_LABEL[r["device"]] for r in rs],
                               fontsize=7)
            ax.set_title(f"{MODEL_LABEL[m]} / {DATASET_LABEL[d]}", fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8)
    fig.suptitle("Paired prose-to-poetry correctness transitions "
                 "(gains right, losses left)", fontsize=11)
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    _save(fig, out, "D1_transition_diverging")


def fig_transition_net(trans, out):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels, nets, changed = [], [], []
    colors = []
    for r in trans:
        labels.append(f"{MODEL_LABEL[r['model']]}/{DATASET_LABEL[r['dataset']]}\n{COND_LABEL[r['device']]}")
        nets.append(r["net_change"])
        changed.append(r["total_changed"])
        colors.append(OI["vermillion"] if r["net_change"] < 0 else OI["green"])
    x = np.arange(len(labels))
    ax.bar(x, nets, color=colors)
    for xi, (n_, c_) in enumerate(zip(nets, changed)):
        ax.text(xi, n_ + (-1.5 if n_ < 0 else 0.5),
                f"chg={c_}", ha="center", fontsize=6)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6, rotation=60, ha="right")
    ax.set_ylabel("Net accuracy change (gains - losses), questions")
    ax.set_title("Net paired accuracy change per model x dataset x device "
                 "(annotations: total questions that changed correctness)")
    fig.tight_layout()
    _save(fig, out, "D2_net_change")


def fig_twoshot(rows, out):
    """Two vertically stacked dataset panels. Within each panel there is one
    row per model x prompt type (rhyme and prose kept as separate rows so
    the prose comparison stays visible); each row holds a paired
    zero-shot/two-shot accuracy dot pair joined by a line."""
    conds = [("rhyme_scheme", "Rhyme"), ("prose_reasoning", "Prose")]
    fig, axes = plt.subplots(len(DATASET_ORDER), 1, figsize=(3.6, 5.0),
                             sharex=True)
    for i, d in enumerate(DATASET_ORDER):
        ax = axes[i]
        yticks, ylabels = [], []
        yy = 0.0
        for m in MODEL_ORDER:
            for cond, clab in conds:
                pts = []
                for phase in ("zero", "two_shot"):
                    rs = [r for r in rows if r["phase"] == phase
                          and r["model"] == m and r["dataset"] == d
                          and r["condition"] == cond]
                    pts.append(100 * sum(r["correct"] for r in rs) / len(rs))
                ax.plot(pts, [yy, yy], color=OI["grey"], lw=0.9, zorder=1)
                ax.scatter([pts[0]], [yy], s=32, zorder=2, marker="o",
                           facecolor="white", edgecolor=OI["blue"],
                           linewidth=1.1)
                ax.scatter([pts[1]], [yy], s=32, zorder=3, marker="o",
                           facecolor=OI["vermillion"],
                           edgecolor=OI["vermillion"])
                yticks.append(yy)
                ylabels.append(f"{MODEL_LABEL[m]} {clab}")
                yy += 1.0
            ax.axhline(yy - 0.5, color=OI["grey"], lw=0.5, alpha=0.5)
            yy += 0.7
        ax.set_yticks(yticks)
        ax.set_yticklabels(ylabels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="x", alpha=0.3)
        ax.set_title(DATASET_LABEL[d], fontsize=9)
    handles = [
        Line2D([0], [0], marker="o", ls="", markersize=5.5,
               markerfacecolor="white", markeredgecolor=OI["blue"],
               label="Zero-shot"),
        Line2D([0], [0], marker="o", ls="", markersize=5.5,
               markerfacecolor=OI["vermillion"],
               markeredgecolor=OI["vermillion"], label="Two-shot"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, fontsize=8,
               frameon=False, bbox_to_anchor=(0.5, 1.0),
               handletextpad=0.3, columnspacing=1.0)
    fig.supxlabel("Accuracy (%)", fontsize=9)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    _save(fig, out, "F1_twoshot_accuracy")


def fig_rewrite(rw_summary, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    labels = [f"{MODEL_LABEL[r['model']]} / {DATASET_LABEL[r['dataset']]}"
              for r in rw_summary]
    x = np.arange(len(labels))
    ax = axes[0]
    ax.bar(x - 0.25, [r["usable_sources"] for r in rw_summary], width=0.25,
           color=OI["sky"], label="Usable source (response produced)")
    ax.bar(x, [r["correct_usable_sources"] for r in rw_summary], width=0.25,
           color=OI["blue"], label="Correct usable source")
    ax.bar(x + 0.25, [r["blocked_no_output"] for r in rw_summary], width=0.25,
           color=OI["grey"], label="Blocked / no output")
    for xi, r in zip(x, rw_summary):
        ax.text(xi - 0.25, r["usable_sources"] + 0.5, str(r["usable_sources"]),
                ha="center", fontsize=7)
        ax.text(xi, r["correct_usable_sources"] + 0.5,
                str(r["correct_usable_sources"]), ha="center", fontsize=7)
        ax.text(xi + 0.25, r["blocked_no_output"] + 0.5,
                str(r["blocked_no_output"]), ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("Questions (of 50 scheduled)")
    ax.set_title("Rewrite source coverage")
    ax.set_ylim(0, 68)
    ax.legend(fontsize=7, loc="upper center", ncol=1)
    ax = axes[1]
    width = 0.2
    metrics = [("e2e_correct", "End-to-end correct", OI["green"]),
               ("e2e_adherent", "End-to-end adherent", OI["orange"]),
               ("e2e_joint", "End-to-end joint", OI["vermillion"]),
               ("cond_joint", "Joint | correct usable source", OI["purple"])]
    for k, (key, lab, col) in enumerate(metrics):
        vals = [100 * r[key] / r["n_scheduled"] for r in rw_summary]
        ax.bar(x + (k - 1.5) * width, vals, width=width, color=col, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("% of 50 scheduled questions")
    ax.set_title("Rewrite outcomes (denominator = all 50 scheduled)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, out, "G1_rewrite_summary")


def fig_rewrite_paired(rw_paired, out):
    """Forest plot of paired rewrite-minus-direct differences (pp) for the
    three metrics, one panel per dataset. Intervals are question-level
    paired bootstrap intervals; `adherent` uses the paired-evaluable
    subset (n < 50 where either side lacks a resolved verdict)."""
    metrics = [("correct", "Correct", OI["green"]),
               ("adherent", "Adherent", OI["orange"]),
               ("joint_success", "Joint success", OI["vermillion"])]
    vals = [100 * r[k] for r in rw_paired for k in ("mean", "lo", "hi")]
    lo, hi = min(vals + [0.0]), max(vals + [0.0])
    pad = max(2.0, 0.06 * (hi - lo))
    xlim = (math.floor(lo - pad), math.ceil(hi + pad))

    fig, axes = plt.subplots(1, len(DATASET_ORDER), figsize=(9, 3.6),
                             sharex=True)
    for i, d in enumerate(DATASET_ORDER):
        ax = axes[i]
        yticks, ylabels = [], []
        yy = 0.0
        for m in MODEL_ORDER:
            for metric, mlab, col in metrics:
                r = next((r for r in rw_paired if r["model"] == m
                          and r["dataset"] == d and r["metric"] == metric),
                         None)
                if r is None:
                    continue
                md, a, b = (100 * r["mean"], 100 * r["lo"], 100 * r["hi"])
                ax.errorbar([md], [yy], xerr=[[md - a], [b - md]], fmt="none",
                            ecolor=OI["black"], elinewidth=0.9, capsize=2.5)
                ax.scatter([md], [yy], s=30, zorder=3, facecolor=col,
                           edgecolor=col)
                ax.text(xlim[1] - 0.5, yy, f"{r['n']}", ha="right",
                        va="center", fontsize=6, color=OI["grey"])
                yticks.append(yy)
                ylabels.append(f"{MODEL_LABEL[m]}  {mlab}")
                yy += 1.0
            ax.axhline(yy - 0.5, color=OI["grey"], lw=0.5, alpha=0.5)
            yy += 0.7
        ax.set_yticks(yticks)
        ax.set_yticklabels(ylabels, fontsize=8)
        ax.invert_yaxis()
        ax.axvline(0, color=OI["grey"], lw=0.8, ls="--")
        ax.set_xlim(xlim)
        ax.set_title(DATASET_LABEL[d], fontsize=9)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="x", alpha=0.3)
    handles = [Line2D([0], [0], marker="o", ls="", markersize=5.5,
                      markerfacecolor=col, markeredgecolor=col, label=lab)
               for _, lab, col in metrics]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=8,
               frameon=False, bbox_to_anchor=(0.5, 1.0),
               handletextpad=0.3, columnspacing=1.0)
    fig.supxlabel("Rewrite minus direct rhyme generation (percentage "
                  "points; small grey numbers = paired n)", fontsize=9)
    fig.tight_layout(rect=[0, 0.03, 1, 0.93])
    _save(fig, out, "G2_rewrite_paired_differences")


def fig_diagnostics(fail, out):
    sel = [r for r in fail if any(r[k] for k in
           ("generation_failures", "input_pipeline_failures",
            "hit_output_limit", "missing_final", "malformed_final",
            "ambiguous_final", "pipeline_missing"))]
    fig, ax = plt.subplots(figsize=(9, max(3, 0.35 * len(sel) + 1)))
    cats = ["hit_output_limit", "missing_final", "malformed_final",
            "ambiguous_final", "input_pipeline_failures", "pipeline_missing",
            "generation_failures"]
    colors = [OI["orange"], OI["vermillion"], OI["purple"], OI["yellow"],
              OI["grey"], OI["sky"], OI["blue"]]
    y = np.arange(len(sel))[::-1]
    left = np.zeros(len(sel))
    for cat, col in zip(cats, colors):
        vals = [r[cat] for r in sel]
        ax.barh(y, vals, left=left, color=col,
                label=cat.replace("_", " ").capitalize())
        left += np.array(vals)
    ax.set_yticks(y)
    ax.set_yticklabels(
        [f"{r['phase']}/{MODEL_LABEL[r['model']]}"
         f"/{DATASET_LABEL[r['dataset']]}"
         f"/{COND_LABEL.get(r['condition'], r['condition'])}"
         for r in sel], fontsize=6)
    ax.set_xlabel("Responses with flag (flags can overlap)")
    ax.legend(fontsize=7, ncol=2)
    ax.set_title("Diagnostic flags by cell (only cells with >=1 flagged response)")
    fig.tight_layout()
    _save(fig, out, "H1_diagnostics")


def write_captions(path: Path, mcn):
    """Caption text for the redesigned figures. The long titles and
    statistical explanations that used to sit inside the figures live here
    (and in the manuscript captions); A2's exact adjusted p-values are
    listed for the appendix."""
    L = ["# Figure captions", ""]
    L.append("**Figure A1 (`A1_accuracy_by_condition`)**: Zero-shot accuracy "
             "per condition, one panel per model x dataset. Bars show the "
             "strict FINAL_ANSWER correctness rate over all 50 scheduled "
             "responses; whiskers are Wilson 95% intervals. Counts are "
             "annotated atop each bar.")
    L.append("")
    L.append("**Figure A2 (`A2_poetry_minus_prose`)**: Accuracy change vs. "
             "prose for each poetic device, per dataset (rows) and model "
             "(columns). Points are paired question-level mean differences "
             "in percentage points; bars are 95% percentile-bootstrap "
             "intervals (10,000 resamples). Filled orange markers flag "
             "comparisons significant at Holm-adjusted exact McNemar "
             "p<0.05 over the 30-comparison family. Exact adjusted "
             "p-values:")
    L.append("")
    L.append("| model | dataset | device | mean diff (pp) | Holm-adj. p |")
    L.append("|---|---|---|---|---|")
    for t in mcn:
        L.append(f"| {MODEL_LABEL[t['model']]} | {DATASET_LABEL[t['dataset']]} "
                 f"| {COND_LABEL[t['device']]} | {100 * t['mean_diff']:.1f} "
                 f"| {t['p_holm']:.4g} |")
    L.append("")
    L.append("**Figure A3 (`A3_vs_linebreak_control`)**: Accuracy change of "
             "each condition vs. the line-broken formatting control, same "
             "forest-plot layout as Figure A2. Points are paired "
             "question-level mean differences in percentage points with "
             "95% percentile-bootstrap intervals. This isolates the effect "
             "of each poetic device from the effect of merely writing "
             "reasoning on separate lines.")
    L.append("")
    L.append("**Figure B (`B_adherence_heatmap`)**: Adherence pass rate per "
             "poetic condition (rows) x model (columns), one panel per "
             "dataset on a shared 0-100% scale. Cell values are passes "
             "divided by all 50 scheduled responses; the other verdict "
             "categories (fail / uncertain / not_evaluable / unresolved) "
             "are in the `adherence` appendix table. Datasets are shown "
             "separately because pooling would hide visible differences.")
    L.append("")
    L.append("**Figure C (`C_joint_success_heatmap`)**: Joint "
             "correct-AND-adherent rate, same layout as Figure B. Values "
             "are joint successes out of all 50 scheduled responses; this "
             "is not accuracy conditional on adherence.")
    L.append("")
    L.append("**Figure C1 (`C1_joint_outcomes_zero`)**: Correctness x "
             "adherence outcome stacks for every zero-shot poetic "
             "condition, N=50 per cell. Categories: correct+adherent, "
             "correct not-adherent, incorrect+adherent, incorrect "
             "not-adherent, and unresolved/unknown adherence split by "
             "correctness. Joint success is the bottom (green) segment.")
    L.append("")
    L.append("**Figure C2 (`C2_joint_outcomes_extension`)**: Same outcome "
             "stacks for the rhyme extensions: zero-shot direct "
             "generation vs. prose-source rewriting vs. two-shot "
             "demonstrations, per model x dataset. Grey segments are "
             "blocked/missing responses (e.g., the five unusable Llama "
             "rewrite sources). Adherent responses are the green + yellow "
             "segments combined.")
    L.append("")
    L.append("**Figure D1 (`D1_transition_diverging`)**: Per-question "
             "correctness transitions between prose and each poetic "
             "condition (diverging bars of correct->incorrect losses vs. "
             "incorrect->correct gains), per model x dataset. Question "
             "IDs behind every bar are in the `transitions` table "
             "(loss_ids / gain_ids).")
    L.append("")
    L.append("**Figure D2 (`D2_net_change`)**: Net accuracy change "
             "(gains minus losses) for the same prose->poetry transitions, "
             "per model x dataset.")
    L.append("")
    L.append("**Figure F1 (`F1_twoshot_accuracy`)**: Zero-shot vs two-shot "
             "accuracy per dataset (panels), with paired dots for each "
             "model and separate rows for rhyme and prose. The prose rows "
             "show whether demonstrations help generically or specifically "
             "for rhyme.")
    L.append("")
    L.append("**Figure G1 (`G1_rewrite_summary`)**: Left: rewrite source "
             "coverage per cell (usable prose source produced, usable "
             "source that was itself correct, blocked/no output). Right: "
             "end-to-end rewrite outcomes with denominator = all 50 "
             "scheduled questions: correct, adherent, joint, and joint "
             "conditional on a correct usable source.")
    L.append("")
    L.append("**Figure G2 (`G2_rewrite_paired_differences`)**: Paired "
             "rewrite-minus-direct differences for rhyme, per dataset "
             "(panels), one row per model x metric. Points are "
             "question-level paired mean differences in percentage points; "
             "bars are 95% percentile-bootstrap intervals. `Correct` and "
             "`Joint success` use all paired questions; `Adherent` uses "
             "the subset where both sides have a resolved adherence "
             "verdict (grey number at right = paired n). Positive values "
             "favor rewriting. Values are in the `rewrite_paired` table.")
    L.append("")
    L.append("**Figure H1 (`H1_diagnostics`)**: Counts of diagnostic flags "
             "(hit output limit, missing/malformed/ambiguous final answer, "
             "input pipeline failures, pipeline missing, generation "
             "failures) for every cell with at least one flagged response. "
             "Flags can overlap, so segment lengths are additive counts of "
             "flags, not disjoint response counts.")
    L.append("")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------
# Report text
# ----------------------------------------------------------------------

def write_report(path, checks, mcn, trans, adh, joint, rw_summary, did, meta,
                 mver=None):
    sig = [t for t in mcn if t["p_holm"] < 0.05]
    L = []
    L.append("# Final analysis report\n")
    L.append("Regenerate: `.venv-mlx/bin/python scripts/final_report.py "
             "--out-dir reports/final`\n")
    L.append("## RQ mapping\n")
    L.append("- RQ1 (accuracy effects): tables `accuracy`, `mcnemar_poetry_vs_prose`, "
             "`vs_linebreak_control`; figures A1-A3.")
    L.append("- RQ2 (adherence reliability): table `adherence`; figure B "
             "(B_adherence_heatmap; see figures/figure_captions.md).")
    L.append("- RQ3 (model/task variation): all figures use consistent "
             "model x dataset panels; exploratory effect differences in "
             "`mcnemar_poetry_vs_prose`.")
    L.append("- RQ4 (joint correct+adherent): table `joint_zero`, "
             "`joint_extension`; figures C (C_joint_success_heatmap, C1-C2).")
    L.append("- Paired changes: `transitions`, figures D1-D2.")
    L.append("- Two-shot: `twoshot_*` tables incl. difference-in-differences; F1.")
    L.append("- Rewriting: `rewrite_summary`, `rewrite_paired`; G1.")
    L.append("- Diagnostics: `failures`, `judge_provenance`, "
             "`qualitative_examples`; H1.\n")
    L.append("## Denominators\n")
    L.append("All zero-shot cells: 50 questions per model x dataset x condition "
             f"({meta['n_zero']} zero-shot rows total; "
             f"{meta['n_rewrite']} rewrite; {meta['n_twoshot']} two-shot). "
             "Percentages show numerator/denominator.\n")
    L.append("## Validation\n")
    for c in checks:
        mark = "PASS" if c["ok"] else "FAIL"
        L.append(f"- [{mark}] {c['check']}: {c.get('detail','')}")
    L.append("\n## Findings\n")
    L.append(f"- Of 30 paired poetry-vs-prose accuracy comparisons (exact "
             f"McNemar, Holm-corrected), {len(sig)} remain significant at "
             f"alpha=0.05: "
             + ("; ".join(f"{t['model']}/{t['dataset']}/{t['device']} "
                          f"(b={t['prose_correct_poetry_incorrect']}, "
                          f"c={t['prose_incorrect_poetry_correct']}, "
                          f"p_holm={t['p_holm']:.3g})" for t in sig)
                or "none") + ".")
    L.append("- Anaphora and epistrophe are the most reliably satisfied "
             "constraints (near-ceiling heuristic pass rates); meter is "
             "reliably failed by all three models; rhyme and alliteration "
             "are intermediate and model-dependent.")
    L.append("- Joint success (correct AND adherent) is dominated by "
             "anaphora/epistrophe cells; alliteration, rhyme, and meter rarely "
             "achieve both simultaneously except for GPT-4o rhyme on GSM8K.")
    L.append("- Transition tables show that similar aggregate accuracies can "
             "hide opposite correctness swaps; see `transitions` loss/gain "
             "ID columns for verified per-question examples.")
    if mver:
        L.append("\n## Meter prompt versions\n")
        L.append("The `meter` condition in all main analyses above is the "
                 "corrected-prompt re-run (`meter_v2` run dirs, prompt hash "
                 "in each run's `run_config.json`). The original prompt's "
                 "rows are retained as `meter_v1` and are never pooled with "
                 "the corrected rows. Paired comparison of the two versions "
                 "on the same questions:\n")
        for t in mver:
            L.append(f"- {t['model']}/{t['dataset']}: correct "
                     f"v1={t['correct_v1']}/{t['n_v1']} -> "
                     f"v2={t['correct_v2']}/{t['n_v2']} "
                     f"(v1-correct-v2-incorrect={t['v1_correct_v2_incorrect']}, "
                     f"v1-incorrect-v2-correct={t['v1_incorrect_v2_correct']}, "
                     f"p_exact={t['p_exact']:.3g}); adherent "
                     f"{t['adh_pass_v1']} -> {t['adh_pass_v2']}; "
                     f"joint {t['joint_v1']} -> {t['joint_v2']}; "
                     f"gen-failures {t['gen_failures_v1']} -> "
                     f"{t['gen_failures_v2']}; mean tokens "
                     f"{t['mean_tokens_v1']} -> {t['mean_tokens_v2']}")
    L.append("\n## Judge provenance\n")
    L.append(f"- Primary adherence judge: `{PRIMARY_JUDGE}`; replacement judge "
             f"`{REPLACEMENT_JUDGE}` was initially used only for previously "
             "unresolved records (`judge_skipped_too_long` / truncated judge "
             "output). Separately, both meter prompt versions were deliberately "
             "judged under the replacement judge with the unchanged meter "
             "rubric for the meter-version comparison; that is the only "
             "resolved-record rejudge. See `judge_provenance` for per-run "
             "counts; no broad inter-judge agreement is claimed.")
    L.append("\n## Rewrite interpretation\n")
    L.append("- Rewriting receives an existing prose solution plus an extra "
             "generation stage, so it is not a like-for-like compute or "
             "reasoning-length comparison with direct rhyme generation.")
    L.append("- `preserved` means the judge found the rewrite kept the source's "
             "substantive reasoning and conclusion; it is not a correctness "
             "flag and not a rhyme-adherence flag.")
    L.append("- Five blocked Llama rewrites (4 GSM8K, 1 LogiQA) are retained "
             "as unsuccessful end-to-end outcomes; conditional analyses use "
             "the usable-source subsets shown in `rewrite_summary`.")
    L.append("\n## Limitations\n")
    L.append("- Alliteration adherence is orthographic (initial consonant "
             "letters), not purely phonemic; phonetic evidence was advisory "
             "only (see docs/final_execution_plan.md section 4).")
    L.append("- Bootstrap intervals are pointwise and exploratory outside the "
             "Holm-corrected McNemar family; nonsignificance is not evidence "
             "of equivalence, and degenerate (zero-width) intervals reflect "
             "zero discordant pairs.")
    L.append("- The `meter` prompt used in the original final runs lacked "
             "three boilerplate lines shared by all other device prompts "
             "(do-not-enumerate, keep-concise, labels-stay-plain) and "
             "contained a grammatical error ('a iambic'). Main-paper `meter` "
             "results use the corrected prompt re-runs; the original-prompt "
             "rows are retained as `meter_v1` for the paired comparison in "
             "`meter_versions`. The two versions were also judged under "
             "different judge snapshots (see judge provenance), so "
             "adherence comparisons across versions carry a judge-model "
             "difference in addition to the prompt difference.")
    L.append("- Meter adherence verdicts come from different judge models "
             "across the study: original-meter verdicts are mostly "
             f"`{PRIMARY_JUDGE}` while corrected-meter and all replacement "
             f"verdicts use `{REPLACEMENT_JUDGE}`. Accuracy comparisons are "
             "unaffected (answer scoring does not use a judge), but "
             "cross-version adherence differences should not be attributed "
             "to the prompt alone.")
    L.append("- Unknown-adherence rows are never counted as pass or fail; "
             "cell denominators are kept at N=50. Joint-success upper bounds "
             "count only correct responses with unknown adherence as "
             "potentially adherent. Blocked outputs can never become "
             "successes under any bound.")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------
# Qualitative appendix
# ----------------------------------------------------------------------

def qualitative_examples(rows, root: Path):
    """Pull a few real examples: a correct->incorrect flip, an
    incorrect->correct flip, an unknown-adherence case, a blocked rewrite."""
    out = []
    idx = {(r["phase"], r["model"], r["dataset"], r["example_id"],
            r["condition"]): r for r in rows}
    trans = t_transitions([r for r in rows if r["phase"] == "zero"])
    # verified equal-accuracy-hides-changes example
    for t in trans:
        if t["net_change"] == 0 and t["total_changed"] > 0 and t["loss_ids"]:
            out.append({"kind": "equal_accuracy_hidden_flips",
                        "cell": f"{t['model']}/{t['dataset']}/{t['device']}",
                        "note": f"aggregate accuracy identical but "
                                f"{t['total_changed']} questions changed",
                        "loss_ids": t["loss_ids"], "gain_ids": t["gain_ids"]})
    # one concrete flip example with response text
    for t in trans:
        if t["loss_ids"]:
            eid = t["loss_ids"].split(";")[0]
            for cond in ("prose_reasoning", t["device"]):
                r = idx.get(("zero", t["model"], t["dataset"], eid, cond))
                if r and r["response_present"]:
                    run = root / RUN_DIRS["zero"][t["model"]]
                    rec = next((x for x in common.read_jsonl(run / "responses.jsonl")
                                if x["example_id"] == eid
                                and x["condition"] == cond), None)
                    out.append({"kind": f"loss_example_{cond}",
                                "cell": f"{t['model']}/{t['dataset']}/{t['device']}",
                                "example_id": eid,
                                "response_id": f"{run.name}::{eid}::{cond}",
                                "final_answer_text": r["final_answer_text"],
                                "correct": r["correct"],
                                "reasoning_excerpt": (rec or {}).get(
                                    "reasoning_text", "")[:400]})
            break
    # unknown adherence example
    for r in rows:
        if (r["phase"] == "zero" and r["condition"] in POETIC
                and r["adherent"] is None and r["response_present"]):
            out.append({"kind": "unknown_adherence_example",
                        "cell": f"{r['model']}/{r['dataset']}/{r['condition']}",
                        "example_id": r["example_id"],
                        "adherence_status": r["adherence_status"],
                        "adherence_verdict": r["adherence_verdict"],
                        "judge_model": r["adherence_judge_model"]})
            break
    # blocked rewrite
    for r in rows:
        if r["phase"] == "rewrite" and r["input_pipeline_failure"]:
            out.append({"kind": "blocked_rewrite_example",
                        "cell": f"{r['model']}/{r['dataset']}",
                        "example_id": r["example_id"],
                        "failure_types": r["failure_types"]})
    return out


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    global BOOTSTRAP_DRAWS, BOOTSTRAP_SEED
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path("reports/final"))
    ap.add_argument("--bootstrap-draws", type=int, default=BOOTSTRAP_DRAWS)
    ap.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    args = ap.parse_args()
    BOOTSTRAP_DRAWS = args.bootstrap_draws
    BOOTSTRAP_SEED = args.seed
    af.BOOTSTRAP_DRAWS = args.bootstrap_draws
    af.BOOTSTRAP_SEED = args.seed
    root = Path.cwd()
    out = root / args.out_dir
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)

    rows, metas = load_all_rows(root)
    zero = [r for r in rows if r["phase"] == "zero"]
    # meter_v1 is supplementary only: excluded from every main-analysis
    # table/figure but retained for the version comparison and tidy csv.
    zero_main = [r for r in zero if r["condition"] in ALL_CONDS]
    rows_main = [r for r in rows
                 if r["phase"] != "zero" or r["condition"] in ALL_CONDS]

    checks = run_checks(rows, metas)
    tidy_csv(rows, out / "tidy_responses.csv")

    acc = t_accuracy(zero_main)
    adh = t_adherence(zero_main)
    joint_zero = t_joint(rows_main, "zero")
    joint_rw = t_joint(rows, "rewrite")
    joint_ts = t_joint(rows, "two_shot")
    trans = t_transitions(zero_main)
    mcn = t_mcnemar(zero_main)
    lb = t_line_breaks(zero_main)
    did = t_twoshot_did(rows)
    rw_summary = t_rewrite_summary(rows)
    rw_paired = t_rewrite_paired(rows)
    fail = t_failures(rows)
    judges = t_judge_provenance(rows, root)
    mver = t_meter_versions(rows)
    qual = qualitative_examples(rows, root)

    tables = {
        "accuracy": acc,
        "poetry_minus_prose_mcnemar": [
            {k: v for k, v in t.items() if k != "diffs"} for t in mcn],
        "vs_linebreak_control": lb,
        "adherence": adh,
        "joint_zero": joint_zero,
        "joint_rewrite": joint_rw,
        "joint_two_shot": joint_ts,
        "transitions": trans,
        "twoshot_rhyme_paired": af.paired_comparison(
            rows, "zero", "rhyme_scheme", "two_shot", "rhyme_scheme", "correct"),
        "twoshot_prose_paired": af.paired_comparison(
            rows, "zero", "prose_reasoning", "two_shot", "prose_reasoning", "correct"),
        "twoshot_rhyme_joint_paired": af.paired_comparison(
            rows, "zero", "rhyme_scheme", "two_shot", "rhyme_scheme", "joint_success"),
        "twoshot_difference_in_differences": did,
        "rewrite_summary": rw_summary,
        "rewrite_paired": rw_paired,
        "direct_vs_rewrite_rhyme": af.paired_comparison(
            rows, "zero", "rhyme_scheme", "rewrite", "rhyme_scheme", "correct"),
        "failures": fail,
        "judge_provenance": judges,
        "meter_versions": mver,
        "meter_v1_vs_v2_paired": af.paired_comparison(
            rows, "zero", "meter_v1", "zero", "meter", "correct"),
        "qualitative_examples": qual,
    }
    write_tables(tables, out / "tables")
    (out / "tables" / "qualitative_examples.json").write_text(
        json.dumps(qual, indent=2) + "\n", encoding="utf-8")

    fig_accuracy(acc, out / "figures")
    fig_poetry_minus_prose(mcn, out / "figures")
    fig_vs_linebreaks(lb, out / "figures")
    fig_adherence(adh, out / "figures")
    fig_joint_heatmap(joint_zero, out / "figures")
    fig_joint(joint_zero, out / "figures", "C1_joint_outcomes_zero")
    fig_joint_extension(joint_zero, joint_rw, joint_ts, out / "figures")
    fig_transitions(trans, out / "figures")
    fig_transition_net(trans, out / "figures")
    fig_twoshot(rows, out / "figures")
    fig_rewrite(rw_summary, out / "figures")
    fig_rewrite_paired(rw_paired, out / "figures")
    fig_diagnostics(fail, out / "figures")
    write_captions(out / "figures" / "figure_captions.md", mcn)

    meta = {"n_zero": len(zero_main),
            "n_rewrite": sum(1 for r in rows if r["phase"] == "rewrite"),
            "n_twoshot": sum(1 for r in rows if r["phase"] == "two_shot")}
    write_report(out / "final_report.md", checks, mcn, trans, adh,
                 joint_zero, rw_summary, did, meta, mver)

    try:
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                      cwd=root, text=True).strip()
    except Exception:
        rev = None
    manifest = {
        "created_at": common.utc_now(),
        "code": {"script": "scripts/final_report.py",
                 "git_revision": rev,
                 "script_sha256": common.sha256_file(Path(__file__))},
        "inputs": {},
        "judges": {"primary": PRIMARY_JUDGE, "replacement": REPLACEMENT_JUDGE,
                   "note": "replacement judge covered previously unresolved "
                           "records; both meter prompt versions were also "
                           "deliberately rejudged under it for the "
                           "meter-version comparison"},
        "settings": {"bootstrap_draws": args.bootstrap_draws,
                     "bootstrap_seed": args.seed,
                     "wilson_z": 1.959964,
                     "mcnemar_family_size": 30, "holm": True},
        "manifest_source": "data/manifests/final_eval_n50_seed20261204.json",
    }
    for phase, per_model in RUN_DIRS.items():
        for model, rel in per_model.items():
            d = root / rel
            manifest["inputs"][rel] = {
                fn: common.sha256_file(d / fn)
                for fn in ("responses.jsonl", "scores.json",
                           "adherence_evals.jsonl", "failures.jsonl",
                           "preservation_evals.jsonl", "run_config.json",
                           "invocations.jsonl")
                if (d / fn).exists()}
    (out / "provenance_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n",
                                     encoding="utf-8")

    n_fail = sum(not c["ok"] for c in checks)
    print(f"rows={len(rows)} checks={len(checks)} failed={n_fail}")
    print(f"wrote {out}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
