#!/usr/bin/env python3
"""Estimate final runtime and OpenAI usage from measured development runs.

The report deliberately separates measured values from extrapolations.
Zero-shot generation times are measured in the dev pilot. Rewriting and
few-shot generation have NOT been measured yet, so their totals here are
lower-bound proxies: same model/condition output time, with additional
long-input prompt-processing time explicitly unmeasured.

Usage:
    python3 scripts/estimate_runtime.py \
        --run-dirs outputs/dev_pilot_qwen outputs/dev_pilot_llama \
            outputs/dev_pilot_gpt4o \
        --out reports/runtime_usage_estimate
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import common

REPO_ROOT = Path(__file__).resolve().parent.parent
ZERO_SHOT_CONDITIONS = [
    "answer_only", "prose_reasoning", "line_breaks", "anaphora",
    "epistrophe", "alliteration", "rhyme_scheme", "meter",
]
REWRITE_CONDITIONS = ["alliteration", "rhyme_scheme", "meter"]
SAMPLING_CONDITIONS = ["prose_reasoning", "alliteration", "rhyme_scheme",
                       "meter"]
MODEL_CONFIGS = {
    "openai": REPO_ROOT / "configs" / "model_gpt-4o-2024-08-06.json",
    "judge": REPO_ROOT / "configs" / "judge_gpt-5-mini-2025-08-07.json",
}


def mean(xs):
    return statistics.mean(xs) if xs else None


def measure_runs(run_dirs: list[Path]) -> dict:
    models = {}
    for run_dir in run_dirs:
        rows = common.read_jsonl(run_dir / "responses.jsonl")
        if not rows:
            continue
        cfg = json.loads((run_dir / "run_config.json").read_text())
        compat = cfg.get("compatibility", {})
        inv = common.read_jsonl(run_dir / "invocations.jsonl")
        first = rows[0].get("model") or {}
        model = first.get("repo") or compat.get("model_repo") or run_dir.name
        backend = first.get("backend") or compat.get("backend")
        by_cond = defaultdict(list)
        prompt_proc, decode_est, tps = [], [], []
        for r in rows:
            by_cond[r["condition"]].append(r["elapsed_seconds"])
            if r.get("prompt_tps") and r.get("prompt_tokens"):
                prompt_proc.append(r["prompt_tokens"] / r["prompt_tps"])
            if r.get("generation_tps") and r.get("generated_tokens"):
                decode_est.append(r["generated_tokens"] / r["generation_tps"])
                tps.append(r["generation_tps"])
        models[model] = {
            "run_dir": str(run_dir), "backend": backend,
            "responses": len(rows),
            "prepare_seconds_measured": [i.get("prepare_seconds")
                                         for i in inv],
            "elapsed_mean_seconds": mean([r["elapsed_seconds"] for r in rows]),
            "elapsed_median_seconds": statistics.median(
                r["elapsed_seconds"] for r in rows),
            "elapsed_total_hours": sum(r["elapsed_seconds"] for r in rows) / 3600,
            "prompt_processing_mean_seconds": mean(prompt_proc),
            "decode_mean_seconds": mean(decode_est),
            "generation_tps_median": statistics.median(tps) if tps else None,
            "by_condition_mean_seconds": {
                c: mean(v) for c, v in sorted(by_cond.items())},
            "by_condition_mean_input_tokens": {
                c: mean([r.get("prompt_tokens") for r in rows
                         if r["condition"] == c and r.get("prompt_tokens")])
                for c in sorted(by_cond)},
            "by_condition_mean_output_tokens": {
                c: mean([r.get("generated_tokens") for r in rows
                         if r["condition"] == c and r.get("generated_tokens")])
                for c in sorted(by_cond)},
        }
    return models


def ledger_usage(path: Path) -> dict:
    entries = common.read_jsonl(path)
    reserves = {e["reservation_id"]: e for e in entries
                if e.get("type") == "reserve"}
    out = defaultdict(lambda: {"requests": 0, "cost_usd": 0.0,
                               "prompt_tokens": 0, "completion_tokens": 0})
    for e in entries:
        if e.get("type") != "commit":
            continue
        r = reserves.get(e["reservation_id"], {})
        key = (r.get("model"), r.get("run_id"))
        u = e.get("usage") or {}
        a = out[key]
        a["requests"] += 1
        a["cost_usd"] += e.get("cost_usd", 0.0)
        a["prompt_tokens"] += u.get("prompt_tokens") or 0
        a["completion_tokens"] += u.get("completion_tokens") or 0
    result = {}
    for (model, run_id), a in out.items():
        a = dict(a)
        a["mean_cost_per_request"] = a["cost_usd"] / a["requests"]
        a["mean_prompt_tokens_per_request"] = a["prompt_tokens"] / a["requests"]
        a["mean_completion_tokens_per_request"] = (
            a["completion_tokens"] / a["requests"])
        result[f"{model} | {run_id}"] = a
    return result


def judge_routing_rates(run_dirs: list[Path]) -> dict:
    total, judged = Counter(), Counter()
    for run_dir in run_dirs:
        evals = common.read_jsonl(run_dir / "adherence_evals.jsonl")
        heuristic = {e["response_id"] for e in evals
                     if e.get("source") == "heuristic"}
        llm = {e["response_id"]: e for e in evals
               if e.get("source") == "llm_judge"}
        for e in evals:
            if e.get("source") != "heuristic":
                continue
            total[e["condition"]] += 1
        for rid in llm:
            # Count a response once even if provider errors/truncations led
            # to multiple judge records for it.
            cond = next((e["condition"] for e in evals
                         if e.get("response_id") == rid), None)
            if cond:
                judged[cond] += 1
    return {c: {"routed_responses": judged[c], "eligible_responses": total[c],
                "observed_rate": judged[c] / total[c] if total[c] else 0.0}
            for c in sorted(total)}


def generation_units(q_per_dataset: int, sample_per_dataset: int,
                     attempts: int) -> dict:
    """Counts per model/condition for the proposed experiment phases."""
    units = defaultdict(Counter)
    for phase, conds, per_cond in [
            ("zero_shot", ZERO_SHOT_CONDITIONS, q_per_dataset * 2),
            ("rewrite", REWRITE_CONDITIONS, q_per_dataset * 2),
            ("fewshot", SAMPLING_CONDITIONS, q_per_dataset * 2),
            ("sampling_zero_shot", SAMPLING_CONDITIONS,
             sample_per_dataset * 2 * attempts),
            ("sampling_fewshot", SAMPLING_CONDITIONS,
             sample_per_dataset * 2 * attempts)]:
        for cond in conds:
            units[phase][cond] = per_cond
    return {p: dict(c) for p, c in units.items()}


def scenario(name: str, q: int, sample: int, attempts: int) -> dict:
    u = generation_units(q, sample, attempts)
    counts = {p: sum(c.values()) for p, c in u.items()}
    return {"name": name, "questions_per_dataset": q,
            "sampling_questions_per_dataset": sample,
            "attempts_per_cell": attempts,
            # Counts in `units` are per model; totals multiply by 3.
            "units_per_model": u,
            "generation_counts_all_models": {
                p: n * 3 for p, n in counts.items()},
            "total_generations": sum(counts.values()) * 3}


def estimate_scenario(sc: dict, measured: dict, routing: dict,
                      judge_cost_per_response: float,
                      generation_pricing: dict) -> dict:
    per_model = {}
    grand_lower = 0.0
    judge_calls = 0.0
    rewrite_preservation_calls = 0
    gpt_input_tokens = 0.0
    gpt_output_tokens = 0.0
    for model, st in measured.items():
        seconds = 0.0
        phase_seconds = {}
        for phase, conds in sc["units_per_model"].items():
            ps = 0.0
            for cond, count in conds.items():
                base = st["by_condition_mean_seconds"].get(
                    cond, st["elapsed_mean_seconds"])
                ps += base * count
                if st.get("backend") == "openai":
                    gpt_input_tokens += count * (
                        st["by_condition_mean_input_tokens"].get(cond) or 0)
                    gpt_output_tokens += count * (
                        st["by_condition_mean_output_tokens"].get(cond) or 0)
                if cond in routing and phase != "zero_shot_control_only":
                    judge_calls += count * routing[cond]["observed_rate"]
            if phase == "rewrite":
                rewrite_preservation_calls += sum(conds.values())
            phase_seconds[phase] = ps
            seconds += ps
        # Lower-bound loading assumption: one process per phase per model.
        prep = mean(st["prepare_seconds_measured"]) or 0.0
        load_seconds = prep * len(sc["units_per_model"])
        per_model[model] = {
            "generation_seconds_lower_bound": seconds,
            "generation_hours_lower_bound": seconds / 3600,
            "phase_seconds_lower_bound": phase_seconds,
            "assumed_model_loads": len(sc["units_per_model"]),
            "model_load_seconds": load_seconds,
            "total_hours_lower_bound_including_loads":
                (seconds + load_seconds) / 3600,
        }
        grand_lower += seconds + load_seconds
    adherence_judge_cost = judge_calls * judge_cost_per_response
    preservation_cost = rewrite_preservation_calls * judge_cost_per_response
    gpt_generation_cost = (
        gpt_input_tokens * generation_pricing["input_usd_per_1m"] / 1e6
        + gpt_output_tokens * generation_pricing["output_usd_per_1m"] / 1e6)
    return {**sc, "per_model": per_model,
            "summed_model_hours_lower_bound": grand_lower / 3600,
            "wall_clock_hours_if_models_sequential": grand_lower / 3600,
            "estimated_adherence_judge_calls": judge_calls,
            "estimated_rewrite_preservation_judge_calls":
                rewrite_preservation_calls,
            "estimated_gpt_input_tokens_lower_bound": gpt_input_tokens,
            "estimated_gpt_output_tokens_lower_bound": gpt_output_tokens,
            "estimated_gpt_generation_cost_usd_lower_bound":
                gpt_generation_cost,
            "estimated_adherence_judge_cost_usd": adherence_judge_cost,
            "estimated_rewrite_preservation_judge_cost_usd":
                preservation_cost,
            "estimated_total_openai_cost_lower_bound":
                gpt_generation_cost + adherence_judge_cost + preservation_cost,
            "estimate_caveat": (
                "Generation times are lower-bound proxies: zero-shot uses "
                "measured direct-generation means; rewrite/few-shot reuse "
                "those means and do not include unmeasured long-input "
                "prompt processing or changed output lengths.")}


def render(report: dict) -> str:
    lines = [
        "# Runtime and API-usage estimates", "",
        "Measured development-pilot values are reported first. Scenario "
        "totals are estimates, not measurements. Few-shot inputs and "
        "rewrite prompts do not exist yet, so long-input prompt-processing "
        "time is explicitly unmeasured and the generation totals are lower "
        "bounds.", "",
        "## Measured generation (dev pilot, 1,024-token cap)", "",
        "| model | responses | mean s/response | total measured h | prompt-processing mean s | model-load s |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for m, s in report["measured_models"].items():
        lines.append(
            f"| {m} | {s['responses']} | {s['elapsed_mean_seconds']:.2f} | "
            f"{s['elapsed_total_hours']:.2f} | "
            f"{s['prompt_processing_mean_seconds']} | "
            f"{s['prepare_seconds_measured']} |")
    lines += ["", "## Scenario comparison", "",
              "| scenario | generations | lower-bound summed model h | GPT generation cost lower bound | adherence judge calls | est. adherence judge cost | rewrite-preservation calls |",
              "|---|---:|---:|---:|---:|---:|"]
    for sc in report["scenarios"]:
        lines.append(
            f"| {sc['name']} | {sc['total_generations']} | "
            f"{sc['summed_model_hours_lower_bound']:.1f} | "
            f"${sc['estimated_gpt_generation_cost_usd_lower_bound']:.2f} | "
            f"{sc['estimated_adherence_judge_calls']:.0f} | "
            f"${sc['estimated_adherence_judge_cost_usd']:.2f} | "
            f"{sc['estimated_rewrite_preservation_judge_calls']} |")
    lines += [
        "", "### Generation-count reconciliation", "",
        "| scenario | zero-shot | rewriting | few-shot | sampling | total |",
        "|---|---:|---:|---:|---:|---:|"]
    for sc in report["scenarios"]:
        c = sc["generation_counts_all_models"]
        sampling = c.get("sampling_zero_shot", 0) + c.get("sampling_fewshot", 0)
        lines.append(
            f"| {sc['name']} | {c['zero_shot']} | {c['rewrite']} | "
            f"{c['fewshot']} | {sampling} | {sc['total_generations']} |")
    lines += [
        "", "## OpenAI measurements and assumptions", "",
        f"- Generation pricing source/date: {report['pricing']['generation']['source']} "
        f"verified {report['pricing']['generation']['verified_utc']}; "
        f"input ${report['pricing']['generation']['input_usd_per_1m']}/1M, "
        f"output ${report['pricing']['generation']['output_usd_per_1m']}/1M.",
        f"- Judge pricing source/date: {report['pricing']['judge']['source']} "
        f"verified {report['pricing']['judge']['verified_utc']}.",
        f"- Observed judge cost: ${report['judge_cost']['per_api_request']:.5f} "
        "per committed API request, or "
        f"${report['judge_cost']['per_routed_response_including_retries']:.5f} "
        "per routed response after historical retries/truncations. The "
        "projection uses the latter because it better reflects the observed "
        "pipeline, but the current 16,384-token judge cap has not been "
        "measured.",
        "- The ledger tracks this pipeline only; it does not establish the "
        "remaining OpenAI account balance.",
        "- GPT generation token/cost projections are not yet reliable for "
        "rewriting/few-shot because those input prompts do not exist.",
        ""]
    return "\n".join(lines)


def build_report(run_dirs: list[Path], ledger: Path) -> dict:
    measured = measure_runs(run_dirs)
    usage = ledger_usage(ledger)
    routing = judge_routing_rates(run_dirs)
    # Historical judge cost includes provider errors/truncations and final
    # successful calls. The per-routed-response figure is therefore more
    # conservative than cost per committed request.
    judge_keys = [v for k, v in usage.items()
                  if k.startswith("gpt-5-mini") and "judge:" in k]
    req_cost = sum(v["cost_usd"] for v in judge_keys)
    req_n = sum(v["requests"] for v in judge_keys)
    unique_routed = sum(v["routed_responses"] for v in routing.values())
    per_routed = req_cost / unique_routed if unique_routed else 0.0
    scenarios = [
        scenario("A target scope", 50, 10, 8),
        scenario("B smaller main set", 25, 10, 8),
        scenario("C narrower sampling", 25, 5, 4),
    ]
    gen_pricing = json.loads(MODEL_CONFIGS["openai"].read_text())["pricing"]
    estimates = [estimate_scenario(s, measured, routing, per_routed,
                                   gen_pricing)
                 for s in scenarios]
    gen_cfg = json.loads(MODEL_CONFIGS["openai"].read_text())["pricing"]
    judge_cfg = json.loads(MODEL_CONFIGS["judge"].read_text())["pricing"]
    return {
        "generated_at": common.utc_now(),
        "measured_models": measured,
        "ledger_usage_measured": usage,
        "judge_routing_observed": routing,
        "judge_cost": {
            "per_api_request": req_cost / req_n if req_n else 0.0,
            "per_routed_response_including_retries": per_routed,
            "committed_judge_cost_usd": req_cost,
            "committed_judge_requests": req_n,
        },
        "pricing": {"generation": gen_cfg, "judge": judge_cfg},
        "scenarios": estimates,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--ledger", type=Path,
                    default=REPO_ROOT / "outputs" / "openai_ledger.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    report = build_report(args.run_dirs, args.ledger)
    json_out = args.out.with_suffix(".json")
    md_out = args.out.with_suffix(".md")
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False)
                        + "\n", encoding="utf-8")
    md_out.write_text(render(report), encoding="utf-8")
    print(f"wrote {json_out} and {md_out}")
    for sc in report["scenarios"]:
        print(f"{sc['name']}: {sc['total_generations']} generations, "
              f"lower-bound {sc['summed_model_hours_lower_bound']:.1f} "
              "summed model-hours")
    return 0


if __name__ == "__main__":
    sys.exit(main())
