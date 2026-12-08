#!/usr/bin/env python3
"""Focused final-experiment runtime and budget estimate.

This supersedes the old broad-scope estimate: the matrix is exactly the
frozen direction (8 zero-shot conditions, rhyme-only rewriting, matched
two-shot rhyme/prose, no repeated sampling). The script is offline. It
uses measured dev-pilot runtimes, token usage, judge routing, resolved
judge-call costs, and the repository ledger. Rewrite and two-shot prompts
are longer than direct prompts; before the development smoke test those
long-input components are explicitly labeled extrapolations, not measurements.

Usage:
  python3 scripts/final_budget_estimate.py \
    --run-dirs outputs/dev_pilot_qwen outputs/dev_pilot_llama outputs/dev_pilot_gpt4o \
    --out reports/final_budget_estimate
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import budget as budget_mod
import common

REPO_ROOT = Path(__file__).resolve().parent.parent
ZERO_SHOT = ["answer_only", "prose_reasoning", "line_breaks", "anaphora",
             "epistrophe", "alliteration", "rhyme_scheme", "meter"]
POETIC_JUDGED = ["alliteration", "rhyme_scheme", "meter"]
Q_PER_DATASET = 50
DATASETS = 2
MODELS = 3
PER_CONDITION_ALL_MODELS = Q_PER_DATASET * DATASETS * MODELS  # 300
PER_CONDITION_ONE_MODEL = Q_PER_DATASET * DATASETS            # 100
GPT_CONFIG = REPO_ROOT / "configs" / "model_gpt-4o-2024-08-06.json"


def mean(xs, default=0.0):
    xs = list(xs)
    return statistics.mean(xs) if xs else default


def quantile(xs, q):
    xs = sorted(xs)
    if not xs:
        return 0.0
    pos = (len(xs) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    frac = pos - lo
    return xs[lo] * (1 - frac) + xs[hi] * frac


def load_measurements(run_dirs: list[Path]) -> dict:
    out = {}
    for run_dir in run_dirs:
        rows = common.read_jsonl(run_dir / "responses.jsonl")
        if not rows:
            continue
        first_model = rows[0].get("model") or {}
        name = first_model.get("repo") or run_dir.name
        backend = first_model.get("backend") or "unknown"
        by_cond = defaultdict(list)
        for r in rows:
            by_cond[r["condition"]].append(r)
        cond_stats = {}
        for cond, rs in by_cond.items():
            cond_stats[cond] = {
                "n": len(rs),
                "elapsed_mean": mean(r.get("elapsed_seconds") or 0 for r in rs),
                "elapsed_p95": quantile([r.get("elapsed_seconds") or 0 for r in rs], .95),
                "prompt_tokens_mean": mean(r.get("prompt_tokens") or 0 for r in rs),
                "output_tokens_mean": mean(r.get("generated_tokens") or 0 for r in rs),
                "output_tokens_p95": quantile([r.get("generated_tokens") or 0 for r in rs], .95),
                "cost_mean": mean((r.get("provider") or {}).get("cost_usd") or 0 for r in rs),
            }
        elapsed = [r.get("elapsed_seconds") or 0 for r in rows]
        prompt_rates = []
        for r in rows:
            if r.get("prompt_tps") and r.get("prompt_tokens"):
                prompt_rates.append(1.0 / r["prompt_tps"])
        out[name] = {
            "run_dir": str(run_dir), "backend": backend, "responses": len(rows),
            "elapsed_mean": mean(elapsed), "elapsed_p95": quantile(elapsed, .95),
            "seconds_per_prompt_token_mean": mean(prompt_rates),
            "conditions": cond_stats,
        }
    return out


def judge_stats(run_dirs: list[Path]) -> dict:
    routed = Counter()
    total = Counter()
    resolved_costs = defaultdict(list)
    resolved_input = defaultdict(list)
    resolved_output = defaultdict(list)
    total_billed_by_response = defaultdict(list)
    for run_dir in run_dirs:
        evals = common.read_jsonl(run_dir / "adherence_evals.jsonl")
        heur = [e for e in evals if e.get("source") == "heuristic"]
        for e in heur:
            total[e["condition"]] += 1
            if e.get("needs_judge"):
                routed[e["condition"]] += 1
        by_response = defaultdict(list)
        for e in evals:
            if e.get("source") == "llm_judge":
                by_response[(e["response_id"], e["condition"])].append(e)
        for (_, cond), es in by_response.items():
            costs = [(x.get("judge") or {}).get("cost_usd") or 0
                     for x in es if (x.get("judge") or {}).get("cost_usd")]
            if costs:
                total_billed_by_response[cond].append(sum(costs))
            for x in es:
                if x.get("processing_status") != "resolved":
                    continue
                j = x.get("judge") or {}
                if j.get("cost_usd") is not None:
                    resolved_costs[cond].append(j["cost_usd"])
                usage = j.get("usage") or {}
                resolved_input[cond].append(usage.get("prompt_tokens") or 0)
                resolved_output[cond].append(usage.get("completion_tokens") or 0)
    return {
        c: {
            "eligible": total[c],
            "routed": routed[c],
            "routing_rate": routed[c] / total[c] if total[c] else 0,
            "resolved_cost_mean": mean(resolved_costs[c]),
            "resolved_cost_max": max(resolved_costs[c] or [0]),
            "resolved_cost_p95": quantile(resolved_costs[c] or [0], .95),
            "resolved_input_mean": mean(resolved_input[c]),
            "resolved_output_mean": mean(resolved_output[c]),
            "historical_total_billed_per_routed_mean": mean(total_billed_by_response[c]),
            "historical_total_billed_note": "includes superseded 600-output-token truncations and temperature-request errors; not the expected future rate",
        }
        for c in sorted(total)
    }


def generation_estimate(measured: dict) -> dict:
    """Estimate final-matrix generation runtime/cost.

    Token assumptions for unmeasured long-input modes:
    - rewrite input ~= direct prose input + source prose output tokens + 150
      tokens for the rewrite instructions;
    - two-shot input ~= target direct input + two demonstrations, each
      approximated by one direct input plus one direct output for the same
      condition;
    - outputs are assumed condition-matched to zero-shot outputs until the
      development smoke test measures them.
    """
    result = {}
    for model, st in measured.items():
        cs = st["conditions"]
        backend = st["backend"]
        phases = {}
        zero_seconds = sum(cs[c]["elapsed_mean"] * PER_CONDITION_ONE_MODEL
                           for c in ZERO_SHOT if c in cs)
        zero_seconds_p95 = sum(cs[c]["elapsed_p95"] * PER_CONDITION_ONE_MODEL
                               for c in ZERO_SHOT if c in cs)
        phases["zero_shot"] = {"count": 800, "seconds_expected": zero_seconds,
                               "seconds_conservative": zero_seconds_p95}

        # Rewrite: one per source at most, 100 per model. Runtime starts
        # with direct rhyme cost plus prompt processing of the source text.
        sec_per_token = st.get("seconds_per_prompt_token_mean") or 0
        rewrite_extra_prompt_tokens = cs.get("prose_reasoning", {}).get(
            "output_tokens_mean", 0) + 150
        rewrite_extra_seconds = (rewrite_extra_prompt_tokens * sec_per_token)
        rw_mean = cs.get("rhyme_scheme", {}).get("elapsed_mean", st["elapsed_mean"])
        rw_p95 = cs.get("rhyme_scheme", {}).get("elapsed_p95", st["elapsed_p95"])
        phases["rewrite"] = {
            "count": 100,
            "seconds_expected": (rw_mean + rewrite_extra_seconds) * 100,
            "seconds_conservative": (rw_p95 + 2 * rewrite_extra_seconds) * 100,
            "long_input_assumption_tokens": rewrite_extra_prompt_tokens,
        }

        fs_seconds = fs_p95 = 0.0
        fewshot_assumed_tokens = {}
        for cond in ("prose_reasoning", "rhyme_scheme"):
            if cond not in cs:
                continue
            demo_tokens = 2 * (cs[cond]["prompt_tokens_mean"]
                               + cs[cond]["output_tokens_mean"])
            fewshot_assumed_tokens[cond] = demo_tokens
            extra_s = demo_tokens * sec_per_token
            fs_seconds += (cs[cond]["elapsed_mean"] + extra_s) * 100
            fs_p95 += (cs[cond]["elapsed_p95"] + 2 * extra_s) * 100
        phases["two_shot"] = {
            "count": 200, "seconds_expected": fs_seconds,
            "seconds_conservative": fs_p95,
            "long_input_assumption_tokens": fewshot_assumed_tokens,
        }
        total_exp = sum(p["seconds_expected"] for p in phases.values())
        total_cons = sum(p["seconds_conservative"] for p in phases.values())
        result[model] = {
            "backend": backend, "phases": phases,
            "hours_expected": total_exp / 3600,
            "hours_conservative": total_cons / 3600,
            "long_input_status": "rewrite/two-shot input-time component is an extrapolation until smoke-test measurement",
        }

        if backend == "openai":
            pricing = json.loads(GPT_CONFIG.read_text())["pricing"]
            def cost(inp, out):
                return (inp * pricing["input_usd_per_1m"] / 1e6
                        + out * pricing["output_usd_per_1m"] / 1e6)
            gpt = {}
            zero_in = zero_out = 0.0
            zero_in_cons = zero_out_cons = 0.0
            for c in ZERO_SHOT:
                zero_in += cs[c]["prompt_tokens_mean"] * 100
                zero_out += cs[c]["output_tokens_mean"] * 100
                zero_in_cons += cs[c]["prompt_tokens_mean"] * 100
                zero_out_cons += cs[c]["output_tokens_p95"] * 100
            gpt["zero_shot"] = {
                "count": 800,
                "input_tokens_expected": zero_in,
                "output_tokens_expected": zero_out,
                "cost_expected": cost(zero_in, zero_out),
                "cost_conservative": cost(zero_in_cons * 1.10, zero_out_cons),
            }
            pr = cs["prose_reasoning"]
            rh = cs["rhyme_scheme"]
            rw_in = (pr["prompt_tokens_mean"] + pr["output_tokens_mean"] + 150) * 100
            rw_out = rh["output_tokens_mean"] * 100
            rw_out_cons = rh["output_tokens_p95"] * 100
            gpt["rewrite"] = {
                "count": 100, "input_tokens_expected": rw_in,
                "output_tokens_expected": rw_out,
                "cost_expected": cost(rw_in, rw_out),
                "cost_conservative": cost(rw_in * 1.25, rw_out_cons),
            }
            fs_in = fs_out = fs_in_cons = fs_out_cons = 0.0
            for cond in ("prose_reasoning", "rhyme_scheme"):
                cst = cs[cond]
                one_in = (cst["prompt_tokens_mean"]
                          + 2 * (cst["prompt_tokens_mean"]
                                 + cst["output_tokens_mean"]))
                fs_in += one_in * 100
                fs_in_cons += one_in * 1.25 * 100
                fs_out += cst["output_tokens_mean"] * 100
                fs_out_cons += cst["output_tokens_p95"] * 100
            gpt["two_shot"] = {
                "count": 200, "input_tokens_expected": fs_in,
                "output_tokens_expected": fs_out,
                "cost_expected": cost(fs_in, fs_out),
                "cost_conservative": cost(fs_in_cons, fs_out_cons),
            }
            # Bounded demonstration construction: <=30 prose + <=30 rewrite,
            # all GPT-4o. Scale one-model per-response assumptions to 30%.
            demo_prose_in = pr["prompt_tokens_mean"] * 30
            demo_prose_out = pr["output_tokens_mean"] * 30
            demo_rw_in = (pr["prompt_tokens_mean"] + pr["output_tokens_mean"] + 150) * 30
            demo_rw_out = rh["output_tokens_mean"] * 30
            demo_cost = cost(demo_prose_in + demo_rw_in,
                             demo_prose_out + demo_rw_out)
            demo_cost_cons = cost((demo_prose_in + demo_rw_in) * 1.25,
                                  pr["output_tokens_p95"] * 30
                                  + rh["output_tokens_p95"] * 30)
            gpt["demonstration_generation"] = {
                "count_max": 60, "cost_expected": demo_cost,
                "cost_conservative": demo_cost_cons,
            }
            gpt["final_total_cost_expected"] = sum(
                gpt[p]["cost_expected"] for p in
                ("zero_shot", "rewrite", "two_shot"))
            gpt["final_total_cost_conservative"] = sum(
                gpt[p]["cost_conservative"] for p in
                ("zero_shot", "rewrite", "two_shot"))
            result[model]["gpt_cost"] = gpt
    return result


def adherence_estimate(jstats: dict) -> dict:
    rows = {}
    total_calls = total_cost = total_cons = 0.0
    for cond in POETIC_JUDGED:
        st = jstats[cond]
        calls = PER_CONDITION_ALL_MODELS * st["routing_rate"]
        cost = calls * st["resolved_cost_mean"]
        cons = calls * st["resolved_cost_p95"]
        rows[cond] = {
            "responses": PER_CONDITION_ALL_MODELS,
            "routing_rate": st["routing_rate"],
            "calls_expected": calls,
            "cost_expected": cost,
            "cost_conservative": cons,
        }
        total_calls += calls
        total_cost += cost
        total_cons += cons
    rewrite_calls = PER_CONDITION_ALL_MODELS * jstats["rhyme_scheme"]["routing_rate"]
    rewrite_cost = rewrite_calls * jstats["rhyme_scheme"]["resolved_cost_mean"]
    rewrite_cons = rewrite_calls * jstats["rhyme_scheme"]["resolved_cost_p95"]
    return {
        "main": rows,
        "main_total": {"calls_expected": total_calls,
                       "cost_expected": total_cost,
                       "cost_conservative": total_cons},
        "rewrite_rhyme": {"calls_expected": rewrite_calls,
                          "cost_expected": rewrite_cost,
                          "cost_conservative": rewrite_cons},
        "two_shot_rhyme": {"calls_expected": rewrite_calls,
                           "cost_expected": rewrite_cost,
                           "cost_conservative": rewrite_cons},
        "routing_caveat": "rates reflect the CURRENT letter-primary alliteration implementation; any approved phonetic-rescue routing change can increase alliteration judge volume",
    }


def preservation_estimate(jstats: dict) -> dict:
    # No preservation production calls exist yet. Use the mean/max cost of
    # resolved alliteration adherence calls as the closest long-input proxy:
    # those inputs carry phonetic evidence and are the longest deviceJudge
    # inputs measured so far. This is a proxy, not a measurement.
    proxy_mean = jstats["alliteration"]["resolved_cost_mean"]
    proxy_max = jstats["alliteration"]["resolved_cost_p95"]
    return {
        "calls_max": 300,
        "cost_expected": 300 * proxy_mean,
        "cost_conservative": 300 * proxy_max,
        "proxy": "resolved alliteration adherence judge cost; actual preservation inputs/costs unmeasured",
    }


def render(report: dict) -> str:
    b = report["budget"]
    lines = [
        "# Focused final-experiment budget/runtime estimate", "",
        "Matrix: 50 questions per dataset × 2 datasets × 3 models. Counts are 800 zero-shot generations per model (2,400 total), at most 100 rhyme rewrites per model (300 total), and 200 two-shot generations per model (600 total). Demonstration construction is bounded separately at up to 60 GPT-4o generations. Repeated sampling is excluded.", "",
        "Measurements come from the completed dev pilot. Rewrite/two-shot long inputs are extrapolations until the smoke test; they are not represented as measured values. Conservative means observed p95-style high-end token/runtime/cost assumptions plus an explicit planning allowance; it is a planning scenario, not a guaranteed upper bound.", "",
        "| item | expected | conservative planning | status/assumption |",
        "|---|---:|---:|---|",
    ]
    rt = report["runtime"]
    qwen = next((v for k, v in rt.items() if "Qwen" in k), None)
    llama = next((v for k, v in rt.items() if "Llama" in k), None)
    if qwen:
        lines.append(f"| Qwen local generation | {qwen['hours_expected']:.2f} h | {qwen['hours_conservative']:.2f} h | measured dev means/p95 + unmeasured long-input extrapolation |")
    if llama:
        lines.append(f"| Llama local generation | {llama['hours_expected']:.2f} h | {llama['hours_conservative']:.2f} h | measured dev means/p95; repetitive truncations represented in dev distribution |")
    gpt = report["gpt_generation"]
    lines.append(f"| GPT-4o final generation | ${gpt['final_total_cost_expected']:.2f} | ${gpt['final_total_cost_conservative']:.2f} | dev token use; rewrite/few-shot input lengths extrapolated |")
    lines.append(f"| Demonstration generation (≤60 calls) | ${gpt['demonstration_generation']['cost_expected']:.2f} | ${gpt['demonstration_generation']['cost_conservative']:.2f} | bounded candidate budget; no iterative regeneration |")
    adh = report["adherence"]
    main = adh["main_total"]
    ext = (adh["rewrite_rhyme"]["cost_expected"]
           + adh["two_shot_rhyme"]["cost_expected"])
    extc = (adh["rewrite_rhyme"]["cost_conservative"]
            + adh["two_shot_rhyme"]["cost_conservative"])
    lines.append(f"| Main-study adherence judging | ${main['cost_expected']:.2f} | ${main['cost_conservative']:.2f} | current routing rates and resolved-call costs; alliteration caveat below |")
    lines.append(f"| Rewrite + two-shot rhyme adherence | ${ext:.2f} | ${extc:.2f} | same rhyme routing/cost assumptions; output mix unmeasured |")
    pres = report["preservation"]
    lines.append(f"| Rewrite-preservation judging | ${pres['cost_expected']:.2f} | ${pres['cost_conservative']:.2f} | proxy only; no production measurements yet |")
    demo_j = report["demonstration_validation_cost"]
    lines.append(f"| Demonstration adherence/preservation judging | ${demo_j['expected']:.2f} | ${demo_j['conservative']:.2f} | bounded validation estimate |")
    retry = report["retry_allowance"]
    lines.append(f"| Retry/failed-billable-call allowance | ${retry['expected']:.2f} | ${retry['conservative']:.2f} | explicit planning allowance, not a measured upper bound |")
    lines.append(f"| Existing committed spending | ${b['committed_usd']:.2f} | ${b['committed_usd']:.2f} | repository ledger only |")
    lines.append(f"| Existing open reservations | ${b['open_reserved_usd']:.2f} | ${b['open_reserved_usd']:.2f} | none should remain open during planning |")
    lines.append(f"| **Projected cumulative spending** | **${report['cumulative_expected']:.2f}** | **${report['cumulative_conservative']:.2f}** | includes existing ledger spend |")
    lines.append(f"| **Headroom under $20 ledger cap** | **${20-report['cumulative_expected']:.2f}** | **${20-report['cumulative_conservative']:.2f}** | ledger does not know outside spending |")
    lines += [
        "",
        "## Arithmetic cross-check of the provisional $5.20 judging estimate", "",
    ]
    for cond, row in adh["main"].items():
        lines.append(
            f"- {cond}: 300 responses × routing {row['routing_rate']:.4f} "
            f"= {row['calls_expected']:.2f} calls × mean resolved cost; "
            f"expected contribution ${row['cost_expected']:.3f}.")
    lines += [
        f"- Main-study total: ${main['cost_expected']:.3f}.",
        f"- Rhyme rewrite adherence: ${adh['rewrite_rhyme']['cost_expected']:.3f}; two-shot rhyme adherence: ${adh['two_shot_rhyme']['cost_expected']:.3f}.",
        f"- Preservation proxy: ${pres['cost_expected']:.3f}.",
        f"- Sum using one successful call per routed response: ${main['cost_expected'] + ext + pres['cost_expected']:.3f}.",
        "",
        "The provisional arithmetic is therefore internally correct **for the current implementation and for successful completed judge calls only**. It excludes demonstration judging and does not reserve anything for retries, truncated/invalid judge outputs, or longer preservation inputs. The alliteration routing rate especially reflects the current letter-primary implementation, not the clarified phonetic policy.",
        "",
        "## Historical retry caveat", "",
        "Early dev judging included superseded misconfiguration costs (600-token truncations and a temperature parameter rejected by the reasoning-family judge). Those are visible in the ledger but are not treated as the expected future rate because the current configuration has already produced resolved calls. They motivate the explicit retry allowance rather than silently doubling every estimate.",
    ]
    return "\n".join(lines) + "\n"


def build_report(run_dirs: list[Path], budget_config: Path) -> dict:
    measured = load_measurements(run_dirs)
    js = judge_stats(run_dirs)
    rt = generation_estimate(measured)
    gpt_model = next((v for v in rt.values() if v["backend"] == "openai"), {})
    gpt_cost = gpt_model.get("gpt_cost", {})
    adh = adherence_estimate(js)
    pres = preservation_estimate(js)
    # Demonstration validation: at most 30 rhyme adherence calls and 30
    # preservation calls. Not all candidates will need/merit both, so this
    # is deliberately a bound-shaped estimate using observed mean costs.
    rh = js["rhyme_scheme"]["resolved_cost_mean"]
    al = js["alliteration"]["resolved_cost_mean"]
    demo_j = {
        "expected": 30 * rh + 30 * al,
        "conservative": 30 * js["rhyme_scheme"]["resolved_cost_p95"]
                      + 30 * js["alliteration"]["resolved_cost_p95"],
    }
    judge_expected = (adh["main_total"]["cost_expected"]
                      + adh["rewrite_rhyme"]["cost_expected"]
                      + adh["two_shot_rhyme"]["cost_expected"]
                      + pres["cost_expected"] + demo_j["expected"])
    judge_cons = (adh["main_total"]["cost_conservative"]
                  + adh["rewrite_rhyme"]["cost_conservative"]
                  + adh["two_shot_rhyme"]["cost_conservative"]
                  + pres["cost_conservative"] + demo_j["conservative"])
    retry = {"expected": 0.10 * judge_expected,
             "conservative": 0.25 * judge_cons,
             "policy": "10% expected / 25% conservative explicit planning allowance; not a measured upper bound"}
    ledger = budget_mod.BudgetLedger(budget_config)
    st = ledger.state()
    gen_expected = gpt_cost.get("final_total_cost_expected", 0) + gpt_cost.get(
        "demonstration_generation", {}).get("cost_expected", 0)
    gen_cons = gpt_cost.get("final_total_cost_conservative", 0) + gpt_cost.get(
        "demonstration_generation", {}).get("cost_conservative", 0)
    additional_expected = gen_expected + judge_expected + retry["expected"]
    additional_cons = gen_cons + judge_cons + retry["conservative"]
    return {
        "created_at": common.utc_now(),
        "matrix": {
            "questions_per_dataset": Q_PER_DATASET, "datasets": DATASETS,
            "models": MODELS, "zero_shot": 2400,
            "rewrite_max": 300, "two_shot": 600,
            "final_total_max": 3300,
            "demonstration_generation_max": 60,
            "repeated_sampling": "excluded",
        },
        "measured": measured,
        "judge_stats": js,
        "runtime": rt,
        "gpt_generation": gpt_cost,
        "adherence": adh,
        "preservation": pres,
        "demonstration_validation_cost": demo_j,
        "retry_allowance": retry,
        "budget": st,
        "additional_expected": additional_expected,
        "additional_conservative": additional_cons,
        "cumulative_expected": st["committed_usd"] + st["open_reserved_usd"] + additional_expected,
        "cumulative_conservative": st["committed_usd"] + st["open_reserved_usd"] + additional_cons,
        "limitations": [
            "ledger covers only this repository pipeline, not outside OpenAI spending",
            "rewrite/few-shot input length and output distributions are unmeasured until smoke test",
            "alliteration routing rate reflects current letter-primary implementation, pending phonetic-policy decision",
            "preservation judge cost uses a proxy because no production calls exist",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--budget-config", type=Path,
                    default=REPO_ROOT / "configs" / "budget.json")
    ap.add_argument("--out", type=Path, required=True,
                    help="output prefix; writes .json and .md")
    args = ap.parse_args()
    report = build_report(args.run_dirs, args.budget_config)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    json_path = args.out.with_suffix(".json")
    md_path = args.out.with_suffix(".md")
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    md_path.write_text(render(report), encoding="utf-8")
    print(f"wrote {json_path} and {md_path}")
    print(f"projected cumulative: expected ${report['cumulative_expected']:.2f}; "
          f"conservative ${report['cumulative_conservative']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
