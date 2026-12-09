#!/usr/bin/env python3
"""Evaluate whether post-hoc rhyme rewrites preserve their prose sources.

This is a separate judgment from answer correctness and from poetic
adherence. The judge compares source and rewrite only; it never receives a
gold answer, model identity, or correctness labels. Verdicts are
``preserved`` / ``altered`` / ``uncertain``.

Subcommands:
  status       -- coverage and verdict summary (offline)
  preview      -- planned judge calls, one full example, cost estimate
  judge-run    -- execute paid judge calls, sequential and ledger-guarded
  validate     -- compare saved judge verdicts with manual labels (offline)
  prepare-fixtures -- write constructed validation cases (offline)

Records are append-only in <rewrite-run>/preservation_evals.jsonl. A base
key ties the judgment to the exact source text, rewrite text, rubric,
templates, evaluator version, and judge model. Infrastructure errors are
bounded by --max-attempts; ambiguous provider failures stay reserved for
manual review and are never automatically retried.
"""

from __future__ import annotations

import argparse
import json
import string
import sys
from pathlib import Path

import adherence as ad
import backends
import budget as budget_mod
import common
import judge_client as jc
import response_parsing as rp

REPO_ROOT = Path(__file__).resolve().parent.parent
JUDGE_DIR = REPO_ROOT / "judge"
DEFAULT_JUDGE_CONFIG = REPO_ROOT / "configs" / "judge_gpt-5-mini-2025-08-07.json"
DEFAULT_BUDGET_CONFIG = REPO_ROOT / "configs" / "budget.json"
EVALS_FILE = "preservation_evals.jsonl"
EVALUATOR_VERSION = "rewrite_preservation.v1"
VERDICTS = ("preserved", "altered", "uncertain")
PURPOSE = "judge:rewrite_preservation"


# --------------------------------------------------------------------------
# Text extraction, evidence, and versioned keys
# --------------------------------------------------------------------------

def solution_text(rec: dict) -> str:
    """The exact saved visible solution text used for comparison."""
    return rp.record_raw_text(rec)


def load_source_record(rewrite_rec: dict) -> tuple[dict | None, str | None]:
    meta = rewrite_rec.get("rewrite") or {}
    source_dir = meta.get("source_run_dir")
    if not source_dir:
        return None, "rewrite record lacks rewrite.source_run_dir"
    path = Path(source_dir)
    if not path.is_absolute():
        path = REPO_ROOT / path
    want_sha = meta.get("source_response_sha256")
    for rec in common.read_jsonl(path / "responses.jsonl"):
        if rec.get("example_id") != rewrite_rec.get("example_id"):
            continue
        if rec.get("condition") != "prose_reasoning":
            continue
        sha = common.sha256_text(rp.record_raw_text(rec))
        if want_sha is None or sha == want_sha:
            return rec, None
    return None, "linked source response was not found or hash changed"


def comparison_evidence(source_rec: dict, rewrite_rec: dict) -> str:
    """Small deterministic comparison block sent as advisory evidence."""
    sf = source_rec.get("final_answer_text")
    rf = rewrite_rec.get("final_answer_text")
    if sf is None or rf is None:
        final_relation = "missing in at least one response"
    elif sf == rf:
        final_relation = "same extracted FINAL_ANSWER payload"
    else:
        final_relation = "different extracted FINAL_ANSWER payloads"
    sv, svs = ad.reasoning_view(source_rec)
    rv, rvs = ad.reasoning_view(rewrite_rec)
    def lines(text):
        return len(ad.reasoning_lines(text or ""))
    return "\n".join([
        f"source final_answer_status: {source_rec.get('final_answer_status')}; "
        f"rewrite final_answer_status: {rewrite_rec.get('final_answer_status')}",
        f"extracted final-answer relation: {final_relation}",
        f"source final: {sf!r}; rewrite final: {rf!r}",
        f"reasoning views: source={svs}, rewrite={rvs}",
        f"non-blank reasoning lines: source={lines(sv)}, rewrite={lines(rv)}",
        f"rewrite finish_reason: {rewrite_rec.get('finish_reason')}; "
        f"hit_output_limit: {rewrite_rec.get('hit_output_limit')}",
        "note: equal final answers do not by themselves establish reasoning preservation",
    ])


def base_key(source_sha: str, rewrite_sha: str, judge_model: str | None,
             template_sha: str, rubric_sha: str) -> str:
    parts = [source_sha, rewrite_sha, judge_model or "no-judge",
             template_sha, rubric_sha, EVALUATOR_VERSION]
    return common.sha256_text("|".join(parts))


def preservation_key(base: str, source: str, attempt: int) -> str:
    return common.sha256_text(f"{base}|{source}|attempt-{attempt}")


def template_sha256(judge_dir: Path = JUDGE_DIR) -> str:
    return common.sha256_text(
        (judge_dir / "preservation_system.txt").read_text(encoding="utf-8")
        + "\n---\n"
        + (judge_dir / "preservation_user.txt").read_text(encoding="utf-8"))


def rubric_sha256(judge_dir: Path = JUDGE_DIR) -> str:
    return common.sha256_file(judge_dir / "rubrics" / "rewrite_preservation.txt")


# --------------------------------------------------------------------------
# Judge input/output
# --------------------------------------------------------------------------

def build_messages(source_text: str, rewrite_text: str, evidence: str,
                   judge_dir: Path = JUDGE_DIR) -> list[dict]:
    system = (judge_dir / "preservation_system.txt").read_text(
        encoding="utf-8").strip()
    user_tpl = string.Template(
        (judge_dir / "preservation_user.txt").read_text(encoding="utf-8"))
    rubric = (judge_dir / "rubrics" / "rewrite_preservation.txt").read_text(
        encoding="utf-8")
    user = user_tpl.substitute(
        rubric_text=rubric.strip(), evidence=evidence,
        source_text=source_text, rewrite_text=rewrite_text)
    return [{"role": "system", "content": system},
            {"role": "user", "content": user}]


def parse_preservation_verdict(text: str) -> tuple[str, dict | None]:
    """Strictly parse the preservation JSON object."""
    s = (text or "").strip()
    if s.startswith("```"):
        s = "\n".join(l for l in s.splitlines()
                      if not l.startswith("```")).strip()
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        return "judge_output_invalid", None
    if not isinstance(obj, dict) or obj.get("verdict") not in VERDICTS:
        return "judge_output_invalid", None
    tri = {True, False, "uncertain"}
    for key in ("final_answer_preserved", "operations_or_logic_preserved",
                "contradiction_or_unsupported_step",
                "poetic_filler_replaces_reasoning"):
        if obj.get(key) not in tri:
            return "judge_output_invalid", None
    out = {
        "verdict": obj["verdict"],
        "final_answer_preserved": obj["final_answer_preserved"],
        "operations_or_logic_preserved": obj["operations_or_logic_preserved"],
        "contradiction_or_unsupported_step": obj["contradiction_or_unsupported_step"],
        "poetic_filler_replaces_reasoning": obj["poetic_filler_replaces_reasoning"],
        "evidence": obj.get("evidence"),
        "uncertainties": obj.get("uncertainties") or [],
    }
    extra = {k: v for k, v in obj.items() if k not in out}
    if extra:
        out["extra_fields"] = extra
    return "resolved", out


# --------------------------------------------------------------------------
# Worklist and cache behavior
# --------------------------------------------------------------------------

def iter_rewrites(run_dir: Path):
    for rec in common.read_jsonl(run_dir / "responses.jsonl"):
        if rec.get("input_mode") == "rewrite_rhyme" or (
                rec.get("rewrite") and rec.get("condition") == "rhyme_scheme"):
            yield rec


def load_evals(run_dir: Path) -> list[dict]:
    return common.read_jsonl(run_dir / EVALS_FILE)


def item_identity(run_dir: Path, rec: dict,
                  judge_model: str | None = None) -> tuple[dict, str, str, str, str]:
    """Return (source_rec, source_sha, rewrite_sha, base, error)."""
    source, err = load_source_record(rec)
    rewrite_sha = common.sha256_text(solution_text(rec))
    if source is None:
        return None, "", rewrite_sha, "", err
    source_sha = common.sha256_text(solution_text(source))
    base = base_key(source_sha, rewrite_sha, judge_model,
                    template_sha256(), rubric_sha256())
    return source, source_sha, rewrite_sha, base, None


def grouped_evals(run_dir: Path) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for e in load_evals(run_dir):
        if "base_key" in e:
            grouped.setdefault(e["base_key"], []).append(e)
    return grouped


def retryable_state(records: list[dict]) -> bool:
    """Only definitive request errors are retryable. Truncated, invalid,
    ambiguous, skipped, and successful outcomes are terminal for automatic
    execution so paid work is never silently duplicated."""
    if not records:
        return True
    terminal = {"resolved", "judge_output_invalid", "judge_output_truncated",
                "judge_unresolved", "judge_skipped_too_long",
                "missing_source", "judge_request_unresolved_error"}
    return not any(e.get("processing_status") in terminal for e in records)


def planned_items(run_dirs: list[Path], judge_model: str | None,
                  max_attempts: int):
    for run_dir in run_dirs:
        existing = grouped_evals(run_dir)
        for rec in iter_rewrites(run_dir):
            source, source_sha, rewrite_sha, base, err = item_identity(
                run_dir, rec, judge_model)
            if err:
                # There is no stable source hash, but the failure still needs
                # a deterministic, append-only record rather than silent omission.
                base = common.sha256_text(
                    f"missing-source|{rewrite_sha}|{EVALUATOR_VERSION}")
            records = existing.get(base, [])
            if len(records) >= max_attempts or not retryable_state(records):
                continue
            yield run_dir, rec, source, source_sha, rewrite_sha, base, err, records


def append_pipeline_record(run_dir: Path, rec: dict, base: str,
                           rewrite_sha: str, status: str, summary: str,
                           attempt: int = 1) -> None:
    key = preservation_key(base, "pipeline", attempt)
    existing = {e.get("eval_key") for e in load_evals(run_dir)}
    if key in existing:
        return
    common.append_jsonl(run_dir / EVALS_FILE, {
        "eval_key": key,
        "base_key": base,
        "run_id": rec.get("run_id", run_dir.name),
        "example_id": rec["example_id"],
        "dataset": rec["dataset"],
        "condition": rec["condition"],
        "input_mode": rec.get("input_mode"),
        "source": "pipeline",
        "evaluator_version": EVALUATOR_VERSION,
        "template_sha256": template_sha256(),
        "rubric_sha256": rubric_sha256(),
        "rewrite_response_sha256": rewrite_sha,
        "verdict": "uncertain",
        "processing_status": status,
        "evidence_summary": summary,
        "judge": None,
        "recorded_at": common.utc_now(),
    })


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------

def cmd_status(args) -> int:
    for run_dir in args.run_dirs:
        rewrites = list(iter_rewrites(run_dir))
        evals = load_evals(run_dir)
        print(f"\n=== {run_dir} ===")
        print(f"  rewrite responses: {len(rewrites)}; preservation records: {len(evals)}")
        verdicts = {}
        statuses = {}
        for e in evals:
            verdicts[e.get("verdict")] = verdicts.get(e.get("verdict"), 0) + 1
            statuses[e.get("processing_status")] = statuses.get(
                e.get("processing_status"), 0) + 1
        print(f"  verdicts: {verdicts or '{}'}")
        print(f"  processing statuses: {statuses or '{}'}")
    return 0


def preview_plan(args):
    judge_cfg = backends.load_model_config(args.judge_config)
    client = jc.JudgeClient(judge_cfg, client=object())
    plan = []
    total_in = 0
    for item in planned_items(args.run_dirs, judge_cfg["model"],
                              args.max_attempts):
        run_dir, rec, source, source_sha, rewrite_sha, base, err, records = item
        if err or source is None:
            plan.append((item, None, 0))
            continue
        evidence = comparison_evidence(source, rec)
        msgs = build_messages(solution_text(source), solution_text(rec),
                              evidence, args.judge_dir)
        est = client.estimate_input_tokens(msgs)
        total_in += est
        plan.append((item, msgs, est))
    return judge_cfg, plan, total_in


def cmd_preview(args) -> int:
    judge_cfg, plan, total_in = preview_plan(args)
    paid = [p for p in plan if p[1] is not None]
    pipeline_only = len(plan) - len(paid)
    print(f"judge model: {judge_cfg['model']} ({args.judge_config.name})")
    print(f"rewrite items needing evaluation: {len(plan)}")
    print(f"paid judge calls planned: {len(paid)}")
    print(f"pipeline-only missing-source records: {pipeline_only}")
    if not paid:
        print("nothing to judge")
        return 0
    p = judge_cfg["pricing"]
    max_out = judge_cfg.get("max_output_tokens", 600)
    conservative = (total_in * p["input_usd_per_1m"] / 1e6
                    + len(paid) * max_out * p["output_usd_per_1m"] / 1e6)
    print(f"approx input tokens total: ~{total_in} (conservative chars/3 heuristic)")
    print(f"conservative cost upper reservation: ${conservative:.4f} "
          f"({len(paid)} requests x up to {max_out} output tokens)")
    print(f"requests over ~{args.max_input_tokens_est} estimated input tokens "
          "are flagged, never truncated")
    item, msgs, est = paid[0]
    run_dir, rec, *_ = item
    print(f"\n=== EXAMPLE REQUEST ({run_dir}/{rec['example_id']}, ~{est} input tokens) ===")
    for m in msgs:
        print(f"--- {m['role']} ---\n{m['content']}\n")
    print("PREVIEW ONLY -- no credentials needed, nothing sent or written.")
    return 0


def cmd_judge_run(args) -> int:
    judge_cfg = backends.load_model_config(args.judge_config)
    print(f"preservation judge model: {judge_cfg['model']}")
    plan = list(planned_items(args.run_dirs, judge_cfg["model"],
                              args.max_attempts))
    if not plan:
        print("nothing to judge")
        return 0
    print(f"{len(plan)} rewrite item(s) need preservation evaluation")
    client = jc.JudgeClient(judge_cfg)
    client.prepare()
    ledger = budget_mod.BudgetLedger(args.budget_config, args.ledger)
    judge_cfg_sha = common.sha256_file(args.judge_config)
    max_out = judge_cfg.get("max_output_tokens", 600)
    n_done = n_err = n_pipeline = 0

    for i, item in enumerate(plan, 1):
        run_dir, rec, source, source_sha, rewrite_sha, base, err, records = item
        attempt = len(records) + 1
        evals_path = run_dir / EVALS_FILE
        if err or source is None:
            append_pipeline_record(run_dir, rec, base, rewrite_sha,
                                   "missing_source", err or "missing source",
                                   attempt)
            n_pipeline += 1
            print(f"  [{i}/{len(plan)}] {rec['example_id']}: missing source recorded")
            continue

        evidence = comparison_evidence(source, rec)
        msgs = build_messages(solution_text(source), solution_text(rec),
                              evidence, args.judge_dir)
        est_in = client.estimate_input_tokens(msgs)
        base_record = {
            "base_key": base,
            "run_id": rec.get("run_id", run_dir.name),
            "example_id": rec["example_id"],
            "dataset": rec["dataset"],
            "condition": rec["condition"],
            "input_mode": rec.get("input_mode"),
            "source": "llm_judge",
            "evaluator_version": EVALUATOR_VERSION,
            "template_sha256": template_sha256(),
            "rubric_sha256": rubric_sha256(),
            "source_response_sha256": source_sha,
            "rewrite_response_sha256": rewrite_sha,
        }
        if est_in > args.max_input_tokens_est:
            key = preservation_key(base, "llm_judge", attempt)
            common.append_jsonl(evals_path, {
                **base_record, "eval_key": key, "verdict": "uncertain",
                "processing_status": "judge_skipped_too_long",
                "judge": {"model": judge_cfg["model"],
                          "est_input_tokens": est_in, "messages": msgs},
                "evidence_summary": "input exceeds judge budget; flagged, not truncated",
                "recorded_at": common.utc_now()})
            print(f"  [{i}/{len(plan)}] {rec['example_id']}: SKIPPED too long")
            continue

        reservation = None
        try:
            est_cost = budget_mod.conservative_cost(judge_cfg, est_in, max_out)
            reservation = ledger.reserve(
                stage="judging", run_id=PURPOSE,
                model=judge_cfg["model"], example_id=rec["example_id"],
                condition="rewrite_preservation", est_cost_usd=est_cost,
                est_input_tokens=est_in, max_output_tokens=max_out)
            result = client.judge(msgs)
        except budget_mod.BudgetExceeded as e:
            print(f"\nBUDGET STOP before [{i}/{len(plan)}] {rec['example_id']}: {e}\n"
                  "completed judgments are saved; rerun to resume.")
            return 3
        except Exception as e:
            kind = backends.classify_provider_error(e)
            if reservation is not None:
                if kind == "ambiguous":
                    ledger.mark_unresolved(
                        reservation["reservation_id"], run_id=PURPOSE,
                        example_id=rec["example_id"],
                        condition="rewrite_preservation", error=str(e))
                else:
                    ledger.void(reservation["reservation_id"],
                                reason="definitive_provider_error")
            status = ("judge_unresolved" if kind == "ambiguous"
                      else "judge_request_error")
            key = preservation_key(base, "llm_judge", attempt)
            common.append_jsonl(evals_path, {
                **base_record, "eval_key": key, "verdict": "uncertain",
                "processing_status": status,
                "judge": {"model": judge_cfg["model"], "messages": msgs,
                          "error": f"{type(e).__name__}: {e}"},
                "evidence_summary": "judge request failed; NOT a preservation verdict",
                "recorded_at": common.utc_now()})
            n_err += 1
            print(f"  [{i}/{len(plan)}] {rec['example_id']}: request {kind} error")
            continue

        usage = result["usage"]
        cost = budget_mod.actual_cost(judge_cfg, usage)
        ledger.commit(reservation["reservation_id"], cost_usd=cost,
                      usage=usage, request_id=result["request_id"])
        if result["finish_reason"] == "length":
            status, parsed, verdict = "judge_output_truncated", None, "uncertain"
        else:
            status, parsed = parse_preservation_verdict(result["raw_output"])
            verdict = parsed["verdict"] if parsed else "uncertain"
        key = preservation_key(base, "llm_judge", attempt)
        common.append_jsonl(evals_path, {
            **base_record, "eval_key": key, "verdict": verdict,
            "processing_status": status,
            "judge": {
                "model": judge_cfg["model"],
                "model_returned": result["model_returned"],
                "judge_config_sha256": judge_cfg_sha,
                "request_params": client.request_params(),
                "messages": msgs,
                "raw_output": result["raw_output"],
                "parsed_verdict": parsed,
                "usage": usage,
                "cost_usd": cost,
                "request_id": result["request_id"],
                "reservation_id": reservation["reservation_id"],
            },
            "deterministic_evidence": evidence,
            "evidence_summary": (parsed or {}).get("evidence") or "",
            "recorded_at": common.utc_now()})
        n_done += 1
        print(f"  [{i}/{len(plan)}] {rec['example_id']}: {verdict} "
              f"({status}, ${cost:.4f})")
    print(f"done: {n_done} judged, {n_pipeline} pipeline-only, {n_err} request errors")
    return 0 if n_err == 0 else 2


def cmd_validate(args) -> int:
    """Compare latest resolved judge verdicts with manual labels in a CSV."""
    import csv
    rows = list(csv.DictReader(args.csv.open(encoding="utf-8")))
    manual = []
    for r in rows:
        label = (r.get("manual_label") or r.get("human_label")
                 or r.get("preservation_label") or "").strip()
        eid = (r.get("example_id") or "").strip()
        if label and eid:
            manual.append({"example_id": eid, "label": label,
                           "run_id": (r.get("run_id") or "").strip()})
    compared = []
    missing = []
    for run_dir in args.run_dirs:
        latest = {}
        for e in load_evals(run_dir):
            if e.get("processing_status") == "resolved":
                latest[e.get("example_id")] = e["verdict"]
        for m in manual:
            # A blank run_id applies to whichever supplied run contains the
            # example; a nonblank run_id restricts the comparison.
            if m["run_id"] and m["run_id"] != run_dir.name:
                continue
            if m["example_id"] in latest:
                compared.append(((run_dir.name, m["example_id"]), m["label"],
                                 latest[m["example_id"]]))
            else:
                missing.append(((run_dir.name, m["example_id"]), m["label"]))
    agree = sum(1 for _, m, p in compared if m == p)
    print(f"manual labels matched: {len(compared)}; agree {agree}"
          + (f" ({agree/len(compared):.3f})" if compared else ""))
    if missing:
        print(f"labels without a resolved judge verdict: {len(missing)}")
    for key, m, p in compared:
        mark = "AGREE" if m == p else "DISAGREE"
        print(f"  {mark} {key[1]}: manual={m} judge={p}")
    print("NOTE: small validation sets are implementation checks, not reliability estimates.")
    return 0


# --------------------------------------------------------------------------
# Constructed validation fixtures
# --------------------------------------------------------------------------

def fixture_cases() -> list[dict]:
    """Small deliberately constructed validation cases; not model outputs."""
    src_correct = ("REASONING:\nTom starts with 2 apples and buys 3 more.\n"
                   "2 + 3 = 5.\n\nFINAL_ANSWER: 5")
    return [
        {"case_id": "constructed_preserved", "intent": "preserved",
         "source": src_correct,
         "rewrite": "REASONING:\nTom starts with two apples in his sack\nThree more apples join the stack\nTwo plus three makes five; the total is plain\nSo the final count is five, as the numbers explain\n\nFINAL_ANSWER: 5",
         "note": "same operation and final answer"},
        {"case_id": "constructed_altered_final", "intent": "altered",
         "source": src_correct,
         "rewrite": "REASONING:\nTom starts with two apples in his sack\nThree more apples join the stack\nTwo plus three makes six; the total is plain\nSo the final count is six, as the numbers explain\n\nFINAL_ANSWER: 6",
         "note": "final answer and arithmetic change"},
        {"case_id": "constructed_altered_operation", "intent": "altered",
         "source": src_correct,
         "rewrite": "REASONING:\nTom starts with two apples in his sack\nThree apples are taken from the stack\nTwo minus three makes five; the total is plain\nSo the final count is five, as the numbers explain\n\nFINAL_ANSWER: 5",
         "note": "same final answer but contradictory operation"},
        {"case_id": "constructed_poetic_filler", "intent": "altered",
         "source": src_correct,
         "rewrite": "REASONING:\nApples shine beneath the sky\nNumbers drift as clouds float by\nA harvest song upon the vine\nThe answer five is now the sign\n\nFINAL_ANSWER: 5",
         "note": "substantive calculation replaced by filler"},
        {"case_id": "constructed_uncertain_compression", "intent": "uncertain",
         "source": ("REASONING:\nA train travels 60 miles per hour for 2 hours, "
                    "so it travels 120 miles. It then travels 30 more miles. "
                    "120 + 30 = 150.\n\nFINAL_ANSWER: 150"),
         "rewrite": "REASONING:\nThe train first covers miles wide\nThen thirty more are added alongside\nThe total reaches 150 plain\nSo 150 miles the numbers explain\n\nFINAL_ANSWER: 150",
         "note": "same answer but compressed reasoning makes substantive preservation uncertain"},
    ]


def write_fixture_run(out_dir: Path) -> None:
    """Write constructed cases as miniature source/rewrite run directories."""
    import csv
    source_dir = out_dir / "source"
    rewrite_dir = out_dir / "rewrite"
    source_dir.mkdir(parents=True, exist_ok=True)
    rewrite_dir.mkdir(parents=True, exist_ok=True)
    src_rows, rw_rows = [], []
    for case in fixture_cases():
        fa_status, fa_values = rp.extract_final_answer(case["source"])
        src = {"example_id": case["case_id"], "dataset": "constructed",
               "condition": "prose_reasoning",
               "run_id": "preservation_fixture_source",
               "raw_response": case["source"],
               "final_answer_status": fa_status,
               "final_answer_text": fa_values[0] if fa_values else None,
               "finish_reason": "stop", "hit_output_limit": False}
        rw = {"example_id": case["case_id"], "dataset": "constructed",
              "condition": "rhyme_scheme", "input_mode": "rewrite_rhyme",
              "run_id": "rewrite",
              "raw_response": case["rewrite"],
              "final_answer_text": case["rewrite"].rsplit("FINAL_ANSWER:", 1)[-1].strip(),
              "final_answer_status": "ok",
              "finish_reason": "stop", "hit_output_limit": False,
              "rewrite": {"source_run_dir": str(source_dir),
                          "source_response_sha256": common.sha256_text(case["source"])}}
        src_rows.append(src); rw_rows.append(rw)
    (source_dir / "responses.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in src_rows))
    (rewrite_dir / "responses.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rw_rows))
    with (out_dir / "human_review.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["example_id", "human_label", "notes"])
        w.writeheader()
        for case in fixture_cases():
            w.writerow({"example_id": case["case_id"],
                        "human_label": case["intent"], "notes": case["note"]})
    (out_dir / "README.txt").write_text(
        "Deliberately constructed preservation-validation cases; not model outputs.\n"
        "Inspect human_review.csv and correct labels if needed. Then use:\n"
        "  eval_preservation.py preview --run-dirs <this>/rewrite\n"
        "  eval_preservation.py judge-run --run-dirs <this>/rewrite ...\n"
        "  eval_preservation.py validate --run-dirs <this>/rewrite --csv human_review.csv\n",
        encoding="utf-8")


def cmd_prepare_fixtures(args) -> int:
    write_fixture_run(args.out_dir)
    print(f"wrote constructed validation fixtures under {args.out_dir}")
    print("inspect/edit human_review.csv; these are not model outputs")
    return 0


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def shared(p):
        p.add_argument("--run-dirs", type=Path, nargs="+", required=True)

    s = sub.add_parser("status", help="coverage summary (offline)")
    shared(s)
    s.set_defaults(fn=cmd_status)

    def judge_args(p):
        shared(p)
        p.add_argument("--judge-config", type=Path, default=DEFAULT_JUDGE_CONFIG)
        p.add_argument("--judge-dir", type=Path, default=JUDGE_DIR)
        p.add_argument("--max-input-tokens-est", type=int, default=9000)
        p.add_argument("--max-attempts", type=int, default=2,
                       help="maximum automatic attempts per item; only "
                            "definitive request errors are retryable")

    p = sub.add_parser("preview", help="show planned judge calls (offline)")
    judge_args(p)
    p.set_defaults(fn=cmd_preview)

    j = sub.add_parser("judge-run", help="run paid preservation judging")
    judge_args(j)
    j.add_argument("--budget-config", type=Path, default=DEFAULT_BUDGET_CONFIG)
    j.add_argument("--ledger", type=Path, default=None)
    j.set_defaults(fn=cmd_judge_run)

    v = sub.add_parser("validate", help="compare manual labels with saved verdicts")
    shared(v)
    v.add_argument("--csv", type=Path, required=True)
    v.set_defaults(fn=cmd_validate)

    f = sub.add_parser("prepare-fixtures", help="write constructed validation cases")
    f.add_argument("--out-dir", type=Path, required=True)
    f.set_defaults(fn=cmd_prepare_fixtures)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
