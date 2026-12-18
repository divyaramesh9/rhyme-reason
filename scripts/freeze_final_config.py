#!/usr/bin/env python3
"""Write the versioned final-experiment configuration for the focused design.

The default output is a draft. Use ``--freeze`` only after the alliteration
policy/prompt decision, budget sub-cap, validated demonstration bank, and smoke
checkpoint have all been explicitly approved. The command records hashes; it
does not run generation or judging.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import common

REPO_ROOT = Path(__file__).resolve().parent.parent
CONDITIONS = ["answer_only", "prose_reasoning", "line_breaks", "anaphora",
              "epistrophe", "alliteration", "rhyme_scheme", "meter"]
MODELS = ["configs/model_qwen2.5-7b-instruct-4bit.json",
          "configs/model_llama-3.1-8b-instruct-4bit.json",
          "configs/model_gpt-4o-2024-08-06.json"]


def sha(path: Path) -> str:
    return common.sha256_file(path)


def model_entries():
    out=[]
    for rel in MODELS:
        p=REPO_ROOT/rel; cfg=json.loads(p.read_text())
        out.append({"config":rel,"config_sha256":sha(p),
                    "backend":cfg.get("backend","mlx_local"),
                    "repo_id":cfg.get("repo_id"),"revision":cfg.get("revision"),
                    "openai_model_snapshot":cfg.get("model")})
    return out


def build(args):
    index_path=REPO_ROOT/"data/manifests/final_manifest_index.json"
    index=json.loads(index_path.read_text())
    final=REPO_ROOT/index["files"]["final"]
    counts={ds:len(p["example_ids"]) for ds,p in json.loads(final.read_text())["pools"].items()}
    bank_path=Path(args.demo_bank) if args.demo_bank else None
    bank_sha=sha(bank_path) if bank_path and bank_path.exists() else None
    cfg={
      "config_version":"final_experiment.v2",
      "status":"frozen" if args.freeze else "draft_pending_validation",
      "created_at":common.utc_now(),
      "supersedes":"configs/final_experiment.v1.draft.json",
      "scope":{"final_questions_per_dataset":args.questions_per_dataset,
               "same_questions_across_models_and_conditions":True,
               "manifest_count_check":{"observed":counts},
               "excluded":["repeated_sampling","combined_constraints","new_constraints",
                           "alliteration_meter_rewriting_or_few_shot"]},
      "matrix":{"zero_shot":{"conditions":CONDITIONS,"generations":2400},
                "posthoc_rhyme_rewrite":{"max_generations":300,
                  "source_condition":"prose_reasoning","target_condition":"rhyme_scheme",
                  "eligibility":"non-empty visible reasoning and exactly one FINAL_ANSWER marker; correctness irrelevant; unusable/missing sources are explicit pipeline failures"},
                "two_shot":{"conditions":["rhyme_scheme","prose_reasoning"],"shots":2,
                  "generations":600,"matching":"same demonstration identities/order, target wording, output format, decoding, output cap"},
                "planned_total_max":3300},
      "data_manifests":index["files"],
      "data_manifest_index_sha256":sha(index_path),
      "models":model_entries(),
      "decoding":{"output_cap_tokens":args.output_cap,
        "local_models":"greedy argmax (mlx make_sampler(temp=0.0)); no repetition penalty",
        "gpt4o":"temperature=0 requested; provider does not guarantee bit-identical repeats",
        "truncation_policy":"preserve as failures/outcomes; never repair, extend, or regenerate merely because truncated/wrong/malformed/nonadherent"},
      "input_modes":{"direct":"zero-shot conditions",
        "rewrite_rhyme":{"prompt":"prompts/rewrite/rhyme_scheme.txt",
          "prompt_sha256":sha(REPO_ROOT/"prompts/rewrite/rhyme_scheme.txt")},
        "two_shot":{"demonstration_bank":str(bank_path) if bank_path else None,
          "demonstration_bank_sha256":bank_sha,
          "response_fields":{"rhyme_scheme":"rhyme_response","prose_reasoning":"prose_response"}}},
      "prompt_template_sha256":{"system":sha(REPO_ROOT/"prompts/system.txt"),
        **{c:sha(REPO_ROOT/f"prompts/{c}.txt") for c in CONDITIONS}},
      "alliteration_policy":{"decision":args.alliteration_policy,
        "prompt_decision":args.alliteration_prompt_decision,
        "note":"must match the implemented evaluator/rubric versions at freeze time"},
      "evaluation_policy":{
        "answer_scoring":"strict line-anchored uppercase FINAL_ANSWER only; missing/malformed/ambiguous/truncated finals are unsuccessful outcomes",
        "adherence_py_sha256":sha(REPO_ROOT/"scripts/adherence.py"),
        "evaluator_policy_sha256":sha(REPO_ROOT/"configs/evaluator_policy.json"),
        "parser_sha256":sha(REPO_ROOT/"scripts/response_parsing.py"),
        "scorer_sha256":sha(REPO_ROOT/"scripts/score_answers.py"),
        "judge_config":"configs/judge_gpt-5-mini-2025-08-07.json",
        "judge_config_sha256":sha(REPO_ROOT/"configs/judge_gpt-5-mini-2025-08-07.json"),
        "rewrite_preservation":{"evaluator":"scripts/eval_preservation.py",
          "evaluator_sha256":sha(REPO_ROOT/"scripts/eval_preservation.py"),
          "rubric":"judge/rubrics/rewrite_preservation.txt",
          "rubric_sha256":sha(REPO_ROOT/"judge/rubrics/rewrite_preservation.txt")}},
      "budget":{"total_cap_usd":20.0,"judging_subcap_usd":args.judging_subcap,
        "note":"sub-cap applies only if the user has explicitly approved changing configs/budget.json"},
      "resume_policy":{"generation":"append-only completed question/condition work skipped; changed cache identity requires a new output directory",
        "judging":"sequential ledger-guarded; ambiguous provider failures reserved; no silent evaluator substitution"},
      "freeze_dependencies":{
        "satisfied":[
          "explicit alliteration evaluator/prompt decision (letter-primary retained)",
          "explicit budget sub-cap approval recorded in configs/budget.json"],
        "pending":[
          "validated manually reviewed demonstration bank",
          "bounded smoke checkpoint inspected",
          "no pending implementation changes affecting prompts/evaluators"]}}
    return cfg


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--questions-per-dataset",type=int,default=50)
    ap.add_argument("--output-cap",type=int,default=1024)
    ap.add_argument("--demo-bank",default=None)
    ap.add_argument("--alliteration-policy",choices=["current_letter_primary","proposed_phonetic"],default="current_letter_primary")
    ap.add_argument("--alliteration-prompt-decision",choices=["keep_letter_wording","sound_wording_revision"],default="keep_letter_wording")
    ap.add_argument("--judging-subcap",type=float,default=12.0)
    ap.add_argument("--freeze",action="store_true")
    ap.add_argument("--out",type=Path)
    a=ap.parse_args()
    cfg=build(a)
    errors=[]
    obs=cfg["scope"]["manifest_count_check"]["observed"]
    if any(n!=a.questions_per_dataset for n in obs.values()):
        errors.append(f"manifest counts are {obs}, expected {a.questions_per_dataset} per dataset")
    if a.freeze:
        if not a.demo_bank or not Path(a.demo_bank).exists(): errors.append("--freeze requires an existing --demo-bank")
        if a.alliteration_policy!="proposed_phonetic" and a.alliteration_prompt_decision=="sound_wording_revision":
            errors.append("inconsistent placeholder alliteration choices; edit command arguments explicitly")
        if a.judging_subcap<=0: errors.append("judging subcap must be positive")
    out=a.out or REPO_ROOT/("configs/final_experiment.v2.frozen.json" if a.freeze else "configs/final_experiment.v2.draft.generated.json")
    if errors:
        for e in errors: print("error: "+e,file=sys.stderr)
        return 1
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(cfg,indent=2,ensure_ascii=False)+"\n")
    print(f"wrote {out} ({cfg['status']})")
    return 0

if __name__=="__main__": sys.exit(main())
