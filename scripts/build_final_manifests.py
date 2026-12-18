#!/usr/bin/env python3
"""Build and validate the final experiment's separated data manifests.

Writes four ID-only manifests (development/debugging, demonstration
candidates, held-out evaluation, and the preselected repeated-sampling
subset). Final evaluation uses official test splits; development and
demonstrations use the established non-test pools. Manifests record content
hashes and exclusion counts, never question or answer text.

Usage:
    python3 scripts/build_final_manifests.py --final-size-per-dataset 50
    python3 scripts/build_final_manifests.py --final-size-per-dataset 50 --check
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import common
import select_disjoint_pilot as sdp

REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESSED = REPO_ROOT / "data" / "processed"
MANIFESTS = REPO_ROOT / "data" / "manifests"
OUTPUTS = REPO_ROOT / "outputs"
POOLS = {
    "gsm8k": {"dev_split": "train", "test_split": "test"},
    "logiqa_v2": {"dev_split": "validation", "test_split": "test"},
}
DATASETS = ("gsm8k", "logiqa_v2")
PRIOR_MANIFESTS = ("pilot.json", "pilot_disjoint.json", "screening4.json",
                   "dev_pilot.json")
LIMITATIONS = (
    "Content matching is exact after the repository's established key: "
    "GSM8K question text; LogiQA passage+question+ordered A-D option "
    "texts. Reordered options, paraphrases, and near-duplicates are not "
    "detected. For final evaluation this script conservatively excludes "
    "any test item whose content occurs anywhere in the corresponding "
    "development pool, which is stricter than excluding only previously "
    "used items."
)


def content_hash(rec: dict) -> str:
    key = sdp.content_key(rec)
    return common.sha256_text(json.dumps(key, ensure_ascii=False,
                                         sort_keys=True, default=list))


def load_inputs(dataset: str, split: str) -> dict[str, dict]:
    return {r["example_id"]: r for r in common.read_jsonl(
        PROCESSED / f"{dataset}_{split}.inputs.jsonl")}


def manifest_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    m = json.loads(path.read_text(encoding="utf-8"))
    return {eid for p in m.get("pools", {}).values()
            for eid in p.get("example_ids", [])}


def used_ids() -> tuple[set[str], dict]:
    ids, sources = set(), {}
    for name in PRIOR_MANIFESTS:
        got = manifest_ids(MANIFESTS / name)
        sources[f"data/manifests/{name}"] = len(got)
        ids |= got
    for p in sorted(OUTPUTS.glob("*/responses.jsonl")) + sorted(
            OUTPUTS.glob("*/failures.jsonl")):
        got = {r["example_id"] for r in common.read_jsonl(p)}
        sources[str(p.relative_to(REPO_ROOT))] = len(got)
        ids |= got
    return ids, sources


def ids_to_keys(ids: set[str], all_dev: dict[str, dict]) -> set[str]:
    return {content_hash(r) for r in all_dev.values()
            if r["example_id"] in ids}


def choose_unique(records: dict[str, dict], forbidden_keys: set[str],
                  forbidden_ids: set[str], n: int, seed: int) -> dict:
    eligible, seen = [], set()
    excluded = {"used_or_prior_id": 0, "content_in_test_or_dev": 0,
                "duplicate_content_in_pool": 0}
    for eid in sorted(records):
        h = content_hash(records[eid])
        if eid in forbidden_ids:
            excluded["used_or_prior_id"] += 1
        elif h in forbidden_keys:
            excluded["content_in_test_or_dev"] += 1
        elif h in seen:
            excluded["duplicate_content_in_pool"] += 1
        else:
            seen.add(h)
            eligible.append(eid)
    chosen = sorted(random.Random(seed).sample(
        eligible, min(n, len(eligible))))
    return {"example_ids": chosen, "eligible_count": len(eligible),
            "excluded": excluded,
            "shortfall": max(0, n - len(chosen)),
            "content_hashes": {eid: content_hash(records[eid])
                               for eid in chosen}}


def write(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def build(args) -> dict:
    prior_ids, sources = used_ids()
    out = {"seed": args.seed, "sampling_seed": args.sampling_seed,
           "matching_rule": sdp.MATCHING_RULE, "limitations": LIMITATIONS,
           "exclusion_sources": sources, "files": {}}

    dev_pools, demo_pools, final_pools, sampling_pools = {}, {}, {}, {}
    validation = {"problems": [], "counts": {}}
    for ds in DATASETS:
        spec = POOLS[ds]
        dev_records = load_inputs(ds, spec["dev_split"])
        test_records = load_inputs(ds, spec["test_split"])
        dev_by_id = dev_records
        test_keys = {content_hash(r) for r in test_records.values()}

        # 1. Development/debugging: the union of pilot_disjoint and
        # dev_pilot. This is intentionally descriptive of actual past use,
        # not a claim that these items are fresh.
        union, dup = [], []
        seen_keys = set()
        for name in ("pilot_disjoint.json", "dev_pilot.json"):
            for eid in sorted(manifest_ids(MANIFESTS / name) & set(dev_by_id)):
                h = content_hash(dev_by_id[eid])
                if h in seen_keys:
                    dup.append({"example_id": eid,
                                "reason": "duplicate_content_in_development_union"})
                    continue
                seen_keys.add(h)
                union.append(eid)
        dev_keys = {content_hash(dev_by_id[eid]) for eid in union}
        dev_pools[ds] = {"split": spec["dev_split"], "example_ids": union,
                         "selected_count": len(union),
                         "content_hashes": {eid: content_hash(dev_by_id[eid])
                                            for eid in union},
                         "excluded": dup}

        # 2. Demonstration candidates: fresh non-test items, disjoint by
        # content from the development/debugging union and all prior output.
        forbidden = set(test_keys) | dev_keys | ids_to_keys(prior_ids, dev_by_id)
        demo = choose_unique(dev_records, forbidden, prior_ids,
                             args.demo_size_per_dataset, args.seed + 11)
        demo_pools[ds] = {"split": spec["dev_split"], **demo}
        if demo["shortfall"]:
            validation["problems"].append(
                f"{ds}: demonstration shortfall {demo['shortfall']}")

        # 3. Final evaluation: official test split. Conservative content
        # exclusion uses the whole corresponding dev pool, so every prior or
        # future dev/demo item from that pool is covered by content.
        dev_pool_keys = {content_hash(r) for r in dev_records.values()}
        eligible, excluded = [], []
        for eid in sorted(test_records):
            h = content_hash(test_records[eid])
            if h in dev_pool_keys:
                excluded.append({"example_id": eid,
                                 "reason": "content_occurs_in_development_pool"})
            else:
                eligible.append(eid)
        chosen = sorted(random.Random(args.seed).sample(
            eligible, min(args.final_size_per_dataset, len(eligible))))
        if len(chosen) < args.final_size_per_dataset:
            validation["problems"].append(
                f"{ds}: final evaluation shortfall "
                f"{args.final_size_per_dataset - len(chosen)}")
        final_pools[ds] = {
            "split": spec["test_split"], "eval_pool_size": len(test_records),
            "eligible_count": len(eligible), "example_ids": chosen,
            "selected_count": len(chosen),
            "excluded": excluded,
            "content_hashes": {eid: content_hash(test_records[eid])
                               for eid in chosen}}

        # 4. Repeated-sampling subset: random in advance from final IDs.
        samp_n = min(args.sampling_size_per_dataset, len(chosen))
        samp = sorted(random.Random(args.sampling_seed).sample(
            sorted(chosen), samp_n))
        sampling_pools[ds] = {
            "split": spec["test_split"], "example_ids": samp,
            "selected_count": len(samp),
            "content_hashes": {eid: content_hash(test_records[eid])
                               for eid in samp},
            "selection_rule": "random.Random(sampling_seed).sample over sorted final IDs before any final generation"}
        validation["counts"][ds] = {
            "development": len(union), "demonstrations": len(demo["example_ids"]),
            "final": len(chosen), "sampling": len(samp)}

    base = {
        "stage": "evaluation preparation",
        "seed": args.seed,
        "matching_rule": sdp.MATCHING_RULE,
        "limitations": LIMITATIONS,
        "dataset_versions": "data/manifests/sources.json",
    }
    files = {
        "development": (MANIFESTS / "final_dev_debug.json", {
            **base, "name": "final_dev_debug", "stage": "development",
            "purpose": "Union of existing non-test debugging/pilot questions; records actual prior development exposure.",
            "pools": dev_pools}),
        "demonstrations": (MANIFESTS / "final_demo_candidates.json", {
            **base, "name": "final_demo_candidates", "stage": "development",
            "purpose": "Unvalidated demonstration candidates for the next stage; not a validated demonstration bank.",
            "selection_seed": args.seed + 11,
            "pools": demo_pools}),
        "final": (MANIFESTS / f"final_eval_n{args.final_size_per_dataset}_seed{args.seed}.json", {
            **base, "name": f"final_eval_n{args.final_size_per_dataset}_seed{args.seed}",
            "stage": "evaluation",
            "purpose": "Held-out final evaluation questions from official test splits.",
            "pools": final_pools}),
        "sampling": (MANIFESTS / f"final_sampling_subset_n{args.sampling_size_per_dataset}_seed{args.sampling_seed}.json", {
            **base, "name": f"final_sampling_subset_n{args.sampling_size_per_dataset}_seed{args.sampling_seed}",
            "stage": "evaluation",
            "purpose": "Preselected repeated-sampling subset of the final evaluation manifest.",
            "sampling_seed": args.sampling_seed,
            "pools": sampling_pools}),
    }
    for role, (path, obj) in files.items():
        obj["problems"] = validation["problems"]
        write(path, obj)
        out["files"][role] = str(path.relative_to(REPO_ROOT))
    out["validation"] = validation
    write(MANIFESTS / "final_manifest_index.json", out)
    return out


def check_file(path: Path) -> list[str]:
    problems = []
    m = json.loads(path.read_text(encoding="utf-8"))
    for ds, pool in m.get("pools", {}).items():
        records = load_inputs(ds, pool["split"])
        ids = pool.get("example_ids", [])
        if len(ids) != len(set(ids)):
            problems.append(f"{path.name}/{ds}: duplicate IDs")
        missing = [eid for eid in ids if eid not in records]
        if missing:
            problems.append(f"{path.name}/{ds}: {len(missing)} IDs missing")
        hashes = [content_hash(records[eid]) for eid in ids if eid in records]
        if len(hashes) != len(set(hashes)):
            problems.append(f"{path.name}/{ds}: duplicate content in sample")
        stored = pool.get("content_hashes", {})
        for eid in ids:
            if eid in records and stored.get(eid) != content_hash(records[eid]):
                problems.append(f"{path.name}/{ds}: content hash mismatch for {eid}")
    text = path.read_text(encoding="utf-8")
    for forbidden in ('"question"', '"context"', '"options"', '"gold_answer"'):
        if forbidden in text:
            problems.append(f"{path.name}: possible content/answer field leakage")
    return problems


def cmd_build(args) -> int:
    result = build(args)
    problems = result["validation"]["problems"]
    for role, rel in result["files"].items():
        problems += check_file(REPO_ROOT / rel)
        print(f"{role}: wrote {rel}")
    for ds, c in result["validation"]["counts"].items():
        print(f"{ds}: development={c['development']} demos={c['demonstrations']} "
              f"final={c['final']} sampling={c['sampling']}")
    print(f"index: {MANIFESTS / 'final_manifest_index.json'}")
    for p in problems:
        print(f"PROBLEM: {p}", file=sys.stderr)
    return 1 if problems else 0


def cmd_check(args) -> int:
    index = MANIFESTS / "final_manifest_index.json"
    if not index.exists():
        print("error: final_manifest_index.json not built", file=sys.stderr)
        return 1
    data = json.loads(index.read_text(encoding="utf-8"))
    problems = []
    for rel in data["files"].values():
        problems += check_file(REPO_ROOT / rel)
    final = json.loads((REPO_ROOT / data["files"]["final"]).read_text())
    sampling = json.loads((REPO_ROOT / data["files"]["sampling"]).read_text())
    for ds in DATASETS:
        f = set(final["pools"][ds]["example_ids"])
        s = set(sampling["pools"][ds]["example_ids"])
        if not s <= f:
            problems.append(f"{ds}: sampling subset is not contained in final")
    if problems:
        for p in problems:
            print(f"PROBLEM: {p}", file=sys.stderr)
        return 1
    print("final manifests OK: schema, splits, hashes, within-sample uniqueness, and sampling subset verified")
    print("content-level test/dev separation is enforced at build time; see limitations in the manifest index")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--final-size-per-dataset", type=int, required=True)
    ap.add_argument("--demo-size-per-dataset", type=int, default=15)
    ap.add_argument("--sampling-size-per-dataset", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--sampling-seed", type=int, default=20261205)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        return cmd_check(args)
    return cmd_build(args)


if __name__ == "__main__":
    sys.exit(main())
