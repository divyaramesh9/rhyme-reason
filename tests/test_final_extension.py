"""Hardware-independent tests for the focused final-experiment extension."""

import json
from pathlib import Path

import eval_preservation as ep
import freeze_selection as fs
import prompt_lib
import run_generation as rg

REPO_ROOT = Path(__file__).resolve().parent.parent

GSM8K_REC = {
    "example_id": "g1", "dataset": "gsm8k", "split": "train",
    "question": "Tom has 2 apples and buys 3. How many apples?",
    "context": None, "options": None,
}

PROSE_RAW = "REASONING:\nTom starts with 2 and adds 3, so 2+3=5.\n\nFINAL_ANSWER: 5"
RHYME_RAW = "REASONING:\nTwo apples start the count\nThree more join the amount\nFive is the total we see\nSo five apples there be\n\nFINAL_ANSWER: 5"


def templates():
    return prompt_lib.load_templates(REPO_ROOT / "prompts")


def synthetic_bank():
    return {
        "bank_version": "final_demo_bank.v1",
        "datasets": {
            "gsm8k": {"examples": [
                {"example_id": "demo1", "order": 1,
                 "input": dict(GSM8K_REC, example_id="demo1"),
                 "prose_response": PROSE_RAW,
                 "rhyme_response": RHYME_RAW,
                 "manual_review": {"approved": True}},
                {"example_id": "demo2", "order": 2,
                 "input": dict(GSM8K_REC, example_id="demo2",
                               question="Sue has 4 pears and eats 1. How many pears?"),
                 "prose_response": PROSE_RAW,
                 "rhyme_response": RHYME_RAW,
                 "manual_review": {"approved": True}},
            ]}
        },
    }


def test_rewrite_prompt_contains_source_verbatim_and_no_gold():
    t = templates()
    rt = prompt_lib.load_rewrite_template("rhyme_scheme", REPO_ROOT / "prompts")
    msgs = prompt_lib.build_rewrite_messages(GSM8K_REC, PROSE_RAW, t, rt)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert PROSE_RAW in msgs[1]["content"]
    assert "Do not correct mathematical or logical errors" in msgs[1]["content"]
    assert "gold_answer" not in json.dumps(msgs)


def test_fewshot_messages_match_example_order_and_condition_response():
    bank = synthetic_bank()
    t = templates()
    msgs = prompt_lib.build_fewshot_messages(
        GSM8K_REC, "rhyme_scheme", t, bank)
    assert [m["role"] for m in msgs] == [
        "system", "user", "assistant", "user", "assistant", "user"]
    assert msgs[2]["content"] == RHYME_RAW
    assert msgs[4]["content"] == RHYME_RAW
    assert GSM8K_REC["question"] in msgs[-1]["content"]
    prose = prompt_lib.build_fewshot_messages(
        GSM8K_REC, "prose_reasoning", t, bank)
    assert prose[2]["content"] == PROSE_RAW
    # Same demonstration identities/order; only the assistant response field changes.
    assert msgs[1]["content"] != prose[1]["content"]  # device instructions differ
    assert "demo1" not in json.dumps(msgs)  # ids are metadata, not prompt text


def test_demo_bank_validation_rejects_answer_leakage_and_unapproved():
    bank = synthetic_bank()
    assert rg.validate_demo_bank(bank) == []
    leaked = json.loads(json.dumps(bank))
    leaked["datasets"]["gsm8k"]["examples"][0]["input"]["gold_answer"] = "5"
    assert any("answer fields" in p for p in rg.validate_demo_bank(leaked))
    unapproved = json.loads(json.dumps(bank))
    unapproved["datasets"]["gsm8k"]["examples"][0]["manual_review"] = {"approved": False}
    assert any("manual review" in p for p in rg.validate_demo_bank(unapproved))


def test_rewrite_source_eligibility_policy():
    ok = {"raw_response": PROSE_RAW}
    assert rg.rewrite_source_status(ok)[0] == "eligible"
    truncated = {"raw_response": "REASONING:\n2+3=5 but no conclusion"}
    assert rg.rewrite_source_status(truncated)[0] == "missing_or_ambiguous_final_answer"
    ambiguous = {"raw_response": "REASONING:\nx\nFINAL_ANSWER: 4\nFINAL_ANSWER: 5"}
    assert rg.rewrite_source_status(ambiguous)[0] == "missing_or_ambiguous_final_answer"
    empty = {"raw_response": "FINAL_ANSWER: 5"}
    assert rg.rewrite_source_status(empty)[0] == "empty_visible_reasoning"
    assert rg.rewrite_source_status(None)[0] == "missing_source_response"
    # Incorrect and even malformed payloads remain usable when the marker is
    # unambiguous: rewriting must not correct or silently discard them.
    malformed = {"raw_response": "REASONING:\nunclear\nFINAL_ANSWER: five"}
    assert rg.rewrite_source_status(malformed)[0] == "eligible"


def test_preservation_verdict_parser():
    valid = json.dumps({
        "verdict": "preserved",
        "final_answer_preserved": True,
        "operations_or_logic_preserved": True,
        "contradiction_or_unsupported_step": False,
        "poetic_filler_replaces_reasoning": False,
        "evidence": "same operation and answer",
        "uncertainties": [],
    })
    status, parsed = ep.parse_preservation_verdict(valid)
    assert status == "resolved" and parsed["verdict"] == "preserved"
    bad = valid.replace('"preserved"', '"pass"', 1)
    assert ep.parse_preservation_verdict(bad)[0] == "judge_output_invalid"


def test_preservation_messages_contain_no_gold_or_model_identity():
    msgs = ep.build_messages(PROSE_RAW, RHYME_RAW, "test evidence", REPO_ROOT / "judge")
    blob = json.dumps(msgs).lower()
    assert "gold_answer" not in blob
    assert "correctness results" not in blob
    assert "qwen" not in blob and "llama" not in blob and "gpt-4o" not in blob
    assert PROSE_RAW in msgs[1]["content"]
    assert RHYME_RAW in msgs[1]["content"]


def test_public_metadata_uses_repo_relative_paths():
    index = json.loads(
        (REPO_ROOT / "data/manifests/final_manifest_index.json").read_text())
    for source in index["exclusion_sources"]:
        assert not Path(source).is_absolute()
        assert "/Users/" not in source

    frozen = json.loads(
        (REPO_ROOT / "configs/device_selection.frozen.json").read_text())
    assert frozen["selection_file"] == "configs/device_selection.json"
    assert not Path(frozen["selection_file"]).is_absolute()


def test_meter_prompt_versions_document_correction():
    current = (REPO_ROOT / "prompts/meter.txt").read_text()
    original = (REPO_ROOT / "prompts/meter_v1.txt").read_text()
    assert "an iambic pentameter" in current
    assert "Do not enumerate the lines." in current
    assert "a iambic pentameter" in original
    assert "Do not enumerate the lines." not in original


def test_frozen_selection_verify_accepts_documented_meter_supersession():
    assert fs.verify(REPO_ROOT / "configs/device_selection.frozen.json") == 0
