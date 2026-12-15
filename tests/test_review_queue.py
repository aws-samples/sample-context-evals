# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""`review-queue --run R` (#30): every question most arms got wrong in a graded run goes in the owner-review queue
as `disagreement` (ADR 0002), keeping the other reasons and every owner decision; variants are left out, run
failures don't count, and held-out questions count only from a final run. The same pass queues `drift` (#22) and
`matcher_gold`, a question whose answer the run's matcher check accepted with cause `gold` (#34)."""

import csv
import datetime as dt
import hashlib
import json

import pytest

from context_evals import review
from context_evals.cli import main
from context_evals.files import read_jsonl, write_jsonl

TODAY = dt.date(2026, 12, 8)


def question(qid, status="auto-checked", **kw):
    return {"id": qid, "text": f"question {qid}", "expected_behavior": "answer", "primary_group": "join",
            "verification_status": status, "negative": None,
            "gold": {"kind": "sql", "sql": "SELECT 1", "result": {"columns": ["x"], "rows": [[1]]}}, **kw}


def outcome(qid, arm, result, model="m1", trial=1):
    return {"question_id": qid, "arm": arm, "model": model, "trial": trial, "outcome": result}


def make_set(tmp_path, main_, held=(), vs=(), queue=()):
    s = tmp_path / "set"
    s.mkdir()
    write_jsonl(s / "questions.jsonl", main_)
    write_jsonl(s / "held_out.jsonl", [{**h, "held_out": True} for h in held])
    write_jsonl(s / "variants.jsonl", list(vs))
    sha = hashlib.sha256((s / "held_out.jsonl").read_bytes()).hexdigest()
    (s / "build_config.json").write_text(json.dumps({
        "held_out": {"file": "held_out.jsonl", "n": len(held), "sha256": sha},
        "owner_review_queue": list(queue)}))
    return s


def make_run(tmp_path, outcomes, final=False, name="run"):
    r = tmp_path / name
    r.mkdir()
    (r / "run_config.json").write_text(json.dumps({"final": final}))
    write_jsonl(r / "outcomes.jsonl", outcomes)
    return r


def queue_of(s):
    return {e["id"]: e["reasons"] for e in json.loads((s / "build_config.json").read_text())["owner_review_queue"]}


# --- which questions most arms got wrong ---------------------------------------------------------------------

def test_a_question_is_queued_when_a_strict_majority_of_arms_got_it_wrong():
    o = [outcome("q1", a, "confident_error") for a in "ABC"]  # 3 of 3
    o += [outcome("q2", "A", "correct"), outcome("q2", "B", "partial"), outcome("q2", "C", "wrong_abstention")]
    o += [outcome("q3", "A", "correct"), outcome("q3", "B", "correct"), outcome("q3", "C", "confident_error")]
    o += [outcome("q4", "A", "correct"), outcome("q4", "B", "confident_error")]  # 1 of 2 is not most
    found = review.disagreements(o)
    assert {q: d["queued"] for q, d in found.items()} == {"q1": True, "q2": True, "q3": False, "q4": False}
    assert found["q2"]["wrong"] == ["B", "C"] and found["q2"]["share"] == pytest.approx(2 / 3)
    # The threshold is a flag: at 0.25, one wrong arm of two is enough.
    assert review.disagreements(o, arm_share=0.25)["q4"]["queued"]


def test_each_arm_is_averaged_over_trials_and_then_models_and_run_failures_do_not_count():
    o = [
        # Arm A: model m1 wrong 2 of 3, model m2 wrong 0 of 1 -> mean 1/3: not wrong.
        outcome("q", "A", "confident_error", "m1", 1), outcome("q", "A", "confident_error", "m1", 2),
        outcome("q", "A", "correct", "m1", 3), outcome("q", "A", "correct", "m2", 1),
        # Arm B: every trial a run failure, so B doesn't count at all.
        outcome("q", "B", "run_failure", "m1", 1), outcome("q", "B", "run_failure", "m2", 1),
        # Arm C: a run failure and a confident error -> wrong 1 of 1.
        outcome("q", "C", "run_failure", "m1", 1), outcome("q", "C", "confident_error", "m1", 2),
        # Arm D: wrong on both models.
        outcome("q", "D", "partial", "m1", 1), outcome("q", "D", "confident_error", "m2", 1),
    ]
    found = review.disagreements(o)["q"]
    assert found["arms"] == 3 and found["wrong"] == ["C", "D"] and found["queued"]
    # Only run failures, or too few arms answering: never queued.
    assert not review.disagreements([outcome("x", a, "run_failure") for a in "ABC"]).get("x")
    assert not review.disagreements([outcome("x", "A", "confident_error")])["x"]["queued"]  # --min-arms 2
    assert review.disagreements([outcome("x", "A", "confident_error")], min_arms=1)["x"]["queued"]


# --- the queue -----------------------------------------------------------------------------------------------

def wrong(qid, arms="ABC"):
    return [outcome(qid, a, "confident_error") for a in arms]


def test_review_queue_adds_disagreement_keeping_other_reasons_and_never_queues_twice(tmp_path):
    s = make_set(tmp_path, [question("q1"), question("q2"), question("q3", "needs-owner-review")],
                 vs=[{**question("q1-typo"), "variant_of": "q1", "variant_kind": "typo"}],
                 queue=[{"id": "q3", "reasons": ["round_trip"]}, {"id": "q1-typo", "reasons": ["sample"]}])
    run_dir = make_run(tmp_path, [*wrong("q1"), *wrong("q3"), *wrong("q1-typo"),
                                  outcome("q2", "A", "correct"), outcome("q2", "B", "correct")])
    done = review.queue_disagreements(s, run_dir, today=TODAY)
    assert list(done["queued"]) == ["q1", "q3"] and done["newly_queued"] == ["q1", "q3"]
    assert queue_of(s) == {"q3": ["round_trip", "disagreement"], "q1-typo": ["sample"], "q1": ["disagreement"]}
    main_ = {q["id"]: q for q in read_jsonl(s / "questions.jsonl")}
    assert main_["q1"]["owner_review"]["reasons"] == ["disagreement"]
    assert main_["q3"]["owner_review"]["reasons"] == ["round_trip", "disagreement"]
    assert main_["q1"]["verification_status"] == "auto-checked"  # queuing doesn't change the status
    rows = {r["id"]: r for r in csv.DictReader((s / "owner_review.csv").open())}
    assert rows["q3"]["reasons"] == "round_trip; disagreement" and "q1" in rows
    # Again, on the same run: nothing new, nobody twice, one record per run.
    again = review.queue_disagreements(s, run_dir, today=TODAY)
    assert again["newly_queued"] == [] and len(queue_of(s)) == 3
    assert len(json.loads((s / "build_config.json").read_text())["owner_review"]["disagreement_runs"]) == 1


def test_an_owner_verified_question_keeps_its_decision_and_is_flagged(tmp_path):
    verified = question("q1", "owner-verified", owner_review={"queued": True, "reasons": ["sample"],
                                                              "decision": "verified", "reviewer": "owner"})
    rejected = question("q2", "owner-rejected", owner_review={"decision": "rejected"})
    s = make_set(tmp_path, [verified, rejected], queue=[{"id": "q1", "reasons": ["sample"]},
                                                         {"id": "q2", "reasons": ["sample"]}])
    run_dir = make_run(tmp_path, [*wrong("q1"), *wrong("q2")])
    done = review.queue_disagreements(s, run_dir, today=TODAY)
    assert done["queued"] == {} and list(done["flagged_verified"]) == ["q1"] and done["skipped_rejected"] == ["q2"]
    assert queue_of(s) == {"q1": ["sample"], "q2": ["sample"]}
    q1 = read_jsonl(s / "questions.jsonl")[0]
    assert q1["verification_status"] == "owner-verified" and q1["owner_review"]["decision"] == "verified"
    assert q1["owner_review"]["flagged"] == [{"reason": "disagreement", "run": str(run_dir),
                                              "flagged_on": "2026-12-08", "arms_wrong": ["A", "B", "C"],
                                              "arms": 3}]
    review.queue_disagreements(s, run_dir, today=TODAY)
    assert len(read_jsonl(s / "questions.jsonl")[0]["owner_review"]["flagged"]) == 1  # once per run
    row = next(csv.DictReader((s / "owner_review.csv").open()))
    assert row["id"] == "q1" and row["decision"] == "verified"


def test_held_out_questions_are_queued_only_from_a_final_run_and_their_file_is_not_rewritten(tmp_path):
    s = make_set(tmp_path, [question("q1")], held=[question("h1")], queue=[{"id": "h1", "reasons": ["held_out"]}])
    held_bytes = (s / "held_out.jsonl").read_bytes()
    final = make_run(tmp_path, [*wrong("q1"), *wrong("h1")], final=True)
    with pytest.raises(SystemExit, match="final run"):
        review.queue_disagreements(s, final)  # without --final
    # A run that isn't final can't hold held-out outcomes.
    with pytest.raises(SystemExit, match="isn't a final run"):
        review.queue_disagreements(s, make_run(tmp_path, wrong("h1"), name="tuning"), final=True)
    done = review.queue_disagreements(s, final, final=True, today=TODAY)
    assert list(done["queued"]) == ["q1", "h1"] and done["held_out_queued"] == 1
    assert queue_of(s)["h1"] == ["held_out", "disagreement"]
    assert (s / "held_out.jsonl").read_bytes() == held_bytes  # the hash the final run saw still holds


def test_review_queue_refuses_an_ungraded_run_and_unknown_questions(tmp_path):
    s = make_set(tmp_path, [question("q1")])
    ungraded = tmp_path / "ungraded"
    ungraded.mkdir()
    with pytest.raises(SystemExit, match="grade it first"):
        review.queue_disagreements(s, ungraded)
    with pytest.raises(SystemExit, match="aren't in the eval set"):
        review.queue_disagreements(s, make_run(tmp_path, wrong("other")))


def test_the_cli_takes_the_threshold_flags(tmp_path, capsys):
    s = make_set(tmp_path, [question("q1"), question("q2")])
    run_dir = make_run(tmp_path, [outcome("q1", "A", "correct"), outcome("q1", "B", "confident_error"),
                                  *wrong("q2", "A")])
    main(["review-queue", "--set", str(s), "--run", str(run_dir)])
    assert ("0 questions most arms got wrong, 0 whose gold drifted and 0 the matcher check found with wrong gold "
            "are queued") in capsys.readouterr().out
    main(["review-queue", "--set", str(s), "--run", str(run_dir), "--arm-share", "0.4", "--min-arms", "1"])
    assert "2 questions most arms got wrong, 0 whose gold drifted" in capsys.readouterr().out
    assert queue_of(s) == {"q1": ["disagreement"], "q2": ["disagreement"]}


# --- gold drift (#22) ----------------------------------------------------------------------------------------

def drift_check(qid, status="drifted", phase="end"):
    return {"question_id": qid, "phase": phase, "checked_at": "2026-12-08T00:00:00Z", "pinned": False,
            "snapshot": None, "status": status, "reason": None, "rows": 1}


def test_a_drifted_gold_is_queued_as_drift_and_a_drifted_variant_queues_its_source(tmp_path):
    verified = question("q4", "owner-verified", owner_review={"decision": "verified"})
    s = make_set(tmp_path, [question("q1"), question("q2"), question("q3"), verified],
                 vs=[{**question("q2-typo"), "variant_of": "q2", "variant_kind": "typo"}])
    run_dir = make_run(tmp_path, [*wrong("q1"), outcome("q3", "A", "correct"), outcome("q3", "B", "correct")])
    write_jsonl(run_dir / "gold_drift.jsonl", [
        drift_check("q1", "same", "start"), drift_check("q1"), drift_check("q2-typo", "failed", "start"),
        drift_check("q3", "same"), drift_check("q4")])
    done = review.queue_disagreements(s, run_dir, today=TODAY)
    assert queue_of(s) == {"q1": ["disagreement", "drift"], "q2": ["drift"]}
    assert list(done["queued"]) == ["q1"]
    assert done["drift_queued"] == {"q1": {"status": "drifted", "phase": "end"},
                                    "q2": {"status": "failed", "phase": "start"}}
    assert done["newly_queued"] == ["q1", "q2"]
    # An owner-verified question keeps its decision and is flagged for drift.
    assert done["drift_flagged_verified"] == {"q4": {"status": "drifted", "phase": "end"}}
    q4 = {q["id"]: q for q in read_jsonl(s / "questions.jsonl")}["q4"]
    assert q4["verification_status"] == "owner-verified"
    assert [m["reason"] for m in q4["owner_review"]["flagged"]] == ["drift"]
    again = review.queue_disagreements(s, run_dir, today=TODAY)
    assert again["newly_queued"] == []
    q4 = {q["id"]: q for q in read_jsonl(s / "questions.jsonl")}["q4"]
    assert len(q4["owner_review"]["flagged"]) == 1  # once per run and reason


# --- wrong gold found by the matcher check (#34) -------------------------------------------------------------

def matcher_check(run_dir, grades):
    """The run's matcher sample and imported grades, one per (question id, arm, human_grade, causes)."""
    keys = [f"{qid}|{arm}|m1|1" for qid, arm, _, _ in grades]
    (run_dir / "matcher_sample.json").write_text(json.dumps({"rows": [
        {"key": k, "question_id": qid, "arm": arm} for k, (qid, arm, _, _) in zip(keys, grades)]}))
    write_jsonl(run_dir / "matcher_grades.jsonl", [{"key": k, "human_grade": g, "cause": causes}
                                                   for k, (_, _, g, causes) in zip(keys, grades)])


def test_an_answer_accepted_with_cause_gold_queues_its_question_as_matcher_gold(tmp_path):
    verified = question("q4", "owner-verified", owner_review={"decision": "verified"})
    rejected = question("q5", "owner-rejected", owner_review={"decision": "rejected"})
    s = make_set(tmp_path, [question("q1"), question("q2"), question("q3"), verified, rejected],
                 queue=[{"id": "q1", "reasons": ["sample"]}])
    run_dir = make_run(tmp_path, wrong("q1"))
    matcher_check(run_dir, [
        ("q1", "A", "acceptable", ["gold"]), ("q1", "B", "acceptable", ["rounding", "gold"]),
        ("q2", "A", "acceptable", ["rounding"]),  # the matcher's fault, not the gold's
        ("q3", "A", "not_acceptable", []),
        ("q4", "A", "acceptable", ["gold"]), ("q5", "A", "acceptable", ["gold"])])
    done = review.queue_disagreements(s, run_dir, today=TODAY)
    assert queue_of(s) == {"q1": ["sample", "disagreement", "matcher_gold"]}
    assert done["matcher_gold_queued"] == {"q1": {"answers": ["q1|A|m1|1", "q1|B|m1|1"]}}
    assert done["newly_queued"] == ["q1"]
    main_ = {q["id"]: q for q in read_jsonl(s / "questions.jsonl")}
    assert main_["q1"]["owner_review"]["reasons"] == ["sample", "disagreement", "matcher_gold"]
    assert main_["q1"]["verification_status"] == "auto-checked"
    # An owner-verified question keeps its decision and is flagged; a rejected one is skipped.
    assert done["matcher_gold_flagged_verified"] == {"q4": {"answers": ["q4|A|m1|1"]}}
    assert done["skipped_rejected"] == ["q5"]
    assert main_["q4"]["verification_status"] == "owner-verified"
    assert main_["q4"]["owner_review"]["flagged"] == [{"reason": "matcher_gold", "run": str(run_dir),
                                                       "flagged_on": "2026-12-08", "answers": ["q4|A|m1|1"]}]
    rows = {r["id"]: r for r in csv.DictReader((s / "owner_review.csv").open())}
    assert rows["q1"]["reasons"] == "sample; disagreement; matcher_gold"
    # Again: nothing new, nobody twice, flagged once per run and reason.
    again = review.queue_disagreements(s, run_dir, today=TODAY)
    assert again["newly_queued"] == [] and queue_of(s) == {"q1": ["sample", "disagreement", "matcher_gold"]}
    q4 = {q["id"]: q for q in read_jsonl(s / "questions.jsonl")}["q4"]
    assert len(q4["owner_review"]["flagged"]) == 1


def test_a_run_with_no_matcher_grades_queues_no_matcher_gold(tmp_path):
    s = make_set(tmp_path, [question("q1")])
    run_dir = make_run(tmp_path, wrong("q1"))
    (run_dir / "matcher_sample.json").write_text(json.dumps({"rows": []}))  # drawn, nothing graded yet
    assert review.queue_disagreements(s, run_dir, today=TODAY)["matcher_gold_queued"] == {}


def test_held_out_matcher_gold_is_queued_only_from_a_final_run_without_rewriting_its_file(tmp_path):
    s = make_set(tmp_path, [question("q1")], held=[question("h1")], queue=[{"id": "h1", "reasons": ["held_out"]}])
    held_bytes = (s / "held_out.jsonl").read_bytes()
    final = make_run(tmp_path, [outcome("q1", "A", "correct"), outcome("h1", "A", "confident_error")], final=True)
    matcher_check(final, [("h1", "A", "acceptable", ["gold"])])
    with pytest.raises(SystemExit, match="final run"):
        review.queue_disagreements(s, final)  # without --final
    # A run that isn't final can't have held-out answers in its matcher check.
    tuning = make_run(tmp_path, [outcome("q1", "A", "correct")], name="tuning")
    matcher_check(tuning, [("h1", "A", "acceptable", ["gold"])])
    with pytest.raises(SystemExit, match="isn't a final run"):
        review.queue_disagreements(s, tuning, final=True)
    done = review.queue_disagreements(s, final, final=True, today=TODAY)
    assert done["matcher_gold_queued"] == {"h1": {"answers": ["h1|A|m1|1"]}} and done["held_out_queued"] == 1
    assert queue_of(s)["h1"] == ["held_out", "matcher_gold"]
    assert (s / "held_out.jsonl").read_bytes() == held_bytes


def test_matcher_import_points_to_review_queue_which_queues_the_gold_it_found(tmp_path, capsys):
    from test_matcher_validation import graded_csv, make, outcome as matcher_outcome

    s, r = make(tmp_path, [matcher_outcome("q1", "A"), matcher_outcome("q1", "B"), matcher_outcome("q2", "A")])
    main(["matcher-sample", "--set", str(s), "--run", str(r)])
    path = graded_csv(r, lambda row: ("acceptable", "gold") if row["question_id"] == "q1" else ("not_acceptable", ""))
    main(["matcher-import", "--set", str(s), "--run", str(r), "--file", str(path)])
    assert (f"2 acceptable answers have cause gold; queue their questions for owner review with `review-queue "
            f"--set {s} --run {r}`") in capsys.readouterr().out
    main(["review-queue", "--set", str(s), "--run", str(r)])
    assert "1 the matcher check found with wrong gold are queued" in capsys.readouterr().out
    assert queue_of(s) == {"q1": ["disagreement", "matcher_gold"]}  # both arms missed it, against wrong gold
