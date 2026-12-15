# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""`grade` on text questions: the LLM judge checks atomic assertions, and its outcomes are cached."""

import json
import shutil
from pathlib import Path

import pytest

from context_evals import judge
from context_evals.cli import main
from context_evals.llm import ReplayMiss

JUDGE = Path(__file__).resolve().parent.parent / "fixtures" / "judge"

FULL = "Within 30 days of delivery, refunded to the original payment method."


def grade_text(tmp_path, answer, status="answered", model="opus", cassette=JUDGE / "cassette.jsonl", extra=()):
    """Grade one run of fixture question t1 and return its outcome record."""
    set_dir, run_dir = tmp_path / "set", tmp_path / "run"
    set_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(exist_ok=True)
    shutil.copy(JUDGE / "questions.jsonl", set_dir / "questions.jsonl")
    r = {"question_id": "t1", "arm": "floor", "model": model, "trial": 0, "answer_status": status,
         "answer": answer, "sql": "", "result": None, "error": None}
    (run_dir / "runs.jsonl").write_text(json.dumps(r) + "\n")
    main(["grade", "--set", str(set_dir), "--run", str(run_dir), "--llm", f"replay:{cassette}",
          "--judge-cache", str(tmp_path / "judge_cache.jsonl"), *extra])
    return json.loads((run_dir / "outcomes.jsonl").read_text())


def test_an_answer_that_supports_every_assertion_is_correct(tmp_path, no_aws):
    o = grade_text(tmp_path, FULL)
    assert o["outcome"] == "correct"
    assert o["method"] == "judge"
    assert o["reason"]


@pytest.mark.parametrize("label, answer, outcome, reason", [
    ("one assertion missing", "You can get a refund within 30 days of delivery.", "partial",
     "1 of 2 assertions supported; missing: #2"),
    ("one assertion contradicted", "Refunds are allowed within 14 days of delivery, to the original payment method.",
     "confident_error", "1 of 2 assertions supported; contradicted: #1"),
    ("nothing supported", "Please contact customer support about refunds.", "confident_error",
     "0 of 2 assertions supported; missing: #1, #2"),
])
def test_the_assertions_decide_the_match(tmp_path, no_aws, label, answer, outcome, reason):
    o = grade_text(tmp_path, answer)
    assert (o["outcome"], o["reason"].startswith(f"judge: {reason}")) == (outcome, True), label


def test_the_outcome_record_keeps_each_assertion_rating_and_the_judge(tmp_path, no_aws):
    o = grade_text(tmp_path, "You can get a refund within 30 days of delivery.")
    assert [(a["assertion"], a["verdict"]) for a in o["assertions"]] == [
        ("Refunds are allowed up to 30 days after delivery.", "supported"),
        ("The refund goes to the original payment method.", "missing"),
    ]
    assert o["judge_model"] == "global.anthropic.claude-sonnet-5-5"
    assert o["judge_version"]


@pytest.mark.parametrize("status, outcome", [("cannot_answer", "wrong_abstention"), (None, "run_failure")])
def test_a_text_question_that_wasnt_answered_needs_no_judge(tmp_path, no_aws, status, outcome):
    # An empty cassette: any judge call would be a replay miss.
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    assert grade_text(tmp_path, "", status=status, cassette=empty)["outcome"] == outcome


@pytest.mark.parametrize("agent_model, judge_model", [
    ("sonnet", "claude-sonnet-5-5"),
    ("claude-sonnet-5-5", "claude-sonnet-5-5"),
    ("opus", "global.anthropic.claude-opus-5-5"),
])
def test_the_judge_must_differ_from_the_agent_model(tmp_path, no_aws, agent_model, judge_model):
    with pytest.raises(ValueError, match="same model family"):
        grade_text(tmp_path, FULL, model=agent_model, extra=["--judge-model", judge_model])


@pytest.mark.parametrize("judge_model", ["sonnet", "haiku"])
def test_the_judge_model_must_be_pinned(tmp_path, no_aws, judge_model):
    with pytest.raises(ValueError, match="isn't pinned"):
        grade_text(tmp_path, FULL, extra=["--judge-model", judge_model])


@pytest.fixture
def empty_cassette(tmp_path):
    """A cassette with no recordings: any judge call is a replay miss."""
    p = tmp_path / "empty.jsonl"
    p.write_text("")
    return p


def write_run(set_dir, run_dir, arm="floor", model="opus", trial=0, questions=None):
    set_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    (set_dir / "questions.jsonl").write_text(questions or (JUDGE / "questions.jsonl").read_text())
    r = {"question_id": "t1", "arm": arm, "model": model, "trial": trial, "answer_status": "answered",
         "answer": FULL, "sql": "", "result": None, "error": None}
    (run_dir / "runs.jsonl").write_text(json.dumps(r) + "\n")


def test_regrading_the_same_answer_uses_the_cache(tmp_path, no_aws, empty_cassette):
    first = grade_text(tmp_path, FULL)
    again = grade_text(tmp_path, FULL, cassette=empty_cassette)
    assert (again["outcome"], again["reason"], again["assertions"]) == \
        (first["outcome"], first["reason"], first["assertions"])
    assert (first["judge_cached"], again["judge_cached"]) == (False, True)
    assert (first["judge_cost_usd"], again["judge_cost_usd"]) == (0.002, 0)


def test_a_fully_cached_regrade_needs_no_llm(tmp_path, no_aws):
    grade_text(tmp_path, FULL)
    main(["grade", "--set", str(tmp_path / "set"), "--run", str(tmp_path / "run"),
          "--judge-cache", str(tmp_path / "judge_cache.jsonl")])
    assert json.loads((tmp_path / "run" / "outcomes.jsonl").read_text())["outcome"] == "correct"


def test_the_cache_is_shared_across_runs_arms_and_trials(tmp_path, no_aws, empty_cassette):
    grade_text(tmp_path, FULL)
    other = tmp_path / "other-run"
    write_run(tmp_path / "set", other, arm="docs", model="haiku", trial=2)
    main(["grade", "--set", str(tmp_path / "set"), "--run", str(other), "--llm", f"replay:{empty_cassette}",
          "--judge-cache", str(tmp_path / "judge_cache.jsonl")])
    assert json.loads((other / "outcomes.jsonl").read_text())["judge_cached"] is True


def test_a_different_answer_is_judged_again(tmp_path, no_aws, empty_cassette):
    grade_text(tmp_path, FULL)
    with pytest.raises(ReplayMiss):
        grade_text(tmp_path, FULL + " Refunds are quick.", cassette=empty_cassette)


def test_changing_the_judge_model_invalidates_the_cache(tmp_path, no_aws, empty_cassette):
    grade_text(tmp_path, FULL)
    with pytest.raises(ReplayMiss, match="claude-fable-5-2"):
        grade_text(tmp_path, FULL, cassette=empty_cassette, extra=["--judge-model", "claude-fable-5-2"])


def test_changing_the_judge_prompt_invalidates_the_cache(tmp_path, no_aws, empty_cassette, monkeypatch):
    grade_text(tmp_path, FULL)
    monkeypatch.setattr(judge, "JUDGE_PROMPT", judge.JUDGE_PROMPT + "\nBe strict.")
    with pytest.raises(ReplayMiss):
        grade_text(tmp_path, FULL, cassette=empty_cassette)


def test_changing_the_gold_invalidates_the_cache(tmp_path, no_aws, empty_cassette):
    grade_text(tmp_path, FULL)
    q = json.loads((JUDGE / "questions.jsonl").read_text())
    q["gold"]["assertions"].append("Refunds take 5 business days.")
    write_run(tmp_path / "edited-set", tmp_path / "run", questions=json.dumps(q) + "\n")
    with pytest.raises(ReplayMiss):
        main(["grade", "--set", str(tmp_path / "edited-set"), "--run", str(tmp_path / "run"),
              "--llm", f"replay:{empty_cassette}", "--judge-cache", str(tmp_path / "judge_cache.jsonl")])


def test_the_cache_defaults_to_the_git_ignored_results_directory(tmp_path, no_aws, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_run(tmp_path / "set", tmp_path / "run")
    main(["grade", "--set", "set", "--run", "run", "--llm", f"replay:{JUDGE / 'cassette.jsonl'}"])
    assert (tmp_path / "results" / "judge_cache.jsonl").exists()
