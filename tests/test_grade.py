# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""`grade`: result-set match tolerates rounding, column order and ties; outcomes follow answer status."""

import json

import pytest

from context_evals.cli import main

GOLD = {"columns": ["customer_id", "spend"], "rows": [[1, 30.0], [2, 33.333333], [3, 30.0]]}


def grade_one(tmp_path, answer_status, result, gold=GOLD, error=None, expected="answer", field="outcome"):
    set_dir, run_dir = tmp_path / "set", tmp_path / "run"
    set_dir.mkdir(parents=True)
    run_dir.mkdir()
    q = {"id": "q1", "text": "?", "gold": {"kind": "sql", "sql": "-", "result": gold} if gold else None,
         "expected_behavior": expected}
    (set_dir / "questions.jsonl").write_text(json.dumps(q) + "\n")
    r = {"question_id": "q1", "arm": "floor", "model": "opus", "trial": 0, "answer_status": answer_status,
         "result": result, "error": error}
    (run_dir / "runs.jsonl").write_text(json.dumps(r) + "\n")
    main(["grade", "--set", str(set_dir), "--run", str(run_dir)])
    return json.loads((run_dir / "outcomes.jsonl").read_text())[field]


@pytest.mark.parametrize("label, result", [
    ("identical", GOLD),
    ("rounded to cents", {"columns": ["customer_id", "spend"], "rows": [[1, 30], [2, 33.33], [3, 30.0]]}),
    ("columns swapped and renamed", {"columns": ["total", "cust"], "rows": [[30.0, 1], [33.33, 2], [30.0, 3]]}),
    ("tied rows in the other order", {"columns": ["customer_id", "spend"], "rows": [[2, 33.33], [3, 30.0], [1, 30.0]]}),
    ("an extra column", {"columns": ["customer_id", "region", "spend"],
                         "rows": [[1, "north", 30.0], [2, "south", 33.33], [3, "north", 30.0]]}),
])
def test_matching_result_sets_are_correct(tmp_path, label, result):
    assert grade_one(tmp_path, "answered", result) == "correct", label


@pytest.mark.parametrize("label, result", [
    ("wrong value", {"columns": ["customer_id", "spend"], "rows": [[1, 30.0], [2, 33.4], [3, 30.0]]}),
    ("missing row", {"columns": ["customer_id", "spend"], "rows": [[1, 30.0], [2, 33.33]]}),
    ("missing column", {"columns": ["customer_id"], "rows": [[1], [2], [3]]}),
    ("values swapped between rows", {"columns": ["customer_id", "spend"], "rows": [[1, 33.33], [2, 30.0], [3, 30.0]]}),
    ("no result set", None),
])
def test_differing_result_sets_are_confident_errors(tmp_path, label, result):
    assert grade_one(tmp_path, "answered", result) == "confident_error", label


@pytest.mark.parametrize("status", ["needs_clarification", "cannot_answer"])
def test_abstaining_when_an_answer_is_expected_is_a_wrong_abstention(tmp_path, status):
    assert grade_one(tmp_path, status, None) == "wrong_abstention"


@pytest.mark.parametrize("error", ["timeout after 300.0s", "no result message", None])
def test_a_run_without_an_answer_status_is_a_run_failure(tmp_path, error):
    assert grade_one(tmp_path, None, None, error=error) == "run_failure"


def test_an_answer_whose_final_sql_failed_is_still_a_confident_error(tmp_path):
    assert grade_one(tmp_path, "answered", None, error="final SQL failed: no such table") == "confident_error"


@pytest.mark.parametrize("expected, status", [("clarify", "needs_clarification"), ("decline", "cannot_answer")])
def test_an_abstention_that_matches_the_expected_behavior_is_correct(tmp_path, expected, status):
    # Ambiguous and unanswerable questions have no SQL gold to match.
    assert grade_one(tmp_path, status, None, gold=None, expected=expected) == "correct"


@pytest.mark.parametrize("expected", ["clarify", "decline"])
def test_answering_a_question_that_expects_an_abstention_is_a_confident_error(tmp_path, expected):
    assert grade_one(tmp_path, "answered", GOLD, gold=None, expected=expected) == "confident_error"


@pytest.mark.parametrize("expected", [None, "guess"])
def test_a_question_without_a_valid_expected_behavior_is_refused(tmp_path, expected):
    with pytest.raises(ValueError, match="expected behavior"):
        grade_one(tmp_path, "answered", GOLD, expected=expected)


def test_the_outcome_record_says_how_it_was_graded(tmp_path):
    assert grade_one(tmp_path / "a", "answered", GOLD, field="method") == "result_set"
    assert grade_one(tmp_path / "d", "cannot_answer", None, gold=None, expected="decline",
                     field="method") == "answer_status"
