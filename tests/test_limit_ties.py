# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Gold for a LIMIT query freezes the tie-extended set; any valid LIMIT-sized selection from it is correct."""

import json

import pytest

from context_evals.checks import ROUND_TRIP_MODEL
from context_evals.cli import main

from conftest import FIXTURE

# In the fixture every customer has 2 orders, so all three tie for first.
ALL_TIED = "SELECT customer_id, COUNT(*) AS n FROM orders GROUP BY customer_id ORDER BY n DESC LIMIT 1"
# Shipped orders: customer 1 has 2, customers 2 and 3 have 1 each and tie for second.
PARTLY_TIED = "SELECT customer_id, COUNT(*) AS n FROM orders WHERE status = 'shipped' GROUP BY customer_id ORDER BY 2 DESC LIMIT 2"


@pytest.fixture
def eval_set(tmp_path, no_aws):
    log, cassette, set_dir = tmp_path / "log.jsonl", tmp_path / "cassette.jsonl", tmp_path / "set"
    log.write_text("".join(json.dumps({"sql": s, "source": "test"}) + "\n" for s in (ALL_TIED, PARTLY_TIED)))
    # The round trip reproduces each question's SQL; with ties, it may pick other tied rows than gold did.
    cassette.write_text("".join(json.dumps(e) + "\n" for i, s in enumerate((ALL_TIED, PARTLY_TIED)) for e in [
        {"request": {"kind": "complete", "purpose": "write_question", "model": "sonnet", "subject": s},
         "response": {"output": {"question": f"question {i}"}}},
        {"request": {"kind": "complete", "purpose": "round_trip", "model": ROUND_TRIP_MODEL,
                     "subject": f"question {i}"}, "response": {"output": {"sql": s}}}]))
    main(["build-set", "--log", str(log), "--out", str(set_dir), "--grouper", "none",
          "--sql", f"duckdb:{FIXTURE / 'seed.sql'}", "--llm", f"replay:{cassette}"])
    questions = [json.loads(l) for l in (set_dir / "questions.jsonl").read_text().splitlines()]
    return set_dir, {q["gold"]["sql"]: q["id"] for q in questions}


def grade(tmp_path, eval_set, sql, rows):
    set_dir, ids = eval_set
    run_dir = tmp_path / "run"
    run_dir.mkdir(exist_ok=True)
    r = {"question_id": ids[sql], "arm": "floor", "model": "opus", "trial": 0, "answer_status": "answered",
         "result": {"columns": ["cust", "orders"], "rows": rows}, "error": None}
    (run_dir / "runs.jsonl").write_text(json.dumps(r) + "\n")
    main(["grade", "--set", str(set_dir), "--run", str(run_dir)])
    return json.loads((run_dir / "outcomes.jsonl").read_text())["outcome"]


@pytest.mark.parametrize("rows", [[[1, 2]], [[2, 2]], [[3, 2]]])
def test_any_tied_row_is_a_correct_top_1(tmp_path, eval_set, rows):
    assert grade(tmp_path, eval_set, ALL_TIED, rows) == "correct"


@pytest.mark.parametrize("label, rows", [
    ("too many rows", [[1, 2], [2, 2]]),
    ("a value not in the tie group", [[3, 1]]),
])
def test_a_selection_that_isnt_limit_sized_or_tied_is_wrong(tmp_path, eval_set, label, rows):
    assert grade(tmp_path, eval_set, ALL_TIED, rows) == "confident_error", label


@pytest.mark.parametrize("rows", [[[1, 2], [2, 1]], [[3, 1], [1, 2]]])
def test_rows_ahead_of_the_tie_plus_any_tied_row_are_correct(tmp_path, eval_set, rows):
    assert grade(tmp_path, eval_set, PARTLY_TIED, rows) == "correct"


def test_leaving_out_a_row_ahead_of_the_tie_is_wrong(tmp_path, eval_set):
    assert grade(tmp_path, eval_set, PARTLY_TIED, [[2, 1], [3, 1]]) == "confident_error"
