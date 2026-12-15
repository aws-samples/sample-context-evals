# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The tracer bullet: all four commands on the placeholder fixture, with no AWS."""

import json

from context_evals.cli import main

from conftest import FIXTURE


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_four_commands_run_end_to_end_on_the_fixture(tmp_path, monkeypatch, no_aws, fixture_backends, capsys):
    monkeypatch.chdir(tmp_path)
    eval_set = tmp_path / "evalset"

    main(["build-set", "--log", str(FIXTURE / "query_log.jsonl"), "--out", str(eval_set), *fixture_backends])
    questions = read_jsonl(eval_set / "questions.jsonl")
    assert len(questions) == 3
    assert {q["text"] for q in questions} == {
        "How many orders are there in each status?",
        "What is the average value of shipped orders for customers in the north region?",
        "Which customer has spent the most on shipped orders, and how much?",
    }
    # The LLM grouper's hand-written response in the fixture cassette: one call for all three.
    assert {q["text"][:14]: (q["primary_group"], q["secondary_tags"]) for q in questions} == {
        "How many order": ("single-table", []),
        "What is the av": ("join", []),
        "Which customer": ("governed-metric", ["single-table"]),
    }
    top = next(q for q in questions if q["text"].startswith("Which customer"))
    assert top["gold"]["result"] == {"columns": ["customer_id", "spend"], "rows": [[2, 40.0]]}
    assert top["expected_behavior"] == "answer"
    assert top["verification_status"] == "auto-checked"

    # One model and one trial keep the tracer bullet small; test_trials.py covers the full matrix.
    main(["run", "--set", str(eval_set), "--run-id", "tracer", "--models", "opus", "--trials", "1",
          "--split-trials", "1", *fixture_backends])
    run_dir = tmp_path / "results" / "tracer"
    runs = read_jsonl(run_dir / "runs.jsonl")
    assert len(runs) == 3
    assert all(r["arm"] == "floor" and r["model"] == "opus" for r in runs)
    two_sql_calls = next(r for r in runs if r["question_id"] == next(
        q["id"] for q in questions if q["text"].startswith("What is the average")))
    # Calls are counted per run in the tool wrapper, by API; local DuckDB has no AWS price.
    assert two_sql_calls["api_calls"] == {"duckdb": 2}
    assert two_sql_calls["aws_cost_usd"] == 0.0

    main(["grade", "--set", str(eval_set), "--run", str(run_dir), *fixture_backends])
    outcomes = {o["question_id"]: o["outcome"] for o in read_jsonl(run_dir / "outcomes.jsonl")}
    assert outcomes[top["id"]] == "confident_error"
    assert sorted(outcomes.values()) == ["confident_error", "correct", "correct"]

    capsys.readouterr()
    main(["report", "--set", str(eval_set), "--run", str(run_dir), *fixture_backends])
    out = capsys.readouterr().out
    # 2 of 3 correct; $0.01 + $0.02 + $0.03 of model cost and no AWS cost over 2 correct answers.
    assert "floor" in out
    assert "66.7%" in out
    assert "$0.0300" in out
    assert (run_dir / "report.txt").read_text().strip() in out
    # The pinned model ID is disclosed (#28); the fixture cassette predates observed models.
    assert "agent models opus = claude-opus-5-5 (observed model not recorded)" in out
    assert json.loads((run_dir / "report.json").read_text())["agent_model_ids"] == {
        "opus": {"model_id": "claude-opus-5-5", "observed": [], "mismatched_cells": 0}}
