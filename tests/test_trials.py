# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""`run` covers arms x models x trials, adds trials where arms split, and resumes without redoing cells."""

import json
from collections import Counter
from pathlib import Path

import pytest

from context_evals.cli import main

from conftest import FIXTURE


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def cell(r):
    return (r["question_id"], r["arm"], r["model"], r["trial"])


@pytest.fixture
def eval_set(tmp_path, monkeypatch, no_aws, fixture_backends):
    monkeypatch.chdir(tmp_path)
    main(["build-set", "--log", str(FIXTURE / "query_log.jsonl"), "--out", "set", *fixture_backends])
    return {q["text"]: q["id"] for q in read_jsonl(tmp_path / "set" / "questions.jsonl")}


def test_run_covers_every_question_arm_model_and_trial(tmp_path, eval_set, fixture_backends):
    main(["run", "--set", "set", "--run-id", "r", "--models", "opus", "haiku", "--trials", "2",
          "--split-trials", "2", *fixture_backends])
    runs = read_jsonl(tmp_path / "results" / "r" / "runs.jsonl")
    expected = {(q, "floor", m, t) for q in eval_set.values() for m in ("opus", "haiku") for t in (1, 2)}
    assert Counter(map(cell, runs)) == Counter(expected)
    config = json.loads((tmp_path / "results" / "r" / "run_config.json").read_text())
    assert (config["agent_models"], config["trials"], config["split_trials"]) == (["opus", "haiku"], 2, 2)


def test_by_default_run_uses_both_models_and_three_trials(tmp_path, eval_set, fixture_backends):
    main(["run", "--set", "set", "--run-id", "r", *fixture_backends])
    config = json.loads((tmp_path / "results" / "r" / "run_config.json").read_text())
    assert (config["agent_models"], config["trials"], config["split_trials"]) == (["opus", "haiku"], 3, 5)
    runs = read_jsonl(tmp_path / "results" / "r" / "runs.jsonl")
    assert {r["model"] for r in runs} == {"opus", "haiku"}
    assert {r["trial"] for r in runs} >= {1, 2, 3}


def test_a_question_where_the_arms_split_gets_trials_4_and_5(tmp_path, eval_set, fixture_backends):
    # In the fixture cassette, haiku answers the north-region average correctly on trials 1 and 3 but wrongly
    # on trial 2, so that (question, model) splits. Every other (question, model) is all correct or all wrong.
    main(["run", "--set", "set", "--run-id", "r", *fixture_backends])
    runs = read_jsonl(tmp_path / "results" / "r" / "runs.jsonl")
    split = eval_set["What is the average value of shipped orders for customers in the north region?"]
    extra = {cell(r) for r in runs if r["trial"] > 3}
    assert extra == {(split, "floor", "haiku", 4), (split, "floor", "haiku", 5)}
    assert len(runs) == 3 * 2 * 3 + 2


def backends_with(cassette):
    return ["--sql", f"duckdb:{FIXTURE / 'seed.sql'}", "--llm", f"replay:{cassette}"]


def test_rerunning_a_finished_run_makes_no_agent_calls(tmp_path, eval_set, fixture_backends):
    main(["run", "--set", "set", "--run-id", "r", *fixture_backends])
    runs_path = tmp_path / "results" / "r" / "runs.jsonl"
    before = runs_path.read_text()
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    # Any agent call would miss the empty cassette and raise.
    main(["run", "--set", "set", "--run-id", "r", *backends_with(empty)])
    assert runs_path.read_text() == before


def test_rerunning_after_an_interruption_skips_completed_cells(tmp_path, eval_set, fixture_backends):
    # Crash partway through trial 1: haiku has no recording for the last question in the set.
    last = list(eval_set)[-1]
    full = (FIXTURE / "cassette.jsonl").read_text().splitlines()
    partial = tmp_path / "partial.jsonl"
    partial.write_text("".join(line + "\n" for line in full
                               if not ('"model": "haiku"' in line and last in line)))
    with pytest.raises(Exception, match="no recorded response"):
        main(["run", "--set", "set", "--run-id", "r", *backends_with(partial)])
    runs_path = tmp_path / "results" / "r" / "runs.jsonl"
    done = runs_path.read_text()
    assert len(done.splitlines()) == 5
    # The process also died partway through writing a record.
    with runs_path.open("a") as f:
        f.write('{"question_id": "q-cut", "arm": "floor", "model": "haiku", "tri')

    main(["run", "--set", "set", "--run-id", "r", *fixture_backends])
    text = runs_path.read_text()
    assert text.startswith(done)  # the completed records are kept as they were, not redone
    runs = read_jsonl(runs_path)  # and the torn record is gone, so every line parses
    counts = Counter(map(cell, runs))
    assert set(counts.values()) == {1}
    assert len(counts) == 3 * 2 * 3 + 2


def test_resuming_with_different_trial_counts_is_refused(tmp_path, eval_set, fixture_backends):
    main(["run", "--set", "set", "--run-id", "r", "--models", "opus", "--trials", "1", "--split-trials", "1",
          *fixture_backends])
    with pytest.raises(SystemExit, match="different configuration"):
        main(["run", "--set", "set", "--run-id", "r", "--models", "opus", "--trials", "2",
              "--split-trials", "2", *fixture_backends])


def test_a_resume_can_add_a_model_without_redoing_the_old_cells(tmp_path, eval_set, fixture_backends):
    one = ["--trials", "1", "--split-trials", "1"]
    main(["run", "--set", "set", "--run-id", "r", "--models", "opus", *one, *fixture_backends])
    runs_path = tmp_path / "results" / "r" / "runs.jsonl"
    before = runs_path.read_text()
    main(["run", "--set", "set", "--run-id", "r", "--models", "haiku", *one, *fixture_backends])
    assert runs_path.read_text().startswith(before)
    runs = read_jsonl(runs_path)
    assert Counter(r["model"] for r in runs) == {"opus": 3, "haiku": 3}
    config = json.loads((tmp_path / "results" / "r" / "run_config.json").read_text())
    assert config["agent_models"] == ["opus", "haiku"]


def test_run_failures_are_kept_unless_retry_failures_is_given(tmp_path, eval_set, fixture_backends):
    args = ["run", "--set", "set", "--run-id", "r", "--models", "opus", "--trials", "1", "--split-trials", "1"]
    main([*args, *fixture_backends])
    runs_path = tmp_path / "results" / "r" / "runs.jsonl"
    runs = read_jsonl(runs_path)
    failed = cell(runs[0])
    runs[0].update(answer_status=None, error="timeout after 300s")
    runs_path.write_text("".join(json.dumps(r) + "\n" for r in runs))

    main([*args, *fixture_backends])  # a plain resume treats the run failure as a finished cell
    assert read_jsonl(runs_path)[0]["answer_status"] is None

    main([*args, "--retry-failures", *fixture_backends])
    after = {cell(r): r for r in read_jsonl(runs_path)}
    assert len(after) == len(runs) == len(read_jsonl(runs_path))
    assert after[failed]["answer_status"] == "answered"


def test_run_passes_the_judge_settings_to_the_split_grader(tmp_path, eval_set, fixture_backends, monkeypatch):
    import context_evals.grading as grading

    seen = []
    real = grading.grade

    def spy(set_dir, run_dir, backends, judge_model, judge_cache=None, final=False):
        seen.append((judge_model, judge_cache))
        return real(set_dir, run_dir, backends, judge_model, judge_cache, final=final)

    monkeypatch.setattr(grading, "grade", spy)
    main(["run", "--set", "set", "--run-id", "r", "--models", "haiku", "--judge-model",
          "global.anthropic.claude-sonnet-5-5", "--judge-cache", "jc.jsonl", *fixture_backends])
    assert seen == [("global.anthropic.claude-sonnet-5-5", Path("jc.jsonl"))]
