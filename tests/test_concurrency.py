# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""`run --concurrency N` (Q173): cells run N at a time, with the same records, resume, budget and split trials as a
serial run, and per-cell counts that stay with their cell."""

import dataclasses
import json
import random
import threading
import time
from collections import Counter

import pytest

from context_evals import runner
from context_evals.backends import make_backends
from context_evals.cli import main
from context_evals.llm import AgentResult, RecordingLLM

from conftest import FIXTURE


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def cell(r):
    return (r["question_id"], r["arm"], r["model"], r["trial"])


# What a cell's record says about the cell, not about when or how fast it ran.
TIMING = ("latency_ms", "concurrency")


def comparable(records):
    def one(r):
        r = {k: v for k, v in r.items() if k not in TIMING}
        if r.get("result"):  # an unordered query's rows come back in any order; grading compares them as a set
            r["result"] = {**r["result"], "rows": sorted(r["result"]["rows"], key=json.dumps)}
        return json.dumps(r, sort_keys=True)

    return sorted(map(one, records))


@pytest.fixture
def eval_set(tmp_path, monkeypatch, no_aws, fixture_backends):
    monkeypatch.chdir(tmp_path)
    main(["build-set", "--log", str(FIXTURE / "query_log.jsonl"), "--out", "set", *fixture_backends])
    return [q for q in read_jsonl(tmp_path / "set" / "questions.jsonl")]


def backends_with(cassette):
    return ["--sql", f"duckdb:{FIXTURE / 'seed.sql'}", "--llm", f"replay:{cassette}"]


def test_a_concurrent_run_records_the_same_cells_as_a_serial_one(tmp_path, eval_set, fixture_backends):
    # The default trials (3, then 5 where the arms split), so the split-trial phase runs on the pool too.
    main(["run", "--set", "set", "--run-id", "serial", *fixture_backends])
    main(["run", "--set", "set", "--run-id", "pool", "--concurrency", "4", *fixture_backends])
    serial = read_jsonl(tmp_path / "results" / "serial" / "runs.jsonl")
    pool = read_jsonl(tmp_path / "results" / "pool" / "runs.jsonl")
    assert len(pool) == len(serial) == 3 * 2 * 3 + 2
    assert comparable(pool) == comparable(serial)
    assert {r["concurrency"] for r in serial} == {1} and {r["concurrency"] for r in pool} == {4}
    config = json.loads((tmp_path / "results" / "pool" / "run_config.json").read_text())
    assert config["concurrency"] == 4


def test_grade_and_report_dont_depend_on_the_order_of_runs_jsonl(tmp_path, eval_set, fixture_backends):
    main(["run", "--set", "set", "--run-id", "r", *fixture_backends])
    run_dir = tmp_path / "results" / "r"
    main(["grade", "--set", "set", "--run", str(run_dir), *fixture_backends])
    main(["report", "--set", "set", "--run", str(run_dir), *fixture_backends])
    outcomes, report = (run_dir / "outcomes.jsonl").read_text(), json.loads((run_dir / "report.json").read_text())

    lines = (run_dir / "runs.jsonl").read_text().splitlines(keepends=True)
    random.Random(7).shuffle(lines)  # the order cells might finish in under --concurrency
    (run_dir / "runs.jsonl").write_text("".join(lines))
    main(["grade", "--set", "set", "--run", str(run_dir), *fixture_backends])
    main(["report", "--set", "set", "--run", str(run_dir), *fixture_backends])
    assert (run_dir / "outcomes.jsonl").read_text() == outcomes
    assert json.loads((run_dir / "report.json").read_text()) == report


def test_the_report_shows_the_concurrency_with_latency(tmp_path, eval_set, fixture_backends):
    main(["run", "--set", "set", "--run-id", "r", "--concurrency", "3", *fixture_backends])
    run_dir = tmp_path / "results" / "r"
    main(["grade", "--set", "set", "--run", str(run_dir), *fixture_backends])
    main(["report", "--set", "set", "--run", str(run_dir), *fixture_backends])
    text = (run_dir / "report.txt").read_text()
    assert "latency measured at concurrency 3; latency rises with concurrency" in text
    assert "cells run at concurrency 3" in text
    cells = json.loads((run_dir / "report.json").read_text())["main"]["cells"]
    assert {c["cost"]["concurrency"] == [3] for c in cells} == {True}


def test_a_resume_finishes_a_partial_concurrent_run_and_may_change_the_concurrency(tmp_path, eval_set,
                                                                                    fixture_backends):
    # Crash partway: haiku has no recording for the last question, so that cell raises on its worker. The cells
    # in flight are recorded, no new ones start, and the error comes back as in a serial run.
    last = eval_set[-1]["text"]
    full = (FIXTURE / "cassette.jsonl").read_text().splitlines()
    partial = tmp_path / "partial.jsonl"
    partial.write_text("".join(line + "\n" for line in full if not ('"model": "haiku"' in line and last in line)))
    with pytest.raises(Exception, match="no recorded response"):
        main(["run", "--set", "set", "--run-id", "r", "--concurrency", "4", *backends_with(partial)])
    runs_path = tmp_path / "results" / "r" / "runs.jsonl"
    first = read_jsonl(runs_path)  # every line whole
    assert 0 < len(first) < 18 and set(Counter(map(cell, first)).values()) == {1}
    # and the process also died partway through writing a record
    with runs_path.open("a") as f:
        f.write('{"question_id": "q-cut", "arm": "floor", "model": "haiku", "tri')

    main(["run", "--set", "set", "--run-id", "r", "--concurrency", "2", *fixture_backends])
    runs = read_jsonl(runs_path)
    assert runs[:len(first)] == first  # kept as they were, not redone
    counts = Counter(map(cell, runs))
    assert set(counts.values()) == {1} and len(counts) == 3 * 2 * 3 + 2
    assert json.loads((tmp_path / "results" / "r" / "run_config.json").read_text())["concurrency"] == 2
    assert {r["concurrency"] for r in runs[len(first):]} == {2}


def test_the_split_trials_start_only_after_every_earlier_trial_is_recorded(tmp_path, eval_set, fixture_backends,
                                                                           monkeypatch):
    seen = []
    find_splits = runner.split_questions

    def spy(set_dir, run_dir, *args, **kwargs):
        seen.append(Counter(r["trial"] for r in read_jsonl(run_dir / "runs.jsonl")))
        return find_splits(set_dir, run_dir, *args, **kwargs)

    monkeypatch.setattr(runner, "split_questions", spy)
    main(["run", "--set", "set", "--run-id", "r", "--concurrency", "5", *fixture_backends])
    assert seen == [Counter({1: 6, 2: 6, 3: 6})]
    runs = read_jsonl(tmp_path / "results" / "r" / "runs.jsonl")
    split = next(q["id"] for q in eval_set if q["text"].startswith("What is the average value of shipped"))
    assert {cell(r) for r in runs if r["trial"] > 3} == {(split, "floor", "haiku", 4), (split, "floor", "haiku", 5)}


def test_the_start_and_end_checks_run_once_around_every_cell(tmp_path, eval_set, fixture_backends, monkeypatch):
    phases = []
    check = runner.check_gold

    def spy(questions, pins, out_dir, phase):
        phases.append((phase, len(read_jsonl(out_dir / "runs.jsonl")) if (out_dir / "runs.jsonl").exists() else 0))
        return check(questions, pins, out_dir, phase)

    monkeypatch.setattr(runner, "check_gold", spy)
    main(["run", "--set", "set", "--run-id", "r", "--concurrency", "4", *fixture_backends])
    assert phases == [("start", 0), ("end", 20)]


class ScriptedLLM:
    """Calls run_sql a number of times that depends on the question and trial, slowly enough that cells overlap,
    and charges `cost` per cell. Raises for questions in `raise_on`; returns a run failure for those in `fail_on`."""

    def __init__(self, calls, cost=0.01, raise_on=(), fail_on=(), answer_bytes=0, delay=0.01):
        self.calls, self.cost, self.raise_on, self.fail_on = calls, cost, set(raise_on), set(fail_on)
        self.answer_bytes, self.delay = answer_bytes, delay
        self.lock = threading.Lock()
        self.active = self.most_active = self.started = self.raised = 0

    def run_agent(self, request, tools):
        with self.lock:
            self.active += 1
            self.started += 1
            self.most_active = max(self.most_active, self.active)
        try:
            if request.question in self.raise_on:
                time.sleep(self.delay)
                with self.lock:
                    self.raised += 1
                raise RuntimeError("a harness bug")
            run_sql = next(t for t in tools if t.name == "run_sql")
            n = self.calls(request.question, request.trial)
            for i in range(n):
                time.sleep(self.delay * random.random())
                run_sql.handler({"sql": f"SELECT {i} AS n"})
            if request.question in self.fail_on:
                return AgentResult(output=None, cost_usd=self.cost, error="timeout after 300s")
            return AgentResult(output={"answer_status": "answered", "answer": str(n) + "x" * self.answer_bytes,
                                       "sql": "SELECT 1 AS one"},
                               cost_usd=self.cost, duration_ms=1)
        finally:
            with self.lock:
                self.active -= 1


def calls_for(question, trial):
    return (len(question) + 3 * trial) % 5 + 1


def scripted_run(tmp_path, llm, **kwargs):
    backends = dataclasses.replace(make_backends(f"duckdb:{FIXTURE / 'seed.sql'}", None), llm=llm)
    kwargs = {"trials": 3, "split_trials": 3, **kwargs}
    return runner.run(tmp_path / "set", tmp_path / "results" / "r", backends, ["floor"], ["opus", "haiku"],
                      **kwargs)


def test_each_cells_call_counts_stay_its_own_under_concurrency(tmp_path, eval_set):
    llm = ScriptedLLM(calls_for)
    scripted_run(tmp_path, llm, concurrency=6)
    assert llm.most_active > 1  # the cells did overlap
    text = {q["id"]: q["text"] for q in eval_set}
    runs = read_jsonl(tmp_path / "results" / "r" / "runs.jsonl")
    assert len(runs) == len(eval_set) * 2 * 3
    for r in runs:
        n = calls_for(text[r["question_id"]], r["trial"])
        assert r["api_calls"] == {"duckdb": n}, cell(r)
        assert r["answer"] == str(n) and r["sql_errors"] == 0


def test_appends_never_interleave(tmp_path, eval_set):
    # Records far bigger than a write buffer, from many cells finishing together.
    scripted_run(tmp_path, ScriptedLLM(lambda q, t: 1, answer_bytes=200_000, delay=0.001), concurrency=8)
    lines = (tmp_path / "results" / "r" / "runs.jsonl").read_text().splitlines()
    assert len(lines) == len(eval_set) * 2 * 3
    assert all(len(json.loads(line)["answer"]) > 200_000 for line in lines)


def test_recording_from_many_threads_keeps_every_cassette_line_whole(tmp_path, eval_set):
    cassette = tmp_path / "cassette.jsonl"
    scripted_run(tmp_path, RecordingLLM(ScriptedLLM(lambda q, t: 1, answer_bytes=100_000, delay=0.001), cassette),
                 concurrency=8)
    entries = [json.loads(line) for line in cassette.read_text().splitlines()]
    assert len(entries) == len(eval_set) * 2 * 3


def test_a_run_failure_is_that_cells_record_and_the_pool_goes_on(tmp_path, eval_set):
    failing = eval_set[0]["text"]
    scripted_run(tmp_path, ScriptedLLM(calls_for, fail_on=[failing]), concurrency=4)
    runs = read_jsonl(tmp_path / "results" / "r" / "runs.jsonl")
    assert len(runs) == len(eval_set) * 2 * 3
    failed = [r for r in runs if r["answer_status"] is None]
    assert {r["question_id"] for r in failed} == {eval_set[0]["id"]} and len(failed) == 6
    assert {r["error"] for r in failed} == {"timeout after 300s"}


def test_a_harness_error_stops_new_cells_but_records_the_ones_in_flight(tmp_path, eval_set):
    llm = ScriptedLLM(calls_for, raise_on=[eval_set[-1]["text"]], delay=0.05)
    with pytest.raises(RuntimeError, match="a harness bug"):
        scripted_run(tmp_path, llm, concurrency=3)
    runs = read_jsonl(tmp_path / "results" / "r" / "runs.jsonl")
    assert len(runs) == llm.started - llm.raised  # every cell that started and didn't raise is recorded
    assert eval_set[-1]["id"] not in {r["question_id"] for r in runs}
    assert len(runs) < len(eval_set) * 2 * 3  # no cell started after the error was seen


@pytest.mark.parametrize("concurrency", [1, 3])
def test_the_budget_stops_new_cells_and_a_higher_budget_resumes(tmp_path, eval_set, concurrency, capsys):
    total = len(eval_set) * 2 * 3
    with pytest.raises(SystemExit, match="budget stop") as stopped:
        scripted_run(tmp_path, ScriptedLLM(calls_for, cost=1.0), concurrency=concurrency, budget_usd=5)
    assert "Resume with a higher --budget-usd" in str(stopped.value)
    runs = read_jsonl(tmp_path / "results" / "r" / "runs.jsonl")
    # Cells start until $5 is recorded; the ones in flight then (at most concurrency - 1 more) finish.
    assert 5 <= len(runs) <= 5 + concurrency - 1
    assert "end" in {c["phase"] for c in read_jsonl(tmp_path / "results" / "r" / "gold_drift.jsonl")}

    with pytest.raises(SystemExit, match="budget stop"):  # the same budget: already reached, nothing starts
        scripted_run(tmp_path, ScriptedLLM(calls_for, cost=1.0), concurrency=concurrency, budget_usd=5)
    assert len(read_jsonl(tmp_path / "results" / "r" / "runs.jsonl")) == len(runs)

    scripted_run(tmp_path, ScriptedLLM(calls_for, cost=1.0), concurrency=concurrency, budget_usd=100)
    counts = Counter(map(cell, read_jsonl(tmp_path / "results" / "r" / "runs.jsonl")))
    assert len(counts) == total and set(counts.values()) == {1}
    assert f"progress: {total}/{total} cells, model ${total:.2f}, AWS $0.00 so far" in capsys.readouterr().err


def test_progress_is_printed_every_25_cells(tmp_path, eval_set, capsys):
    scripted_run(tmp_path, ScriptedLLM(lambda q, t: 1, delay=0.001), concurrency=4, trials=10, split_trials=10)
    total = len(eval_set) * 2 * 10
    lines = [line for line in capsys.readouterr().err.splitlines() if line.startswith("progress:")]
    done = [int(line.split()[1].split("/")[0]) for line in lines]
    assert done == [*range(25, total + 1, 25), *([total] if total % 25 else [])]
    assert all(f"/{total} cells, model $" in line and ", AWS $" in line for line in lines)


def test_concurrency_must_be_positive(tmp_path, eval_set):
    with pytest.raises(SystemExit, match="at least 1"):
        scripted_run(tmp_path, ScriptedLLM(calls_for), concurrency=0)


class SlowPages:
    """A fake boto3 client whose metadata reads are slow, counting them."""

    def __init__(self):
        self.reads = 0

    def list_table_metadata(self, **kwargs):
        self.reads += 1
        time.sleep(0.05)
        return {"TableMetadataList": [{"Name": "orders", "Columns": [{"Name": "id"}]}]}

    def get_paginator(self, name):
        client = self

        class Paginator:
            def paginate(self, **kwargs):
                client.reads += 1
                time.sleep(0.05)
                return [{"TableList": [{"Name": "orders", "StorageDescriptor": {"Columns": [{"Name": "id"}]}}]}]

        return Paginator()


def test_the_backends_lazy_reads_happen_once_when_cells_ask_at_once():
    from concurrent.futures import ThreadPoolExecutor

    from context_evals.athena import AthenaEngine
    from context_evals.glue import GlueCatalog

    for make, read in [(lambda c: AthenaEngine(c, "wg", "db"), lambda e: e.schema()),
                       (lambda c: GlueCatalog(c, "db"), lambda e: e.list_tables())]:
        client = SlowPages()
        backend = make(client)
        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(lambda _: read(backend), range(8)))
        assert client.reads == 1
        assert all(r == results[0] for r in results)
