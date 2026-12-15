# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The record/replay LLM, and the builder never receiving AWS Context."""

import dataclasses
import json

import pytest

from context_evals.arms import FLOOR, Usage
from context_evals.backends import Backends, KnowledgeSources, make_backends
from context_evals.builder import build_set
from context_evals.llm import AgentResult, Completion, RecordingLLM, ReplayLLM, ReplayMiss

from conftest import FIXTURE


class ScriptedLLM:
    """Stands in for a real model when recording."""

    def complete(self, *, purpose, subject, prompt, schema, model):
        return Completion(output={"question": f"question for {subject}"}, cost_usd=0.5)

    def run_agent(self, request, tools):
        tools[0].handler({"sql": "SELECT 1"})
        return AgentResult(output={"answer_status": "answered", "answer": "1", "sql": "SELECT 1"},
                           tool_calls=[{"tool": "run_sql", "input": {"sql": "SELECT 1"}}], cost_usd=0.25)


@pytest.fixture
def sql():
    return make_backends(f"duckdb:{FIXTURE / 'seed.sql'}", None).sql


def test_recorded_agent_run_replays_and_re_executes_its_tool_calls(tmp_path, sql):
    cassette = tmp_path / "c.jsonl"
    recorder = Backends(sql=sql, llm=RecordingLLM(ScriptedLLM(), cassette))
    recorder.llm.run_agent(FLOOR.request("q", recorder), FLOOR.tools(recorder, Usage()))

    replayer = Backends(sql=sql, llm=ReplayLLM(cassette))
    usage = Usage()
    result = replayer.llm.run_agent(FLOOR.request("q", replayer), FLOOR.tools(replayer, usage))
    assert result.output["answer"] == "1"
    assert result.cost_usd == 0.25
    assert usage.api_calls == {"duckdb": 1}


class TrialScriptedLLM:
    """Answers differently on each trial, the way a real model can."""

    def run_agent(self, request, tools):
        return AgentResult(output={"answer_status": "answered", "answer": f"trial {request.trial}", "sql": ""})


def test_each_recorded_trial_replays_its_own_response(tmp_path, sql):
    cassette = tmp_path / "c.jsonl"
    recorder = Backends(sql=sql, llm=RecordingLLM(TrialScriptedLLM(), cassette))
    for trial in (1, 2):
        request = dataclasses.replace(FLOOR.request("q", recorder), trial=trial)
        recorder.llm.run_agent(request, FLOOR.tools(recorder, Usage()))

    replayer = Backends(sql=sql, llm=ReplayLLM(cassette))
    answers = [replayer.llm.run_agent(dataclasses.replace(FLOOR.request("q", replayer), trial=t),
                                      FLOOR.tools(replayer, Usage())).output["answer"] for t in (2, 1)]
    assert answers == ["trial 2", "trial 1"]


def test_a_recording_without_a_trial_serves_every_trial(tmp_path, sql):
    # The hand-written fixture cassette has no trials on most entries.
    replayer = Backends(sql=sql, llm=ReplayLLM(FIXTURE / "cassette.jsonl"))
    question = "How many orders are there in each status?"
    for trial in (1, 4):
        request = dataclasses.replace(FLOOR.request(question, replayer, "opus"), trial=trial)
        assert replayer.llm.run_agent(request, FLOOR.tools(replayer, Usage())).output["answer_status"] == "answered"


def test_replay_refuses_a_cassette_recorded_with_a_different_prompt(tmp_path, sql):
    cassette = tmp_path / "c.jsonl"
    recorder = Backends(sql=sql, llm=RecordingLLM(ScriptedLLM(), cassette))
    recorder.llm.run_agent(FLOOR.request("q", recorder), FLOOR.tools(recorder, Usage()))

    changed = dataclasses.replace(FLOOR, prompt_extra=lambda source: "Something new.\n")
    replayer = Backends(sql=sql, llm=ReplayLLM(cassette))
    with pytest.raises(ReplayMiss, match="prompt changed"):
        replayer.llm.run_agent(changed.request("q", replayer), changed.tools(replayer, Usage()))


def test_replay_reports_an_unrecorded_request(tmp_path, sql):
    replayer = Backends(sql=sql, llm=ReplayLLM(FIXTURE / "cassette.jsonl"))
    with pytest.raises(ReplayMiss, match="no recorded response"):
        replayer.llm.run_agent(FLOOR.request("never recorded", replayer), FLOOR.tools(replayer, Usage()))


class Untouchable:
    def __getattr__(self, name):
        raise AssertionError("the eval-set builder touched AWS Context")


def test_builder_never_touches_aws_context(tmp_path, sql):
    backends = Backends(sql=sql, llm=ReplayLLM(FIXTURE / "cassette.jsonl"),
                        knowledge=KnowledgeSources(context=Untouchable()))
    questions = build_set(FIXTURE / "query_log.jsonl", tmp_path / "set", backends)
    assert len(questions) == 3
    assert all(q["writer_inputs"][0] == "sql" for q in questions)


def test_builder_excludes_a_query_whose_gold_fails_with_a_reason(tmp_path, sql):
    log = tmp_path / "log.jsonl"
    log.write_text(json.dumps({"sql": "SELECT * FROM no_such_table", "source": "t"}) + "\n")
    backends = Backends(sql=sql, llm=ReplayLLM(FIXTURE / "cassette.jsonl"))
    assert build_set(log, tmp_path / "set", backends) == []
    entry = json.loads((tmp_path / "set" / "build_log.jsonl").read_text())
    assert entry["status"] == "excluded" and "gold SQL failed" in entry["reason"]
