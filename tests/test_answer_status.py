# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Every arm's structured output carries the answer status, and `run` records it."""

import json

import pytest

from context_evals.arms import ARMS
from context_evals.cli import main

from conftest import FIXTURE, every_arm_backends


@pytest.mark.parametrize("name", sorted(ARMS))
def test_every_arm_requires_an_answer_status(name):
    schema = ARMS[name].request("?", every_arm_backends()).output_schema
    assert "answer_status" in schema["required"]
    assert schema["properties"]["answer_status"]["enum"] == ["answered", "needs_clarification", "cannot_answer"]


def test_run_records_each_answer_status(tmp_path, monkeypatch, no_aws, fixture_backends):
    monkeypatch.chdir(tmp_path)
    main(["build-set", "--log", str(FIXTURE / "query_log.jsonl"), "--out", "set", *fixture_backends])
    main(["run", "--set", "set", "--run-id", "r", *fixture_backends])
    runs = [json.loads(line) for line in (tmp_path / "results" / "r" / "runs.jsonl").read_text().splitlines()]
    assert runs and {r["answer_status"] for r in runs} == {"answered"}
