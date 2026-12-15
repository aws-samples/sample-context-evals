# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""`run` with arms B and C: knowledge-source flags, run records, and what run_config.json records for the report."""

import json
import shutil

import pytest

from context_evals.cli import main

from conftest import FIXTURE, KNOWLEDGE

ONE_TRIAL = ["--models", "opus", "--trials", "1", "--split-trials", "1"]
KNOWLEDGE_FLAGS = ["--catalog", str(KNOWLEDGE / "catalog.json"), "--documents", str(KNOWLEDGE / "documents")]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def backends_with(cassette):
    return ["--sql", f"duckdb:{FIXTURE / 'seed.sql'}", "--llm", f"replay:{cassette}"]


ARMS_BC = backends_with(KNOWLEDGE / "cassette.jsonl")


@pytest.fixture
def eval_set(tmp_path, monkeypatch, no_aws, fixture_backends):
    monkeypatch.chdir(tmp_path)
    main(["build-set", "--log", str(FIXTURE / "query_log.jsonl"), "--out", "set", *fixture_backends])


def run_config(tmp_path, run_id="r"):
    return json.loads((tmp_path / "results" / run_id / "run_config.json").read_text())


def test_run_with_knowledge_flags_runs_arms_b_and_c_by_default(tmp_path, eval_set):
    # The default arms are the floor arm and every arm whose knowledge source is given.
    both = tmp_path / "both.jsonl"
    both.write_text((FIXTURE / "cassette.jsonl").read_text() + (KNOWLEDGE / "cassette.jsonl").read_text())
    main(["run", "--set", "set", "--run-id", "r", *ONE_TRIAL, *KNOWLEDGE_FLAGS, *backends_with(both)])
    runs = read_jsonl(tmp_path / "results" / "r" / "runs.jsonl")
    assert sorted({r["arm"] for r in runs}) == ["catalog", "docs", "floor"]
    biggest = next(r for r in runs if r["arm"] == "catalog" and r["answer"].startswith("Customer"))
    assert biggest["api_calls"] == {"glue:GetTables": 1, "duckdb": 1}
    assert biggest["aws_cost_usd"] == pytest.approx(1e-6)
    assert all(r["api_calls"] == {"duckdb": 1} for r in runs if r["arm"] == "docs")


def test_run_config_records_each_arms_knowledge_source_and_the_truncation_flag(tmp_path, eval_set):
    main(["run", "--set", "set", "--run-id", "r", "--arms", "catalog", "docs", *ONE_TRIAL, *KNOWLEDGE_FLAGS,
          *ARMS_BC])
    arms = run_config(tmp_path)["arms"]
    assert arms["catalog"]["knowledge_source"] == "catalog"
    assert arms["catalog"]["truncated"] is False
    assert arms["catalog"]["source"]["tables"] == 2
    assert arms["docs"]["knowledge_source"] == "documents"
    assert arms["docs"]["truncated"] is False
    assert (arms["docs"]["source"]["documents_used"], arms["docs"]["source"]["documents_total"]) == (2, 2)


def test_a_truncated_docs_arm_is_flagged_in_run_config(tmp_path, eval_set):
    corpus = tmp_path / "docs"
    shutil.copytree(KNOWLEDGE / "documents", corpus)
    (corpus / "archive.md").write_text("x" * 500_000)  # about 125k tokens, so the set is over the cap
    subset = tmp_path / "subset.txt"
    subset.write_text("finance-definitions.md\ntickets/TKT-1.md\n")
    main(["run", "--set", "set", "--run-id", "r", "--arms", "docs", *ONE_TRIAL, "--documents", str(corpus),
          "--documents-subset", str(subset), *ARMS_BC])
    docs = run_config(tmp_path)["arms"]["docs"]
    assert docs["truncated"] is True
    assert docs["source"]["omitted"] == ["archive.md"]


def test_running_an_arm_without_its_knowledge_source_is_refused_before_any_cell_runs(tmp_path, eval_set):
    with pytest.raises(SystemExit, match="pass --documents"):
        main(["run", "--set", "set", "--run-id", "r", "--arms", "catalog", "docs", *ONE_TRIAL,
              "--catalog", str(KNOWLEDGE / "catalog.json"), *ARMS_BC])
    assert not (tmp_path / "results" / "r" / "runs.jsonl").exists()


def test_a_resume_with_changed_documents_is_refused(tmp_path, eval_set):
    corpus = tmp_path / "docs"
    shutil.copytree(KNOWLEDGE / "documents", corpus)
    args = ["run", "--set", "set", "--run-id", "r", "--arms", "docs", *ONE_TRIAL, "--documents", str(corpus),
            *ARMS_BC]
    main(args)
    (corpus / "finance-definitions.md").write_text("Spend now includes pending orders.\n")
    with pytest.raises(SystemExit, match="different configuration"):
        main(args)


def test_a_resume_can_add_arm_b_to_a_floor_run(tmp_path, eval_set, fixture_backends):
    main(["run", "--set", "set", "--run-id", "r", *ONE_TRIAL, *fixture_backends])
    assert list(run_config(tmp_path)["arms"]) == ["floor"]
    main(["run", "--set", "set", "--run-id", "r", "--arms", "catalog", *ONE_TRIAL,
          "--catalog", str(KNOWLEDGE / "catalog.json"), *ARMS_BC])
    assert list(run_config(tmp_path)["arms"]) == ["floor", "catalog"]
    runs = read_jsonl(tmp_path / "results" / "r" / "runs.jsonl")
    assert sorted({r["arm"] for r in runs}) == ["catalog", "floor"]
