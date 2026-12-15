# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The agent model and the question-writer model are configurable, pinned to model IDs and recorded (#28)."""

import json

import pytest

from context_evals import models
from context_evals.cli import main
from context_evals.llm import ReplayMiss

from conftest import FIXTURE


def test_default_models_are_recorded(tmp_path, monkeypatch, no_aws, fixture_backends):
    monkeypatch.chdir(tmp_path)
    main(["build-set", "--log", str(FIXTURE / "query_log.jsonl"), "--out", "set", *fixture_backends])
    build = json.loads((tmp_path / "set" / "build_config.json").read_text())
    assert build["writer_model"] == "sonnet"
    assert build["model_ids"] == {"writer_model": "claude-sonnet-5-5",
                                  "round_trip_model": "global.anthropic.claude-opus-5-5",
                                  "paraphrase_model": "claude-sonnet-5-5"}
    assert build["grouper"]["model_id"] == "claude-sonnet-5-5"
    main(["run", "--set", "set", "--run-id", "r", *fixture_backends])
    config = json.loads((tmp_path / "results" / "r" / "run_config.json").read_text())
    assert config["agent_models"] == ["opus", "haiku"]
    assert config["agent_model_ids"] == {"opus": "claude-opus-5-5", "haiku": "claude-haiku-5-5"}
    recs = [json.loads(line) for line in (tmp_path / "results" / "r" / "runs.jsonl").read_text().splitlines()]
    assert {(r["model"], r["model_id"]) for r in recs} == {("opus", "claude-opus-5-5"), ("haiku", "claude-haiku-5-5")}


def test_the_chosen_models_reach_the_llm(tmp_path, monkeypatch, no_aws, fixture_backends):
    # The fixture cassette has question-writer completions from sonnet only, and agent runs from opus and haiku
    # only, so other models miss it. The requests carry the pinned IDs; the cassette, recorded before pinning, is
    # keyed by the aliases, which replay falls back to.
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ReplayMiss, match="'model': 'claude-haiku-5-5'"):
        main(["build-set", "--log", str(FIXTURE / "query_log.jsonl"), "--out", "set", "--writer-model", "haiku",
              *fixture_backends])
    main(["build-set", "--log", str(FIXTURE / "query_log.jsonl"), "--out", "set", *fixture_backends])
    with pytest.raises(ReplayMiss, match="'model': 'claude-sonnet-5-5'"):
        main(["run", "--set", "set", "--run-id", "r", "--models", "sonnet", *fixture_backends])


@pytest.mark.parametrize("name, pinned", [
    ("opus", "claude-opus-5-5"), ("Sonnet", "claude-sonnet-5-5"), ("haiku", "claude-haiku-5-5"),
    ("opus[1m]", "claude-opus-5-5[1m]"),
    ("claude-opus-5-5", "claude-opus-5-5"),  # a full ID, as given
    ("global.anthropic.claude-opus-5-5", "global.anthropic.claude-opus-5-5"),  # a Bedrock ID, as given
    ("us.anthropic.claude-sonnet-4-5-20250929-v1:0", "us.anthropic.claude-sonnet-4-5-20250929-v1:0"),
])
def test_aliases_resolve_to_pinned_ids_and_ids_are_kept(name, pinned):
    assert models.resolve(name) == pinned


@pytest.mark.parametrize("name", ["fable", "best", "default", "opusplan"])
def test_a_bare_name_the_cli_would_resolve_per_machine_is_refused(name):
    with pytest.raises(models.ModelError, match="Claude Code would resolve it per machine"):
        models.resolve(name)


def test_two_names_for_one_model_are_refused():
    with pytest.raises(models.ModelError, match="opus, claude-opus-5-5 -> claude-opus-5-5"):
        models.resolve_all(["opus", "claude-opus-5-5"])


@pytest.mark.parametrize("observed, pinned, same", [
    ("us.anthropic.claude-opus-5-5", "claude-opus-5-5", True),
    ("global.anthropic.claude-opus-5-5-v1:0", "claude-opus-5-5", True),
    ("claude-opus-5-5-20261101", "claude-opus-5-5", True),
    ("claude-opus-5-5", "global.anthropic.claude-opus-5-5", True),
    ("us.anthropic.claude-sonnet-4-5-20250929-v1:0", "claude-sonnet-5-5", False),  # found live (#28)
    ("claude-haiku-5-5", "claude-opus-5-5", False),
])
def test_an_observed_model_matches_its_pin_across_provider_forms(observed, pinned, same):
    assert models.same_model(observed, pinned) is same


def test_the_sdk_gets_the_pinned_id_and_our_alias_table(monkeypatch):
    from context_evals.agent_sdk import isolated_options

    monkeypatch.setenv("ANTHROPIC_DEFAULT_SONNET_MODEL", "us.anthropic.claude-sonnet-4-5-20250929-v1:0")
    opts = isolated_options(model="sonnet", system_prompt=None, max_turns=1, output_schema={}, tools=[])
    assert opts.model == "claude-sonnet-5-5"
    assert opts.env == {"ANTHROPIC_DEFAULT_OPUS_MODEL": "claude-opus-5-5",
                        "ANTHROPIC_DEFAULT_SONNET_MODEL": "claude-sonnet-5-5",
                        "ANTHROPIC_DEFAULT_HAIKU_MODEL": "claude-haiku-5-5"}
    with pytest.raises(models.ModelError):
        isolated_options(model="fable", system_prompt=None, max_turns=1, output_schema={}, tools=[])


def session_on(model_usage: dict):
    """A stubbed SDK session that answers at once and reports `model_usage`, as the result message does."""
    from claude_agent_sdk import ResultMessage

    seen = {}

    async def fake_query(*, prompt, options):
        seen["model"] = options.model
        yield ResultMessage(subtype="success", duration_ms=10, duration_api_ms=9, is_error=False, num_turns=1,
                            session_id="s", total_cost_usd=0.01, usage={"input_tokens": 1, "output_tokens": 1},
                            structured_output={"answer_status": "cannot_answer", "answer": "no", "sql": ""},
                            model_usage=model_usage)

    return fake_query, seen


@pytest.mark.parametrize("used, mismatch", [("us.anthropic.claude-opus-5-5", False),
                                            ("us.anthropic.claude-sonnet-4-5-20250929-v1:0", True)])
def test_each_record_carries_the_pinned_and_the_observed_model(monkeypatch, capsys, used, mismatch):
    import dataclasses

    from context_evals import agent_sdk
    from context_evals.arms import FLOOR
    from context_evals.backends import make_backends
    from context_evals.runner import run_one

    fake_query, seen = session_on({used: {"inputTokens": 1, "outputTokens": 1, "costUSD": 0.01}})
    monkeypatch.setattr(agent_sdk, "query", fake_query)
    backends = dataclasses.replace(make_backends(f"duckdb:{FIXTURE / 'seed.sql'}", None), llm=agent_sdk.AgentSdkLLM())
    rec = run_one({"id": "q1", "text": "how many?"}, FLOOR, "opus", 1, backends)
    assert seen["model"] == "claude-opus-5-5"
    assert (rec["model"], rec["model_id"], rec["models_observed"]) == ("opus", "claude-opus-5-5", [used])
    assert rec["model_mismatch"] is mismatch
    assert ("pinned to claude-opus-5-5 but the SDK reports" in capsys.readouterr().err) is mismatch


def test_a_completion_warns_when_the_sdk_used_another_model(monkeypatch, capsys):
    from context_evals import agent_sdk

    fake_query, _ = session_on({"us.anthropic.claude-sonnet-4-5-20250929-v1:0": {}})
    monkeypatch.setattr(agent_sdk, "query", fake_query)
    c = agent_sdk.AgentSdkLLM().complete(purpose="write_question", subject="s", prompt="p", schema={}, model="sonnet")
    assert c.models_observed == ["us.anthropic.claude-sonnet-4-5-20250929-v1:0"]
    assert "write_question completion was pinned to claude-sonnet-5-5" in capsys.readouterr().err


@pytest.fixture
def one_run(tmp_path, monkeypatch, no_aws, fixture_backends):
    monkeypatch.chdir(tmp_path)
    main(["build-set", "--log", str(FIXTURE / "query_log.jsonl"), "--out", "set", *fixture_backends])
    main(["run", "--set", "set", "--run-id", "r", "--models", "opus", "--trials", "1", "--split-trials", "1",
          *fixture_backends])
    return tmp_path / "results" / "r" / "run_config.json"


def resume(fixture_backends, *models_):
    main(["run", "--set", "set", "--run-id", "r", "--models", *models_, "--trials", "1", "--split-trials", "1",
          *fixture_backends])


def test_a_resume_whose_model_resolves_to_another_id_is_refused(one_run, fixture_backends):
    config = json.loads(one_run.read_text())
    one_run.write_text(json.dumps({**config, "agent_model_ids": {"opus": "claude-opus-5-0"}}))  # an older table
    with pytest.raises(SystemExit, match="opus: claude-opus-5-0 then, claude-opus-5-5 now"):
        resume(fixture_backends, "opus")


def test_a_resume_under_another_name_for_the_same_model_is_refused(one_run, fixture_backends):
    with pytest.raises(SystemExit, match="already runs that model under another name"):
        resume(fixture_backends, "claude-opus-5-5")


def test_a_resume_may_add_a_model_and_records_its_id(one_run, fixture_backends):
    resume(fixture_backends, "opus", "haiku")
    assert json.loads(one_run.read_text())["agent_model_ids"] == {"opus": "claude-opus-5-5",
                                                                  "haiku": "claude-haiku-5-5"}


def test_a_run_from_before_pinning_resumes_on_the_pinned_ids_with_a_warning(one_run, fixture_backends, capsys):
    config = json.loads(one_run.read_text())
    del config["agent_model_ids"]
    one_run.write_text(json.dumps(config))
    capsys.readouterr()
    resume(fixture_backends, "opus")
    assert "predates pinned model IDs (#28)" in capsys.readouterr().err
    assert json.loads(one_run.read_text())["agent_model_ids"] == {"opus": "claude-opus-5-5"}


def test_an_unpinnable_model_stops_the_run_before_anything_is_written(tmp_path, monkeypatch, no_aws,
                                                                      fixture_backends):
    monkeypatch.chdir(tmp_path)
    main(["build-set", "--log", str(FIXTURE / "query_log.jsonl"), "--out", "set", *fixture_backends])
    with pytest.raises(models.ModelError):
        resume(fixture_backends, "fable")
    assert not (tmp_path / "results" / "r").exists()


# --- the runtime's background small model (found live: every session reports it beside the pinned model) -------

def test_the_background_small_model_is_not_unexpected_when_the_pinned_model_ran(monkeypatch, capsys):
    for v in models.SMALL_MODEL_ENV:
        monkeypatch.delenv(v, raising=False)
    sonnet = "global.anthropic.claude-sonnet-5-5"
    assert models.unexpected(sonnet, ["claude-haiku-5-5", "claude-sonnet-5-5"]) == []
    assert models.unexpected(sonnet, ["us.anthropic.claude-haiku-5-5-v1:0", sonnet]) == []
    assert models.warn_unexpected("x", sonnet, ["claude-haiku-5-5", sonnet]) == [] and not capsys.readouterr().err
    # Without the pinned model, the small model is all that ran: that still warns.
    assert models.warn_unexpected("x", sonnet, ["claude-haiku-5-5"]) == ["claude-haiku-5-5"]
    assert "pinned to" in capsys.readouterr().err
    # Any other model still counts, background or not.
    assert models.unexpected(sonnet, [sonnet, "claude-haiku-5-5", "claude-opus-4-8"]) == ["claude-opus-4-8"]
    # The machine's small model, named by either variable, is background too.
    monkeypatch.setenv("ANTHROPIC_SMALL_FAST_MODEL", "us.anthropic.claude-haiku-4-5-20251001-v1:0")
    assert models.unexpected(sonnet, [sonnet, "us.anthropic.claude-haiku-4-5-20251001-v1:0"]) == []
    monkeypatch.setenv("ANTHROPIC_DEFAULT_HAIKU_MODEL", "claude-haiku-4-6")
    assert models.unexpected(sonnet, [sonnet, "claude-haiku-4-6"]) == []
    # A run pinned to haiku itself is judged on haiku.
    assert models.unexpected("claude-haiku-5-5", ["claude-sonnet-5-5"]) == ["claude-sonnet-5-5"]


def test_per_model_usage_shows_the_background_models_share():
    one = models.usage({"claude-sonnet-5-5": {"inputTokens": 1000, "outputTokens": 500, "cacheReadInputTokens": 0,
                                              "cacheCreationInputTokens": 0, "costUSD": 0.09},
                        "claude-haiku-5-5": {"inputTokens": 300, "outputTokens": 20, "cacheReadInputTokens": 0,
                                             "cacheCreationInputTokens": 0, "costUSD": 0.01}})
    assert one["claude-sonnet-5-5"]["share"] == 0.9 and one["claude-haiku-5-5"]["share"] == 0.1
    assert one["claude-haiku-5-5"]["input_tokens"] == 300
    assert models.usage(None) is None and models.usage({}) is None
    # No cost: shares by tokens.
    tok = models.usage({"a-1": {"inputTokens": 3, "outputTokens": 0}, "b-1": {"inputTokens": 1, "outputTokens": 0}})
    assert tok["a-1"]["share"] == 0.75
    total = models.add_usage({}, one)
    models.add_usage(total, models.usage({"claude-sonnet-5-5": {"inputTokens": 1, "outputTokens": 1,
                                                                "costUSD": 0.10}}))
    assert total["claude-sonnet-5-5"]["cost_usd"] == pytest.approx(0.19)
    assert total["claude-haiku-5-5"]["share"] == pytest.approx(0.05)


def test_the_report_shows_each_observed_models_share_of_cost():
    from context_evals.report import _agent_models

    usage = models.usage({"claude-opus-5-5": {"inputTokens": 1, "outputTokens": 1, "costUSD": 0.98},
                          "claude-haiku-5-5": {"inputTokens": 1, "outputTokens": 1, "costUSD": 0.02}})
    config = {"agent_models": ["opus"], "agent_model_ids": {"opus": "claude-opus-5-5"}, "arms": {"floor": {}}}
    records = [{"arm": "floor", "model": "opus", "models_observed": sorted(usage), "models_usage": usage,
                "model_mismatch": False}]
    line = _agent_models(config, records)
    assert "claude-haiku-5-5 2% of cost" in line and "claude-opus-5-5 98% of cost" in line
    assert "other than the pinned" not in line


def test_the_system_prompt_goes_to_the_cli_as_a_file_outside_the_empty_cwd():
    """Linux caps one argument at 128 KiB and arm C's prompt is bigger (found live), so every prompt is a file."""
    from pathlib import Path

    from context_evals.agent_sdk import isolated_options

    big = "x" * 300_000
    opts = isolated_options(model="sonnet", system_prompt=big, max_turns=1, output_schema={}, tools=[])
    assert opts.system_prompt["type"] == "file"
    path = Path(opts.system_prompt["path"])
    assert path.read_text() == big
    assert Path(opts.cwd) not in path.parents and not any(Path(opts.cwd).iterdir())
    assert isolated_options(model="sonnet", system_prompt=None, max_turns=1, output_schema={},
                            tools=[]).system_prompt is None


def test_a_failed_tool_call_is_recorded_on_its_call(monkeypatch):
    """A throttled or failed knowledge-source call shows in the record (`tool_calls[].error`), not only in a
    worse answer (#28: concurrency raises the chance of AWS throttling)."""
    from claude_agent_sdk import AssistantMessage, ResultMessage, ToolResultBlock, ToolUseBlock, UserMessage

    from context_evals import agent_sdk
    from context_evals.llm import AgentRequest

    async def fake_query(prompt, options):
        yield AssistantMessage(content=[ToolUseBlock(id="t1", name="mcp__warehouse__ask_context", input={"q": "x"}),
                                        ToolUseBlock(id="t2", name="mcp__warehouse__run_sql", input={"sql": "s"})],
                               model="claude-opus-5-5")
        yield UserMessage(content=[ToolResultBlock(tool_use_id="t1", is_error=True,
                                                   content=[{"type": "text", "text": "ask_context failed: "
                                                             "ThrottlingException: Rate exceeded"}]),
                                   ToolResultBlock(tool_use_id="t2", content="ok")])
        yield ResultMessage(subtype="success", duration_ms=1, duration_api_ms=1, is_error=False, num_turns=2,
                            session_id="s", structured_output={"answer": "a"})

    monkeypatch.setattr(agent_sdk, "query", fake_query)
    request = AgentRequest(arm="agentic", model="opus", system_prompt="p", question="q", output_schema={},
                           max_turns=5, timeout_s=30)
    r = agent_sdk.AgentSdkLLM().run_agent(request, [])
    assert r.tool_calls[0]["error"].startswith("ask_context failed: ThrottlingException")
    assert "error" not in r.tool_calls[1]
