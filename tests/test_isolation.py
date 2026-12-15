# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The floor arm runs isolated, and the shared settings are defined once and can't vary by arm."""

import dataclasses
import json
from pathlib import Path

import pytest

from context_evals.agent_sdk import isolated_options
from context_evals.arms import ARMS, FLOOR, SHARED, Arm, Usage
from context_evals.backends import make_backends
from context_evals.cli import main

from conftest import FIXTURE, every_arm_backends


@pytest.fixture
def backends():
    return make_backends(f"duckdb:{FIXTURE / 'seed.sql'}", None)


def test_agent_sdk_options_isolate_the_agent(backends):
    request = FLOOR.request("How many orders are there?", backends)
    tools = FLOOR.tools(backends, Usage())
    opts = isolated_options(model=request.model, system_prompt=request.system_prompt,
                            max_turns=request.max_turns, output_schema=request.output_schema, tools=tools)
    assert opts.setting_sources == []
    assert opts.tools == []
    assert opts.strict_mcp_config is True
    assert list(Path(opts.cwd).iterdir()) == []
    assert opts.allowed_tools == ["mcp__warehouse__run_sql"]
    assert list(opts.mcp_servers) == ["warehouse"]


@pytest.mark.parametrize("field", ["model", "max_turns", "timeout_s", "base_prompt", "system_prompt"])
def test_an_arm_cannot_override_shared_settings(field):
    with pytest.raises(TypeError):
        Arm(name="x", knowledge_source="docs", **{field: "anything"})


def test_every_arm_gets_the_shared_settings_and_sql_tool():
    backends = every_arm_backends()
    for arm in ARMS.values():
        req = arm.request("q", backends)
        assert (req.model, req.max_turns, req.timeout_s) == (SHARED.model, SHARED.max_turns, SHARED.timeout_s)
        assert arm.tools(backends, Usage())[0].name == "run_sql"


def test_floor_arm_prompt_lists_schema_names_only(backends):
    prompt = FLOOR.system_prompt(backends)
    assert "- customers: customer_id, region" in prompt
    assert "- orders: order_id, customer_id, status, total" in prompt


def test_run_records_shared_settings_and_isolation(tmp_path, monkeypatch, no_aws, fixture_backends):
    monkeypatch.chdir(tmp_path)
    main(["build-set", "--log", str(FIXTURE / "query_log.jsonl"), "--out", "set", *fixture_backends])
    main(["run", "--set", "set", "--run-id", "r", *fixture_backends])
    config = json.loads((tmp_path / "results" / "r" / "run_config.json").read_text())
    assert config["shared"] == dataclasses.asdict(SHARED)
    assert config["isolation"]["setting_sources"] == []
    assert config["isolation"]["strict_mcp_config"] is True


def test_an_sdk_error_result_is_the_cells_run_failure_not_the_runs(monkeypatch):
    # Newer SDKs raise ResultError on an API error (e.g. expired model credentials) instead of returning it.
    from claude_agent_sdk import ResultError

    from context_evals.agent_sdk import AgentSdkLLM
    from context_evals.llm import AgentRequest

    async def fails(self, request, tools):
        raise ResultError("Claude Code returned an error result: AWS authentication failed")

    monkeypatch.setattr(AgentSdkLLM, "_run", fails)
    request = AgentRequest(model="m", system_prompt="s", question="q", max_turns=1, timeout_s=5, output_schema={})
    result = AgentSdkLLM().run_agent(request, [])
    assert result.output is None and result.error.startswith("agent error: ") and "authentication" in result.error


def capped_session(max_turns: int, *, raise_after: bool = True):
    """A stubbed SDK session that hits the turn cap: max_turns model responses with two parallel tool calls each
    (one AssistantMessage per content block, as the SDK yields them), a tool result per call, then the CLI's
    error_max_turns result and, as newer SDKs do, a ResultError. num_turns is the CLI's own count: the prompt
    plus every tool result."""
    from claude_agent_sdk import AssistantMessage, ResultError, ResultMessage, ToolUseBlock, UserMessage

    seen = {}
    num_turns = 1 + 2 * max_turns

    async def fake_query(*, prompt, options):
        seen["options"] = options
        for t in range(max_turns):
            for i in range(2):
                yield AssistantMessage(content=[ToolUseBlock(id=f"t{t}-{i}", name="mcp__warehouse__run_sql",
                                                             input={"sql": "SELECT 1"})],
                                       model="m", message_id=f"msg-{t}")
            for i in range(2):
                yield UserMessage(content=[{"type": "tool_result", "tool_use_id": f"t{t}-{i}", "content": "1"}])
        yield ResultMessage(subtype="error_max_turns", duration_ms=1234, duration_api_ms=1000, is_error=True,
                            num_turns=num_turns, session_id="s", total_cost_usd=0.42,
                            usage={"input_tokens": 900, "output_tokens": 80})
        if raise_after:
            raise ResultError("Claude Code returned an error result: Reached maximum number of turns",
                              {"type": "result", "subtype": "error_max_turns", "is_error": True,
                               "num_turns": num_turns, "total_cost_usd": 0.42,
                               "usage": {"input_tokens": 900, "output_tokens": 80}})

    return fake_query, seen


@pytest.mark.parametrize("raise_after", [True, False])
def test_an_arm_cell_at_the_turn_cap_keeps_its_cost_and_records_max_turns(monkeypatch, backends, raise_after):
    # #28: the cap counts model turns while the SDK's num_turns counts tool results, and a newer SDK raises after
    # the capped result, which used to drop the cell's cost, usage and tool calls (recorded as a free failure).
    from context_evals import agent_sdk

    request = FLOOR.request("How many orders are there?", backends)
    fake_query, seen = capped_session(request.max_turns, raise_after=raise_after)
    monkeypatch.setattr(agent_sdk, "query", fake_query)
    result = agent_sdk.AgentSdkLLM().run_agent(request, FLOOR.tools(backends, Usage()))
    assert seen["options"].max_turns == SHARED.max_turns == request.max_turns  # the shared cap reaches the CLI
    assert result.error == "max_turns" and result.output is None
    assert result.model_turns == SHARED.max_turns  # at the cap, in the unit it caps
    assert result.num_turns == 1 + 2 * SHARED.max_turns  # what the SDK reports: past the cap
    assert (result.cost_usd, result.usage["input_tokens"]) == (0.42, 900)
    assert len(result.tool_calls) == 2 * SHARED.max_turns


def test_every_arm_gets_the_same_turn_cap_and_timeout():
    # The eval invariant: every arm has the same turn budget, and it's what reaches the SDK's options.
    b = every_arm_backends()
    requests = {name: arm.request("q", b) for name, arm in ARMS.items()}
    assert {(r.max_turns, r.timeout_s) for r in requests.values()} == {(SHARED.max_turns, SHARED.timeout_s)}
    for r in requests.values():
        assert isolated_options(model=r.model, system_prompt=r.system_prompt, max_turns=r.max_turns,
                                output_schema=r.output_schema, tools=[]).max_turns == SHARED.max_turns


def test_the_turn_counter_counts_responses_not_blocks_or_tool_results():
    from claude_agent_sdk import AssistantMessage, TextBlock, ToolUseBlock, UserMessage

    from context_evals.agent_sdk import TurnCounter

    c = TurnCounter()
    for m in [AssistantMessage(content=[TextBlock("thinking out loud")], model="m", message_id="a"),
              AssistantMessage(content=[ToolUseBlock("1", "x", {})], model="m", message_id="a"),
              AssistantMessage(content=[ToolUseBlock("2", "x", {})], model="m", message_id="a"),
              UserMessage(content="r1"), UserMessage(content="r2"),
              AssistantMessage(content=[ToolUseBlock("3", "x", {})], model="m", parent_tool_use_id="9",
                               message_id="sub"),  # a subagent's response isn't the session's turn
              UserMessage(content="r3"),
              AssistantMessage(content=[TextBlock("no id")], model="m"),
              AssistantMessage(content=[TextBlock("same response, no id")], model="m"),
              UserMessage(content="r4"),
              AssistantMessage(content=[TextBlock("done")], model="m", message_id="b")]:
        c.see(m)
    assert c.turns == 3
