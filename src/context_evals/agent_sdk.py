# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The real LLM backend, on the Claude Agent SDK. Adapted from the prototype's agents.py and grade.py.

Every agent and every one-shot completion runs isolated: an empty temp cwd, no
setting sources (no CLAUDE.md, skills, hooks), no built-in tools, and a strict
MCP config holding only the arm's own tools. Model calls use Claude Code's auth
(Amazon Bedrock when CLAUDE_CODE_USE_BEDROCK=1, with the AWS profile and Region
you choose).

Models are pinned (#28, models.py): the model argument is resolved to a model ID before it reaches the SDK, and
the child process gets our alias table as its ANTHROPIC_DEFAULT_*_MODEL variables, so the CLI can't resolve an
alias from whatever the machine has set. Each result reports the models the session used (model_usage).
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import time
from pathlib import Path
from typing import Any

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ResultError,
    ResultMessage,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
    create_sdk_mcp_server,
    query,
    tool,
)

from context_evals import models
from context_evals.llm import AgentRequest, AgentResult, Completion, ToolError, ToolSpec

SERVER = "warehouse"
MAX_TOOL_TEXT = 12_000

# Recorded in every run's config so a reader can check the agents ran isolated.
ISOLATION = {"cwd": "empty temp dir", "setting_sources": [], "tools": [], "strict_mcp_config": True}

# Why a session stopped, from its result's subtype. The CLI ends a capped session with `error_max_turns` (or
# `error_max_budget_usd`); newer SDKs yield that result and then raise ResultError.
STOPS = {"error_max_turns": "max_turns", "error_max_budget_usd": "max_budget_usd",
         "error_max_structured_output_retries": "max_structured_output_retries"}


def stop_reason(subtype: str | None) -> str | None:
    return STOPS.get(subtype, subtype) if subtype else None


class TurnCounter:
    """Counts model turns: the top-level session's assistant responses, the unit `max_turns` caps (#28).

    The CLI's cap counts model turns, one per response however many tool calls it makes. The result's
    `num_turns` counts something else: the prompt plus every tool result. With parallel tool calls the two
    differ; the first curation's 221 `num_turns` were the prompt, 219 tool calls and the structured-output
    call, in about 104 model turns. The SDK yields one AssistantMessage per content block, so a response is
    counted once, by its message ID.
    """

    def __init__(self) -> None:
        self._ids: set[str] = set()
        self._anonymous = 0
        self._after_assistant = False

    def see(self, msg: Any) -> None:
        top = isinstance(msg, AssistantMessage) and msg.parent_tool_use_id is None
        if top:
            if msg.message_id:
                self._ids.add(msg.message_id)
            elif not self._after_assistant:
                self._anonymous += 1  # no ID: a run of assistant messages is one response
        self._after_assistant = top

    @property
    def turns(self) -> int:
        return len(self._ids) + self._anonymous


def error_result(e: ResultError) -> dict:
    """What a raised error result carries: stop, cost, usage and the SDK's num_turns."""
    data = getattr(e, "data", None) or {}
    subtype = data.get("subtype")
    return {"stop": stop_reason(subtype) if subtype and subtype != "success" else None,
            "cost_usd": data.get("total_cost_usd"), "usage": dict(data.get("usage") or {}),
            "num_turns": data.get("num_turns"), "duration_ms": data.get("duration_ms"),
            "models_observed": models.observed(data.get("model_usage") or data.get("modelUsage")),
            "models_usage": models.usage(data.get("model_usage") or data.get("modelUsage"))}


def _text(payload: Any, is_error: bool = False) -> dict[str, Any]:
    text = payload if isinstance(payload, str) else json.dumps(payload, default=str)
    if len(text) > MAX_TOOL_TEXT:
        text = text[:MAX_TOOL_TEXT] + "\n...[truncated]"
    out: dict[str, Any] = {"content": [{"type": "text", "text": text}]}
    if is_error:
        out["is_error"] = True
    return out


def _sdk_tool(spec: ToolSpec):
    @tool(spec.name, spec.description, spec.input_schema)
    async def handler(args: dict) -> dict:
        try:
            return _text(spec.handler(args))
        except ToolError as e:
            return _text(str(e), is_error=True)

    return handler


def _error_text(content: Any) -> str:
    """A failed tool result's text, short: the SDK gives a string or a list of content blocks."""
    if isinstance(content, list):
        content = " ".join(str(c.get("text", "")) if isinstance(c, dict) else str(c) for c in content)
    return str(content or "error")[:300]


def _prompt_file(system_prompt: str | None) -> dict | None:
    """Every system prompt goes to the CLI as a file (`--system-prompt-file`), never as one argument: Linux caps a
    single argument at 128 KiB, and arm C's prompt, which holds the documents, is bigger (found live on a
    Linux host). Every arm passes it the same way. The file sits in its own temp dir, outside the agent's
    empty cwd."""
    if system_prompt is None:
        return None
    path = Path(tempfile.mkdtemp(prefix="ctx-evals-prompt-")) / "system_prompt.md"
    path.write_text(system_prompt, encoding="utf-8")
    return {"type": "file", "path": str(path)}


def isolated_options(*, model: str, system_prompt: str | None, max_turns: int, output_schema: dict,
                     tools: list[ToolSpec], max_budget_usd: float | None = None) -> ClaudeAgentOptions:
    sdk_tools = [_sdk_tool(t) for t in tools]
    mcp_servers = {SERVER: create_sdk_mcp_server(SERVER, tools=sdk_tools)} if sdk_tools else {}
    return ClaudeAgentOptions(
        system_prompt=_prompt_file(system_prompt),
        tools=[],  # no built-in Claude Code tools (Bash, Read, ...)
        mcp_servers=mcp_servers,
        strict_mcp_config=True,  # ignore any user/project MCP servers
        allowed_tools=[f"mcp__{SERVER}__{t.name}" for t in tools],
        permission_mode="dontAsk",
        setting_sources=[],  # no user/project settings, CLAUDE.md, skills or hooks
        model=models.resolve(model),  # a pinned ID, never an alias the CLI resolves per machine
        env=models.child_env(),
        max_turns=max_turns,
        max_budget_usd=max_budget_usd,  # only `curate propose` sets one; the arms are bounded by turns and time
        output_format={"type": "json_schema", "schema": output_schema},
        cwd=tempfile.mkdtemp(prefix="ctx-evals-agent-"),  # empty cwd: no project files leak in
        verbatim_prompts=True,  # no @file or /command expansion of the question text
    )


class AgentSdkLLM:
    async def _run(self, request: AgentRequest, tools: list[ToolSpec]) -> AgentResult:
        options = isolated_options(model=request.model, system_prompt=request.system_prompt,
                                   max_turns=request.max_turns, output_schema=request.output_schema, tools=tools)
        tool_calls: list[dict] = []
        by_use_id: dict[str, dict] = {}
        result: ResultMessage | None = None
        turns = TurnCounter()
        try:
            async for msg in query(prompt=request.question, options=options):
                turns.see(msg)
                if isinstance(msg, AssistantMessage):
                    for b in msg.content:
                        if isinstance(b, ToolUseBlock):
                            call = {"tool": b.name.removeprefix(f"mcp__{SERVER}__"), "input": b.input}
                            tool_calls.append(call)
                            by_use_id[b.id] = call
                elif isinstance(msg, UserMessage) and isinstance(msg.content, list):
                    # A tool that failed (a throttle, an AWS error, a bad query) is recorded on its call, so a
                    # knowledge source failing under load shows in the results instead of only in a worse answer.
                    for b in msg.content:
                        if isinstance(b, ToolResultBlock) and b.is_error and b.tool_use_id in by_use_id:
                            by_use_id[b.tool_use_id]["error"] = _error_text(b.content)
                elif isinstance(msg, ResultMessage):
                    result = msg
        except ResultError as e:
            # Newer SDKs raise after an error result (max turns, an API error). Before #28 that lost the cell's
            # cost, usage and tool calls, so a capped cell was recorded as free. Keep what the result said.
            if result is None:
                r = error_result(e)
                return AgentResult(output=None, tool_calls=tool_calls, usage=r["usage"],
                                   cost_usd=r["cost_usd"] or 0.0, num_turns=r["num_turns"],
                                   model_turns=turns.turns, duration_ms=r["duration_ms"],
                                   models_observed=r["models_observed"], models_usage=r["models_usage"],
                                   error=r["stop"] or f"agent error: {str(e)[:500]}")
            if not result.is_error:
                raise
        if result is None:
            return AgentResult(output=None, tool_calls=tool_calls, model_turns=turns.turns,
                               error="no result message")
        so = result.structured_output
        error = None
        if result.is_error:
            error = (stop_reason(result.subtype) if result.subtype and result.subtype != "success"
                     else f"agent error: {str(result.result or 'error')[:500]}")
        return AgentResult(
            output=so if isinstance(so, dict) else None,
            tool_calls=tool_calls,
            usage=dict(result.usage or {}),
            cost_usd=result.total_cost_usd or 0.0,
            num_turns=result.num_turns,
            model_turns=turns.turns,
            duration_ms=result.duration_ms,
            error=error,
            models_observed=models.observed(result.model_usage),
            models_usage=models.usage(result.model_usage),
        )

    def run_agent(self, request: AgentRequest, tools: list[ToolSpec]) -> AgentResult:
        started = time.monotonic()

        async def bounded() -> AgentResult:
            return await asyncio.wait_for(self._run(request, tools), timeout=request.timeout_s)

        try:
            return asyncio.run(bounded())
        except TimeoutError:
            return AgentResult(output=None, duration_ms=int((time.monotonic() - started) * 1000),
                               error=f"timeout after {request.timeout_s}s")
        except ResultError as e:
            # Newer SDKs raise on an error result (an API error, such as expired model credentials) instead of
            # returning it. It's this cell's run failure, recorded like a timeout, not the whole run's.
            return AgentResult(output=None, duration_ms=int((time.monotonic() - started) * 1000),
                               error=f"agent error: {str(e)[:500]}")

    def complete(self, *, purpose: str, subject: str, prompt: str, schema: dict, model: str) -> Completion:
        async def go() -> Completion:
            options = isolated_options(model=model, system_prompt=None, max_turns=2, output_schema=schema, tools=[])
            result = None
            async for m in query(prompt=prompt, options=options):
                if isinstance(m, ResultMessage):
                    result = m
            if result is None or not isinstance(result.structured_output, dict):
                raise RuntimeError(f"{purpose}: no structured output ({(result.result if result else '')[:300]})")
            seen = models.observed(result.model_usage)
            models.warn_unexpected(f"{purpose} completion", models.resolve(model), seen)
            return Completion(output=result.structured_output, cost_usd=result.total_cost_usd or 0.0,
                              models_observed=seen, models_usage=models.usage(result.model_usage))

        return asyncio.run(go())
