# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The LLM backend: one-shot structured completions and isolated agent runs.

The real implementation is `agent_sdk.AgentSdkLLM`. `ReplayLLM` serves recorded
responses from a cassette (JSONL) so tests and demos need no model or AWS
access; `RecordingLLM` wraps a real LLM and writes the cassette.

On replay, an agent's recorded tool calls are re-executed against the run's
real tools, so tool wrappers still count calls and the SQL engine still runs.

Requests carry pinned model IDs (models.py, #28). A cassette recorded before then is keyed by the alias
(`opus`); replay falls back to it, so an old cassette still serves the ID its alias now resolves to.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from context_evals.models import aliases_for


class ToolError(Exception):
    """Raised by a tool handler; the agent sees the message as an error result."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict  # JSON schema for the tool's arguments
    handler: Callable[[dict], Any]  # returns a JSON-able payload or raises ToolError


@dataclass(frozen=True)
class AgentRequest:
    model: str
    system_prompt: str
    question: str
    max_turns: int
    timeout_s: float
    output_schema: dict
    # Which trial of the (question, arm, model) cell this is. It only keys recordings; it never reaches the model.
    trial: int | None = None
    # Which arm asks, so arms asking the same question get separate recordings. It only keys recordings too.
    # None for the floor arm, whose recordings predate this key.
    arm: str | None = None


@dataclass
class AgentResult:
    output: dict | None
    tool_calls: list[dict] = field(default_factory=list)
    usage: dict = field(default_factory=dict)  # Anthropic usage keys
    cost_usd: float = 0.0
    num_turns: int | None = None  # as the SDK counts them: the prompt plus one per tool result
    duration_ms: int | None = None
    error: str | None = None
    # Model turns (assistant responses): the unit max_turns caps (#28). None in recordings made before then.
    model_turns: int | None = None
    # The models the SDK reports the session used (its model_usage keys, #28). None in older recordings.
    models_observed: list[str] | None = None
    # Per-model tokens, cost and share of the session (models.usage), so a record shows how much the runtime's
    # background model did. None in older recordings.
    models_usage: dict[str, dict] | None = None


@dataclass
class Completion:
    output: dict
    cost_usd: float = 0.0
    models_observed: list[str] | None = None
    models_usage: dict[str, dict] | None = None


class LLM(Protocol):
    def complete(self, *, purpose: str, subject: str, prompt: str, schema: dict, model: str) -> Completion:
        """One structured completion. `subject` identifies the request (e.g. the SQL) for replay."""
        ...

    def run_agent(self, request: AgentRequest, tools: list[ToolSpec]) -> AgentResult: ...


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _complete_key(purpose: str, subject: str, model: str) -> dict:
    return {"kind": "complete", "purpose": purpose, "model": model, "subject": subject}


def _agent_key(request: AgentRequest, with_trial: bool = True) -> dict:
    key = {"kind": "agent", "model": request.model, "question": request.question}
    if request.arm is not None:
        key["arm"] = request.arm
    if with_trial and request.trial is not None:
        key["trial"] = request.trial
    return key


def _freeze(key: dict) -> str:
    return json.dumps(key, sort_keys=True)


class ReplayMiss(LookupError):
    pass


class ReplayLLM:
    """Serves responses from a cassette.

    Each line is {"request": {...key...}, "response": {...}}. A request may also
    carry "prompt_sha256"; when present, replay refuses a request whose prompt
    has changed since recording, so a stale cassette can't pass silently.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._entries: dict[str, dict] = {}
        for line in self.path.read_text().splitlines():
            if line.strip():
                e = json.loads(line)
                req = dict(e["request"])
                req.pop("prompt_sha256", None)
                self._entries[_freeze(req)] = e

    def _lookup(self, key: dict, prompt: str, fallbacks: list[dict] = ()) -> dict:
        entry = next((e for k in (key, *fallbacks) if (e := self._entries.get(_freeze(k))) is not None), None)
        if entry is None:
            raise ReplayMiss(f"no recorded response in {self.path} for {key}; re-record with --llm record:<path>")
        recorded = entry["request"].get("prompt_sha256")
        if recorded and recorded != sha256(prompt):
            raise ReplayMiss(f"prompt changed since recording for {key}; re-record the cassette")
        return entry["response"]

    def complete(self, *, purpose: str, subject: str, prompt: str, schema: dict, model: str) -> Completion:
        r = self._lookup(_complete_key(purpose, subject, model), prompt,
                         [_complete_key(purpose, subject, a) for a in aliases_for(model)])
        return Completion(output=r["output"], cost_usd=r.get("cost_usd", 0.0),
                          models_observed=r.get("models_observed"), models_usage=r.get("models_usage"))

    def run_agent(self, request: AgentRequest, tools: list[ToolSpec]) -> AgentResult:
        # A recording of this trial if there is one; otherwise a recording made without a trial serves every
        # trial. A recording made before model IDs were pinned (#28) is keyed by our alias for the ID.
        old = [dataclasses.replace(request, model=a) for a in aliases_for(request.model)]
        keys = [_agent_key(request, with_trial=False)]
        keys += [k for o in old for k in (_agent_key(o), _agent_key(o, with_trial=False))]
        r = self._lookup(_agent_key(request), request.system_prompt, keys)
        by_name = {t.name: t for t in tools}
        for call in r.get("tool_calls", []):
            tool = by_name.get(call["tool"])
            if tool is None:
                raise ReplayMiss(f"recorded call to tool {call['tool']!r}, which this arm doesn't have")
            try:
                tool.handler(call["input"])
            except ToolError:
                pass  # the agent saw an error; the recording already reflects what it did next
        return AgentResult(
            output=r.get("output"),
            tool_calls=r.get("tool_calls", []),
            usage=r.get("usage", {}),
            cost_usd=r.get("cost_usd", 0.0),
            num_turns=r.get("num_turns"),
            duration_ms=r.get("duration_ms"),
            error=r.get("error"),
            model_turns=r.get("model_turns"),
            models_observed=r.get("models_observed"),
            models_usage=r.get("models_usage"),
        )


class RecordingLLM:
    """Passes calls to a real LLM and appends each response to a cassette."""

    def __init__(self, inner: LLM, path: str | Path) -> None:
        self.inner = inner
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # `run --concurrency` records from several threads (Q173). A long line is more than one write() under
        # the buffer, so without the lock two cells' lines could interleave.
        self._lock = threading.Lock()

    def _append(self, key: dict, prompt: str, response: dict) -> None:
        line = json.dumps({"request": {**key, "prompt_sha256": sha256(prompt)}, "response": response},
                          default=str) + "\n"
        with self._lock, self.path.open("a") as f:
            f.write(line)

    def complete(self, *, purpose: str, subject: str, prompt: str, schema: dict, model: str) -> Completion:
        c = self.inner.complete(purpose=purpose, subject=subject, prompt=prompt, schema=schema, model=model)
        self._append(_complete_key(purpose, subject, model), prompt, asdict(c))
        return c

    def run_agent(self, request: AgentRequest, tools: list[ToolSpec]) -> AgentResult:
        r = self.inner.run_agent(request, tools)
        self._append(_agent_key(request), request.system_prompt, asdict(r))
        return r
