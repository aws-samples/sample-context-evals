# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Model IDs are pinned (#28): every model argument resolves to a model ID before anything runs.

Claude Code resolves the aliases `opus`, `sonnet` and `haiku` from the ANTHROPIC_DEFAULT_{OPUS,SONNET,HAIKU}_MODEL
environment variables, so the same alias names a different model on another machine. Found live: on a machine
without them, `sonnet` resolved to an old, unavailable model. The harness resolves its aliases from the table
below instead, passes the resulting ID to the SDK, sets those variables for the child process too, records both
the requested name and the ID, and compares the ID with the model the SDK reports it used.

A full ID (`claude-opus-5-5`) or a Bedrock ID (`global.anthropic.claude-opus-5-5`) is kept as given. Any other
bare name (`best`, `fable`) is refused: Claude Code would resolve it per machine too.
"""

from __future__ import annotations

import re
import sys

# The aliases the harness accepts, and the model each one means. Changing an entry changes what a run resolves
# to, so a resume of a run made under the old entry is refused.
PINNED = {"opus": "claude-opus-5-5", "sonnet": "claude-sonnet-5-5", "haiku": "claude-haiku-5-5"}
ENV = {"opus": "ANTHROPIC_DEFAULT_OPUS_MODEL", "sonnet": "ANTHROPIC_DEFAULT_SONNET_MODEL",
       "haiku": "ANTHROPIC_DEFAULT_HAIKU_MODEL"}


class ModelError(ValueError):
    """A model name that isn't one of our aliases or a model ID, or two names for one model."""


def resolve(name: str) -> str:
    """The pinned model ID for a model argument: our alias's ID, or the ID as given."""
    n = name.strip()
    base, bracket, suffix = n.partition("[")  # a context-window suffix such as [1m] is kept
    if base.lower() in PINNED:
        return PINNED[base.lower()] + bracket + suffix
    if any(c.isdigit() for c in base):
        return n
    raise ModelError(f"model {name!r} isn't one of the harness's aliases ({', '.join(PINNED)}) or a model ID "
                     f"such as {PINNED['opus']!r}; Claude Code would resolve it per machine")


def resolve_all(names: list[str]) -> dict[str, str]:
    """Each requested name's pinned ID, in order. Two names for one model would run the same cells twice."""
    out = {n: resolve(n) for n in names}
    by_id: dict[str, list[str]] = {}
    for n, i in out.items():
        by_id.setdefault(i, []).append(n)
    dupes = {i: ns for i, ns in by_id.items() if len(ns) > 1}
    if dupes:
        raise ModelError("these model arguments name the same model: "
                         + "; ".join(f"{', '.join(ns)} -> {i}" for i, ns in dupes.items()))
    return out


def aliases_for(model_id: str) -> list[str]:
    """Our aliases that resolve to this ID: the names recordings made before pinning were keyed by."""
    return [a for a, i in PINNED.items() if i == model_id]


def child_env() -> dict[str, str]:
    """Environment for the Claude Code child process, so any alias it resolves internally is ours too."""
    return {ENV[a]: i for a, i in PINNED.items()}


def normalize(model_id: str) -> str:
    """A model ID without its provider form: no Bedrock Region or `anthropic.` prefix, no `-v1:0` suffix and
    no context-window suffix, so `us.anthropic.claude-opus-5-5` and `claude-opus-5-5` compare equal."""
    m = model_id.strip().lower().partition("[")[0]
    m = re.sub(r"^(?:[a-z]+\.)?anthropic\.", "", m)
    return re.sub(r"-v\d+(?::\d+)?$", "", m)


def same_model(observed: str, pinned: str) -> bool:
    o, p = normalize(observed), normalize(pinned)
    return o == p or re.fullmatch(re.escape(p) + r"-\d{8}", o) is not None  # a dated snapshot of the ID


def observed(model_usage: dict | None) -> list[str]:
    """The models the SDK says a session used: its result's model_usage keys."""
    return sorted(model_usage or {})


# Found live: every session also reports the Claude Code runtime's small model, which it calls in the background
# (titles, summaries). It isn't the model under test, so it doesn't count as unexpected when the pinned model ran too.
SMALL_MODEL_ENV = ("ANTHROPIC_DEFAULT_HAIKU_MODEL", "ANTHROPIC_SMALL_FAST_MODEL")


def background_models(env: dict[str, str] | None = None) -> list[str]:
    """The runtime's background small model, in every form it may take: our pinned haiku (which child_env gives
    the CLI) and whatever ANTHROPIC_DEFAULT_HAIKU_MODEL or ANTHROPIC_SMALL_FAST_MODEL name here."""
    import os

    env = os.environ if env is None else env
    found = [PINNED["haiku"], *(env[v] for v in SMALL_MODEL_ENV if env.get(v))]
    out: list[str] = []
    for m in found:
        try:
            m = resolve(m)
        except ModelError:
            pass
        if m not in out:
            out.append(m)
    return out


def is_background(model_id: str, env: dict[str, str] | None = None) -> bool:
    return any(same_model(model_id, b) for b in background_models(env))


def unexpected(pinned: str, seen: list[str] | None, env: dict[str, str] | None = None) -> list[str]:
    """Models a session used other than the pinned one. Empty when nothing was reported (a replay of an older
    recording, or a session that failed before any model call). The runtime's background small model doesn't
    count when the pinned model was observed too; when it wasn't, every other model counts, so a session that ran
    on the small model alone still warns."""
    other = [m for m in seen or [] if not same_model(m, pinned)]
    if len(other) < len(seen or []):  # the pinned model ran
        other = [m for m in other if not is_background(m, env)]
    return other


def warn_unexpected(what: str, pinned: str, seen: list[str] | None) -> list[str]:
    """Warn, on stderr, when a session used a model other than the pinned one; returns those models."""
    other = unexpected(pinned, seen)
    if other:
        print(f"warning: {what} was pinned to {pinned} but the SDK reports {', '.join(other)}", file=sys.stderr)
    return other


def usage(model_usage: dict | None) -> dict[str, dict] | None:
    """Per-model tokens and cost from a result's model_usage (the CLI's modelUsage), with each model's share of
    the session's cost (or of its tokens, when no cost is given), so a record shows how much the background
    model did. None when the SDK gave none."""
    if not model_usage:
        return None

    def get(u, *keys):
        u = u if isinstance(u, dict) else getattr(u, "__dict__", {})
        return next((u[k] for k in keys if u.get(k) is not None), 0) or 0

    rows = {m: {"input_tokens": int(get(u, "inputTokens", "input_tokens")),
                "output_tokens": int(get(u, "outputTokens", "output_tokens")),
                "cache_read_input_tokens": int(get(u, "cacheReadInputTokens", "cache_read_input_tokens")),
                "cache_creation_input_tokens": int(get(u, "cacheCreationInputTokens",
                                                       "cache_creation_input_tokens")),
                "cost_usd": float(get(u, "costUSD", "cost_usd"))}
            for m, u in sorted(model_usage.items())}
    cost = sum(r["cost_usd"] for r in rows.values())
    tokens = {m: r["input_tokens"] + r["output_tokens"] + r["cache_read_input_tokens"]
              + r["cache_creation_input_tokens"] for m, r in rows.items()}
    for m, r in rows.items():
        r["share"] = round(r["cost_usd"] / cost if cost else (tokens[m] / sum(tokens.values())
                                                              if sum(tokens.values()) else 0.0), 4)
    return rows


def add_usage(total: dict[str, dict], one: dict[str, dict] | None) -> dict[str, dict]:
    """Sum per-model usage across sessions (in place), recomputing each model's share of the total."""
    for m, r in (one or {}).items():
        t = total.setdefault(m, {k: 0 for k in r if k != "share"})
        for k, v in r.items():
            if k != "share":
                t[k] = t.get(k, 0) + v
    cost = sum(r.get("cost_usd", 0) for r in total.values())
    for r in total.values():
        r["cost_usd"] = round(r.get("cost_usd", 0), 6)
        r["share"] = round(r["cost_usd"] / cost, 4) if cost else 0.0
    return total
