# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Arm H, the router, simulated offline from two arms' graded runs (docs/eval-design.md section 3).

The router takes the cheap arm's answer, and escalates to the expensive arm when the cheap arm reports
`needs_clarification` or `cannot_answer` (`report --router-escalate` can narrow this to one of them). An escalated question pays for both calls (cost, tokens, turns,
AWS calls) and waits for both (latency). Nothing else escalates: a run failure keeps the cheap arm's result,
because the cheap arm reported no status to route on. Trials pair by number, so trial t of the router is
trial t of the cheap arm, escalated to trial t of the expensive arm.
"""

from __future__ import annotations

from collections import Counter

ESCALATE_ON = ("needs_clarification", "cannot_answer")
SUMMED = ("cost_usd", "model_cost_usd", "aws_cost_usd", "latency_ms", "turns", "input_tokens", "output_tokens",
          "cache_read_tokens", "cache_write_tokens")


def name(cheap: str, expensive: str) -> str:
    return f"H:{cheap}>{expensive}"


def simulate(records: list[dict], cheap: str, expensive: str,
             escalate_on: tuple[str, ...] = ESCALATE_ON) -> list[dict]:
    """The router's records, one per run of the cheap arm. Each record is graded, with `escalated` set.
    `escalate_on` is the cheap arm's answer statuses that escalate: by default both abstentions (the design's
    rule); a status left out keeps the cheap arm's answer. A run failure never escalates."""
    unknown = set(escalate_on) - set(ESCALATE_ON)
    if unknown or not escalate_on:
        raise ValueError(f"escalate_on must be one or more of {ESCALATE_ON}; got {escalate_on}")
    by_arm: dict[str, dict[tuple, dict]] = {cheap: {}, expensive: {}}
    for r in records:
        if r["arm"] in by_arm:
            by_arm[r["arm"]][(r["question_id"], r["model"], r["trial"])] = r
    for arm, runs in by_arm.items():
        if not runs:
            raise SystemExit(f"--router {cheap} {expensive}: no runs of arm {arm} in this run")
    out = []
    for key, c in sorted(by_arm[cheap].items(), key=lambda kv: tuple(map(str, kv[0]))):
        escalated = c.get("answer_status") in escalate_on
        if not escalated:
            out.append({**c, "arm": name(cheap, expensive), "escalated": False})
            continue
        e = by_arm[expensive].get(key)
        if e is None:
            raise SystemExit(f"--router {cheap} {expensive}: {expensive} has no run for question {key[0]}, "
                             f"model {key[1]}, trial {key[2]} to escalate to")
        merged = {**e, "arm": name(cheap, expensive), "escalated": True,
                  "api_calls": dict(Counter(c.get("api_calls") or {}) + Counter(e.get("api_calls") or {}))}
        for f in SUMMED:
            merged[f] = (c.get(f) or 0) + (e.get(f) or 0)
        both = c.get("model_turns") is not None and e.get("model_turns") is not None  # recorded since #28
        merged["model_turns"] = c["model_turns"] + e["model_turns"] if both else None
        out.append(merged)
    return out
