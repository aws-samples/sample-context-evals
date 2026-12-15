# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The curation record (#28): who curated the Agent Context that arms F and G read, what it cost and how much of it
is in effect, for `report --curation DIR` to disclose and `economics` to add to the Context arms' setup cost.

DIR is the curation directory:

  propose_summary.json  `curate propose`: the curator agent's model, turns, tool calls, model cost and AWS Context
                        calls, and the documents it read (required)
  applied.jsonl         `curate apply`: one record per edit sent, with its change set and status. Every
                        applied.jsonl under DIR counts, so an apply staged in a subdirectory (Q155) is included
  context_state.json    `context-state record` (optional): the curated state's hash, compared with the run's

The AWS Context calls are priced again at the run's AWS rates, as the arms' calls are, so a pricing run reprices
curation too. Nothing here calls AWS.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from context_evals.pricing import AGENT_UNIT_USD, aws_cost, estimated_apis

SUMMARY_FILE = "propose_summary.json"
APPLIED_FILE = "applied.jsonl"
STATE_FILE = "context_state.json"
PUBLISHED = "PUBLISHED"
# The arms that read the curated Agent Context: F and G. Their setup pays for the curation.
CONTEXT_ARMS = ("context", "agentic")
# The curation-hours rows that are the human review of the curator's edits.
REVIEW_ARM, REVIEW_PHASE = "context", "setup"


def _rates(aws_rates) -> dict | None:
    """A pricing run's rates (the run config's aws_rates when it's one), else None for the estimates."""
    return aws_rates if isinstance(aws_rates, dict) and aws_rates.get("usd_per_call") else None


def load(path: Path, aws_rates=None) -> dict:
    """The curation record in `path`, as report.json carries it."""
    d = Path(path)
    if not d.is_dir():
        raise SystemExit(f"--curation {path}: not a directory")
    try:
        summary = json.loads((d / SUMMARY_FILE).read_text())
    except FileNotFoundError:
        raise SystemExit(f"--curation {path}: no {SUMMARY_FILE} (written by `curate propose`)") from None
    except json.JSONDecodeError as e:
        raise SystemExit(f"--curation {path}: {SUMMARY_FILE} isn't JSON ({e})") from None
    latest, files = {}, []  # the last record of each edit: a pending one sent again is recorded again
    for f in sorted(d.rglob(APPLIED_FILE)):
        files.append(str(f.relative_to(d)))
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                key = json.dumps({k: v for k, v in r.items() if k not in ("applied_at", "change_set_id", "status")},
                                 sort_keys=True)
                if key not in latest or str(r.get("applied_at")) >= str(latest[key].get("applied_at")):
                    latest[key] = r
    applied = list(latest.values())
    published = [r for r in applied if r.get("status") == PUBLISHED]
    rates = _rates(aws_rates)
    calls = {k: int(v) for k, v in (summary.get("aws_context_calls") or {}).items()}
    aws_usd = aws_cost(calls, rates)
    model_usd = float(summary.get("model_cost_usd") or 0.0)
    state = None
    if (d / STATE_FILE).exists():
        s = json.loads((d / STATE_FILE).read_text())
        state = {"state_sha256": s.get("state_sha256"), "recorded_at": s.get("recorded_at"),
                 "agent_context_id": (s.get("agent_context") or {}).get("agent_context_id")}
    return {
        "dir": str(d), "curated_by": summary.get("curated_by"), "model": summary.get("model"),
        "stop": summary.get("stop"), "finished": summary.get("finished"),
        "max_turns": summary.get("max_turns"), "model_turns": summary.get("model_turns"),
        "num_turns": summary.get("num_turns"), "tool_calls": summary.get("tool_calls"),
        "documents_read": len(summary.get("documents_read") or []), "proposals": summary.get("proposals"),
        "model_cost_usd": model_usd, "aws_context_calls": calls, "aws_context_cost_usd": aws_usd,
        "aws_context_agent_units": aws_usd / AGENT_UNIT_USD,
        "aws_context_estimated": bool(set(calls) & set(estimated_apis(rates))),
        "cost_usd": model_usd + aws_usd,
        "applied_files": files, "edits_applied": len(published),
        "change_sets": len({r.get("change_set_id") for r in published}),
        "not_published": dict(sorted(Counter(str(r.get("status")) for r in applied
                                             if r.get("status") != PUBLISHED).items())),
        "context_state": state,
    }


def review_hours(hours: list[dict] | None) -> dict | None:
    """The human review of the curation: the curation-hours rows with arm=context and phase=setup, by setting.
    None when no log was given."""
    if hours is None:
        return None
    by: dict[str, float] = {}
    for row in hours:
        if (row.get("arm") or "").strip() == REVIEW_ARM and (row.get("phase") or "").strip() == REVIEW_PHASE:
            setting = (row.get("setting") or "").strip() or "not recorded"
            by[setting] = by.get(setting, 0.0) + float(row.get("hours") or 0)
    return {"hours": sum(by.values()), "by_setting": dict(sorted(by.items()))}


def _usd(x: float) -> str:
    return f"${x:,.2f}"


def _turns(c: dict) -> str:
    if c.get("model_turns") is not None:
        cap = f" of {c['max_turns']}" if c.get("max_turns") else ""
        return f"{c['model_turns']}{cap} model turns"
    # Recorded before #28 counted model turns: the SDK's num_turns is the prompt plus one per tool result.
    return f"{c.get('num_turns', 'not recorded')} turns as the SDK counts them (prompt plus tool results)"


def _review(review: dict | None) -> str:
    if review is None:
        return "human review not logged (no --hours)"
    if not review["by_setting"]:
        return f"human review not logged (no arm={REVIEW_ARM}, phase={REVIEW_PHASE} rows in the hours log)"
    settings = ", ".join(f"{s} {h:g} h" for s, h in review["by_setting"].items())
    return f"human review {review['hours']:g} h ({settings})"


def disclosure(curation: dict | None, review: dict | None, config: dict) -> str | None:
    """The report's curation disclosure. None when neither arm F nor G ran."""
    if not set(CONTEXT_ARMS) & set(config.get("arms") or {}):
        return None
    if curation is None:
        return ("not recorded (report without --curation), so who curated the Agent Context, what it cost and how "
                "much of it a person reviewed isn't disclosed")
    c = curation
    who = "an agent" if c.get("curated_by") == "agent" else str(c.get("curated_by") or "not recorded")
    stop = "" if c.get("stop") in (None, "success") else f", stopped at {c['stop']}"
    est = " estimated" if c["aws_context_estimated"] else ""
    pending = (f" ({', '.join(f'{n} {s}' for s, n in c['not_published'].items())} not published)"
               if c["not_published"] else "")
    line = (f"Agent Context curated by {who} ({c.get('model') or 'model not recorded'}, {_turns(c)}, "
            f"{c.get('tool_calls', 'not recorded')} tool calls{stop}, {_usd(c['model_cost_usd'])} model + "
            f"{_usd(c['aws_context_cost_usd'])} AWS Context ({c['aws_context_agent_units']:.1f}{est} agent-units), "
            f"{c['edits_applied']} edits applied in {c['change_sets']} change sets{pending}, from "
            f"{c['documents_read']} documents); {_review(review)}")
    state, run_state = c.get("context_state"), config.get("context_state") or {}
    if state and state.get("state_sha256"):
        line += f"; curated state sha256 {state['state_sha256'][:12]} (recorded {state.get('recorded_at')})"
        if not run_state:
            line += ", not checked by this run (no --context-state)"
        elif run_state.get("state_sha256") == state["state_sha256"]:
            line += ", the state this run checked"
        else:
            line += (f", NOT the state this run checked ({str(run_state.get('state_sha256'))[:12]}), so the "
                     f"record may describe a different curation")
    return line
