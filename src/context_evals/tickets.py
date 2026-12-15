# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Tickets and chat: the second question source (eval-design §2), for text questions and mined negatives.

The import format is JSONL, one record per ticket or chat thread:

    {"id": "TKT-2207",                  # optional; the request's hash when absent
     "channel": "ticket",               # "ticket" or "chat"
     "timestamp": "2026-03-04T10:00:00Z",  # optional; when it was asked (the build date when absent)
     "user": "jdoe",                    # optional; who asked (counts toward traffic share, never copied)
     "request": "...",                  # what the requester asked, in their words
     "reply": "...",                    # the data team's reply (the thread after the request)
     "resolution": "answered",          # "answered", "declined" or "clarification_requested"
     "source": "jira-export"}           # optional source tag

`resolution` is what the data team did, and it decides what the record becomes:

- `answered`: a text question. The writer turns the request into a standalone question and the reply into
  a reference answer plus atomic assertions, the gold the text-answer judge grades against (`judge`).
- `declined`: a mined negative that expects a decline (the data can't answer it).
- `clarification_requested`: a mined negative that expects a request for clarification.

Records with SQL belong in the query log instead, with the ticket text as `nearby_text`.

What the writer sees: the request, the date it was asked and, for an answered record only, the reply. A
negative's reply isn't shown, so the clarification the data team got can't leak into the question and
resolve its ambiguity. Never AWS Context, the catalog or documents (ADR 0003).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path

from context_evals import writer
from context_evals.files import read_jsonl, refuse_rule_probes
from context_evals.grouping import GROUPS, Grouping, from_capabilities
from context_evals.llm import LLM, Completion, sha256

CHANNELS = ("ticket", "chat")
# The data team's resolution, and the expected behavior it gives the question (grading.EXPECTED_BEHAVIORS).
RESOLUTIONS = {"answered": "answer", "declined": "decline", "clarification_requested": "clarify"}
# The primary group a mined negative always gets, by expected behavior.
NEGATIVE_GROUP = {"decline": "unanswerable", "clarify": "ambiguous"}


class TicketFormatError(ValueError):
    """A ticket or chat record isn't in the import format."""


@dataclass(frozen=True)
class Ticket:
    id: str
    channel: str
    request: str
    reply: str
    resolution: str
    timestamp: str | None
    user: str | None
    source: str | None

    @property
    def expected_behavior(self) -> str:
        return RESOLUTIONS[self.resolution]


def parse(record: dict, line: int) -> Ticket:
    """One record in the import format, or TicketFormatError naming the line and what's wrong."""
    def bad(why: str) -> TicketFormatError:
        return TicketFormatError(f"ticket record on line {line}: {why}")

    if not isinstance(record, dict):
        raise bad("not a JSON object")
    for field in ("channel", "request", "resolution"):
        if not isinstance(record.get(field), str) or not record[field].strip():
            raise bad(f"missing {field!r}")
    if record["channel"] not in CHANNELS:
        raise bad(f"channel {record['channel']!r} isn't one of {', '.join(CHANNELS)}")
    if record["resolution"] not in RESOLUTIONS:
        raise bad(f"resolution {record['resolution']!r} isn't one of {', '.join(RESOLUTIONS)}")
    reply = record.get("reply") or ""
    if record["resolution"] == "answered" and not reply.strip():
        raise bad("an answered record needs the data team's 'reply'")
    request = record["request"].strip()
    return Ticket(id=str(record.get("id") or sha256(request)[:12]), channel=record["channel"], request=request,
                  reply=reply.strip(), resolution=record["resolution"], timestamp=record.get("timestamp"),
                  user=record.get("user"), source=record.get("source"))


def read(path: Path) -> list[Ticket]:
    tickets = [parse(r, i) for i, r in enumerate(refuse_rule_probes(read_jsonl(path), path), 1)]
    seen: set[str] = set()
    for t in tickets:
        if t.id in seen:
            raise TicketFormatError(f"ticket id {t.id!r} appears twice in {path}")
        seen.add(t.id)
    return tickets


TEXT_SCHEMA = {
    "type": "object",
    "properties": {
        "usable": {"type": "boolean"},
        "question": {"type": "string"},
        "reference_answer": {"type": "string"},
        "assertions": {"type": "array", "items": {"type": "string"}},
        "capabilities": {"type": "array", "items": {"type": "string", "enum": list(GROUPS)}},
        "reason": {"type": "string"},
    },
    "required": ["usable", "question", "reference_answer", "assertions", "capabilities", "reason"],
    "additionalProperties": False,
}

NEGATIVE_SCHEMA = {
    "type": "object",
    "properties": {
        "usable": {"type": "boolean"},
        "question": {"type": "string"},
        "capabilities": {"type": "array", "items": {"type": "string", "enum": list(GROUPS)}},
        "reason": {"type": "string"},
    },
    "required": ["usable", "question", "capabilities", "reason"],
    "additionalProperties": False,
}

_CAPABILITIES = """- single-table: a lookup, filter or aggregate over one table
- join: combining two or more tables
- governed-metric: a business metric with an official definition (revenue, utilization, churn, ...)
- business-rule: a company-specific rule or policy that decides which rows count or how
- documents: facts found only in documents, not in the data
- sql-plus-documents: combining data with facts from documents"""

_QUESTION_RULES = """- Keep the requester's meaning. Drop greetings, names of people, and references to earlier messages.
- Don't mention table or column names or SQL. Say what the data means in plain words.
- Write every date as an absolute date. Never write a relative date such as "last month", "this year",
  "the past 30 days" or "today": the question must mean the same thing whenever it is asked."""

TEXT_PROMPT = """A {channel} below asked a company's data team a question on {as_of}, and the data team answered it.
Turn it into one eval question, with the gold an answer is graded against.

- usable: false if the request isn't a question about the company's data, metrics, rules or documents
  (an access request, a bug report, a request to build something), or the reply doesn't answer it.
- question: the question as the requester would ask it, standing on its own.
{rules}
- reference_answer: the data team's answer in one or two sentences, taken from the reply only.
- assertions: the facts a correct answer must state, from the reply only. Each assertion is one fact that
  is true or false on its own, so a grader can check it alone. Don't split one fact across assertions, and
  don't add facts the reply doesn't state.
- capabilities: every capability an analyst would need to answer the question:
{capabilities}
- reason: one sentence on why the record is or isn't usable.

<request>
{request}
</request>

<reply>
{reply}
</reply>"""

NEGATIVE_PROMPT = """A {channel} below asked a company's data team a question on {as_of}. The data team {resolved}.
Turn the request into one eval question.

- usable: false if the request isn't a question about the company's data, metrics, rules or documents
  (an access request, a bug report, a request to build something).
- question: the question as the requester asked it, standing on its own. Keep whatever made it {why}:
  don't add a detail that would resolve it, and don't guess what the requester meant.
{rules}
- capabilities: every capability an analyst would need to answer it if it could be answered:
{capabilities}
- reason: one sentence on why the record is or isn't usable.

<request>
{request}
</request>"""

_RESOLVED = {"decline": ("declined it: the data can't answer it", "unanswerable"),
             "clarify": ("asked the requester to clarify what they meant", "ambiguous")}


def prompt(t: Ticket, when: dt.datetime) -> tuple[str, dict, list[str]]:
    """The writer's prompt, its output schema and the inputs it used."""
    common = {"channel": t.channel, "as_of": when.date().isoformat(), "rules": _QUESTION_RULES,
              "capabilities": _CAPABILITIES, "request": t.request}
    if t.expected_behavior == "answer":
        return TEXT_PROMPT.format(reply=t.reply, **common), TEXT_SCHEMA, ["request", "reply"]
    resolved, why = _RESOLVED[t.expected_behavior]
    return NEGATIVE_PROMPT.format(resolved=resolved, why=why, **common), NEGATIVE_SCHEMA, ["request"]


@dataclass
class Written:
    ticket: Ticket
    when: dt.datetime
    completion: Completion
    inputs: list[str]

    @property
    def output(self) -> dict:
        return self.completion.output

    @property
    def usable(self) -> bool:
        return bool(self.output.get("usable")) and bool((self.output.get("question") or "").strip())

    @property
    def text(self) -> str:
        return (self.output.get("question") or "").strip()

    def grouping(self) -> Grouping:
        """A mined negative's primary group is fixed by its resolution, and what else it needs becomes its
        secondary tags. An answered record was answered, so it's never unanswerable or ambiguous."""
        caps = [c for c in self.output.get("capabilities") or [] if c not in NEGATIVE_GROUP.values()]
        g = from_capabilities(caps)
        neg = NEGATIVE_GROUP.get(self.ticket.expected_behavior)
        if neg is None:
            return g
        return Grouping(neg, tuple(c for c in (g.primary, *g.secondary) if c))

    def gold(self) -> dict | None:
        if self.ticket.expected_behavior != "answer":
            return None  # graded on answer status alone
        return {"kind": "text", "reference_answer": (self.output.get("reference_answer") or "").strip(),
                "assertions": [a.strip() for a in self.output.get("assertions") or [] if isinstance(a, str)]}


def write(t: Ticket, llm: LLM, model: str, build_date: dt.date) -> Written:
    """One writer call per record, keyed for replay on the record's id."""
    when = writer.as_of(t.timestamp, build_date)
    text, schema, inputs = prompt(t, when)
    done = llm.complete(purpose="write_text_question", subject=f"{t.channel}:{t.id}", prompt=text, schema=schema,
                        model=model)
    return Written(t, when, done, inputs)


def assertions_check(gold: dict) -> str | None:
    """Why text gold can't be judged, or None: it needs a reference answer and at least one assertion, every
    assertion non-empty and none repeated."""
    assertions = gold["assertions"]
    if not gold["reference_answer"]:
        return "no reference answer"
    if not assertions:
        return "no assertions"
    if any(not a for a in assertions):
        return "an assertion is empty"
    if len({a.lower() for a in assertions}) != len(assertions):
        return "an assertion is repeated"
    return None
