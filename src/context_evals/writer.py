# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The question writer: turns one logged query into the natural-language question it answers.

What it may see (ADR 0003): the SQL, any real phrasing found near it (ticket
text, chat, dashboard titles), and, when there's no such phrasing, the data
catalog's entries for the tables the query reads. Never AWS Context. Each
question records which of those inputs the writer used.

What a question may say: no table or column names, and no relative dates.
`check` rejects a question that breaks either rule; the builder then replaces
it with the next candidate in its group.
"""

from __future__ import annotations

import datetime as dt
import re
from typing import Iterable

import sqlglot
from sqlglot import exp

from context_evals.knowledge import FileCatalog


WRITER_MODEL = "sonnet"

QUESTION_SCHEMA = {
    "type": "object",
    "properties": {"question": {"type": "string"}},
    "required": ["question"],
    "additionalProperties": False,
}

WRITER_PROMPT = """A user ran the SQL query below against their company's data warehouse on {as_of}.
Write the natural-language question the user was trying to answer, as they would ask a data analyst.

- Don't mention table or column names, SQL or the query itself. Say what the data means in plain words.
- Write every date as an absolute date. Never write a relative date such as "last month", "this year",
  "the past 30 days" or "today": the question must mean the same thing whenever it is asked.
- Ask for exactly what the query returns, no more and no less.
- State the business intent of the query as the person who ran it would ask it: what they wanted to know,
  for which period, branch, region or customer type. Don't describe the filters, joins, exclusions, code
  values, conversion rates or date cut-offs the SQL uses to implement company policy (for example which
  branches, customers, accounts or invoices it leaves out, which status codes it counts, how it converts
  currency, how it credits revenue, caps amounts or decides when something is overdue). Someone who knows
  the business should be able to ask the question without knowing how the warehouse encodes its rules.
  If the nearby text names a metric (such as rental revenue or active customers), use the metric's name,
  not its definition.

<sql>
{sql}
</sql>
{context}"""


def prompt(sql: str, when: dt.datetime, nearby_text: str = "", catalog_text: str = "") -> tuple[str, list[str]]:
    """The writer's prompt and the inputs it used, in the order they're recorded on the question."""
    inputs, context = ["sql"], ""
    if nearby_text:
        inputs.append("nearby_text")
        context += ("\nText found near the query (a ticket, chat message or dashboard title):\n"
                    f"<text>\n{nearby_text}\n</text>\n")
    if catalog_text:
        inputs.append("catalog")
        context += f"\nThe data catalog's descriptions of the tables the query reads:\n<catalog>\n{catalog_text}</catalog>\n"
    return WRITER_PROMPT.format(as_of=when.date().isoformat(), sql=sql, context=context), inputs


def catalog_excerpt(catalog: FileCatalog | None, tables: Iterable[str]) -> str:
    """The catalog's descriptions of the given tables and their columns, as text; empty if none.

    `catalog` is arm B's knowledge source (`knowledge.FileCatalog`), so the writer and arm B read the same
    catalog. Table names match case-insensitively."""
    if catalog is None:
        return ""
    by_name = {n.lower(): (n, t) for n, t in catalog.tables.items()}
    lines = []
    for table in sorted({t.lower() for t in tables}):
        if table not in by_name:
            continue
        name, entry = by_name[table]
        lines.append(f"- {name}: {entry.get('description') or ''}".rstrip())
        for col, c in (entry.get("columns") or {}).items():
            desc = c.get("description") if isinstance(c, dict) else c
            if desc:
                lines.append(f"  - {col}: {desc}")
    return "".join(line + "\n" for line in lines)


def _identifier_like(name: str) -> bool:
    """A name nobody would say in a sentence: it has an underscore or a digit, or is camelCase.
    Plain-word names (orders, status, region) are ordinary language, so a question may use them."""
    return bool(re.search(r"[_\d]", name) or re.search(r"[a-z][A-Z]", name))


def sql_names(sql: str, dialect: str | None = None) -> tuple[set[str], set[str]]:
    """(table names, other names: columns and aliases) that appear in the query."""
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except sqlglot.errors.ParseError:
        return set(), set()
    tables = {t.name for t in tree.find_all(exp.Table)}
    others = {c.name for c in tree.find_all(exp.Column)} | {a.alias for a in tree.find_all(exp.Alias)}
    return tables, {n for n in others if n}


def named_identifier(text: str, tables: Iterable[str], names: Iterable[str]) -> str | None:
    """The first table or column name the question uses, or None.

    Rejects identifier-like names (see `_identifier_like`) as whole words, case-insensitively, and any
    `table.column` reference."""
    tables = set(tables)
    for t in sorted(tables, key=str.lower):
        m = re.search(rf"(?<![\w.]){re.escape(t)}\.\w+", text, re.IGNORECASE)
        if m:
            return m.group(0).lower()
    for n in sorted({*tables, *names}, key=str.lower):
        if _identifier_like(n) and re.search(rf"(?<![\w.]){re.escape(n)}(?![\w])", text, re.IGNORECASE):
            return n.lower()
    return None


_UNIT = r"(?:day|week|month|quarter|year|fiscal year|fiscal quarter|fiscal period|period)s?"
_NUM = r"(?:\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|twelve|few|couple of)"
RELATIVE_DATE = re.compile("|".join([
    r"\b(?:today|tonight|yesterday|tomorrow)(?:'s)?\b",
    rf"\b(?:this|last|next|past|previous|prior|coming|current) {_UNIT}\b",
    rf"\b(?:last|next|past|previous|prior|coming) {_NUM} {_UNIT}\b",
    rf"\b{_NUM} {_UNIT} ago\b",
    r"\b(?:year|month|quarter|week)[- ]to[- ]date\b",
    r"\b(?:ytd|mtd|qtd|wtd)\b",
    r"\bso far this\b",
    r"\b(?:right )?now\b",
]), re.IGNORECASE)


def relative_date(text: str) -> str | None:
    """The first relative date phrase in a question ("last month", "past 30 days"), or None. Phrases
    relative to the data ("most recent order") aren't dates relative to today, so they're fine."""
    m = RELATIVE_DATE.search(text)
    return m.group(0).lower() if m else None


def check(text: str, tables: Iterable[str], names: Iterable[str]) -> str | None:
    """Why a written question is rejected, or None if it's fine."""
    name = named_identifier(text, tables, names)
    if name:
        return f"question names a table or column: {name}"
    phrase = relative_date(text)
    if phrase:
        return f"question has a relative date: {phrase}"
    return None


# Functions that read the clock, by sqlglot node, and by name for those sqlglot leaves anonymous.
_TODAY = tuple(getattr(exp, n) for n in ("CurrentDate",) if hasattr(exp, n))
_NOW = tuple(getattr(exp, n) for n in ("CurrentTimestamp", "CurrentDatetime", "CurrentTime",
                                        "CurrentTimestampLTZ") if hasattr(exp, n))
_NOW_NAMES = {"now", "get_current_timestamp", "transaction_timestamp", "statement_timestamp", "getdate",
              "sysdate", "localtimestamp", "current_localtimestamp"}


def as_of(timestamp: str | None, build_date: dt.date) -> dt.datetime:
    """When the user ran the query, in UTC; the build date when the log doesn't say."""
    if not timestamp:
        return dt.datetime.combine(build_date, dt.time())
    t = dt.datetime.fromisoformat(timestamp)
    return t.astimezone(dt.timezone.utc).replace(tzinfo=None) if t.tzinfo else t


def pin_clock(sql: str, when: dt.datetime, dialect: str | None = None) -> str:
    """The query with every read of the clock (CURRENT_DATE, now(), ...) replaced by `when`, so gold is
    what the user saw, not what the query returns on the day the set is built. Unchanged if it has none."""
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except sqlglot.errors.ParseError:
        return sql
    changed = False

    def pin(node: exp.Expression) -> exp.Expression:
        nonlocal changed
        if isinstance(node, _TODAY):
            changed = True
            return exp.cast(exp.Literal.string(when.date().isoformat()), exp.DataType.Type.DATE)
        if isinstance(node, _NOW) or (isinstance(node, exp.Anonymous) and node.name.lower() in _NOW_NAMES):
            changed = True
            return exp.cast(exp.Literal.string(when.isoformat(sep=" ")), exp.DataType.Type.TIMESTAMP)
        return node

    pinned = tree.transform(pin)
    return pinned.sql(dialect=dialect) if changed else sql
