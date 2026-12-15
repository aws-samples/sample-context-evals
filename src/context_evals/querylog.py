# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Query-log demand: which logged queries are human questions, and how many people asked each.

Machine traffic is dropped before anything runs: DDL, DML, other non-query
statements, and queries from service roles. Service roles are recognized only
by the record's `user` field, matched case-insensitively against glob patterns
(configurable, `DEFAULT_SERVICE_ROLE_PATTERNS` by default).

The rest collapse by query fingerprint: the query with every literal replaced
by `?`, comments dropped, identifiers lowercased and formatting normalized, so
reruns count as one. Each fingerprint keeps its count of distinct users, which
is what traffic share is computed from. User names stay in memory only.
"""

from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatchcase

import sqlglot
from sqlglot import exp

DEFAULT_SERVICE_ROLE_PATTERNS = (
    "svc-*", "svc_*", "*-svc", "service-*", "*service-role*", "*serviceaccount*",
    "*etl*", "*airflow*", "*dbt*", "*-bot", "*dashboard*", "*scheduler*",
)

_DML = (exp.Insert, exp.Update, exp.Delete, exp.Merge)
_DDL = (exp.Create, exp.Drop, exp.Alter, exp.TruncateTable)


def statement_kind(sql: str, dialect: str | None = None) -> str:
    """`query` for a single read-only query; otherwise why it isn't one: `ddl`, `dml`,
    `other_statement` (SHOW, GRANT, SET, ...), `multi_statement` or `unparseable`."""
    try:
        statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    except sqlglot.errors.ParseError:
        return "unparseable"
    if len(statements) != 1:
        return "multi_statement" if statements else "unparseable"
    s = statements[0]
    if isinstance(s, _DML):
        return "dml"
    if isinstance(s, _DDL):
        return "ddl"
    if isinstance(s, exp.Query):
        return "query"
    return "other_statement"


def is_service_role(user: str | None, patterns: tuple[str, ...] | list[str]) -> bool:
    if not user:
        return False
    u = user.lower()
    return any(fnmatchcase(u, p.lower()) for p in patterns)


def drop_reason(record: dict, patterns: tuple[str, ...] | list[str], dialect: str | None = None) -> str | None:
    """Why a logged query is machine traffic, or None if it's a human query to keep."""
    if is_service_role(record.get("user"), patterns):
        return "service_role"
    kind = statement_kind(record["sql"], dialect)
    return None if kind == "query" else kind


def fingerprint(sql: str, dialect: str | None = None) -> str:
    """The query with literals stripped and formatting normalized. Raises ParseError if it won't parse."""
    tree = sqlglot.parse_one(sql, read=dialect)

    def strip(node: exp.Expression) -> exp.Expression:
        if isinstance(node.parent, (exp.Ordered, exp.Group)):
            return node  # ORDER BY 2 and GROUP BY 1 are ordinals, not values
        if isinstance(node, exp.Neg) and isinstance(node.this, (exp.Literal, exp.Placeholder)):
            return exp.Placeholder()
        if isinstance(node, exp.Literal):
            return exp.Placeholder()
        return node

    tree = tree.transform(strip)
    for in_ in tree.find_all(exp.In):
        values = in_.expressions
        if values and all(isinstance(v, exp.Placeholder) for v in values):
            in_.set("expressions", [exp.Placeholder()])
    return tree.sql(dialect=dialect, normalize=True, comments=False)


@dataclass(frozen=True)
class Candidate:
    """One query fingerprint from human traffic: a potential question.

    `sql`, `nearby_text`, `source` and `timestamp` come from one representative
    run: one with nearby text if there is one, then the latest.
    """

    fingerprint: str
    sql: str
    nearby_text: str
    source: str | None
    timestamp: str | None
    runs: int
    distinct_users: int


UNKNOWN_USER = "(unknown)"  # every run without a user counts as this one user


def collapse(records: list[dict], dialect: str | None = None) -> list[Candidate]:
    """Group human queries by fingerprint, ordered by fingerprint so log order doesn't matter."""
    by_fp: dict[str, list[dict]] = {}
    for r in records:
        by_fp.setdefault(fingerprint(r["sql"], dialect), []).append(r)
    out = []
    for fp in sorted(by_fp):
        runs = by_fp[fp]
        rep = max(runs, key=lambda r: (bool(r.get("nearby_text")), r.get("timestamp") or ""))
        out.append(Candidate(
            fingerprint=fp, sql=rep["sql"], nearby_text=rep.get("nearby_text") or "",
            source=rep.get("source"), timestamp=rep.get("timestamp"), runs=len(runs),
            distinct_users=len({r.get("user") or UNKNOWN_USER for r in runs}),
        ))
    return out
