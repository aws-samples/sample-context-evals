# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Freezing gold for a SQL question.

For a query whose outermost clause is ORDER BY ... LIMIT n, the rows tied with
the last row at the LIMIT boundary are an arbitrary pick. So gold also freezes
the tie-extended set: the rows ahead of the tie group (`required`) and every row
in the tie group (`tied`). Any answer made of all required rows plus enough
tied rows to reach n is correct.

Ties are found only when every ORDER BY key is an output column (by name, alias
or ordinal). Otherwise the gold has no tie extension and the build log says so.
"""

from __future__ import annotations

import sqlglot
from sqlglot import exp

from context_evals.backends import SqlEngine

DIALECTS = {"duckdb": "duckdb", "athena": "athena", "ExecuteSql": "postgres"}


def _limit_and_keys(sql: str, dialect: str | None) -> tuple[int, list[str | int], str] | str | None:
    """(n, order keys as output names or 0-based ordinals, SQL without the LIMIT); None if there's no
    ORDER BY ... LIMIT; or a reason why ties can't be checked."""
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except sqlglot.errors.ParseError:
        return "ties not checked: couldn't parse the query" if "LIMIT" in sql.upper() else None
    limit, order = tree.args.get("limit"), tree.args.get("order")
    if not isinstance(limit, exp.Limit) or order is None:
        return None
    if tree.args.get("offset"):
        return "ties not checked: the query has an OFFSET"
    n_expr = limit.expression
    if not isinstance(n_expr, exp.Literal) or not n_expr.is_int:
        return "ties not checked: LIMIT isn't an integer literal"
    keys: list[str | int] = []
    for o in order.expressions:
        e = o.this
        if isinstance(e, exp.Literal) and e.is_int:
            keys.append(int(e.this) - 1)
        elif isinstance(e, exp.Column) and not e.table:  # a qualified column may not be the output column
            keys.append(e.name)
        else:
            return "ties not checked: an ORDER BY key isn't an output column"
    unlimited = tree.copy()
    unlimited.set("limit", None)
    return int(n_expr.this), keys, unlimited.sql(dialect=dialect)


def freeze(sql: str, engine: SqlEngine) -> tuple[dict, str | None]:
    """Return (gold, note). Raises SqlError if the gold query fails."""
    result = engine.execute(sql)
    gold: dict = {"kind": "sql", "sql": sql, "result": result.to_json()}
    parsed = _limit_and_keys(sql, DIALECTS.get(engine.name))
    if parsed is None or isinstance(parsed, str):
        return gold, parsed
    n, keys, unlimited_sql = parsed
    full = engine.execute(unlimited_sql)
    try:
        idx = [k if isinstance(k, int) else full.columns.index(k) for k in keys]
    except ValueError:
        return gold, "ties not checked: an ORDER BY key isn't an output column"
    if any(i >= len(full.columns) for i in idx):
        return gold, "ties not checked: an ORDER BY ordinal is out of range"
    if len(full.rows) <= n or n == 0:
        return gold, None

    def key(row: list) -> tuple:
        return tuple(row[i] for i in idx)

    boundary = key(full.rows[n - 1])
    group = [i for i, r in enumerate(full.rows) if key(r) == boundary]
    if group[-1] == n - 1:
        return gold, None  # nothing tied beyond the boundary
    gold["ties"] = {
        "limit": n,
        "required": full.rows[: group[0]],
        "tied": [full.rows[i] for i in group],
    }
    return gold, f"LIMIT {n} boundary has {len(group)} tied rows"
