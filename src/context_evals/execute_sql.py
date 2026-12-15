# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""AWS Context's `ExecuteSql` as the SQL engine every arm shares: `--sql execute-sql:<agent-context-id>/<database>`.

`ExecuteSql` is never an arm's own tool (that would vary the SQL tool between arms, ADR 0001). It is an
engine, like DuckDB or Athena, so when a run uses it, every arm's `run_sql` and the harness's rerun of the final
SQL go through it, and through the same quirk handling in `rewrite`:

- Unquoted identifiers are upper-cased by the engine, so every identifier is double-quoted, with unquoted ones
  lower-cased first (how Glue stores names, and how DuckDB and Athena resolve them).
- Tables must be referenced by their quoted Glue table ARN and listed in the request's `tables`, so each
  reference to a known table (bare, or qualified with the database) becomes its ARN, aliased to the name the
  agent wrote so qualified column references still resolve.

The agent writes plain table names in every arm; it never sees an ARN or an account ID. Read-only like the
other engines: anything but one SELECT or WITH query is refused before it reaches AWS Context.
"""

from __future__ import annotations

import threading
from typing import Any

from context_evals.athena import DEFAULT_MAX_ROWS, _value
from context_evals.backends import ResultSet, SqlError
from context_evals.querylog import statement_kind

API = "ExecuteSql"
DIALECT = "postgres"  # the engine reads a PostgreSQL dialect (prototype notes)
MAX_TABLES = 10  # ExecuteSql's limit on `tables`


def rewrite(sql: str, table_arns: dict[str, str], database: str) -> tuple[str, list[str]]:
    """The statement ExecuteSql needs and the ARNs of the tables it reads.

    `table_arns` maps each table name in `database` to its Glue table ARN. CTE names shadow table names, and a
    table qualified with another database is left alone (the engine will reject it). Raises SqlError if the
    query doesn't parse or reads no known table.
    """
    import sqlglot
    from sqlglot import exp
    from sqlglot.optimizer.normalize_identifiers import normalize_identifiers

    try:
        tree = sqlglot.parse_one(sql, read=DIALECT)
    except sqlglot.errors.ParseError as e:
        raise SqlError(f"could not parse the query: {str(e)[:500]}") from e
    tree = normalize_identifiers(tree, dialect=DIALECT)
    ctes = {c.alias_or_name for c in tree.find_all(exp.CTE)}
    used: list[str] = []
    for t in list(tree.find_all(exp.Table)):
        name, db = t.name, t.db
        if not name or (db and db != database) or (not db and name in ctes) or name not in table_arns:
            continue
        arn = table_arns[name]
        if arn not in used:
            used.append(arn)
        t.set("this", exp.to_identifier(arn, quoted=True))
        t.set("db", None)
        t.set("catalog", None)
        if not t.alias:
            t.set("alias", exp.TableAlias(this=exp.to_identifier(name)))
    if not used:
        raise SqlError("the query reads no known table; use the table names listed in the prompt")
    if len(used) > MAX_TABLES:
        raise SqlError(f"the query reads {len(used)} tables; ExecuteSql allows at most {MAX_TABLES}")
    return tree.sql(dialect=DIALECT, identify=True), used


def _cell(value: dict, type_name: str) -> Any:
    """An ExecuteSql value (a tagged union) as the JSON value the DuckDB engine gives."""
    if not value or value.get("nullValue"):
        return None
    for key in ("booleanValue", "longValue", "doubleValue"):
        if key in value:
            return value[key]
    if "stringValue" in value:
        return _value(value["stringValue"], type_name)
    if "jsonValue" in value:
        return value["jsonValue"]
    if "blobValue" in value:
        return bytes(value["blobValue"]).hex()
    return None


class ExecuteSqlEngine:
    """Read-only SQL through AWS Context's ExecuteSql on the Agent Context's Glue connection.

    `agent_context` is an `AgentContext` (agent_context.py), used only to find the Glue connection; `glue` is a
    boto3 Glue client for the schema in the floor prompt. Both lookups are the harness's calls, read once, and
    aren't charged to any arm.
    """

    name = API
    dialect_notes = ("PostgreSQL-style SQL. One SELECT or WITH statement, no trailing semicolon. Refer to tables "
                     "by the names listed above. Correlated subqueries in the SELECT list are not supported; use "
                     "joins or CTEs.")

    def __init__(self, agent_context, glue, database: str, *, max_rows: int = DEFAULT_MAX_ROWS) -> None:
        self.agent_context, self.glue, self.database = agent_context, glue, database
        self.max_rows = max_rows
        self._schema: dict[str, list[str]] | None = None
        self._target: dict | None = None
        # Both lookups are read once, lazily, though `run --concurrency` cells may ask at once (Q173). execute()
        # otherwise shares only the thread-safe boto3 client.
        self._lock = threading.Lock()

    def _connection(self) -> dict:
        with self._lock:
            return self._read_connection()

    def _read_connection(self) -> dict:
        if self._target is None:
            conn = self.agent_context.connection("GLUE_DATA_CATALOG")
            # arn:<partition>:context:<region>:<account>:connection/<id>
            _, partition, _, region, account, _ = conn["arn"].split(":", 5)
            self._target = {"arn": conn["arn"], "id": conn["id"], "partition": partition, "region": region,
                            "account": account}
        return self._target

    def table_arns(self) -> dict[str, str]:
        t = self._connection()
        return {name: f"arn:{t['partition']}:glue:{t['region']}:{t['account']}:table/{self.database}/{name}"
                for name in self.schema()}

    def describe(self) -> dict:
        """What the run config records, so a resume against another Agent Context or database is refused."""
        return {"agent_context_id": self.agent_context.agent_context_id, "database": self.database,
                "connection_id": self._connection()["id"]}

    def execute(self, sql: str) -> ResultSet:
        kind = statement_kind(sql, DIALECT)
        if kind != "query":
            raise SqlError(f"refused ({kind}): this engine is read-only and runs exactly one SELECT or WITH query")
        statement, tables = rewrite(sql, self.table_arns(), self.database)
        from botocore.exceptions import BotoCoreError, ClientError

        try:
            res = self.agent_context.client.execute_sql(
                agentContextId=self.agent_context.agent_context_id, connectionId=self._connection()["arn"],
                query={"sql": {"statement": statement, "tables": [{"glueTableArn": a} for a in tables]}})
        except (ClientError, BotoCoreError) as e:
            raise SqlError(str(e)) from e
        meta = res.get("columnMetadata", [])
        columns, types = [c["name"] for c in meta], [c.get("typeName") or c.get("type", "") for c in meta]
        rows = [[_cell(v, t) for v, t in zip(r.get("values", []), types)] for r in res.get("rows", [])]
        if len(rows) > self.max_rows:
            raise SqlError(f"the result has more than {self.max_rows} rows; aggregate or filter it")
        return ResultSet(columns, rows)

    def schema(self) -> dict[str, list[str]]:
        """Table and column names for the floor prompt, from Glue `GetTables` (partition keys last). Read once."""
        with self._lock:
            return self._read_schema()

    def _read_schema(self) -> dict[str, list[str]]:
        if self._schema is None:
            out: dict[str, list[str]] = {}
            for page in self.glue.get_paginator("get_tables").paginate(DatabaseName=self.database):
                for t in page["TableList"]:
                    cols = [*(t.get("StorageDescriptor") or {}).get("Columns", []), *t.get("PartitionKeys", [])]
                    out[t["Name"]] = [c["Name"] for c in cols]
            if not out:
                raise SystemExit(f"--sql execute-sql: no tables in the Glue database {self.database}")
            self._schema = dict(sorted(out.items()))
        return self._schema
