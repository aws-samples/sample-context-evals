# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Athena as the SQL engine every arm shares: `--sql athena:<workgroup>/<database>`.

Read-only like the DuckDB engine: anything but one SELECT or WITH query is refused before it reaches Athena.
Each query runs in the given workgroup (which sets the results location and engine version) with the database
as its default, is polled until it finishes or times out (a timed-out query is stopped), and its results are
read page by page. The query ID and bytes scanned come back on the result set, so runs can record them.

Athena has time travel on Iceberg tables (#22): `snapshot()` reads each Iceberg table's current snapshot id from
its `$history` metadata table, in one read-only query, and `snapshots.PinnedEngine` pins queries to it with
`FOR VERSION AS OF`.
"""

from __future__ import annotations

import datetime as dt
import threading
import time
from typing import Any, Callable

from context_evals.backends import ResultSet, SqlError
from context_evals.querylog import statement_kind

CATALOG = "AwsDataCatalog"
PAGE_SIZE = 1000  # GetQueryResults' maximum
DEFAULT_TIMEOUT_S = 120.0
DEFAULT_MAX_ROWS = 10_000
POLL_START_S, POLL_MAX_S = 0.25, 2.0

_INTS = {"tinyint", "smallint", "integer", "int", "bigint"}
_FLOATS = {"double", "float", "real", "decimal"}


def _value(text: str | None, type_: str) -> Any:
    """An Athena result cell (always a string, or absent for NULL) as the JSON value DuckDB would give."""
    if text is None:
        return None
    t = type_.lower().split("(")[0].strip()
    if t in _INTS:
        return int(text)
    if t in _FLOATS:
        return float(text)
    if t == "boolean":
        return text == "true"
    if t.startswith("timestamp"):
        # Athena prints "2025-01-31 08:00:00.000"; DuckDB's engine gives the ISO form.
        try:
            return dt.datetime.fromisoformat(text.replace(" UTC", "")).isoformat()
        except ValueError:
            return text
    return text


class AthenaEngine:
    """Read-only Athena. `client` is a boto3 Athena client made from the user's profile and Region."""

    name = "athena"
    time_travel = "athena"  # the sqlglot dialect snapshots.pin_sql rewrites in (#22)
    dialect_notes = ("Amazon Athena (Trino) SQL. One SELECT or WITH statement, no trailing semicolon. "
                     "Double-quote identifiers that need quoting; dates are DATE '2025-01-31'.")

    def __init__(self, client, workgroup: str, database: str, *, timeout_s: float = DEFAULT_TIMEOUT_S,
                 max_rows: int = DEFAULT_MAX_ROWS, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.client, self.workgroup, self.database = client, workgroup, database
        self.timeout_s, self.max_rows = timeout_s, max_rows
        self._sleep, self._clock = sleep, clock
        self._schema: dict[str, list[str]] | None = None
        self._iceberg: set[str] = set()
        # The schema is read once, lazily; `run --concurrency` cells may ask for it at once (Q173). The boto3
        # client is thread-safe and each query's state is local to execute(), so nothing else is shared.
        self._lock = threading.Lock()

    def describe(self) -> dict:
        """What the run config records, so a resume against another workgroup or database is refused."""
        return {"workgroup": self.workgroup, "database": self.database}

    def execute(self, sql: str) -> ResultSet:
        kind = statement_kind(sql, "athena")
        if kind != "query":
            raise SqlError(f"refused ({kind}): this engine is read-only and runs exactly one SELECT or WITH query")
        # BotoCoreError too (a dropped connection, a read timeout): under `run --concurrency` (Q173) they're likelier,
        # and they're this query's failure, which the agent sees as a tool error, not the whole run's.
        from botocore.exceptions import BotoCoreError, ClientError

        try:
            qid = self.client.start_query_execution(
                QueryString=sql, WorkGroup=self.workgroup,
                QueryExecutionContext={"Catalog": CATALOG, "Database": self.database})["QueryExecutionId"]
        except (ClientError, BotoCoreError) as e:
            raise SqlError(str(e)) from e
        try:
            execution = self._wait(qid)
            columns, rows = self._results(qid)
        except (ClientError, BotoCoreError) as e:
            raise SqlError(str(e), query_id=qid) from e
        return ResultSet(columns, rows, query_id=qid,
                         bytes_scanned=(execution.get("Statistics") or {}).get("DataScannedInBytes"))

    def _wait(self, qid: str) -> dict:
        deadline = self._clock() + self.timeout_s
        delay = POLL_START_S
        while True:
            execution = self.client.get_query_execution(QueryExecutionId=qid)["QueryExecution"]
            status = execution["Status"]
            if status["State"] == "SUCCEEDED":
                return execution
            if status["State"] in ("FAILED", "CANCELLED"):
                raise SqlError(f"{status['State']}: {status.get('StateChangeReason', '')}".strip(), query_id=qid)
            self._sleep(max(min(delay, deadline - self._clock()), 0.0))
            delay = min(delay * 2, POLL_MAX_S)
            if self._clock() >= deadline:
                # Stop our own query so it doesn't keep scanning (and billing) after the agent has moved on.
                self.client.stop_query_execution(QueryExecutionId=qid)
                raise SqlError(f"query timed out after {self.timeout_s:g}s and was stopped", query_id=qid)

    def _results(self, qid: str) -> tuple[list[str], list[list[Any]]]:
        columns: list[str] = []
        types: list[str] = []
        rows: list[list[Any]] = []
        kwargs: dict = {"QueryExecutionId": qid, "MaxResults": PAGE_SIZE}
        first = True
        while True:
            page = self.client.get_query_results(**kwargs)
            rs = page["ResultSet"]
            if first:
                info = rs["ResultSetMetadata"]["ColumnInfo"]
                columns, types = [c["Name"] for c in info], [c["Type"] for c in info]
            data = rs.get("Rows", [])
            if first and data:
                data = data[1:]  # a SELECT's first row is the header
            first = False
            for r in data:
                cells = [c.get("VarCharValue") for c in r.get("Data", [])]
                rows.append([_value(v, t) for v, t in zip(cells, types)])
            if len(rows) > self.max_rows:
                raise SqlError(f"the result has more than {self.max_rows} rows; aggregate or filter it",
                               query_id=qid)
            token = page.get("NextToken")
            if not token:
                return columns, rows
            kwargs["NextToken"] = token

    def schema(self) -> dict[str, list[str]]:
        """Table and column names for the floor prompt, from Athena's table metadata (no query, nothing scanned).
        Fetched once: every arm's prompt gets the same schema. The harness's call, not charged to any arm."""
        with self._lock:
            if self._schema is None:
                out: dict[str, list[str]] = {}
                kwargs: dict = {"CatalogName": CATALOG, "DatabaseName": self.database, "WorkGroup": self.workgroup}
                while True:
                    page = self.client.list_table_metadata(**kwargs)
                    for t in page.get("TableMetadataList", []):
                        out[t["Name"]] = [c["Name"] for c in [*t.get("Columns", []), *t.get("PartitionKeys", [])]]
                        if (t.get("Parameters") or {}).get("table_type", "").upper() == "ICEBERG":
                            self._iceberg.add(t["Name"])
                    if not page.get("NextToken"):
                        break
                    kwargs["NextToken"] = page["NextToken"]
                self._schema = dict(sorted(out.items()))
        return self._schema

    def snapshot(self) -> dict | None:
        """The data snapshot every table in the database is at now, for `build-set` to record (#22): each
        Iceberg table's current snapshot id, read from its `$history` metadata table in one query (the harness's
        call, read-only). Tables that aren't Iceberg, or have no snapshot, can't be pinned and are listed as
        `unpinned`. None when no table can be pinned."""
        from context_evals.snapshots import METHOD, reference_id

        schema = self.schema()
        iceberg = sorted(self._iceberg)
        tables: dict[str, int] = {}
        if iceberg:
            ident = lambda s: '"' + s.replace('"', '""') + '"'
            sql = " UNION ALL ".join(
                f"SELECT '{t.replace(chr(39), chr(39) * 2)}' AS table_name, "
                f"max_by(snapshot_id, made_current_at) AS snapshot_id "
                f"FROM {ident(self.database)}.{ident(t + '$history')} WHERE is_current_ancestor"
                for t in iceberg)
            for name, snapshot_id in self.execute(sql).rows:
                if snapshot_id is not None:
                    tables[name] = int(snapshot_id)
        if not tables:
            return None
        return {"id": reference_id(tables), "engine": self.name, "method": METHOD, "catalog": CATALOG,
                "database": self.database, "taken_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                "tables": dict(sorted(tables.items())), "unpinned": sorted(set(schema) - set(tables))}
