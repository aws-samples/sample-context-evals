# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Write generated rows as Parquet (byte-deterministic) and a DuckDB file.

Rows stream to one CSV per table in a temp directory as they're generated, so
the largest tables never sit in memory, and no extra dependency is needed to
get them into DuckDB fast. Tables built by SQL from the loaded ones (the
distractors and governed marts, `Derived`) are created next, in order. Parquet
is the canonical output: DuckDB writes it byte-identically for identical input
on one thread. The `.duckdb` file is a convenience for `--sql duckdb:`; its
bytes vary between runs, but its contents don't.

The catalog is read back from the DuckDB file's comments, so it can't drift
from what the warehouse says.
"""

from __future__ import annotations

import csv
import datetime as dt
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from context_evals.synthetic.schema import Table


@dataclass(frozen=True)
class Derived:
    """A table built by one SELECT over tables already in the warehouse (physical names)."""

    name: str
    comment: str
    sql: str
    column_comments: dict[str, str] = field(default_factory=dict)
    tags: tuple[str, ...] = ()


def _cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return f"{v:.2f}"
    if isinstance(v, dt.datetime):
        return v.isoformat(sep=" ")
    if isinstance(v, dt.date):
        return v.isoformat()
    return str(v)


def _sql_str(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


class TableSink:
    """Collects rows per table; `close()` writes Parquet, the DuckDB file and reads back the catalog.

    `tables` maps the key callers add rows under (the clean name, for the core) to the table spec
    with its physical name and comments.
    """

    def __init__(self, out_dir: Path, tables: dict[str, Table]) -> None:
        self.out_dir = out_dir
        self.tables = dict(tables)
        self._tmp = tempfile.TemporaryDirectory(prefix="tallgrass-csv-")
        self._files = {}
        self._writers = {}
        self.counts = {k: 0 for k in self.tables}
        self.catalog: dict = {}
        for k in self.tables:
            f = (Path(self._tmp.name) / f"{k}.csv").open("w", newline="")
            self._files[k] = f
            self._writers[k] = csv.writer(f, lineterminator="\n")

    def add(self, table: str, row: tuple) -> None:
        width = len(self.tables[table].columns)
        if len(row) != width:
            raise ValueError(f"{table}: row has {len(row)} values, expected {width}: {row!r}")
        self._writers[table].writerow([_cell(v) for v in row])
        self.counts[table] += 1

    def add_all(self, table: str, rows) -> None:
        for r in rows:
            self.add(table, r)

    def close(self, derived: list[Derived] = ()) -> dict[str, int]:
        """Write everything. Returns row counts by physical table name."""
        import duckdb

        for f in self._files.values():
            f.close()
        tables_dir = self.out_dir / "tables"
        tables_dir.mkdir(parents=True, exist_ok=True)
        db_path = self.out_dir / "tallgrass.duckdb"
        db_path.unlink(missing_ok=True)
        tags: dict[str, tuple[str, ...]] = {}
        try:
            with duckdb.connect(str(db_path)) as con:
                con.execute("SET threads = 1")
                for k, t in self.tables.items():
                    _load(con, t, Path(self._tmp.name) / f"{k}.csv")
                for d in derived:
                    _derive(con, d)
                    tags[d.name] = d.tags
                counts = {}
                for (name,) in con.execute("SELECT table_name FROM duckdb_tables() ORDER BY 1").fetchall():
                    pq = tables_dir / f"{name}.parquet"
                    con.execute(f"COPY {name} TO {_sql_str(str(pq))} (FORMAT parquet, COMPRESSION zstd)")
                    counts[name] = con.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
                self.catalog = _read_catalog(con, tags)
        finally:
            self._tmp.cleanup()
        return counts


def _load(con, table: Table, csv_path: Path) -> None:
    cols = ", ".join(f"{c.name} {c.type}" for c in table.columns)
    con.execute(f"CREATE TABLE {table.name} ({cols})")
    if csv_path.stat().st_size:
        types = "{" + ", ".join(f"{_sql_str(c.name)}: {_sql_str(c.type)}" for c in table.columns) + "}"
        # Rows are stored in key order, whatever order the simulation emitted them in.
        con.execute(
            f"INSERT INTO {table.name} SELECT * FROM read_csv({_sql_str(str(csv_path))}, header = false, "
            f"delim = ',', columns = {types}, nullstr = '', quote = '\"', escape = '\"', auto_detect = false) "
            f"ORDER BY {table.columns[0].name}"
        )
    if table.comment:
        con.execute(f"COMMENT ON TABLE {table.name} IS {_sql_str(table.comment)}")
    for c in table.columns:
        if c.comment:
            con.execute(f"COMMENT ON COLUMN {table.name}.{c.name} IS {_sql_str(c.comment)}")


def _derive(con, d: Derived) -> None:
    # ORDER BY ALL fixes the row order, so the Parquet bytes don't depend on the plan.
    con.execute(f"CREATE TABLE {d.name} AS SELECT * FROM ({d.sql}) ORDER BY ALL")
    if d.comment:
        con.execute(f"COMMENT ON TABLE {d.name} IS {_sql_str(d.comment)}")
    for col, text in d.column_comments.items():
        con.execute(f"COMMENT ON COLUMN {d.name}.{col} IS {_sql_str(text)}")


def _read_catalog(con, tags: dict[str, tuple[str, ...]]) -> dict:
    """The data catalog, as Glue would hold it: table and column descriptions, and tags where set."""
    out: dict = {}
    for name, comment in con.execute("SELECT table_name, comment FROM duckdb_tables() ORDER BY 1").fetchall():
        out[name] = {"description": comment or "", "columns": {}}
        if tags.get(name):
            out[name]["tags"] = list(tags[name])
    for name, col, typ, comment in con.execute(
            "SELECT table_name, column_name, data_type, comment FROM duckdb_columns() WHERE NOT internal "
            "ORDER BY table_name, column_index").fetchall():
        out[name]["columns"][col] = {"type": typ, "description": comment or ""}
    return {"database": "tallgrass", "tables": out}
