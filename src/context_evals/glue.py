# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Arm B's catalog from the Glue Data Catalog: `--catalog glue:<database>`.

It has the same methods and returns the same shapes as `knowledge.FileCatalog`, so arm B's tools don't change:
`list_tables` gives each table's description and `describe_table` its columns' types and comments (partition
keys last). Glue has no glossary, so `list_tables` has none.

The database is read once, on first use, with `GetTables` (read-only). Every tool call is still counted per run
as the Glue call it stands for, as the file catalog's are. A snapshot also means one run never sees the catalog
change under it, and its hash in the run config makes a resume against a changed catalog fail.
"""

from __future__ import annotations

import hashlib
import json
import threading


class GlueCatalog:
    LIST_API = "glue:GetTables"
    DESCRIBE_API = "glue:GetTable"

    def __init__(self, client, database: str) -> None:
        self.client, self.database = client, database
        self._tables: dict[str, dict] | None = None
        self._lock = threading.Lock()  # read once, though `run --concurrency` cells may ask at once (Q173)

    @property
    def tables(self) -> dict[str, dict]:
        """{name: {"description": ..., "columns": {name: {"type": ..., "description": ...}}}}, the
        catalog.json shape."""
        with self._lock:
            return self._read()

    def _read(self) -> dict[str, dict]:
        if self._tables is None:
            tables: dict[str, dict] = {}
            for page in self.client.get_paginator("get_tables").paginate(DatabaseName=self.database):
                for t in page["TableList"]:
                    cols = [*(t.get("StorageDescriptor") or {}).get("Columns", []), *t.get("PartitionKeys", [])]
                    tables[t["Name"]] = {
                        "description": t.get("Description", ""),
                        "columns": {c["Name"]: {"type": c.get("Type", ""), "description": c.get("Comment", "")}
                                    for c in cols},
                    }
            if not tables:
                raise SystemExit(f"--catalog glue:{self.database}: no tables in the Glue database")
            self._tables = dict(sorted(tables.items()))
        return self._tables

    def describe(self) -> dict:
        canonical = json.dumps(self.tables, sort_keys=True, separators=(",", ":"))
        return {"glue_database": self.database, "tables": len(self.tables),
                "glossary_terms": 0, "sha256": hashlib.sha256(canonical.encode()).hexdigest()}

    def list_tables(self) -> dict:
        return {"tables": {n: t["description"] for n, t in self.tables.items()}}

    def describe_table(self, name: str) -> dict | None:
        t = self.tables.get(name)
        if t is None:
            return None
        return {"table": name, "description": t["description"], "columns": t["columns"]}
