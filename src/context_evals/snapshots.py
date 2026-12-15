# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Data snapshots and gold drift (#22, eval-design section 2 "Time").

Gold is a frozen result, so the data it was frozen against matters. Two paths:

- **Pinned.** When the engine has time travel (Athena on Iceberg tables), `build-set` reads each table's
  current Iceberg snapshot id, read-only, and records the reference on every question (`snapshot`). Gold is
  frozen and checked through a `PinnedEngine` at that reference, and `run` gives every arm's `run_sql`, and the
  harness's rerun of the final SQL, the same pinned engine. Pinning is a rewrite in the shared SQL path, like
  ExecuteSql's (execute_sql.py): each reference to a pinned table gets `FOR VERSION AS OF <snapshot id>`. The
  agent writes plain table names and never sees, or needs to write, an AS OF clause; one it writes itself is
  refused, so no arm can read other data than the rest.
- **Not pinned.** DuckDB and ExecuteSql have no time travel, and a set may hold no snapshot. Then nothing is
  rewritten.

Either way `run` re-executes every SQL gold at the start and end of each invocation and records, per
question, whether the result still matches the frozen gold (`gold_drift.jsonl` in the run). Under a pin a
difference means the pin doesn't hold (a table outside the snapshot changed, or the gold isn't deterministic);
without one it means the data changed. The report flags drifted questions in its disclosures.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

from context_evals.backends import Backends, ResultSet, SqlEngine, SqlError

METHOD = "iceberg_version"  # FOR VERSION AS OF <snapshot id>, per table
DRIFT_FILE = "gold_drift.jsonl"
PHASES = ("start", "end")
STATUSES = ("same", "drifted", "failed")


def reference_id(tables: dict[str, int]) -> str:
    """A short id for a snapshot reference: a hash of its tables' snapshot ids."""
    return hashlib.sha256(json.dumps(tables, sort_keys=True).encode()).hexdigest()[:12]


def reference(engine: SqlEngine) -> dict | None:
    """The engine's current snapshot reference, or None when it has no time travel (DuckDB, ExecuteSql) or no
    table it can pin. Read-only."""
    take = getattr(engine, "snapshot", None)
    return take() if callable(take) else None


def why_not(engine: SqlEngine, ref: dict) -> str | None:
    """Why `engine` can't pin to `ref`, or None if it can."""
    if not getattr(engine, "time_travel", None):
        return f"the {engine.name} engine has no time travel"
    target = engine.describe() if hasattr(engine, "describe") else {}
    if ref.get("engine") != engine.name or ref.get("database") != target.get("database"):
        return (f"the snapshot is of {ref.get('engine')} database {ref.get('database')}, not this engine's "
                f"{engine.name} database {target.get('database')}")
    if ref.get("method") != METHOD:
        return f"unknown snapshot method {ref.get('method')!r}"
    return None


def pin_sql(sql: str, ref: dict, dialect: str) -> str:
    """`sql` with every reference to a pinned table at its snapshot (`FOR VERSION AS OF <id>`).

    A table is pinned when it's in `ref["tables"]`, referenced bare or qualified with the snapshot's database
    (and catalog), and not shadowed by a CTE. A query that isn't one read-only statement comes back unchanged, so
    the engine refuses it exactly as it would unpinned. Raises SqlError if the query has its own AS OF clause on
    a pinned table."""
    import sqlglot
    from sqlglot import exp

    from context_evals.querylog import statement_kind

    if statement_kind(sql, dialect) != "query":
        return sql
    tree = sqlglot.parse_one(sql, read=dialect)
    tables = {t.lower(): v for t, v in ref["tables"].items()}
    database, catalog = ref["database"].lower(), (ref.get("catalog") or "").lower()
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    changed = False
    for t in tree.find_all(exp.Table):
        name, db, cat = t.name.lower(), t.db.lower(), t.catalog.lower()
        if not name or name not in tables or (db and db != database) or (cat and cat != catalog) \
                or (not db and name in ctes):
            continue
        if t.args.get("version") is not None:
            raise SqlError("this engine pins every table to the eval set's data snapshot; remove the "
                           "FOR ... AS OF clause")
        t.set("version", exp.Version(this="VERSION", kind="AS OF", expression=exp.Literal.number(tables[name])))
        changed = True
    return tree.sql(dialect=dialect) if changed else sql


class PinnedEngine:
    """An engine whose every query reads the snapshot `ref`. Everything else (name, dialect notes, schema,
    describe) is the wrapped engine's, so prompts, call counts and prices don't change."""

    def __init__(self, engine: SqlEngine, ref: dict) -> None:
        self.engine, self.ref = engine, ref
        self.name, self.dialect_notes = engine.name, engine.dialect_notes

    def execute(self, sql: str) -> ResultSet:
        return self.engine.execute(pin_sql(sql, self.ref, self.engine.time_travel))

    def schema(self) -> dict[str, list[str]]:
        return self.engine.schema()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.engine, name)


def pinned(engine: SqlEngine, ref: dict | None) -> SqlEngine:
    """`engine` pinned to `ref`; `engine` itself when there's no reference. Raises SystemExit if the engine
    can't pin to it (callers that can fall back check `why_not` first)."""
    if ref is None:
        return engine
    reason = why_not(engine, ref)
    if reason:
        raise SystemExit(f"can't pin to data snapshot {ref.get('id')}: {reason}")
    return PinnedEngine(engine, ref)


class Pins:
    """How a run pins its questions: each question to its own snapshot reference, when the engine can.

    If the engine can't pin a reference (no time travel, or another database), the run falls back to the
    no-snapshot path for every question: an arm mustn't read pinned data on some questions and current data on
    others for a reason unrelated to the question."""

    def __init__(self, engine: SqlEngine, questions: list[dict]) -> None:
        self.base = engine
        refs = {q["snapshot"]["id"]: q["snapshot"] for q in questions if q.get("snapshot")}
        self.refs = refs
        self.unpinned_questions = sum(1 for q in questions if not q.get("snapshot"))
        if not refs:
            self.reason = ("the eval set records no data snapshot" if getattr(engine, "time_travel", None)
                           else f"the {engine.name} engine has no time travel")
        else:
            self.reason = next((r for r in (why_not(engine, ref) for ref in refs.values()) if r), None)
        self.pinned = bool(refs) and self.reason is None
        self._engines = {i: PinnedEngine(engine, ref) for i, ref in refs.items()} if self.pinned else {}

    def engine_for(self, question: dict) -> SqlEngine:
        ref = question.get("snapshot")
        return self._engines.get(ref["id"], self.base) if ref and self.pinned else self.base

    def snapshot_id(self, question: dict) -> str | None:
        ref = question.get("snapshot")
        return ref["id"] if ref and self.pinned else None

    def backends(self, backends: Backends, question: dict) -> Backends:
        """The backends for one question's cells: every arm's SQL tool and the final-SQL rerun share them."""
        engine = self.engine_for(question)
        return backends if engine is self.base else dataclasses.replace(backends, sql=engine)

    def describe(self) -> dict:
        """What run_config.json records, so a resume at another snapshot is refused."""
        return {"pinned": self.pinned, "snapshots": sorted(self.refs) if self.pinned else [],
                "reason": self.reason, "unpinned_questions": self.unpinned_questions if self.pinned else None}

    def warning(self) -> str | None:
        if self.refs and not self.pinned:
            return (f"warning: the eval set records data snapshot(s) {', '.join(sorted(self.refs))}, but this run "
                    f"can't pin them ({self.reason}); every arm reads the current data, gold is re-executed and "
                    f"drifted questions are flagged")
        return None


def check_gold(questions: list[dict], pins: Pins, phase: str, now: dt.datetime | None = None) -> list[dict]:
    """Re-execute every SQL gold (questions that expect an answer) and compare its result with the frozen one,
    as `grade` would compare an answer. One record per question; a gold query shared by a question and its
    variants runs once."""
    from context_evals.grading import result_sets_match

    if phase not in PHASES:
        raise ValueError(f"unknown phase {phase!r}")
    checked_at = (now or dt.datetime.now(dt.UTC)).isoformat(timespec="seconds")
    done: dict[tuple[str, str | None], tuple[str, Any]] = {}
    out = []
    for q in questions:
        gold = q.get("gold") or {}
        if gold.get("kind") != "sql" or q.get("expected_behavior") != "answer":
            continue
        ref = pins.snapshot_id(q)
        key = (gold["sql"], ref)
        if key not in done:
            try:
                done[key] = ("ok", pins.engine_for(q).execute(gold["sql"]).to_json())
            except SqlError as e:
                done[key] = ("failed", str(e)[:500])
        kind, value = done[key]
        rec = {"question_id": q["id"], "phase": phase, "checked_at": checked_at, "pinned": ref is not None,
               "snapshot": ref}
        if kind == "failed":
            rec.update(status="failed", reason=f"gold SQL failed: {value}", rows=None)
        elif result_sets_match(gold, value):
            rec.update(status="same", reason=None, rows=len(value["rows"]))
        else:
            rec.update(status="drifted", reason=f"gold now returns a different result ({len(value['rows'])} rows; "
                       f"frozen {len(gold['result']['rows'])})", rows=len(value["rows"]))
        out.append(rec)
    return out


def record(path: Path, records: list[dict]) -> None:
    with path.open("a") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)


def drifted(path: Path) -> dict[str, dict]:
    """{question id: its first check that wasn't `same`} over every check in a run's gold_drift.jsonl."""
    from context_evals.files import read_jsonl

    out: dict[str, dict] = {}
    for r in read_jsonl(path) if path.exists() else []:
        if r["status"] != "same" and r["question_id"] not in out:
            out[r["question_id"]] = r
    return out
