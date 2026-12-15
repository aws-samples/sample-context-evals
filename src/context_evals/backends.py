# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The backends object every command takes: SQL engine, knowledge sources, LLM.

Real backends plug in behind the same interfaces: Athena (athena.py), Glue
(glue.py), a Bedrock knowledge base (kb.py), AWS Context (agent_context.py) and
AWS Context's ExecuteSql as a SQL engine (execute_sql.py). Tests
use local DuckDB, the record/replay LLM and botocore-stubbed AWS clients.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import decimal
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from context_evals.llm import LLM


@dataclass(frozen=True)
class ResultSet:
    """A query result with JSON-safe values."""

    columns: list[str]
    rows: list[list[Any]]
    # Set by engines that have them (Athena): the engine's query ID and bytes scanned. Not part of the result.
    query_id: str | None = field(default=None, compare=False)
    bytes_scanned: int | None = field(default=None, compare=False)

    def to_json(self) -> dict:
        return {"columns": self.columns, "rows": self.rows}

    @classmethod
    def from_json(cls, d: dict) -> ResultSet:
        return cls(columns=list(d["columns"]), rows=[list(r) for r in d["rows"]])


def json_value(v: Any) -> Any:
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, decimal.Decimal):
        return float(v)
    if isinstance(v, (dt.date, dt.datetime, dt.time)):
        return v.isoformat()
    if isinstance(v, bytes):
        return v.hex()
    return str(v)


class SqlError(Exception):
    def __init__(self, message: str, *, query_id: str | None = None) -> None:
        super().__init__(message)
        self.query_id = query_id  # the engine's ID for a query that reached it (Athena), else None


class SqlEngine(Protocol):
    name: str  # API name used to count and price calls, e.g. "duckdb", "athena", "ExecuteSql"
    dialect_notes: str  # SQL rules for the agent prompt; same for every arm

    def execute(self, sql: str) -> ResultSet: ...

    def schema(self) -> dict[str, list[str]]: ...


class DuckDbEngine:
    """Read-only local DuckDB. Accepts a .duckdb file or a .sql seed script."""

    name = "duckdb"
    dialect_notes = "DuckDB SQL. One SELECT or WITH statement, no trailing semicolon."

    def __init__(self, path: str | Path) -> None:
        import duckdb

        path = Path(path)
        if path.suffix == ".sql":
            self._tmp = tempfile.TemporaryDirectory(prefix="ctx-evals-duckdb-")
            db_path = Path(self._tmp.name) / "seed.duckdb"
            with duckdb.connect(str(db_path)) as con:
                con.execute(path.read_text())
        else:
            db_path = path
        self._con = duckdb.connect(str(db_path), read_only=True)
        # A DuckDB connection isn't thread-safe; a cursor (its own connection to the same database) is. Each query
        # gets a fresh one, made under the lock, so `run --concurrency` cells can query at once (Q173).
        self._lock = threading.Lock()

    def execute(self, sql: str) -> ResultSet:
        import duckdb

        try:
            with self._lock:
                cur = self._con.cursor()
            cur.execute(sql)
            columns = [d[0] for d in cur.description or []]
            rows = [[json_value(v) for v in r] for r in cur.fetchall()]
        except duckdb.Error as e:
            raise SqlError(str(e)) from e
        return ResultSet(columns, rows)

    def schema(self) -> dict[str, list[str]]:
        rs = self.execute(
            "SELECT table_name, column_name FROM information_schema.columns "
            "WHERE table_schema = 'main' ORDER BY table_name, ordinal_position"
        )
        out: dict[str, list[str]] = {}
        for table, column in rs.rows:
            out.setdefault(table, []).append(column)
        return out


@dataclass(frozen=True)
class KnowledgeSources:
    """What arms other than the floor arm add. All empty for the floor arm."""

    catalog: Any = None
    documents: Any = None
    knowledge_base: Any = None
    metrics: Any = None
    context: Any = None  # AWS Context. Never given to the eval-set builder (ADR 0003).

    FLAGS = {"catalog": "--catalog", "documents": "--documents", "knowledge_base": "--knowledge-base",
             "metrics": "--metrics", "context": "--agent-context"}

    def require(self, name: str, *, arm: str) -> Any:
        source = getattr(self, name)
        if source is None:
            flag = self.FLAGS.get(name, f"a {name} source")
            raise SystemExit(f"arm {arm!r} needs its knowledge source ({name}): pass {flag}")
        return source

    def available(self) -> set[str]:
        return {f.name for f in dataclasses.fields(self) if getattr(self, f.name) is not None}


@dataclass(frozen=True)
class Backends:
    sql: SqlEngine | None
    llm: LLM | None
    knowledge: KnowledgeSources = field(default_factory=KnowledgeSources)

    def for_builder(self) -> Backends:
        """The builder never sees AWS Context: it doesn't get the source at all."""
        return dataclasses.replace(self, knowledge=dataclasses.replace(self.knowledge, context=None))

    def require_sql(self) -> SqlEngine:
        if self.sql is None:
            raise SystemExit("this command needs a SQL engine: pass --sql")
        return self.sql

    def require_llm(self) -> LLM:
        if self.llm is None:
            raise SystemExit("this command needs an LLM: pass --llm")
        return self.llm


def make_backends(sql: str | None, llm: str | None, *, catalog: str | Path | None = None,
                  documents: str | Path | None = None, documents_subset: str | Path | None = None,
                  knowledge_base: str | None = None, metrics: str | Path | None = None, profile: str | None = None, region: str | None = None,
                  aws_session: Any = None,
                  agent_context: str | None = None) -> Backends:
    """Build backends from CLI specs.

    --sql duckdb:<path.sql|path.duckdb> | athena:<workgroup>/<database>
        | execute-sql:<agent-context-id>/<database>  AWS Context's ExecuteSql, for every arm
    --llm replay:<cassette.jsonl> | record:<cassette.jsonl> | agent-sdk
    --catalog <catalog.json> | glue:<database>     arm B's knowledge source
    --documents <dir> [--documents-subset <file>]  arm C's knowledge source
    --knowledge-base <knowledge base ID>           arm D's knowledge source (a Bedrock knowledge base)
    --metrics <metrics.yaml>                       arm E's knowledge source (the generator's metrics/metrics.yaml)
    --agent-context <Agent Context ID>             arms F and G's knowledge source (AWS Context)
    --profile P --region R                         required by every AWS backend; never defaulted

    `aws_session` replaces the boto3 session made from the profile and Region (tests pass stubbed clients).
    """
    from context_evals.aws import pool_config
    from context_evals.knowledge import DocumentSet, FileCatalog, MetricsLayer

    def aws(needed_by: str):
        nonlocal aws_session
        if aws_session is None:
            from context_evals import aws as aws_mod

            aws_session = aws_mod.session(profile, region, needed_by=needed_by)
        return aws_session

    if documents_subset and not documents:
        raise SystemExit("--documents-subset needs --documents")
    catalog_source = None
    if catalog:
        if str(catalog).startswith("glue:"):
            from context_evals.glue import GlueCatalog

            database = str(catalog)[len("glue:"):]
            if not database:
                raise SystemExit(f"unsupported --catalog {catalog!r}; expected glue:<database> or a catalog.json")
            catalog_source = GlueCatalog(aws(f"--catalog {catalog}").client("glue", config=pool_config()), database)
        else:
            catalog_source = FileCatalog(catalog)
    documents_source = DocumentSet(documents, documents_subset) if documents else None
    kb_source = None
    if knowledge_base:
        from context_evals.kb import BedrockKnowledgeBase

        session = aws(f"--knowledge-base {knowledge_base}")
        kb_source = BedrockKnowledgeBase(session.client("bedrock-agent-runtime", config=pool_config()),
                                         session.client("bedrock-agent", config=pool_config()),
                                         knowledge_base)
        if documents_source is not None:
            # Arm D must search the same documents arm C reads.
            kb_source.check_same_documents(documents_source)
    metrics_source = MetricsLayer(metrics) if metrics else None
    knowledge = KnowledgeSources(catalog=catalog_source, documents=documents_source, knowledge_base=kb_source,
                                 metrics=metrics_source)
    agent_contexts: dict[str, Any] = {}

    def agent_context_source(agent_context_id: str, needed_by: str):
        # One reader per Agent Context, shared by arms F and G and an ExecuteSql engine on the same one.
        if agent_context_id not in agent_contexts:
            from context_evals.agent_context import AgentContext

            agent_contexts[agent_context_id] = AgentContext.from_session(aws(needed_by), agent_context_id)
        return agent_contexts[agent_context_id]

    if agent_context:
        knowledge = dataclasses.replace(
            knowledge, context=agent_context_source(agent_context, f"--agent-context {agent_context}"))

    engine = None
    if sql:
        kind, _, arg = sql.partition(":")
        if kind == "duckdb" and arg:
            engine = DuckDbEngine(arg)
        elif kind == "athena":
            workgroup, _, database = arg.partition("/")
            if not workgroup or not database or "/" in database:
                raise SystemExit(f"unsupported --sql {sql!r}; expected athena:<workgroup>/<database>")
            from context_evals.athena import AthenaEngine

            engine = AthenaEngine(aws(f"--sql {sql}").client("athena", config=pool_config()), workgroup, database)
        elif kind == "execute-sql":
            agent_context_id, _, database = arg.partition("/")
            if not agent_context_id or not database or "/" in database:
                raise SystemExit(f"unsupported --sql {sql!r}; expected execute-sql:<agent-context-id>/<database>")
            from context_evals.execute_sql import ExecuteSqlEngine

            engine = ExecuteSqlEngine(agent_context_source(agent_context_id, f"--sql {sql}"),
                                      aws(f"--sql {sql}").client("glue", config=pool_config()), database)
        else:
            raise SystemExit(f"unsupported --sql {sql!r}; expected duckdb:<path>, athena:<workgroup>/<database> "
                             f"or execute-sql:<agent-context-id>/<database>")

    model = None
    if llm:
        from context_evals import llm as llm_mod

        kind, _, arg = llm.partition(":")
        if kind == "replay" and arg:
            model = llm_mod.ReplayLLM(arg)
        elif kind == "record" and arg:
            from context_evals.agent_sdk import AgentSdkLLM

            model = llm_mod.RecordingLLM(AgentSdkLLM(), arg)
        elif kind == "agent-sdk":
            from context_evals.agent_sdk import AgentSdkLLM

            model = AgentSdkLLM()
        else:
            raise SystemExit(f"unsupported --llm {llm!r}; expected replay:<path>, record:<path> or agent-sdk")
    return Backends(sql=engine, llm=model, knowledge=knowledge)
