# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Arms: the floor arm plus exactly one knowledge source each (ADR 0001).

The shared parts (model, base prompt, SQL tool, turn budget, timeout) are
defined once here. An `Arm` has no fields for them, so no arm can override
them; it can only add a knowledge source, its tools and a prompt addition,
and those hooks see only its own source.

  floor    arm A: SQL and schema names only
  catalog  arm B: the data catalog through list_tables / describe_table
  docs     arm C: the documents in the (cached) system prompt, capped
  kb       arm D: the same documents in a Bedrock knowledge base, through search_documents (plain RAG)
  metrics  arm E: the metrics YAML (semantic layer) through list_metrics / get_metric
  context  arm F: AWS Context's tools: graph search and traversal, and its knowledge bases (agent_context.py)
  agentic  arm G: AWS Context's AgenticRetrieve, through ask_context (agent_context.py)
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable

from context_evals import agent_context
from context_evals.backends import Backends, SqlError
from context_evals.kb import RETRIEVE_API, BedrockKnowledgeBase
from context_evals.knowledge import DocumentSet, FileCatalog, MetricsLayer
from context_evals.llm import AgentRequest, ToolError, ToolSpec

MAX_ROWS = 100


@dataclass(frozen=True)
class SharedSettings:
    model: str = "opus"
    max_turns: int = 25
    timeout_s: float = 300.0


SHARED = SharedSettings()

# The agent models a run covers by default (Opus 5.5 and Haiku 5.5). Every arm runs on each one.
AGENT_MODELS = ("opus", "haiku")
# Trials per (question, arm, model), and the total for questions where the arms split.
TRIALS = 3
SPLIT_TRIALS = 5

BASE_PROMPT = """You answer questions about a company's data.

Tables (name: columns):
{schema}

Use the run_sql tool to query the data. SQL rules:
{dialect_notes}
{extra}
When you're done, report:
- answer_status: "answered" if you answered, "needs_clarification" if the question is ambiguous and you need
  the user to clarify it, or "cannot_answer" if the data and tools can't answer it.
- answer: your answer, stated directly and concisely, with exact numbers, ids and names.
- sql: the single query whose result answers the question (empty if you didn't answer).
Don't guess: if you can't answer, say so."""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer_status": {"type": "string", "enum": ["answered", "needs_clarification", "cannot_answer"]},
        "answer": {"type": "string", "description": "The final answer to the question."},
        "sql": {"type": "string", "description": "The query whose result answers the question."},
    },
    "required": ["answer_status", "answer", "sql"],
    "additionalProperties": False,
}


@dataclass
class Usage:
    """Calls made by one agent run, by API, counted in the tool wrappers."""

    api_calls: Counter = field(default_factory=Counter)
    sql_errors: int = 0
    # From engines that report them (Athena): every query's ID, failed ones included, and the bytes scanned.
    sql_query_ids: list = field(default_factory=list)
    sql_bytes_scanned: int = 0


def sql_tool(backends: Backends, usage: Usage) -> ToolSpec:
    """The SQL tool every arm shares."""
    engine = backends.require_sql()

    def run_sql(args: dict) -> dict:
        usage.api_calls[engine.name] += 1
        try:
            rs = engine.execute(args["sql"].strip().rstrip(";"))
        except SqlError as e:
            usage.sql_errors += 1
            if e.query_id:
                usage.sql_query_ids.append(e.query_id)
            raise ToolError(f"SQL error: {str(e)[:1500]}") from e
        if rs.query_id:
            usage.sql_query_ids.append(rs.query_id)
        usage.sql_bytes_scanned += rs.bytes_scanned or 0
        return {"columns": rs.columns, "rows": rs.rows[:MAX_ROWS], "row_count": len(rs.rows),
                "truncated": len(rs.rows) > MAX_ROWS}

    return ToolSpec(
        name="run_sql",
        description=f"Run one read-only SQL query and return columns and rows (at most {MAX_ROWS} rows are shown).",
        input_schema={"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]},
        handler=run_sql,
    )


def _no_prompt(source: Any) -> str:
    return ""


def _no_tools(source: Any, usage: Usage) -> list[ToolSpec]:
    return []


@dataclass(frozen=True)
class Arm:
    """The floor arm plus one knowledge source.

    `knowledge_source` names a field of `KnowledgeSources`. The arm's hooks get only that one source, never the
    whole backends, so an arm can't reach a second source: `prompt_extra(source)` is added to the base prompt
    and `knowledge_tools(source, usage)` adds tools after the shared SQL tool.
    """

    name: str
    knowledge_source: str | None  # None only for the floor arm
    prompt_extra: Callable[[Any], str] = _no_prompt
    knowledge_tools: Callable[[Any, Usage], list[ToolSpec]] = _no_tools

    def source(self, backends: Backends) -> Any:
        if self.knowledge_source is None:
            return None
        return backends.knowledge.require(self.knowledge_source, arm=self.name)

    def config(self, backends: Backends) -> dict:
        """What run_config.json records for this arm. `truncated` is on every arm so the report can show it
        uniformly; only arm C's documents can be truncated."""
        source = self.source(backends)
        out: dict = {"knowledge_source": self.knowledge_source, "truncated": bool(getattr(source, "truncated", False))}
        if source is not None and hasattr(source, "describe"):
            out["source"] = source.describe()
        return out

    def tools(self, backends: Backends, usage: Usage) -> list[ToolSpec]:
        return [sql_tool(backends, usage), *self.knowledge_tools(self.source(backends), usage)]

    def system_prompt(self, backends: Backends) -> str:
        engine = backends.require_sql()
        schema = "\n".join(f"- {t}: {', '.join(cols)}" for t, cols in engine.schema().items())
        return BASE_PROMPT.format(schema=schema, dialect_notes=engine.dialect_notes,
                                  extra=self.prompt_extra(self.source(backends)))

    def request(self, question: str, backends: Backends, model: str | None = None) -> AgentRequest:
        return AgentRequest(
            model=model or SHARED.model,
            system_prompt=self.system_prompt(backends),
            question=question,
            max_turns=SHARED.max_turns,
            timeout_s=SHARED.timeout_s,
            output_schema=ANSWER_SCHEMA,
            arm=self.name if self.knowledge_source is not None else None,
        )


def catalog_tools(catalog: FileCatalog, usage: Usage) -> list[ToolSpec]:
    """Arm B's tools: the catalog's table list (with its glossary, if any) and one table's description."""

    def list_tables(args: dict) -> dict:
        usage.api_calls[catalog.LIST_API] += 1
        return catalog.list_tables()

    def describe_table(args: dict) -> dict:
        usage.api_calls[catalog.DESCRIBE_API] += 1
        described = catalog.describe_table(str(args.get("table", "")))
        if described is None:
            raise ToolError(f"no table {args.get('table')!r} in the catalog; call list_tables")
        return described

    return [
        ToolSpec(name="list_tables",
                 description="List the tables in the data catalog with their descriptions, and the catalog's "
                             "glossary of business terms if it has one.",
                 input_schema={"type": "object", "properties": {}}, handler=list_tables),
        ToolSpec(name="describe_table",
                 description="Describe one table from the data catalog: its description, column types and "
                             "column comments.",
                 input_schema={"type": "object", "properties": {"table": {"type": "string"}},
                               "required": ["table"]},
                 handler=describe_table),
    ]


def _catalog_prompt(catalog: FileCatalog) -> str:
    return ("\nUse list_tables and describe_table to read the data catalog: table descriptions, column types, "
            "column comments and the glossary.\n")


# Arm A. Schema names only; a table-search tool replaces them when the schema doesn't fit (not yet built).
FLOOR = Arm(name="floor", knowledge_source=None)
# Arm B. The data catalog, through tools.
CATALOG = Arm(name="catalog", knowledge_source="catalog", prompt_extra=_catalog_prompt,
              knowledge_tools=catalog_tools)


def _documents_prompt(documents: DocumentSet) -> str:
    return documents.prompt_block(intro="The company's documents (policies, definitions, memos, tickets). Use "
                                        "them to interpret questions and business rules.")


# Arm C. The documents in the system prompt, which the Agent SDK caches.
DOCS = Arm(name="docs", knowledge_source="documents", prompt_extra=_documents_prompt)

def kb_tools(kb: BedrockKnowledgeBase, usage: Usage) -> list[ToolSpec]:
    """Arm D's one tool: search the knowledge base and get the top passages back."""

    def search_documents(args: dict) -> dict:
        from botocore.exceptions import BotoCoreError, ClientError

        usage.api_calls[RETRIEVE_API] += 1
        try:
            return {"results": kb.retrieve(str(args.get("query", "")))}
        except (ClientError, BotoCoreError) as e:
            raise ToolError(f"knowledge base search failed: {str(e)[:500]}") from e

    return [ToolSpec(
        name="search_documents",
        description=f"Search the company's documents (policies, definitions, memos, tickets) and return the "
                    f"{kb.number_of_results} most relevant passages, each with its source document.",
        input_schema={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        handler=search_documents)]


def _kb_prompt(kb: BedrockKnowledgeBase) -> str:
    return ("\nUse search_documents to search the company's documents (policies, definitions, memos, tickets) "
            "for the business rules and definitions a question depends on.\n")


# Arm D. Plain RAG: the same documents as arm C, in a Bedrock knowledge base, through one retrieve tool.
KB = Arm(name="kb", knowledge_source="knowledge_base", prompt_extra=_kb_prompt, knowledge_tools=kb_tools)


def metrics_tools(layer: MetricsLayer, usage: Usage) -> list[ToolSpec]:
    """Arm E's tools: the metrics YAML's metric list, and one metric's definition with its compiled SQL."""

    def list_metrics(args: dict) -> dict:
        usage.api_calls[layer.LIST_API] += 1
        return layer.list_metrics()

    def get_metric(args: dict) -> dict:
        usage.api_calls[layer.GET_API] += 1
        parameters = args.get("parameters") or {}
        if not isinstance(parameters, dict):
            raise ToolError("parameters must be an object of parameter name to value")
        try:
            got = layer.get_metric(str(args.get("metric", "")), parameters)
        except ValueError as e:
            raise ToolError(str(e)) from e
        if got is None:
            raise ToolError(f"no metric {args.get('metric')!r} in the metrics layer; call list_metrics")
        return got

    return [
        ToolSpec(name="list_metrics",
                 description="List the governed metrics in the semantic layer with their labels, types and "
                             "descriptions.",
                 input_schema={"type": "object", "properties": {}}, handler=list_metrics),
        ToolSpec(name="get_metric",
                 description="Get one metric's full definition (filters, parameters, semantic models) and its "
                             "compiled SQL. Parameters you pass fill the SQL's {{ name }} placeholders; others "
                             "take their defaults, and any without one are listed as unresolved.",
                 input_schema={"type": "object",
                               "properties": {"metric": {"type": "string"},
                                              "parameters": {"type": "object",
                                                             "description": "Parameter name to value."}},
                               "required": ["metric"]},
                 handler=get_metric),
    ]


def _metrics_prompt(layer: MetricsLayer) -> str:
    return ("\nUse list_metrics and get_metric to read the semantic layer's governed metric definitions and "
            "their compiled SQL.\n")


# Arm E. The existing semantic layer: the metrics YAML, through tools.
METRICS = Arm(name="metrics", knowledge_source="metrics", prompt_extra=_metrics_prompt,
              knowledge_tools=metrics_tools)

# Arm F. AWS Context's own tools; SQL stays the shared run_sql (no ExecuteSql tool).
CONTEXT = Arm(name="context", knowledge_source="context", prompt_extra=agent_context.context_prompt,
              knowledge_tools=agent_context.context_tools)
# Arm G. AWS Context does the retrieval; its model calls are charged to the arm through the AgenticRetrieve count.
AGENTIC = Arm(name="agentic", knowledge_source="context", prompt_extra=agent_context.agentic_prompt,
              knowledge_tools=agent_context.agentic_tools)

ARMS: dict[str, Arm] = {a.name: a for a in [FLOOR, CATALOG, DOCS, KB, METRICS, CONTEXT, AGENTIC]}


def available_arms(backends: Backends) -> list[str]:
    """The floor arm and every arm whose knowledge source the backends hold: what `run` runs by default."""
    have = backends.knowledge.available()
    return [a.name for a in ARMS.values() if a.knowledge_source is None or a.knowledge_source in have]
