# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""AWS Context as a knowledge source, for arms F (`context`) and G (`agentic`): `--agent-context <ID>`.

The tools are in-process tools that call boto3 (the `context` and `bedrock-agent-runtime` clients), not AWS
Context's MCP server, so isolation is unchanged: the agent sees only the harness's tools.

  arm F  search_context    SearchAgentContext (AUTO, 8 results)
         explore_context   TraverseAgentContext (both directions, depth 1, 40 neighbors)
         search_documents  RetrieveKnowledgeBase: Bedrock `Retrieve` on every knowledge base the Agent Context
                           maps, merged by score and cut to 5 passages, the same number arm D returns
  arm G  ask_context       AgenticRetrieve, with trace emission off

Neither arm gets `ExecuteSql` as a tool. Both keep the floor arm's `run_sql` on the run's SQL engine, so SQL
stays the same across arms (ADR 0001). `ExecuteSql` can be the run's engine for every arm instead
(`--sql execute-sql:...`, execute_sql.py).

Every call the agent makes is counted per run under the API name AWS Context bills it as, failed calls
included, and priced in pricing.py. The context client makes exactly one request per call (no SDK retries),
so the counts are the billed calls. AgenticRetrieve's model calls happen inside AWS Context and are billed as
agent-units, so they're charged to arm G as AWS cost through its count.

What the Agent Context is (its connections, their ontologies, and what each knowledge base holds) is read
once, with read-only calls, for the run config, so a resume against a changed Agent Context is refused. Arms
never call PutTrace, StartEvaluation, change sets or curation proposals.
"""

from __future__ import annotations

import hashlib
import json
import threading
from typing import Any

from context_evals.kb import NUMBER_OF_RESULTS, BedrockKnowledgeBase
from context_evals.llm import ToolError, ToolSpec

SEARCH_API = "SearchAgentContext"
TRAVERSE_API = "TraverseAgentContext"
RETRIEVE_KB_API = "RetrieveKnowledgeBase"
AGENTIC_API = "AgenticRetrieve"

SEARCH_TYPE = "AUTO"
SEARCH_MAX_RESULTS = 8
TRAVERSE_DIRECTION = "BOTH"
TRAVERSE_DEPTH = 1
TRAVERSE_MAX_RESULTS = 40
AGENTIC_MAX_SOURCES = 15
# AgenticRetrieve can emit a trace for trace analysis (curation). Eval runs mustn't feed the context's curation,
# so it's off, the same as never calling PutTrace.
EMIT_TRACE = "DISABLED"
# AgenticRetrieve can take longer than botocore's 60 s default read timeout; the agent's budget is 300 s.
READ_TIMEOUT_S = 150

GLUE = "GLUE_DATA_CATALOG"
KNOWLEDGE_BASE = "BEDROCK_KNOWLEDGE_BASE"


def client_config():
    """One request per call: no SDK retries, so a counted call is one billed call and a throttle is a tool
    error the agent sees (and may retry, which is counted)."""
    from botocore.config import Config

    from context_evals.aws import pool_config

    return pool_config().merge(Config(read_timeout=READ_TIMEOUT_S,
                                      retries={"mode": "standard", "total_max_attempts": 1}))


def short_id(identifier: str) -> str:
    """A resource's own ID from an ID or ARN, so no account ID is kept: arn:...:connection/conn-1 -> conn-1,
    arn:...:knowledge-base/KB1 -> KB1, arn:aws:glue:<region>:<account>:catalog -> catalog."""
    return identifier.rsplit("/", 1)[-1].rsplit(":", 1)[-1]


def unwrap(props: dict | None) -> dict:
    """Flatten AWS Context's tagged-union property values, such as {"stringValue": "x"} -> "x"."""
    return {k: next(iter(v.values())) if isinstance(v, dict) and len(v) == 1 else v
            for k, v in (props or {}).items()}


def _drop_empty(d: dict) -> dict:
    return {k: v for k, v in d.items() if v not in (None, "", [], {})}


class AgentContext:
    """One Agent Context, read through boto3 clients made from the user's profile and Region."""

    def __init__(self, client, runtime_client, agent_client, agent_context_id: str, *,
                 number_of_results: int = NUMBER_OF_RESULTS) -> None:
        self.client, self.runtime, self.agent = client, runtime_client, agent_client
        self.agent_context_id = agent_context_id
        self.number_of_results = number_of_results
        self._context: dict | None = None
        self._connections: list[dict] | None = None
        self._kbs: list[BedrockKnowledgeBase] | None = None
        # What the Agent Context is, read once, lazily, though `run --concurrency` cells may ask at once (Q173).
        # Reentrant: connections() reads context(). The agent's calls share only the thread-safe boto3 clients.
        self._lock = threading.RLock()

    @classmethod
    def from_session(cls, session, agent_context_id: str) -> AgentContext:
        from context_evals.aws import pool_config

        return cls(session.client("context", config=client_config()),
                   session.client("bedrock-agent-runtime", config=pool_config()),
                   session.client("bedrock-agent", config=pool_config()), agent_context_id)

    # ---- what the Agent Context is (harness calls, read once, not charged to any arm) ----

    def context(self) -> dict:
        with self._lock:
            return self._read_context()

    def _read_context(self) -> dict:
        if self._context is None:
            from botocore.exceptions import ClientError

            try:
                ac = self.client.get_agent_context(agentContextId=self.agent_context_id)
            except ClientError as e:
                raise SystemExit(f"--agent-context {self.agent_context_id}: {e}") from e
            if ac["status"] != "ACTIVE":
                raise SystemExit(f"--agent-context {self.agent_context_id} is {ac['status']}, not ACTIVE")
            self._context = ac
        return self._context

    def connections(self) -> list[dict]:
        """Each mapped connection with its ontologies, in the Agent Context's order."""
        with self._lock:
            if self._connections is None:
                out = []
                for m in self.context().get("connectionMappings", []):
                    conn = self.client.get_connection(connectionId=m["connectionId"])
                    out.append({"mapping": m, "connection": conn})
                self._connections = out
            return self._connections

    def connection(self, type_: str) -> dict:
        """The one mapped connection of a type (the Glue catalog, for ExecuteSql)."""
        found = [c["connection"] for c in self.connections() if c["connection"]["dataSource"]["type"] == type_]
        if len(found) != 1:
            raise SystemExit(f"--agent-context {self.agent_context_id} maps {len(found)} {type_} connections; "
                             f"expected exactly one")
        return found[0]

    def knowledge_bases(self) -> list[BedrockKnowledgeBase]:
        """Every Bedrock knowledge base the Agent Context maps, each returning `number_of_results` passages."""
        with self._lock:
            if self._kbs is None:
                self._kbs = [
                    BedrockKnowledgeBase(self.runtime, self.agent,
                                         short_id(c["connection"]["dataSource"]["location"]["arn"]),
                                         number_of_results=self.number_of_results)
                    for c in self.connections() if c["connection"]["dataSource"]["type"] == KNOWLEDGE_BASE]
            return self._kbs

    def describe(self) -> dict:
        """What the run config records for arms F and G: the Agent Context's identity, a hash of its mappings
        and connections, what its knowledge bases hold, and how the tools call it. No ARNs (they carry the
        account ID)."""
        ac = self.context()
        connections = []
        for c in self.connections():
            m, conn = c["mapping"], c["connection"]
            source = conn["dataSource"]
            connections.append(_drop_empty({
                "connection_id": short_id(conn["id"]),
                "name": conn.get("name"),
                "type": source["type"],
                "source": short_id(source["location"]["arn"]),
                "scope": conn.get("scope"),
                "ontologies": sorted(o["ontologyId"] for o in m.get("ontologyMappings", [])),
                "data_filter": m.get("dataFilter"),
                "extraction_depth": m.get("extractionDepth"),
                "path_segments": m.get("pathSegments"),
            }))
        canonical = json.dumps(connections, sort_keys=True, separators=(",", ":"), default=str)
        return {
            "agent_context_id": ac["id"],
            "name": ac["name"],
            "connections": connections,
            "mappings_sha256": hashlib.sha256(canonical.encode()).hexdigest(),
            "knowledge_bases": {kb.knowledge_base_id: kb.describe() for kb in self.knowledge_bases()},
            "tools": {"search": {"search_type": SEARCH_TYPE, "max_results": SEARCH_MAX_RESULTS},
                      "traverse": {"direction": TRAVERSE_DIRECTION, "max_depth": TRAVERSE_DEPTH,
                                   "max_results": TRAVERSE_MAX_RESULTS},
                      "retrieve_knowledge_base": {"number_of_results": self.number_of_results},
                      "agentic_retrieve": {"emit_trace": EMIT_TRACE, "max_iterations": "service default"}},
        }

    # ---- the agent's calls (each one counted by the tool wrappers) ----

    def search(self, query: str) -> list[dict]:
        res = self.client.search_agent_context(agentContextId=self.agent_context_id, query=query,
                                               searchType=SEARCH_TYPE, maxResults=SEARCH_MAX_RESULTS)
        _check_authorization(res)
        items = []
        for it in res.get("items", []):
            p = unwrap(it.get("properties"))
            items.append(_drop_empty({
                "nodeId": it.get("nodeId"), "type": p.get("nodeType"), "name": p.get("name"),
                "description": p.get("longDescription") or p.get("description"),
                "short": p.get("shortDescription"), "summary": it.get("summary"),
            }))
        return items

    def traverse(self, node_id: str) -> list[dict]:
        res = self.client.traverse_agent_context(
            agentContextId=self.agent_context_id, nodeId=node_id, maxResults=TRAVERSE_MAX_RESULTS,
            traversalStrategy={"direction": TRAVERSE_DIRECTION, "maxDepth": TRAVERSE_DEPTH})
        _check_authorization(res)
        items = []
        for n in res.get("items", []):
            p = unwrap(n.get("properties"))
            edge = str(unwrap(((n.get("pathEdges") or [{}])[0]).get("properties")).get("edgeType", ""))
            items.append(_drop_empty({
                "nodeId": n.get("nodeId"), "edge": edge.split("::")[-1], "type": p.get("nodeType"),
                "name": p.get("name") or p.get("attachmentName"),
                "description": p.get("longDescription") or p.get("description"),
            }))
        return items

    def agentic_retrieve(self, question: str) -> dict:
        res = self.client.agentic_retrieve(agentContextId=self.agent_context_id,
                                           messages=[{"role": "USER", "content": question}],
                                           analysisConfiguration={"emitTrace": EMIT_TRACE})
        _check_authorization(res)
        sources = sorted({c.get("documentId") or c.get("nodeId") for c in res.get("retrievedContext", [])} - {None})
        return {"answer": res.get("answer", ""), "sources": sources[:AGENTIC_MAX_SOURCES]}


def _check_authorization(res: dict) -> None:
    if res.get("authorizationRequired"):
        raise ToolError(f"AWS Context needs authorization: {res['authorizationRequired'].get('message', '')}")


def _aws_errors():
    from botocore.exceptions import BotoCoreError, ClientError

    return (ClientError, BotoCoreError)


def context_tools(ctx: AgentContext, usage: Any) -> list[ToolSpec]:
    """Arm F's tools: AWS Context's graph search and traversal, and retrieval from its knowledge bases."""

    def search_context(args: dict) -> list[dict]:
        usage.api_calls[SEARCH_API] += 1
        try:
            return ctx.search(str(args.get("query", "")))
        except _aws_errors() as e:
            raise ToolError(f"context search failed: {str(e)[:500]}") from e

    def explore_context(args: dict) -> list[dict]:
        usage.api_calls[TRAVERSE_API] += 1
        try:
            return ctx.traverse(str(args.get("node_id", "")))
        except _aws_errors() as e:
            raise ToolError(f"context traversal failed: {str(e)[:500]}") from e

    def search_documents(args: dict) -> dict:
        query = str(args.get("query", ""))
        hits: list[dict] = []
        for kb in ctx.knowledge_bases():
            usage.api_calls[RETRIEVE_KB_API] += 1
            try:
                hits += kb.retrieve(query)
            except _aws_errors() as e:
                raise ToolError(f"knowledge base search failed: {str(e)[:500]}") from e
        hits.sort(key=lambda h: h.get("score") or 0.0, reverse=True)
        return {"results": hits[:ctx.number_of_results]}

    return [
        ToolSpec(name="search_context",
                 description="Search the business knowledge graph (glossary terms, metrics, business rules, "
                             "workflows, tables, documents) for entities matching a natural-language query.",
                 input_schema={"type": "object", "properties": {"query": {"type": "string"}},
                               "required": ["query"]},
                 handler=search_context),
        ToolSpec(name="explore_context",
                 description="List the entities connected to a knowledge graph node (by nodeId from "
                             "search_context).",
                 input_schema={"type": "object", "properties": {"node_id": {"type": "string"}},
                               "required": ["node_id"]},
                 handler=explore_context),
        ToolSpec(name="search_documents",
                 description=f"Search the company's documents (policies, definitions, memos, tickets) and return "
                             f"the {ctx.number_of_results} most relevant passages, each with its source document.",
                 input_schema={"type": "object", "properties": {"query": {"type": "string"}},
                               "required": ["query"]},
                 handler=search_documents),
    ]


def context_prompt(ctx: AgentContext) -> str:
    return ("\nUse search_context and explore_context to look up business knowledge (glossary terms, metrics, "
            "business rules, workflows, tables), and search_documents to search the company's documents.\n")


def agentic_tools(ctx: AgentContext, usage: Any) -> list[ToolSpec]:
    """Arm G's one tool: AWS Context does the retrieval and answers in natural language."""

    def ask_context(args: dict) -> dict:
        usage.api_calls[AGENTIC_API] += 1
        try:
            return ctx.agentic_retrieve(str(args.get("question", "")))
        except _aws_errors() as e:
            raise ToolError(f"ask_context failed: {str(e)[:500]}") from e

    return [ToolSpec(
        name="ask_context",
        description="Ask a knowledge service a natural-language question about business rules, policies, "
                    "definitions, metrics or the data's meaning. Returns an answer and its sources.",
        input_schema={"type": "object", "properties": {"question": {"type": "string"}},
                      "required": ["question"]},
        handler=ask_context)]


def agentic_prompt(ctx: AgentContext) -> str:
    return ("\nUse ask_context to ask a knowledge service about business rules, definitions and metrics; "
            "use run_sql for exact figures.\n")
