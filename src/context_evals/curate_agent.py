# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""`curate propose` (#28, Q154): one isolated agent reads what arms B, C and D can see, plus the Agent Context
read-only, and writes an edits file for a person to review with `curate plan` before `curate apply`.

Isolation is the arms' (agent_sdk.isolated_options): an empty temp cwd, no setting sources, no built-in tools, a
strict MCP config. Its only tools:

  list_documents / read_document   the files under --documents (arm C's), path-checked: no absolute path, no
                                   `..`, no symlinks; nothing else on disk
  read_catalog                     the benchmark catalog (arm B's catalog.json)
  search_context / explore_context SearchAgentContext / TraverseAgentContext through AgentContext.search and
                                   .traverse, read-only; node IDs are swapped for handles (n1, n2, ...) and
                                   descriptions scrubbed, so the agent sees no account ID
  propose_edit                     checks one edits-file entry (curate.check_entry: its source must be a document
                                   it read or a catalog entry) and that its entities resolve exactly, then writes
                                   every proposal so far to --out
  finish                           ends the session

It never sees the repo, the generator, the generator's hidden/ directory, the docs, questions, gold or probe
results. Proposals are written as they come, so a stop at --max-turns or --budget-usd keeps them.
<out dir>/propose_log.jsonl holds every tool call, scrubbed; <out dir>/propose_summary.json the model, cost,
turns, tokens and AWS Context calls, for the report's disclosure and the setup cost.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from context_evals import models
from context_evals.agent_context import AgentContext
from context_evals.curate import (
    Resolver,
    catalog_path,
    check_entry,
    document_path,
    list_documents,
    load_catalog,
    now,
    scrub,
)
from context_evals.llm import ToolError, ToolSpec

MODEL = "opus"  # Opus 5.5, as the arms run it: our alias, pinned to an ID (models.py, #28); Bedrock with
# CLAUDE_CODE_USE_BEDROCK=1
MAX_TURNS = 150
BUDGET_USD = 15.0
TIMEOUT_S = 3 * 3600
CHUNK = 10_000  # characters of a document per read_document call (agent_sdk truncates tool text at 12,000)
CATALOG_PAGE = 60  # tables per read_catalog page
LOG_FILE = "propose_log.jsonl"
SUMMARY_FILE = "propose_summary.json"
TOOLS = ("list_documents", "read_document", "read_catalog", "search_context", "explore_context", "propose_edit",
         "finish")

SYSTEM_PROMPT = """You are a data steward curating an Agent Context: the business knowledge graph that agents \
use to answer business questions over a company's warehouse tables. Improve what it says about the tables so \
those agents read the data correctly.

What to fix:
- Table and column descriptions that are wrong, vague or missing. Explain code values, units and currencies, \
and which date or amount is the one that counts for a purpose.
- Missing relationships between tables or columns, such as a column that refers to another table's key.
- Test, legacy, backup or duplicate tables: mark them as such in their description when a document says so, \
and name the table to use instead.
- Where documents conflict, record the rule that is current now and why, citing the document that makes it \
current (for example a later memo that replaces an earlier policy).

Rules:
- Every edit cites one source: a document you have read (its path as list_documents gives it), or a catalog \
entry written catalog:<table> or catalog:<table>.<column>.
- Only what the documents or the catalog support. Don't invent facts, and don't guess at a code's meaning.
- Don't write SQL or example queries.
- Change only what needs changing; keep descriptions short and factual.

How to work: list and read the documents, read the catalog, and look up what the Agent Context holds with \
search_context and explore_context before proposing an edit. Propose each edit with propose_edit; it checks \
the edit and tells you what's wrong if it can't be applied. Call finish when you're done."""

PROMPT = "Curate the Agent Context. Start by listing the documents."

OUTPUT_SCHEMA = {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}

_REF_SCHEMA = {"type": "object", "description": "{name, type} for a table or other node (type like "
               "AWS::CONTEXT::TABLE), or {column: table.column}",
               "properties": {"name": {"type": "string"}, "type": {"type": "string"},
                              "column": {"type": "string"}}}


class Curator:
    """The agent's tools and what they've done: the documents read, the proposals, the calls made."""

    def __init__(self, documents: Path, catalog_file: Path, ctx: AgentContext, out: Path, *, clock=None) -> None:
        self.documents = Path(documents)
        if not self.documents.is_dir():
            raise SystemExit(f"--documents {documents}: not a directory")
        # The generator's answer key sits in the benchmark's hidden/ directory: never inside what the agent reads.
        if "hidden" in Path(documents).resolve().parts or any(p.is_dir() and p.name == "hidden"
                                                              for p in self.documents.rglob("*")):
            raise SystemExit(f"--documents {documents}: holds or is a hidden/ directory; pass the documents "
                             f"directory only")
        if "hidden" in Path(catalog_file).resolve().parts:
            raise SystemExit(f"--catalog {catalog_file}: inside a hidden/ directory")
        self.catalog = load_catalog(catalog_file)
        if self.catalog is None:
            raise SystemExit(f"--catalog {catalog_file}: no catalog there (arm B's catalog.json)")
        self.catalog_sha256 = hashlib.sha256(Path(catalog_file).read_bytes()).hexdigest()
        self.ctx, self.out, self.clock = ctx, Path(out), clock
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.resolver = Resolver(ctx.client, ctx.agent_context_id)
        self.read: set[str] = set()
        self.proposals: list[dict] = []
        self.api_calls: dict[str, int] = {}
        self.log: list[dict] = []
        self.finished: str | None = None
        self._keys: set[tuple] = set()  # what's been proposed: (entity, attribute) or (from, to, edgeType)
        self._handles: dict[str, str] = {}  # node ID -> handle
        self._nodes: dict[str, str] = {}  # handle -> node ID

    # ---- node handles: the agent never sees a node ID (they hold the account ID)

    def _handle(self, node_id: str | None) -> str | None:
        if not node_id:
            return None
        if node_id not in self._handles:
            h = f"n{len(self._handles) + 1}"
            self._handles[node_id], self._nodes[h] = h, node_id
        return self._handles[node_id]

    def _count(self, op: str) -> None:
        self.api_calls[op] = self.api_calls.get(op, 0) + 1

    # ---- the tools

    def list_documents(self, args: dict) -> dict:
        return {"documents": list_documents(self.documents)}

    def read_document(self, args: dict) -> dict:
        rel = args.get("path")
        try:
            path = document_path(self.documents, rel)
        except ValueError as e:
            raise ToolError(str(e)) from e
        text = path.read_text()
        offset = max(0, int(args.get("offset") or 0))
        chunk = text[offset:offset + CHUNK]
        self.read.add(str(rel))
        nxt = offset + CHUNK if offset + CHUNK < len(text) else None
        return {"path": rel, "length": len(text), "offset": offset, "text": chunk,
                **({"next_offset": nxt} if nxt is not None else {})}

    def read_catalog(self, args: dict) -> dict:
        tables = self.catalog["tables"]
        if args.get("table"):
            t = tables.get(args["table"])
            if t is None:
                raise ToolError(f"no table {args['table']!r} in the catalog")
            return {"table": args["table"], "description": t.get("description", ""),
                    "columns": t.get("columns", {})}
        names = sorted(n for n in tables if n.startswith(str(args.get("prefix") or "")))
        page = max(1, int(args.get("page") or 1))
        shown = names[(page - 1) * CATALOG_PAGE: page * CATALOG_PAGE]
        out: dict = {"tables": {n: tables[n].get("description", "") for n in shown}, "total": len(names),
                     "page": page}
        if page * CATALOG_PAGE < len(names):
            out["next_page"] = page + 1
        if self.catalog.get("glossary"):
            out["glossary"] = self.catalog["glossary"]
        return out

    def search_context(self, args: dict) -> list[dict]:
        self._count("SearchAgentContext")
        try:
            items = self.ctx.search(str(args.get("query", "")))
        except Exception as e:  # noqa: BLE001 - any AWS error is the agent's to see, scrubbed
            raise ToolError(f"search failed: {scrub(str(e))[:500]}") from e
        return scrub([{**it, "nodeId": self._handle(it.get("nodeId"))} for it in items])

    def explore_context(self, args: dict) -> list[dict]:
        node_id = self._nodes.get(str(args.get("node", "")))
        if node_id is None:
            raise ToolError("unknown node: pass a node handle (n1, n2, ...) from search_context or explore_context")
        self._count("TraverseAgentContext")
        try:
            items = self.ctx.traverse(node_id)
        except Exception as e:  # noqa: BLE001
            raise ToolError(f"explore failed: {scrub(str(e))[:500]}") from e
        return scrub([{**it, "nodeId": self._handle(it.get("nodeId"))} for it in items])

    def propose_edit(self, args: dict) -> dict:
        entry = {k: v for k, v in (args or {}).items() if v not in (None, "", {})}
        n = len(self.proposals) + 1
        edit, problems = check_entry(entry, f"proposal {n}", self.documents, self.catalog, read=self.read)
        if edit:
            keys = ({(edit.entity.key, k) for k in edit.set} if edit.op == "update"
                    else {(edit.from_.key, edit.to.key, edit.edge_type)})
            if dup := keys & self._keys:
                problems.append(f"already proposed: {sorted(dup)}; each attribute or relationship once")
            refs = [edit.entity] if edit.op == "update" else [edit.from_, edit.to]
            for ref in refs:
                try:
                    self.resolver.resolve(ref)
                except LookupError as e:
                    problems.append(f"{ref}: {scrub(str(e))}")
        if problems:
            raise ToolError("not proposed: " + "; ".join(problems))
        self.proposals.append(entry)
        self._keys |= keys
        self._write()
        return {"proposed": n, "total": len(self.proposals)}

    def finish(self, args: dict) -> dict:
        self.finished = str(args.get("summary") or "")
        return {"done": True, "proposals": len(self.proposals),
                "next": "end now: reply with your summary as the final answer"}

    # ---- writing

    def _write(self) -> None:
        import yaml

        self.out.parent.mkdir(parents=True, exist_ok=True)
        header = ("# Proposed by an isolated agent (`context-evals curate propose`, #28 Q154).\n"
                  "# Review it with `curate plan` before `curate apply`; edit or delete entries as needed.\n")
        self.out.write_text(header + yaml.safe_dump(self.proposals, sort_keys=False, allow_unicode=True, width=110))

    def tools(self) -> list[ToolSpec]:
        def logged(name, fn):
            def handler(args: dict) -> Any:
                started = time.monotonic()
                rec: dict = {"seq": len(self.log) + 1, "tool": name, "input": scrub(args), "at": now(self.clock)}
                try:
                    out = fn(args)
                    rec["ok"] = True
                    rec["result_chars"] = len(json.dumps(out, default=str))
                    return out
                except ToolError as e:
                    rec |= {"ok": False, "error": scrub(str(e))[:500]}
                    raise
                finally:
                    rec["ms"] = int((time.monotonic() - started) * 1000)
                    self.log.append(rec)
                    with (self.out.parent / LOG_FILE).open("a") as f:
                        f.write(json.dumps(rec, default=str, ensure_ascii=False) + "\n")
            return handler

        specs = [
            ("list_documents", "List the company documents you can read (policies, guides, memos, tickets).",
             {"type": "object", "properties": {}}, self.list_documents),
            ("read_document", f"Read one document by its path from list_documents, {CHUNK} characters at a time "
                              f"from offset (follow next_offset for the rest).",
             {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}},
              "required": ["path"]}, self.read_document),
            ("read_catalog", "Read the data catalog: with table, that table's description and columns; without, "
                             f"the tables (optionally starting with prefix) and their descriptions, "
                             f"{CATALOG_PAGE} a page.",
             {"type": "object", "properties": {"table": {"type": "string"}, "prefix": {"type": "string"},
                                               "page": {"type": "integer"}}}, self.read_catalog),
            ("search_context", "Search the Agent Context for entities (tables, columns, terms, documents) "
                               "matching a query. Returns node handles for explore_context.",
             {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
             self.search_context),
            ("explore_context", "List the entities connected to an Agent Context node, by its handle.",
             {"type": "object", "properties": {"node": {"type": "string"}}, "required": ["node"]},
             self.explore_context),
            ("propose_edit", "Propose one edit. op update: entity and set (attributes to set, such as "
                             "description). op put: add a relationship, from, to and edgeType (uppercase, such "
                             "as REFERENCES). op delete: remove a relationship (from, to, edgeType). source: "
                             "the path of a document you read, or catalog:<table>[.<column>]. note: optional, "
                             "why.",
             {"type": "object", "properties": {
                 "op": {"type": "string", "enum": ["update", "put", "delete"]},
                 "entity": _REF_SCHEMA, "set": {"type": "object"}, "from": _REF_SCHEMA, "to": _REF_SCHEMA,
                 "edgeType": {"type": "string"}, "source": {"type": "string"}, "note": {"type": "string"}},
              "required": ["op", "source"]}, self.propose_edit),
            ("finish", "Finish curating, with a short summary of what you proposed.",
             {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]},
             self.finish),
        ]
        return [ToolSpec(name=n, description=d, input_schema=s, handler=logged(n, fn)) for n, d, s, fn in specs]


def options(curator: Curator, *, model: str, max_turns: int, budget_usd: float, profile: str | None = None,
            region: str | None = None):
    """The arms' isolation (agent_sdk.isolated_options) with the curator's tools and a budget."""
    from context_evals.agent_sdk import isolated_options

    opts = isolated_options(model=model, system_prompt=SYSTEM_PROMPT, max_turns=max_turns,
                            output_schema=OUTPUT_SCHEMA, tools=curator.tools(), max_budget_usd=budget_usd)
    if os.environ.get("CLAUDE_CODE_USE_BEDROCK") == "1":
        # Model calls on Bedrock under the chosen profile and Region, unless the environment already names them.
        opts.env = {**opts.env, **{k: v for k, v in (("AWS_PROFILE", profile), ("AWS_REGION", region))
                                   if v and not os.environ.get(k)}}
    return opts


async def _drive(curator: Curator, opts, query_fn, turns) -> dict:
    from claude_agent_sdk import ResultError, ResultMessage

    from context_evals.agent_sdk import error_result, stop_reason

    result: dict = {"stop": "no result message"}
    try:
        async for msg in query_fn(prompt=PROMPT, options=opts):
            turns.see(msg)
            if isinstance(msg, ResultMessage):
                result = {"stop": stop_reason(msg.subtype), "is_error": msg.is_error, "num_turns": msg.num_turns,
                          "cost_usd": msg.total_cost_usd or 0.0, "usage": dict(msg.usage or {}),
                          "model_usage": {k: (v if isinstance(v, dict) else getattr(v, "__dict__", str(v)))
                                          for k, v in (msg.model_usage or {}).items()},
                          "duration_ms": msg.duration_ms, "summary": (msg.structured_output or {}).get("summary")
                          if isinstance(msg.structured_output, dict) else None}
    except ResultError as e:
        # Newer SDKs raise after yielding an error result (max turns, budget, an API error). Keep the result
        # already read; without one, take what the error carries.
        if result.get("is_error") is None:
            r = error_result(e)
            result = {**r, "stop": r["stop"] or f"agent error: {scrub(str(e))[:300]}", "is_error": True}
    return result


def run(curator: Curator, opts, *, query_fn=None, timeout_s: float = TIMEOUT_S) -> dict:
    """Run the agent to finish, --max-turns, --budget-usd or the timeout. Proposals so far are already written.

    `model_turns` is the unit --max-turns caps (the CLI counts assistant responses); `num_turns` is the SDK's
    count, the prompt plus one per tool result, which parallel tool calls push past the cap (#28)."""
    if query_fn is None:
        from claude_agent_sdk import query as query_fn
    from context_evals.agent_sdk import TurnCounter

    started = time.monotonic()
    turns = TurnCounter()
    try:
        result = asyncio.run(asyncio.wait_for(_drive(curator, opts, query_fn, turns), timeout=timeout_s))
    except TimeoutError:
        result = {"stop": f"timeout after {timeout_s}s"}
    result.setdefault("duration_ms", None)
    if result["duration_ms"] is None:
        result["duration_ms"] = int((time.monotonic() - started) * 1000)
    return {**result, "model_turns": turns.turns}


def summary(curator: Curator, result: dict, *, model: str, max_turns: int, budget_usd: float,
            started_at: str, model_requested: str | None = None) -> dict:
    """`model` is the pinned ID the agent ran on; `model_requested` the --model given (#28)."""
    from context_evals.agent_sdk import ISOLATION
    from context_evals.pricing import AGENT_UNIT_USD, aws_cost

    aws_calls = {k: curator.api_calls.get(k, 0) + curator.resolver.calls.get(k, 0)
                 for k in sorted(set(curator.api_calls) | set(curator.resolver.calls))}
    usd = aws_cost(aws_calls)
    by_op: dict[str, int] = {}
    for p in curator.proposals:
        by_op[p["op"]] = by_op.get(p["op"], 0) + 1
    return scrub({
        "curated_by": "agent", "model": model, "model_requested": model_requested or model,
        "models_observed": sorted(result.get("model_usage") or {}),
        "max_turns": max_turns, "budget_usd": budget_usd,
        "bedrock": os.environ.get("CLAUDE_CODE_USE_BEDROCK") == "1",
        "isolation": {**ISOLATION, "tools": list(TOOLS)},
        "started_at": started_at, "finished_at": now(curator.clock), "stop": result.get("stop"),
        "finished": curator.finished is not None, "agent_summary": curator.finished or result.get("summary"),
        # model_turns is what --max-turns caps; num_turns is the SDK's count (the prompt plus each tool result)
        "model_turns": result.get("model_turns"), "num_turns": result.get("num_turns"),
        "duration_ms": result.get("duration_ms"),
        "model_cost_usd": result.get("cost_usd"), "usage": result.get("usage") or {},
        "model_usage": result.get("model_usage") or {},
        "models_usage": models.usage(result.get("model_usage")),  # per-model shares, the background model's too
        "aws_context_calls": aws_calls, "aws_context_cost_usd": round(usd, 6),
        "aws_context_agent_units": round(usd / AGENT_UNIT_USD, 4),
        "tool_calls": len(curator.log), "documents_read": sorted(curator.read),
        "proposals": len(curator.proposals), "proposals_by_op": by_op,
        "edits_file": curator.out.name, "documents": str(curator.documents), "catalog_sha256": curator.catalog_sha256,
    })


# ---------------------------------------------------------------- CLI

def add_arguments(s) -> None:
    s.add_argument("--model", default=MODEL, help="the curator's model (default: %(default)s, as the arms)")
    s.add_argument("--max-turns", type=int, default=MAX_TURNS,
                   help="model turns: the agent's responses, each however many tool calls it makes (default: "
                        "%(default)s)")
    s.add_argument("--budget-usd", type=float, default=BUDGET_USD, help="model spend cap (default: %(default)s)")
    s.add_argument("--overwrite", action="store_true", help="replace an existing --out and its logs")


def main(args, sess=None, *, query_fn=None, clock=None) -> dict:
    from context_evals import aws, models

    model = models.resolve(args.model)  # refuses a bare name the CLI would resolve per machine, before any call
    out: Path = args.out
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")
    for f in (out.parent / LOG_FILE, out.parent / SUMMARY_FILE):
        if f.exists():
            if not args.overwrite:
                raise SystemExit(f"{f} exists; pass --overwrite to replace it")
            f.unlink()
    sess = sess or aws.session(args.profile, args.region, needed_by="curate propose")
    acid = args.agent_context_id or aws.agent_context_id(sess)
    ctx = AgentContext(sess.client("context"), None, None, acid)
    curator = Curator(args.documents, catalog_path(args), ctx, out, clock=clock)
    out.parent.mkdir(parents=True, exist_ok=True)
    if os.environ.get("CLAUDE_CODE_USE_BEDROCK") != "1":
        print("warning: CLAUDE_CODE_USE_BEDROCK isn't 1, so the model calls use Claude Code's default auth, not "
              "Bedrock as the arms do", file=sys.stderr)
    started_at = now(clock)
    opts = options(curator, model=model, max_turns=args.max_turns, budget_usd=args.budget_usd,
                   profile=args.profile, region=args.region)
    result = run(curator, opts, query_fn=query_fn)
    s = summary(curator, result, model=model, max_turns=args.max_turns, budget_usd=args.budget_usd,
                started_at=started_at, model_requested=args.model)
    models.warn_unexpected("the curator", model, s["models_observed"])
    (out.parent / SUMMARY_FILE).write_text(json.dumps(s, indent=1, default=str) + "\n")
    if not curator.proposals:
        print(f"the agent proposed no edits ({s['stop']}); {out} not written")
    else:
        print(f"{len(curator.proposals)} edits proposed in {out} ({s['stop']}, {s['model_turns']} of "
              f"{args.max_turns} turns, {s['tool_calls']} tool calls, model "
              f"${s['model_cost_usd'] or 0:.2f}, AWS Context ${s['aws_context_cost_usd']:.2f})")
        print(f"review them: context-evals curate plan --edits {out} --documents {args.documents} ...")
    print(f"tool calls in {out.parent / LOG_FILE}, summary in {out.parent / SUMMARY_FILE}")
    return s
