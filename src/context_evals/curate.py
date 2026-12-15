# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Curation by file (#28, Q152, Q153): an edits file (YAML), checked against its sources and resolved against
the Agent Context. Read-only: this module parses, validates, looks entities up and plans. The one write,
CreateChangeSet, is in curate_apply.py.

  context-evals curate plan  --edits FILE --documents DIR ...   resolve every entry and print what would change
  context-evals curate apply --edits FILE --documents DIR ...   the same, then one CreateChangeSet (curate_apply)

An edits file is a YAML list. Each entry is one of:

  - op: update                        # set attributes on an entity (an UpdateOperation: a merge)
    entity: {name: ord_hdr, type: "AWS::CONTEXT::TABLE"}     # or {column: ord_hdr.ord_sts_cd}
    set: {description: "..."}
    source: ops-data-warehouse-quick-reference.md            # under --documents, or catalog:<table>[.<column>]
    note: "optional"
  - op: put                           # add a relationship between two existing entities
    from: {column: ord_ln.ord_id}
    to: {column: ord_hdr.ord_id}
    edgeType: REFERENCES
    source: catalog:ord_ln.ord_id
  - op: delete                        # remove a relationship
    from: {...}
    to: {...}
    edgeType: ...
    source: tickets/TKT-2207.md

Every entry cites a source the other arms can see (Q146): a document under the benchmark's documents directory
(arms C and D) or a catalog entry (arm B). Edits go into AWS Context only, never Glue (Q152): Glue is arm B's
source and the question writer's.

Entities are found by exact name and type with SearchAgentContext (look-alikes such as ord_hdr_test exist, so a
near match is never taken); a column is found from its table with TraverseAgentContext over HAS_COLUMN. Node IDs
are used as AWS Context returns them, never built. They hold the account ID, so they reach only the API
request: anything printed or written is scrubbed.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from context_evals.context_state import _scrub
from context_evals.knowledge import DOCUMENT_SUFFIXES

APPLIED_FILE = "applied.jsonl"
TABLE_TYPE = "AWS::CONTEXT::TABLE"
HAS_COLUMN = "HAS_COLUMN"
MAX_OPERATIONS = 1000  # per change set (ChangeSetOperationList max)
MAX_PROPERTIES = 50  # per operation (Metadata max)
MAX_STRING = 2048  # MetadataStringValue max
SEARCH_RESULTS = 50  # SearchAgentContext's max
TRAVERSE_RESULTS = 1000  # TraverseAgentContext's max
OPS = ("update", "put", "delete")
_EDGE_TYPE = re.compile(r"[A-Z][A-Z0-9_]*(::[A-Z][A-Z0-9_]*)*")
# Keys an edit may not set: reserved by the service, or identity-like (AWS Context builds a node's ID from its
# type and identity properties, so changing one could write a new node instead of updating this one).
RESERVED_KEYS = frozenset({"nodeType", "nodeName", "edgeType", "name", "entityId"})
_IDENTITY_LIKE = re.compile(r"(Arn|arn|Id|ID)$")
# Description-like keys. Arm F's search shows longDescription before description, so the plan warns when an
# edit sets one while the node carries the other.
DESCRIPTION_KEYS = ("longDescription", "description", "shortDescription")
# Effective statuses: an applied entry in one of these isn't sent again.
EFFECTIVE = ("PUBLISHED", "PENDING", "AUTHORIZED", "DRAFT")

_ACCOUNT = re.compile(r"(?<!\d)\d{12}(?!\d)")


def scrub(v: Any) -> Any:
    """No account IDs in anything printed or written: context_state's scrubbing, after decoding the URL-encoded
    ARNs inside node IDs (glueTable:arn%3Aaws%3Aglue%3A...%3A<account>%3Atable%2F...), where a 12-digit account
    sits between word characters and context_state's \\b pattern wouldn't see it."""
    if isinstance(v, dict):
        return {k: scrub(x) for k, x in v.items()}
    if isinstance(v, list):
        return [scrub(x) for x in v]
    if isinstance(v, str):
        return _ACCOUNT.sub("<account>", unquote(v) if "%3A" in v or "%2F" in v else v)
    return _scrub(v)


# ---------------------------------------------------------------- sources

def document_path(root: Path, rel: Any) -> Path:
    """A document under `root` by its relative path: no absolute path, no `..`, no symlink anywhere on the way,
    an .md or .txt file. Raises ValueError saying why not."""
    if not isinstance(rel, str) or not rel.strip():
        raise ValueError("a document path must be a non-empty string")
    p = Path(rel)
    if p.is_absolute() or rel.startswith(("/", "~")) or "\\" in rel:
        raise ValueError(f"{rel!r}: give a path relative to the documents directory")
    if ".." in p.parts:
        raise ValueError(f"{rel!r}: '..' isn't allowed")
    root = Path(root)
    cur = root
    for part in p.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"{rel!r}: symlinks aren't followed")
    if not cur.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"{rel!r}: not under the documents directory")
    if not cur.is_file():
        raise ValueError(f"{rel!r}: no such document")
    if cur.suffix not in DOCUMENT_SUFFIXES:
        raise ValueError(f"{rel!r}: not a document ({' or '.join(DOCUMENT_SUFFIXES)})")
    return cur


def list_documents(root: Path) -> list[str]:
    """Every document under `root`, as arm C reads them (.md and .txt, recursively), without following
    symlinks."""
    root = Path(root)
    out = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        try:
            document_path(root, rel)
        except ValueError:
            continue
        out.append(rel)
    return out


def load_catalog(path: Path | None) -> dict | None:
    """The benchmark catalog (arm B's catalog.json): {table: {"description", "columns": {...}}}."""
    if path is None or not Path(path).is_file():
        return None
    data = json.loads(Path(path).read_text())
    if not isinstance(data.get("tables"), dict):
        raise SystemExit(f"{path}: not a catalog (expected a 'tables' object)")
    return data


def check_source(source: Any, documents: Path, catalog: dict | None, *, read: set[str] | None = None) -> str | None:
    """Why `source` isn't a valid citation, or None. `read`, when given, is the documents an agent read: it may
    cite only those."""
    if not isinstance(source, str) or not source.strip():
        return "source is required: a document path under --documents, or catalog:<table>[.<column>]"
    if source.startswith("catalog:"):
        ref = source[len("catalog:"):]
        if catalog is None:
            return f"source {source!r}: no catalog to check it against (pass --catalog)"
        table, _, column = ref.partition(".")
        t = catalog["tables"].get(table)
        if t is None:
            return f"source {source!r}: no table {table!r} in the catalog"
        if column and column not in (t.get("columns") or {}):
            return f"source {source!r}: table {table!r} has no column {column!r} in the catalog"
        return None
    try:
        document_path(documents, source)
    except ValueError as e:
        return f"source: {e}"
    if read is not None and source not in read:
        return f"source {source!r}: cite only a document you have read"
    return None


# ---------------------------------------------------------------- the edits file

@dataclass(frozen=True)
class Ref:
    """An entity named in an edits file: a node by name and type, or a column as table.column."""
    name: str
    type: str | None = None
    column: bool = False

    @property
    def key(self) -> str:
        return f"column:{self.name}" if self.column else f"{self.type}:{self.name}"

    def __str__(self) -> str:
        return f"column {self.name}" if self.column else f"{self.type} {self.name}"

    def as_dict(self) -> dict:
        return {"column": self.name} if self.column else {"name": self.name, "type": self.type}


@dataclass
class Edit:
    index: int  # 1-based position in the file
    op: str
    source: str
    note: str | None = None
    entity: Ref | None = None  # update
    set: dict = field(default_factory=dict)  # update
    from_: Ref | None = None  # put / delete
    to: Ref | None = None
    edge_type: str | None = None

    def record(self) -> dict:
        """The entry as applied.jsonl keeps it: names, never node IDs."""
        out: dict = {"op": self.op}
        if self.op == "update":
            out |= {"entity": self.entity.as_dict(), "set": self.set}
        else:
            out |= {"from": self.from_.as_dict(), "to": self.to.as_dict(), "edgeType": self.edge_type}
        out["source"] = self.source
        if self.note:
            out["note"] = self.note
        return out


def _ref(v: Any, where: str, problems: list[str]) -> Ref | None:
    if not isinstance(v, dict):
        problems.append(f"{where}: expected {{name, type}} or {{column: table.column}}")
        return None
    unknown = set(v) - {"name", "type", "column"}
    if unknown:
        problems.append(f"{where}: unknown keys {sorted(unknown)}")
    if "column" in v:
        col = v["column"]
        if "name" in v:
            problems.append(f"{where}: give name or column, not both")
        if not isinstance(col, str) or col.count(".") != 1 or not all(col.split(".")):
            problems.append(f"{where}: column must be table.column, got {col!r}")
            return None
        if v.get("type") is not None and not isinstance(v.get("type"), str):
            problems.append(f"{where}: type must be a string")
        return Ref(col, v.get("type"), column=True)
    name, type_ = v.get("name"), v.get("type")
    if not isinstance(name, str) or not name.strip():
        problems.append(f"{where}: name is required")
        return None
    if not isinstance(type_, str) or not type_.strip():
        problems.append(f"{where}: type is required (for example {TABLE_TYPE})")
        return None
    return Ref(name, type_)


def _check_value(key: str, v: Any, where: str, problems: list[str]) -> None:
    if isinstance(v, str):
        if len(v) > MAX_STRING:
            problems.append(f"{where}: {key} is {len(v)} characters; AWS Context takes up to {MAX_STRING}")
        if not v.strip():
            problems.append(f"{where}: {key} is empty")
    elif isinstance(v, (bool, int, float)):
        pass
    elif isinstance(v, list) and all(isinstance(x, str) for x in v):
        if len(v) > 1000 or any(len(x) > MAX_STRING for x in v):
            problems.append(f"{where}: {key} is over AWS Context's list limits (1,000 items of {MAX_STRING})")
    else:
        problems.append(f"{where}: {key} must be a string, number, boolean or list of strings")


def check_entry(entry: Any, where: str, documents: Path, catalog: dict | None, *,
                read: set[str] | None = None) -> tuple[Edit | None, list[str]]:
    """One edits-file entry, checked. Returns the edit (None if it can't be read) and every problem found."""
    problems: list[str] = []
    if not isinstance(entry, dict):
        return None, [f"{where}: expected a mapping"]
    op = entry.get("op")
    if op not in OPS:
        return None, [f"{where}: op must be one of {', '.join(OPS)} (got {op!r})"]
    allowed = {"op", "source", "note"} | ({"entity", "set"} if op == "update" else {"from", "to", "edgeType"})
    if unknown := sorted(set(entry) - allowed):
        problems.append(f"{where}: unknown keys {unknown} for op {op}")
    if (p := check_source(entry.get("source"), documents, catalog, read=read)):
        problems.append(f"{where}: {p}")
    note = entry.get("note")
    if note is not None and not isinstance(note, str):
        problems.append(f"{where}: note must be a string")
    index = int(where.rsplit(" ", 1)[-1]) if where.rsplit(" ", 1)[-1].isdigit() else 0
    edit = Edit(index=index, op=op, source=str(entry.get("source")), note=note)
    if op == "update":
        edit.entity = _ref(entry.get("entity"), f"{where}: entity", problems)
        s = entry.get("set")
        if not isinstance(s, dict) or not s:
            problems.append(f"{where}: set must name at least one attribute, as {{description: ...}}")
        else:
            for k, v in s.items():
                if not isinstance(k, str) or not 1 <= len(k) <= 128:
                    problems.append(f"{where}: attribute names are 1 to 128 characters ({k!r})")
                    continue
                if k in RESERVED_KEYS or k.startswith(("aws:", "~")) or _IDENTITY_LIKE.search(k):
                    problems.append(f"{where}: {k!r} can't be set: it's reserved or identity-like (AWS Context "
                                    f"builds a node's ID from its identity properties)")
                _check_value(k, v, f"{where}: set", problems)
            edit.set = dict(s)
    else:
        edit.from_ = _ref(entry.get("from"), f"{where}: from", problems)
        edit.to = _ref(entry.get("to"), f"{where}: to", problems)
        et = entry.get("edgeType")
        if not isinstance(et, str) or len(et) > 128 or not _EDGE_TYPE.fullmatch(et):
            problems.append(f"{where}: edgeType must be up to 128 characters of uppercase segments separated by "
                            f"::, such as REFERENCES (got {et!r})")
        elif et == "MAPPED_TO":
            problems.append(f"{where}: edgeType MAPPED_TO is reserved for AWS Context's ontology links")
        edit.edge_type = et
        if edit.from_ and edit.to and edit.from_ == edit.to:
            problems.append(f"{where}: from and to are the same entity")
    return (edit if not problems else None), problems


def load_edits(path: Path, documents: Path, catalog: dict | None) -> list[Edit]:
    """Every entry of an edits file, or SystemExit listing every problem in it: one bad entry refuses the file."""
    import yaml

    path = Path(path)
    if not Path(documents).is_dir():
        raise SystemExit(f"--documents {documents}: not a directory")
    try:
        data = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as e:
        raise SystemExit(f"--edits {path}: {e}") from e
    if not isinstance(data, list) or not data:
        raise SystemExit(f"--edits {path}: expected a non-empty YAML list of edits")
    edits, problems = [], []
    for i, entry in enumerate(data, 1):
        edit, ps = check_entry(entry, f"entry {i}", documents, catalog)
        problems += ps
        if edit:
            edits.append(edit)
    seen: dict[tuple, int] = {}
    for e in edits:
        keys = ([("update", e.entity.key, k) for k in e.set] if e.op == "update"
                else [("edge", e.from_.key, e.to.key, e.edge_type)])
        for k in keys:
            if k in seen:
                problems.append(f"entry {e.index}: repeats entry {seen[k]} ({' '.join(map(str, k))})")
            seen.setdefault(k, e.index)
    if problems:
        raise SystemExit(f"--edits {path}: refused, {len(problems)} problems:\n" + "\n".join(f"  {p}"
                                                                                               for p in problems))
    return edits


# ---------------------------------------------------------------- resolving against the Agent Context

@dataclass
class Node:
    node_id: str  # as AWS Context returns it; holds the account ID, so only ever sent, never shown unscrubbed
    type: str
    name: str
    properties: dict  # raw, wrapped ({"stringValue": ...}), as SearchAgentContext / TraverseAgentContext return

    def value(self, key: str) -> Any:
        v = self.properties.get(key)
        return next(iter(v.values())) if isinstance(v, dict) and len(v) == 1 else v


def _prop(props: dict | None, key: str) -> Any:
    v = (props or {}).get(key)
    return next(iter(v.values())) if isinstance(v, dict) and len(v) == 1 else v


class Resolver:
    """Finds entities by exact name and type, read-only, caching what it reads. Calls SearchAgentContext,
    TraverseAgentContext and GetChangeSet only."""

    def __init__(self, client, agent_context_id: str) -> None:
        self.client, self.agent_context_id = client, agent_context_id
        self.calls: dict[str, int] = {}
        self._search: dict[str, list[dict]] = {}
        self._out: dict[str, list[dict]] = {}
        self._nodes: dict[str, Node] = {}

    def _count(self, op: str) -> None:
        self.calls[op] = self.calls.get(op, 0) + 1

    def _search_items(self, query: str, search_type: str) -> list[dict]:
        key = f"{search_type}:{query}"
        if key not in self._search:
            self._count("SearchAgentContext")
            res = self.client.search_agent_context(agentContextId=self.agent_context_id, query=query,
                                                   searchType=search_type, maxResults=SEARCH_RESULTS)
            if res.get("authorizationRequired"):
                raise SystemExit(f"AWS Context needs authorization: {res['authorizationRequired'].get('message')}")
            self._search[key] = res.get("items", [])
        return self._search[key]

    def outgoing(self, node_id: str) -> list[dict]:
        """Every neighbor one hop out of a node, with the edge to it."""
        if node_id not in self._out:
            items: list[dict] = []
            kwargs: dict = {}
            while True:
                self._count("TraverseAgentContext")
                res = self.client.traverse_agent_context(
                    agentContextId=self.agent_context_id, nodeId=node_id, maxResults=TRAVERSE_RESULTS,
                    traversalStrategy={"direction": "OUTGOING", "maxDepth": 1}, **kwargs)
                items += res.get("items", [])
                if not res.get("nextToken"):
                    break
                kwargs["nextToken"] = res["nextToken"]
            self._out[node_id] = items
        return self._out[node_id]

    def find(self, name: str, type_: str) -> Node:
        """The one node with exactly this name and type. Searches AUTO, then KEYWORD if AUTO's 50 results hold
        no exact match. Refuses no match and more than one."""
        matches: dict[str, dict] = {}
        near: set[str] = set()
        for search_type in ("AUTO", "KEYWORD"):
            for it in self._search_items(name, search_type):
                if it.get("entityType", "NODE") != "NODE" or not it.get("nodeId"):
                    continue
                p = it.get("properties") or {}
                n, t = _prop(p, "name"), _prop(p, "nodeType")
                if n == name and t == type_:
                    matches[it["nodeId"]] = it
                elif isinstance(n, str) and (name in n or n in name):
                    near.add(f"{n} ({t})")
            if matches:
                break
        if not matches:
            hint = f"; near: {', '.join(sorted(near)[:8])}" if near else ""
            raise LookupError(f"no {type_} named {name!r} in the Agent Context's search results{hint}")
        if len(matches) > 1:
            raise LookupError(f"{len(matches)} {type_} nodes are named {name!r}: "
                              f"{', '.join(scrub(sorted(matches)))}; refusing to guess")
        node_id, it = next(iter(matches.items()))
        return Node(node_id, type_, name, dict(it.get("properties") or {}))

    def column(self, table_column: str, type_: str | None = None) -> Node:
        """A column, from its table's HAS_COLUMN edges."""
        table, _, column = table_column.partition(".")
        t = self.find(table, TABLE_TYPE)
        found = []
        for n in self.outgoing(t.node_id):
            edges = [_prop(e.get("properties"), "edgeType") for e in n.get("pathEdges") or []]
            if not any(str(e).split("::")[-1] == HAS_COLUMN for e in edges if e):
                continue
            p = n.get("properties") or {}
            if _prop(p, "name") == column and (type_ is None or _prop(p, "nodeType") == type_):
                found.append(n)
        if not found:
            raise LookupError(f"table {table!r} has no {HAS_COLUMN} edge to a column named {column!r}"
                              + (f" of type {type_}" if type_ else ""))
        if len({n["nodeId"] for n in found}) > 1:
            raise LookupError(f"table {table!r} has {len(found)} columns named {column!r}; refusing to guess")
        n = found[0]
        return Node(n["nodeId"], str(_prop(n.get("properties"), "nodeType") or ""), table_column,
                    dict(n.get("properties") or {}))

    def resolve(self, ref: Ref) -> Node:
        if ref.key not in self._nodes:
            self._nodes[ref.key] = self.column(ref.name, ref.type) if ref.column else self.find(ref.name, ref.type)
        return self._nodes[ref.key]

    def edge_types(self, a: Node, b: Node) -> list[str]:
        """The types of the edges from a to b, as stored."""
        out = []
        for n in self.outgoing(a.node_id):
            if n.get("nodeId") != b.node_id:
                continue
            for e in n.get("pathEdges") or []:
                eid = e.get("edgeId") or {}
                if eid.get("from") == a.node_id and eid.get("to") == b.node_id:
                    if (t := _prop(e.get("properties"), "edgeType")):
                        out.append(str(t))
        return sorted(set(out))

    def change_set_status(self, change_set_id: str) -> str:
        self._count("GetChangeSet")
        return self.client.get_change_set(agentContextId=self.agent_context_id, changeSetId=change_set_id)["status"]


# ---------------------------------------------------------------- planning

def wrap(value: Any, existing: dict | None = None) -> dict:
    """A value as AWS Context's AnyValue, keeping the existing property's member when it fits."""
    if isinstance(existing, dict) and len(existing) == 1:
        member = next(iter(existing))
        fits = {"stringValue": str, "boolValue": bool, "intValue": int, "longValue": int,
                "floatValue": float, "doubleValue": float, "stringListValue": list}.get(member)
        if fits and isinstance(value, fits) and not (fits is int and isinstance(value, bool)):
            return {member: value}
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"longValue": value}
    if isinstance(value, float):
        return {"doubleValue": value}
    if isinstance(value, list):
        return {"stringListValue": value}
    return {"stringValue": value}


@dataclass
class Planned:
    edit: Edit
    operation: dict | None  # the ChangeSetOperation to send; None when nothing is left to send
    lines: list[str]  # what the plan prints, scrubbed
    skipped: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    sent_set: dict = field(default_factory=dict)  # update: the attributes actually sent


def read_applied(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def _applied_status(records: list[dict], resolver: Resolver, match) -> tuple[str, str] | None:
    """The latest effective (change set id, status) among applied records that `match`, refreshing PENDING ones
    with GetChangeSet; None if none is still in effect (all rejected or failed, or never applied)."""
    for r in reversed(records):
        if not match(r):
            continue
        status = r.get("status")
        if status in ("PENDING", "AUTHORIZED", "DRAFT") and r.get("change_set_id"):
            status = resolver.change_set_status(r["change_set_id"])
        if status in EFFECTIVE:
            return r.get("change_set_id"), status
    return None


def _short(v: Any, n: int = 160) -> str:
    s = json.dumps(scrub(v), ensure_ascii=False) if v is not None else "(not set)"
    return s if len(s) <= n else s[:n - 1] + "…\""


def plan_edit(edit: Edit, resolver: Resolver, applied: list[dict]) -> Planned:
    """One entry, resolved: the operation to send (or None) and what to print. Raises LookupError when an
    entity can't be found exactly."""
    lines = [f"[{edit.index}] {edit.op}"]
    if edit.op == "update":
        node = resolver.resolve(edit.entity)
        lines[0] += f" {edit.entity} (node {scrub(node.node_id)})"
        planned = Planned(edit, None, lines)
        for key, value in edit.set.items():
            current = node.value(key)
            if current == value:
                planned.skipped.append(key)
                lines.append(f"    {key}: already {_short(value)}; skipped")
                continue
            prior = _applied_status(applied, resolver, lambda r, k=key, v=value: r.get("op") == "update"
                                    and r.get("entity") == edit.entity.as_dict() and (r.get("set") or {}).get(k) == v)
            if prior:
                planned.skipped.append(key)
                lines.append(f"    {key}: already applied in change set {prior[0]} ({prior[1]}); skipped"
                             + ("; search can lag a few minutes behind a change" if prior[1] == "PUBLISHED" else ""))
                continue
            lines.append(f"    {key}: {_short(current)}\n      -> {_short(value)}")
            planned.sent_set[key] = value
            if key in DESCRIPTION_KEYS:
                others = [k for k in DESCRIPTION_KEYS if k != key and node.value(k)]
                if "longDescription" in others:
                    planned.warnings.append(f"the node also has longDescription, which arm F's search shows "
                                            f"before {key}: {_short(node.value('longDescription'), 100)}")
        if planned.sent_set:
            # AWS Context builds a node's ID from its type and identity properties and ignores entity.nodeId, so
            # an update that left an identity property out could write a new node. Which properties are the
            # identity isn't in the service model, so every other property the node already has is sent back
            # unchanged (a merge, so a no-op on those), with the type.
            carried = {k: v for k, v in node.properties.items()
                       if k not in planned.sent_set and k != "nodeType" and not k.startswith(("aws:", "~"))
                       and isinstance(v, dict) and len(v) == 1}
            props = {"nodeType": {"stringValue": node.type}, **carried,
                     **{k: wrap(v, node.properties.get(k)) for k, v in planned.sent_set.items()}}
            if len(props) > MAX_PROPERTIES:
                raise LookupError(f"{edit.entity}: {len(props)} properties with the ones carried unchanged; AWS "
                                  f"Context takes {MAX_PROPERTIES} per operation")
            planned.operation = {"update": {"entity": {"nodeId": node.node_id}, "properties": props}}
            if carried:
                lines.append(f"    sent back unchanged (the node's identity isn't known offline): "
                             f"{', '.join(sorted(carried))}")
    else:
        a, b = resolver.resolve(edit.from_), resolver.resolve(edit.to)
        lines[0] += (f" edge {edit.edge_type}: {edit.from_} (node {scrub(a.node_id)}) -> {edit.to} "
                     f"(node {scrub(b.node_id)})")
        planned = Planned(edit, None, lines)
        existing = resolver.edge_types(a, b)
        same = [t for t in existing if t == edit.edge_type or t.split("::")[-1] == edit.edge_type]
        lines.append(f"    edges now from {edit.from_.name} to {edit.to.name}: {', '.join(existing) or 'none'}")
        prior = _applied_status(applied, resolver, lambda r: r.get("op") == edit.op
                                and r.get("from") == edit.from_.as_dict() and r.get("to") == edit.to.as_dict()
                                and r.get("edgeType") == edit.edge_type)
        if edit.op == "put":
            if same:
                planned.skipped.append("edge")
                lines.append(f"    the edge exists ({', '.join(same)}); skipped")
            elif prior:
                planned.skipped.append("edge")
                lines.append(f"    already applied in change set {prior[0]} ({prior[1]}); skipped")
            else:
                planned.operation = {"put": {"entity": {"edgeId": {"from": a.node_id, "to": b.node_id}},
                                             "properties": {"edgeType": {"stringValue": edit.edge_type}}}}
                lines.append(f"    -> add {edit.edge_type}")
        else:
            if prior:  # checked first: search can lag behind the delete
                planned.skipped.append("edge")
                lines.append(f"    already removed in change set {prior[0]} ({prior[1]}); skipped")
            elif same:
                if len(same) > 1:
                    raise LookupError(f"entry {edit.index}: {len(same)} edges match {edit.edge_type} "
                                      f"({', '.join(same)}); name the stored type exactly")
                planned.operation = {"delete": {"entity": {"edgeId": {"from": a.node_id, "to": b.node_id}},
                                                "properties": {"edgeType": {"stringValue": same[0]}}}}
                lines.append(f"    -> remove {same[0]}")
            else:
                raise LookupError(f"entry {edit.index}: no {edit.edge_type} edge from {edit.from_} to {edit.to} "
                                  f"to remove")
    lines.append(f"    source: {edit.source}" + (f"\n    note: {edit.note}" if edit.note else ""))
    lines += [f"    warning: {w}" for w in planned.warnings]
    return planned


def plan(edits: list[Edit], resolver: Resolver, applied: list[dict]) -> list[Planned]:
    """Every entry resolved, or SystemExit listing every entry that couldn't be (none is sent then)."""
    out, problems = [], []
    for e in edits:
        try:
            out.append(plan_edit(e, resolver, applied))
        except LookupError as err:
            problems.append(f"entry {e.index}: {scrub(str(err))}")
    if problems:
        raise SystemExit(f"refused, {len(problems)} entries couldn't be resolved exactly:\n"
                         + "\n".join(f"  {p}" for p in problems))
    return out


def describe_plan(planned: list[Planned], resolver: Resolver) -> str:
    sending = [p for p in planned if p.operation]
    lines = [ln for p in planned for ln in p.lines]
    lines.append(f"{len(sending)} operations to send, {len(planned) - len(sending)} entries with nothing to send; "
                 f"{sum(resolver.calls.values())} read-only calls ({', '.join(f'{n} {k}' for k, n in sorted(resolver.calls.items()))})")
    return scrub("\n".join(lines))


# ---------------------------------------------------------------- CLI

def add_parser(sub) -> None:
    p = sub.add_parser("curate", help="curate the Agent Context from an edits file (#28, Q153): plan is read-only, "
                                      "apply sends one CreateChangeSet; propose has an isolated agent write the file")
    steps = p.add_subparsers(dest="step", required=True)
    for name, help_ in [("plan", "resolve every edit and print what would change (read-only)"),
                        ("apply", "plan, confirm, send CreateChangeSet, and append to <edits dir>/applied.jsonl")]:
        s = steps.add_parser(name, help=help_)
        s.add_argument("--edits", required=True, type=Path, help="the edits file (YAML)")
        _common(s)
        if name == "apply":
            s.add_argument("--yes", action="store_true", help="don't ask for confirmation")
    s = steps.add_parser("propose", help="run one isolated agent that reads the documents, the catalog and the "
                                         "Agent Context (read-only) and writes an edits file for a person to review")
    s.add_argument("--out", required=True, type=Path, help="the edits file to write (YAML)")
    _common(s)
    from context_evals import curate_agent

    curate_agent.add_arguments(s)


def _common(s) -> None:
    s.add_argument("--documents", required=True, type=Path,
                   help="the benchmark's documents directory (arm C's), which document sources are relative to")
    s.add_argument("--catalog", type=Path, default=None,
                   help="the benchmark catalog (arm B's catalog.json) for catalog: sources; default: catalog.json "
                        "beside --documents")
    s.add_argument("--profile", help="AWS named profile (required; no default)")
    s.add_argument("--region", help="AWS Region of the Agent Context (required; no default)")
    s.add_argument("--agent-context-id", default=None, help="the Agent Context; default: the one named tallgrass")


def catalog_path(args) -> Path:
    return args.catalog or Path(args.documents).parent / "catalog.json"


def main(args, sess=None, *, confirm=input, clock=None) -> None:
    from context_evals import aws

    if args.step == "propose":
        from context_evals import curate_agent

        curate_agent.main(args, sess)
        return
    catalog = load_catalog(catalog_path(args))
    edits = load_edits(args.edits, args.documents, catalog)
    sess = sess or aws.session(args.profile, args.region, needed_by=f"curate {args.step}")
    acid = args.agent_context_id or aws.agent_context_id(sess)
    resolver = Resolver(sess.client("context"), acid)
    applied = read_applied(args.edits.parent / APPLIED_FILE)
    planned = plan(edits, resolver, applied)
    print(f"Agent Context {acid}, {len(edits)} entries from {args.edits}:")
    print(describe_plan(planned, resolver))
    if args.step == "plan":
        return
    from context_evals import curate_apply

    curate_apply.apply(planned, sess.client("context"), acid, args.edits.parent / APPLIED_FILE,
                       yes=args.yes, confirm=confirm, clock=clock)


def now(clock=None) -> str:
    return (clock or (lambda: dt.datetime.now(dt.timezone.utc)))().isoformat().replace("+00:00", "Z")
