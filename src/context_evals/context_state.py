# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""An Agent Context's curated state, recorded once curation ends and checked while it's frozen (#28, Q148).

`context-evals context-state record` writes <run-dir>/context_state.json; `context-state check` reads the live
state again, prints what changed by section and exits non-zero on any change; `run --context-state FILE` refuses
to start or resume arms F and G against a changed Agent Context, and checks again when it ends.

`AgentContext.describe()` (what every run config records) hashes the mappings and connections only. Curation
changes more than that, so the state adds, all read with Get*/List* calls only:

  agent_context       describe() without its tool settings, plus GetAgentContext's status, timestamps and
                      settings (trace analysis, entity resolution, encryption, workforce sign-in)
  connections         each mapped connection's status, sync schedule and timestamps (GetConnection)
  change_sets         ListChangeSets, once per status (the API requires one), and per change set
                      ListChangeSetOperations: counts by operation type and a sha256 of the canonical operations,
                      except for settled system-generated change sets (SYSTEM_GENERATED, TERMINAL)
  curation_proposals  ListCurationProposals, once per status (also required)
  ontologies          GetOntology for each ontology the Agent Context maps (version, revision, timestamps and a
                      sha256 of its source), and its ListOntologies summary when listed; other ontologies in
                      the account are named, outside the hash
  curation_policies   ListCurationPolicies scoped to the Agent Context (id, versions, revision, timestamps)
  tasks               ListTasks (imports of data dictionaries, verified queries and ontologies)

Every list is paginated. ARNs are reduced to their own IDs and 12-digit numbers in messages are scrubbed, so no
account ID is recorded. `state_sha256` is over the canonical state without the volatile fields (VOLATILE): when
it was read and the calls made.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

from context_evals.agent_context import AgentContext, short_id

FILE = "context_state.json"
FORMAT = "context-evals.context-state/1"
# Top-level fields left out of state_sha256: they change on every read without the Agent Context changing.
VOLATILE = ("recorded_at", "calls", "state_sha256", "unhashed")
SECTIONS = ("agent_context", "connections", "change_sets", "curation_proposals", "ontologies",
            "curation_policies", "tasks")

# Change sets the service generates from the sources. Once PUBLISHED or FAILED they don't change, and there are
# thousands (3,266 on the Tallgrass benchmark), so their operations aren't read: their id, status and timestamps
# are still hashed, so a new or changed one still shows. A curator's edits (DIRECT_MODIFICATION, imports,
# accepted trace-analysis proposals) always have their operations read and hashed.
SYSTEM_GENERATED = frozenset({"DATA_SOURCE_EXTRACTION", "DATA_SOURCE_INGESTION", "ENTITY_RESOLUTION",
                              "ONTOLOGY_GROUNDING"})
TERMINAL = frozenset({"PUBLISHED", "FAILED"})

_ARN = re.compile(r"arn:aws[\w-]*:[\w-]+:[\w-]*:\d*:[^\s\"',;]+")
_ACCOUNT = re.compile(r"\b\d{12}\b")


# ---------------------------------------------------------------- reading

def _ts(v: Any) -> Any:
    """A timestamp as UTC ISO 8601, whether botocore parsed it (datetime) or not (a string, as from a stub)."""
    if isinstance(v, str):
        try:
            v = dt.datetime.fromisoformat(v.replace("Z", "+00:00"))
        except ValueError:
            return v
    if isinstance(v, dt.datetime):
        if v.tzinfo is None:
            v = v.replace(tzinfo=dt.timezone.utc)
        return v.astimezone(dt.timezone.utc).isoformat().replace("+00:00", "Z")
    return v


def _scrub(v: Any) -> Any:
    """No account IDs: every ARN becomes its own ID, every other 12-digit number is masked; timestamps are
    normalized."""
    if isinstance(v, dict):
        return {k: _scrub(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_scrub(x) for x in v]
    if isinstance(v, dt.datetime):
        return _ts(v)
    if isinstance(v, str):
        if v.startswith("arn:"):
            return short_id(v)
        return _ACCOUNT.sub("<account>", _ARN.sub(lambda m: short_id(m.group(0)), v))
    return v


def _drop_none(d: dict) -> dict:
    return {k: v for k, v in d.items() if v is not None}


def canonical(v: Any) -> str:
    return json.dumps(v, sort_keys=True, separators=(",", ":"), default=str)


def sha256(v: Any) -> str:
    return hashlib.sha256(canonical(v).encode()).hexdigest()


def state_sha256(state: dict) -> str:
    return sha256({k: v for k, v in state.items() if k not in VOLATILE})


class _Reader:
    def __init__(self, ctx: AgentContext) -> None:
        self.ctx, self.client = ctx, ctx.client
        self.calls: dict[str, int] = {}

    def _count(self, op: str, n: int = 1) -> None:
        self.calls[op] = self.calls.get(op, 0) + n

    def items(self, method: str, op: str, **params) -> list[dict]:
        """Every item of a paginated List* call."""
        out: list[dict] = []
        for page in self.client.get_paginator(method).paginate(**params):
            self._count(op)
            out += page.get("items", [])
        return out

    def enum(self, shape: str) -> list[str]:
        return list(self.client.meta.service_model.shape_for(shape).enum)


def read(ctx: AgentContext, *, clock=None) -> dict:
    """The Agent Context's curated state, read now. Get*/List* calls only. A fresh reader on `ctx`'s clients, so
    nothing an earlier read cached is reused."""
    ctx = AgentContext(ctx.client, ctx.runtime, ctx.agent, ctx.agent_context_id)
    r = _Reader(ctx)
    acid = ctx.agent_context_id
    ac = ctx.context()  # refuses an Agent Context that isn't ACTIVE
    r._count("GetAgentContext")
    described = ctx.describe()
    r._count("GetConnection", len(ctx.connections()))
    described.pop("tools", None)  # the harness's settings, not the Agent Context's state
    agent_context = {
        **described,
        "description": ac.get("description"),
        "status": ac.get("status"),
        "created_at": _ts(ac.get("createdAt")),
        "updated_at": _ts(ac.get("updatedAt")),
        "encryption": _drop_none({"mode": (ac.get("encryptionConfig") or {}).get("encryptionMode"),
                                  "key": (ac.get("encryptionConfig") or {}).get("keyArn")}),
        "trace_analysis": _drop_none({k: (ac.get("traceAnalysisConfig") or {}).get(k)
                                      for k in ("status", "includeContextAgentTraces")}),
        "entity_resolution": (ac.get("entityResolutionConfig") or {}).get("status"),
        "workforce_sign_in": (ac.get("workforceSignInConfig") or {}).get("status"),
        "trusted_identity_sources": len(ac.get("trustedIdentitySources") or []),
    }

    connections = []
    for c in ctx.connections():
        conn = c["connection"]
        connections.append(_drop_none({
            "connection_id": short_id(conn["id"]), "status": conn.get("status"),
            "sub_status": conn.get("subStatus"), "failure": (conn.get("failure") or {}).get("code"),
            "sync_schedule": conn.get("syncSchedule"), "created_at": _ts(conn.get("createdAt")),
            "updated_at": _ts(conn.get("updatedAt"))}))

    change_sets = []
    for status in r.enum("ChangeSetStatus"):
        for cs in r.items("list_change_sets", "ListChangeSets", agentContextId=acid, status=status):
            if cs.get("generatedBy") in SYSTEM_GENERATED and cs.get("status") in TERMINAL:
                operations: Any = "not read (system-generated, settled)"
            else:
                ops = r.items("list_change_set_operations", "ListChangeSetOperations", agentContextId=acid,
                              changeSetId=cs["id"])
                by_type: dict[str, int] = {}
                for op in ops:
                    for kind in op:
                        by_type[kind] = by_type.get(kind, 0) + 1
                operations = {"count": len(ops), "by_type": dict(sorted(by_type.items())),
                              # Sorted, so the hash doesn't depend on the order the API lists them in.
                              "sha256": sha256(sorted(canonical(op) for op in ops))}
            change_sets.append(_drop_none({
                "id": cs["id"], "status": cs.get("status"), "generated_by": cs.get("generatedBy"),
                "access_control": cs.get("accessControl"),
                "status_reason": (cs.get("statusReason") or {}).get("code"),
                "created_at": _ts(cs.get("createdAt")), "updated_at": _ts(cs.get("updatedAt")),
                "operations": operations}))

    proposals = []
    for status in r.enum("CurationProposalStatus"):
        for p in r.items("list_curation_proposals", "ListCurationProposals", agentContextId=acid, status=status):
            proposals.append(_drop_none({
                "id": p["id"], "change_set_id": p.get("changeSetId"), "status": p.get("status"),
                "revision_id": p.get("revisionId"), "generated_by": p.get("generatedBy"), "title": p.get("title"),
                "status_reason": p.get("statusReasonCode") or (p.get("statusReason") or {}).get("code"),
                "created_at": _ts(p.get("createdAt")), "updated_at": _ts(p.get("updatedAt")),
                "expires_at": _ts(p.get("expiresAt"))}))

    from botocore.exceptions import ClientError

    mapped = sorted({o["ontologyId"] for m in ac.get("connectionMappings", [])
                     for o in m.get("ontologyMappings", [])})
    listed = {short_id(o["id"]): o for o in r.items("list_ontologies", "ListOntologies")}
    ontologies = []
    for ident in mapped:
        r._count("GetOntology")
        try:
            o = ctx.client.get_ontology(ontologyId=ident, sourceFormat="TURTLE")
        except ClientError as e:  # recorded, not fatal: an error code is as stable as a definition
            ontologies.append({"id": short_id(ident), "error": e.response.get("Error", {}).get("Code", "error")})
            continue
        summary = listed.get(short_id(ident)) or {}
        ontologies.append(_drop_none({
            "id": short_id(ident), "name": o.get("name"), "status": o.get("status"), "version": o.get("version"),
            "revision_id": o.get("revisionId"), "derivation_version": o.get("derivationVersion"),
            "template": o.get("template"), "default_version": summary.get("defaultVersion"),
            "node_type_count": summary.get("nodeTypeCount"), "edge_type_count": summary.get("edgeTypeCount"),
            "created_at": _ts(o.get("createdAt")), "updated_at": _ts(o.get("updatedAt")),
            "published_at": _ts(o.get("publishedAt")),
            "validation_issues": len(o.get("validationIssues") or []),
            "source_format": o.get("sourceFormat"),
            "source_sha256": None if o.get("source") is None else hashlib.sha256(o["source"].encode()).hexdigest(),
        }))
    unmapped = sorted(set(listed) - {short_id(i) for i in mapped})

    policies = [_drop_none({
        "id": p["id"], "name": p.get("name"), "status": p.get("status"),
        "last_published_version": p.get("lastPublishedVersion"), "revision_id": p.get("revisionId"),
        "auto_reject_after_seconds": p.get("autoRejectAfterSeconds"),
        "created_at": _ts(p.get("createdAt")), "updated_at": _ts(p.get("updatedAt"))})
        for p in r.items("list_curation_policies", "ListCurationPolicies", agentContextId=acid)]

    tasks = [_drop_none({
        "id": t["id"], "type": t.get("type"), "status": t.get("status"),
        "status_reason": t.get("statusReasonCode"), "statistics": t.get("statistics"),
        "created_at": _ts(t.get("createdAt")), "updated_at": _ts(t.get("updatedAt"))})
        for t in r.items("list_tasks", "ListTasks", agentContextId=acid)]

    state = _scrub({
        "format": FORMAT,
        "agent_context_id": acid,
        "agent_context": agent_context,
        "connections": connections,
        "change_sets": sorted(change_sets, key=lambda c: c["id"]),
        "curation_proposals": sorted(proposals, key=lambda p: p["id"]),
        "ontologies": ontologies,
        "curation_policies": sorted(policies, key=lambda p: p["id"]),
        "tasks": sorted(tasks, key=lambda t: t["id"]),
    })
    state["state_sha256"] = state_sha256(state)
    state["recorded_at"] = _ts((clock or (lambda: dt.datetime.now(dt.timezone.utc)))())
    state["calls"] = dict(sorted(r.calls.items()))
    state["unhashed"] = {"unmapped_ontologies": [_scrub(u) for u in unmapped]}
    return state


def warnings(state: dict) -> list[str]:
    """What could change the state by itself while it's frozen."""
    out = []
    if (state["agent_context"].get("trace_analysis") or {}).get("status") == "ENABLED":
        out.append("trace analysis is ENABLED, so AWS Context can propose curation from other callers' traces")
    for c in state["connections"]:
        if c.get("sync_schedule"):
            out.append(f"connection {c['connection_id']} syncs on a schedule ({c['sync_schedule']})")
    if pending := [p["id"] for p in state["curation_proposals"] if p.get("status") == "PENDING_REVIEW"]:
        out.append(f"{len(pending)} curation proposals are pending review; leave them until the runs finish")
    if busy := [t["id"] for t in state["tasks"] if t.get("status") in ("PENDING", "IN_PROGRESS", "CANCELLING")]:
        out.append(f"{len(busy)} tasks are still running")
    return out


# ---------------------------------------------------------------- comparing

def load(path: Path) -> dict:
    """A recorded state, refused if it isn't one or was edited (its hash no longer matches its contents)."""
    try:
        state = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise SystemExit(f"--context-state {path}: {e}") from e
    if state.get("format") != FORMAT or "state_sha256" not in state:
        raise SystemExit(f"{path} isn't a recorded Agent Context state ({FORMAT}); write one with "
                         f"`context-state record`")
    if state_sha256(state) != state["state_sha256"]:
        raise SystemExit(f"{path} was edited: its state_sha256 doesn't match its contents")
    return state


def _key(section: str, item: dict) -> str:
    return str(item.get("id") or item.get("connection_id") or canonical(item))


def _flat(v: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(v, dict) and v:
        out: dict[str, Any] = {}
        for k, x in v.items():
            out.update(_flat(x, f"{prefix}.{k}" if prefix else k))
        return out
    return {prefix: v}


def _field_changes(old: dict, new: dict) -> list[str]:
    a, b = _flat(old), _flat(new)
    return [f"{k}: {a.get(k)!r} -> {b.get(k)!r}" for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]


def differences(recorded: dict, live: dict) -> dict[str, list[str]]:
    """What changed, by section; empty when the states hash the same."""
    out: dict[str, list[str]] = {}
    for section in SECTIONS:
        old, new = recorded.get(section), live.get(section)
        lines: list[str] = []
        if isinstance(old, list) and isinstance(new, list):
            a, b = {_key(section, i): i for i in old}, {_key(section, i): i for i in new}
            lines += [f"added {k}: {canonical(b[k])}" for k in sorted(set(b) - set(a))]
            lines += [f"removed {k}" for k in sorted(set(a) - set(b))]
            lines += [f"{k} {c}" for k in sorted(set(a) & set(b)) for c in _field_changes(a[k], b[k])]
        elif isinstance(old, dict) and isinstance(new, dict):
            lines += _field_changes(old, new)
        elif old != new:
            lines.append(f"{old!r} -> {new!r}")
        if lines:
            out[section] = lines
    for k in sorted((set(recorded) | set(live)) - set(SECTIONS) - set(VOLATILE)):
        if recorded.get(k) != live.get(k):
            out.setdefault("other", []).append(f"{k}: {recorded.get(k)!r} -> {live.get(k)!r}")
    if not out and state_sha256(recorded) != state_sha256(live):
        out["other"] = ["state_sha256 differs"]
    return out


def describe_differences(diffs: dict[str, list[str]], limit: int = 20) -> str:
    lines = []
    for section, changes in diffs.items():
        lines.append(f"{section}: {len(changes)} changed")
        lines += [f"  {c}" for c in changes[:limit]]
        if len(changes) > limit:
            lines.append(f"  ... and {len(changes) - limit} more")
    return "\n".join(lines)


def check(ctx: AgentContext, recorded: dict) -> tuple[dict, dict[str, list[str]]]:
    """The live state and how it differs from the recorded one. Refuses another Agent Context's record."""
    if recorded["agent_context_id"] != ctx.agent_context_id:
        raise SystemExit(f"the recorded state is Agent Context {recorded['agent_context_id']}'s, not "
                         f"{ctx.agent_context_id}'s")
    live = read(ctx)
    return live, differences(recorded, live)


# ---------------------------------------------------------------- run wiring

CHECKS_FILE = "context_state_checks.jsonl"


def run_config(recorded: dict) -> dict:
    """What run_config.json records: compared on resume, so a resume needs the same recorded state."""
    return {"agent_context_id": recorded["agent_context_id"], "state_sha256": recorded["state_sha256"],
            "recorded_at": recorded.get("recorded_at")}


def check_for_run(ctx: AgentContext, recorded: dict, out_dir: Path, phase: str) -> bool:
    """`run`'s check at the start and end of each invocation, appended to the run's context_state_checks.jsonl.
    At the start a changed state stops the run before any cell; at the end it's a warning (the cells already
    ran), and the report discloses it. The arms' context client makes one request per call (no SDK retries), so
    a throttled read stops the start (run again) and is a warning at the end, recorded as an error."""
    from botocore.exceptions import BotoCoreError, ClientError

    try:
        live, diffs = check(ctx, recorded)
    except (ClientError, BotoCoreError) as e:
        with (out_dir / CHECKS_FILE).open("a") as f:
            f.write(json.dumps({"phase": phase, "same": None, "error": _scrub(str(e))[:500]}) + "\n")
        msg = f"couldn't read the Agent Context's state to check it ({phase}): {_scrub(str(e))[:500]}"
        if phase == "start":
            raise SystemExit(msg + "; run again") from e
        print(f"warning: {msg}", file=sys.stderr)
        return False
    with (out_dir / CHECKS_FILE).open("a") as f:
        f.write(json.dumps({"phase": phase, "checked_at": live["recorded_at"], "state_sha256": live["state_sha256"],
                            "same": not diffs, "sections": sorted(diffs)}) + "\n")
    if diffs:
        msg = (f"the Agent Context {ctx.agent_context_id} changed since its state was recorded at "
               f"{recorded.get('recorded_at')} (#28: it's frozen until every run is done):\n"
               + describe_differences(diffs))
        if phase == "start":
            raise SystemExit(msg)
        print(f"warning ({phase}): {msg}", file=sys.stderr)
    return not diffs


def read_checks(run_dir: Path) -> list[dict]:
    path = Path(run_dir) / CHECKS_FILE
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# ---------------------------------------------------------------- CLI

def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("context-state", help="record an Agent Context's curated state, or check it hasn't changed "
                                             "(#28; read-only)")
    steps = p.add_subparsers(dest="step", required=True)
    for name, help_ in [("record", f"read the curated state and write <run-dir>/{FILE}"),
                        ("check", f"read it again and compare to <run-dir>/{FILE}; exits 1 on any change")]:
        s = steps.add_parser(name, help=help_)
        s.add_argument("--run-dir", required=True, type=Path, help=f"directory holding {FILE}")
        s.add_argument("--profile", help="AWS named profile (required; no default)")
        s.add_argument("--region", help="AWS Region of the Agent Context (required; no default)")
        s.add_argument("--agent-context-id", default=None,
                       help="the Agent Context; default: " + ("the one named tallgrass" if name == "record"
                                                              else "the recorded one"))
        if name == "record":
            s.add_argument("--overwrite", action="store_true",
                           help=f"replace an existing {FILE} (a re-record after a change hides the change)")


def reader(sess, agent_context_id: str) -> AgentContext:
    """An AgentContext for reading state. Its clients keep botocore's default retries: these calls aren't
    billed per call like the arms', so a throttle should be retried rather than fail the read."""
    return AgentContext(sess.client("context"), sess.client("bedrock-agent-runtime"), sess.client("bedrock-agent"),
                        agent_context_id)


def main(args: argparse.Namespace, sess=None) -> None:
    from context_evals import aws

    path = args.run_dir / FILE
    sess = sess or aws.session(args.profile, args.region, needed_by="context-state")
    if args.step == "record":
        if path.exists() and not args.overwrite:
            raise SystemExit(f"{path} exists; check it with `context-state check`, or pass --overwrite")
        state = read(reader(sess, args.agent_context_id or aws.agent_context_id(sess)))
        args.run_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state, indent=1, sort_keys=True) + "\n")
        print(summary(state))
        for w in warnings(state):
            print(f"warning: {w}", file=sys.stderr)
        print(f"wrote {path}; check it with `context-state check --run-dir {args.run_dir}`")
        return
    recorded = load(path)
    acid = args.agent_context_id or recorded["agent_context_id"]
    live, diffs = check(reader(sess, acid), recorded)
    if diffs:
        print(f"CHANGED: Agent Context {acid} differs from {path} (recorded {recorded.get('recorded_at')}, "
              f"state {recorded['state_sha256'][:12]}, now {live['state_sha256'][:12]})")
        print(describe_differences(diffs))
        raise SystemExit(1)
    print(f"unchanged: Agent Context {acid} matches {path} (state {recorded['state_sha256'][:12]}, recorded "
          f"{recorded.get('recorded_at')}, checked {live['recorded_at']})")


def summary(state: dict) -> str:
    ac = state["agent_context"]
    by_status: dict[str, int] = {}
    for p in state["curation_proposals"]:
        by_status[p.get("status", "?")] = by_status.get(p.get("status", "?"), 0) + 1
    read = [c for c in state["change_sets"] if isinstance(c["operations"], dict)]
    ops = sum(c["operations"]["count"] for c in read)
    return (f"Agent Context {ac.get('name')} ({state['agent_context_id']}), state {state['state_sha256'][:12]}: "
            f"{len(state['connections'])} connections, {len(state['change_sets'])} change sets "
            f"({len(read)} read: {ops} operations), "
            f"{len(state['curation_proposals'])} curation proposals "
            f"({', '.join(f'{n} {s}' for s, n in sorted(by_status.items())) or 'none'}), "
            f"{len(state['ontologies'])} mapped ontologies, {len(state['curation_policies'])} curation policies, "
            f"{len(state['tasks'])} tasks; {sum(state['calls'].values())} read-only calls")
