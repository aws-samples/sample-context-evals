# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""`curate apply`'s one write: the planned operations as CreateChangeSet calls (#28, Q153).

Kept apart from curate.py so that module stays read-only (it's in the forbidden-operations test) and this one's
only state-changing operation is CreateChangeSet. Up to 1,000 operations go in one change set; more are split.
Each change set's id and status are printed and appended, scrubbed, to <edits dir>/applied.jsonl with the
entries it carried, so a re-apply skips them.

A change set may touch entities of only one source (found live: "A change can touch entities of at most one
source"). For the Glue catalog a source is one table: the table node and its columns. So operations are grouped
by the sources they touch, one change set per group. A relationship between two tables' columns touches two
sources and goes alone. A failed change set is reported and the rest still go; a re-apply retries the failures.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from urllib.parse import unquote

from context_evals.curate import MAX_OPERATIONS, Planned, now, scrub


def client_token(acid: str, operations: list[dict]) -> str:
    """The same operations get the same token, so a retried apply doesn't create a second change set."""
    body = json.dumps({"agentContextId": acid, "operations": operations}, sort_keys=True)
    return hashlib.sha256(body.encode()).hexdigest()  # 64 characters, ClientToken's max


_TABLE = re.compile(r"arn:[^:]*:glue:[^:]*:[^:]*:table/[^/:]+/[^/:]+")


def source_of(node_id: str) -> str:
    """The source a node belongs to: for a Glue table or column, its table's ARN; otherwise the node itself.
    Node IDs come URL-encoded from search (glueTable:arn%3Aaws%3Aglue...), so they're decoded first."""
    m = _TABLE.search(unquote(node_id))
    return m.group(0) if m else node_id


def sources(operation: dict) -> tuple[str, ...]:
    entity = next(iter(operation.values()))["entity"]
    ids = [entity["nodeId"]] if "nodeId" in entity else [entity["edgeId"]["from"], entity["edgeId"]["to"]]
    return tuple(sorted({source_of(i) for i in ids}))


def batches_of(sending: list[Planned]) -> list[list[Planned]]:
    """One batch per set of sources, in first-seen order, each split at MAX_OPERATIONS."""
    groups: dict[tuple[str, ...], list[Planned]] = {}
    for p in sending:
        groups.setdefault(sources(p.operation), []).append(p)
    return [g[i:i + MAX_OPERATIONS] for g in groups.values() for i in range(0, len(g), MAX_OPERATIONS)]


def apply(planned: list[Planned], client, acid: str, applied_path: Path, *, yes: bool = False, confirm=input,
          clock=None) -> list[dict]:
    """Send every planned operation, after confirmation unless `yes`. Returns the records appended."""
    sending = [p for p in planned if p.operation]
    if not sending:
        print("nothing to apply")
        return []
    batches = batches_of(sending)
    if not yes:
        if not sys.stdin.isatty() and confirm is input:
            raise SystemExit("apply asks for confirmation; pass --yes to apply without a terminal")
        answer = confirm(f"Apply {len(sending)} operations to Agent Context {acid} in {len(batches)} change "
                         f"set(s)? [y/N] ")
        if answer.strip().lower() not in ("y", "yes"):
            raise SystemExit("not applied")
    from botocore.exceptions import BotoCoreError, ClientError

    records: list[dict] = []
    failed: list[int] = []
    applied_path.parent.mkdir(parents=True, exist_ok=True)
    for n, batch in enumerate(batches, 1):
        operations = [p.operation for p in batch]
        try:
            res = client.create_change_set(agentContextId=acid, operations=operations,
                                           clientToken=client_token(acid, operations))
        except (ClientError, BotoCoreError) as e:
            failed.append(n)
            print(f"change set {n} of {len(batches)} failed, nothing in it applied ({len(batch)} operations): "
                  f"{scrub(str(e))[:400]}", file=sys.stderr)
            continue
        cs, status = res["id"], res["status"]
        print(f"change set {cs}: {status} ({len(batch)} operations)")
        if status == "PENDING":
            print("  a curation policy holds it: review it in the console under Curation -> Changes to review")
        elif status != "PUBLISHED":
            print(f"  status {status}: check it in the console under Curation -> Changes", file=sys.stderr)
        at = now(clock)
        with applied_path.open("a") as f:
            for p in batch:
                rec = p.edit.record()
                if p.edit.op == "update":
                    rec["set"] = p.sent_set  # only what was sent; the skipped attributes were already in effect
                rec |= {"change_set_id": cs, "status": status, "applied_at": at}
                rec = scrub(rec)
                f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
                records.append(rec)
    if failed:
        print(f"{len(failed)} of {len(batches)} change sets failed (see above); the others were applied and "
              f"recorded. Fix and run apply again: applied entries are skipped.", file=sys.stderr)
    print(f"recorded in {applied_path}. Search can lag a few minutes behind a change: run `curate plan` again "
          f"later; every applied entry should then show as already in effect, and none as ambiguous.")
    if failed:
        raise SystemExit(1)
    return records
