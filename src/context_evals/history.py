# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Query-history adapters: a customer's Athena query executions and Redshift query history, written in the
query-log import format (`build-set --log`), so the two most common AWS sources need no hand export.

  context-evals import-history athena   --profile P --region R [--workgroup WG ...] [--since ..] --out FILE
  context-evals import-history redshift --profile P --region R (--cluster-identifier C | --workgroup-name W)
                                        --database DB [--db-user U | --secret-arn ARN] [--since ..] --out FILE

Each record is `{"sql", "timestamp", "user", "nearby_text": null, "source"}`, one per successful query in the
time window, ordered by timestamp. Only queries the engine reports as reads are written (Athena `DML`,
Redshift `SELECT`); `build-set` still applies its own filter (DDL, DML, service roles) and counts what it drops.

Every call is read-only. Athena: ListWorkGroups, ListQueryExecutions, BatchGetQueryExecution and CloudTrail
LookupEvents. Redshift: the Data API's ExecuteStatement, DescribeStatement and GetStatementResult.
ExecuteStatement runs SQL: one SELECT on the system views SYS_QUERY_HISTORY, SYS_QUERY_TEXT and PG_USER.

Users. Athena doesn't record who ran a query, so by default each execution is joined to the CloudTrail
`StartQueryExecution` event that started it (by query execution ID). Redshift records the database user.
Either way the principal is reduced to a name the service-role patterns can match (`principal_name`): an
assumed-role ARN becomes its role name, an IAM user its user name, Redshift's `IAMR:`/`IAM:` prefixes are
dropped. An IAM Identity Center role (`AWSReservedSSO_*`) keeps its session name, `role/session`, because
the session name is the person and the role is shared; `--role-sessions` does the same for every role.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable

from context_evals.files import write_jsonl

ATHENA_SOURCE = "athena-query-history"
REDSHIFT_SOURCE = "redshift-query-history"
DEFAULT_DAYS = 30
BATCH = 50  # ListQueryExecutions' and BatchGetQueryExecution's maximum
CLOUDTRAIL_SLACK = dt.timedelta(minutes=5)  # a StartQueryExecution event can be logged just before submission
USER_SOURCES = ("cloudtrail", "workgroup", "none")
SSO_ROLE_PREFIX = "AWSReservedSSO_"


# --- time window -------------------------------------------------------------------------------------------

def parse_time(text: str) -> dt.datetime:
    """An ISO 8601 date or date-time as an aware UTC datetime; one without an offset is taken as UTC."""
    t = dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
    return t.replace(tzinfo=dt.timezone.utc) if t.tzinfo is None else t.astimezone(dt.timezone.utc)


def window(since: str | None, until: str | None, now: dt.datetime | None = None) -> tuple[dt.datetime, dt.datetime]:
    """[since, until): `until` defaults to now, `since` to DEFAULT_DAYS before `until`."""
    end = parse_time(until) if until else (now or dt.datetime.now(dt.timezone.utc))
    start = parse_time(since) if since else end - dt.timedelta(days=DEFAULT_DAYS)
    if start >= end:
        raise SystemExit(f"--since ({start.isoformat()}) must be before --until ({end.isoformat()})")
    return start, end


def iso(t: dt.datetime) -> str:
    """The import format's timestamp: UTC, to the second, `Z`-suffixed."""
    if t.tzinfo is None:
        t = t.replace(tzinfo=dt.timezone.utc)
    return t.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def record(sql: str, when: dt.datetime, user: str | None, source: str) -> dict:
    return {"sql": sql, "timestamp": iso(when), "user": user, "nearby_text": None, "source": source}


# --- principals --------------------------------------------------------------------------------------------

def principal_name(arn_or_name: str | None, *, role_sessions: bool = False) -> str | None:
    """A principal as a user name the service-role patterns can match.

    `arn:aws:sts::<account>:assumed-role/Role/session` -> `Role` (`Role/session` for an IAM Identity Center
    role, or any role with `role_sessions`); `arn:aws:iam::<account>:user/path/name` -> `name`;
    `...:federated-user/name` -> `name`; `...:root` -> `root`; Redshift `IAMR:Role` -> `Role`, `IAM:name`
    -> `name`. Anything else is returned unchanged.
    """
    if not arn_or_name:
        return None
    s = arn_or_name
    if s.startswith("arn:"):
        resource = s.split(":", 5)[5] if s.count(":") >= 5 else s
        kind, _, rest = resource.partition("/")
        if kind == "assumed-role":
            role, _, session = rest.partition("/")
            if session and (role_sessions or role.startswith(SSO_ROLE_PREFIX)):
                return f"{role}/{session}"
            return role
        if kind in ("user", "federated-user", "role"):
            return rest.rsplit("/", 1)[-1]
        if resource == "root":
            return "root"
        return s
    for prefix in ("IAMR:", "IAM:"):
        if s.startswith(prefix):
            return principal_name(s[len(prefix):], role_sessions=role_sessions)
    return s


def identity_name(identity: dict, *, role_sessions: bool = False) -> str | None:
    """A CloudTrail `userIdentity` as a user name (see `principal_name`)."""
    if identity.get("arn"):
        return principal_name(identity["arn"], role_sessions=role_sessions)
    if identity.get("type") == "AWSService":
        return identity.get("invokedBy")
    return identity.get("userName") or identity.get("principalId")


# --- Athena ------------------------------------------------------------------------------------------------

def athena_workgroups(athena) -> list[str]:
    """Every enabled workgroup (read-only ListWorkGroups)."""
    names, kwargs = [], {}
    while True:
        page = athena.list_work_groups(**kwargs)
        names += [w["Name"] for w in page.get("WorkGroups", []) if w.get("State", "ENABLED") == "ENABLED"]
        if not page.get("NextToken"):
            return names
        kwargs["NextToken"] = page["NextToken"]


def athena_executions(athena, workgroup: str, since: dt.datetime, until: dt.datetime,
                      stats: Counter) -> Iterable[dict]:
    """Every query execution in the workgroup submitted in [since, until).

    ListQueryExecutions returns IDs newest first, so paging stops at the first batch submitted wholly before
    `since`. Athena keeps about 45 days of history.
    """
    kwargs = {"WorkGroup": workgroup, "MaxResults": BATCH}
    while True:
        page = athena.list_query_executions(**kwargs)
        ids = page.get("QueryExecutionIds", [])
        if ids:
            got = athena.batch_get_query_execution(QueryExecutionIds=ids)
            stats["unprocessed"] += len(got.get("UnprocessedQueryExecutionIds", []))
            batch = got.get("QueryExecutions", [])
            submitted = [qe["Status"].get("SubmissionDateTime") for qe in batch]
            for qe, at in zip(batch, submitted):
                if at is not None and since <= at < until:
                    yield qe
            if submitted and all(at is not None and at < since for at in submitted):
                return
        if not page.get("NextToken"):
            return
        kwargs["NextToken"] = page["NextToken"]


def cloudtrail_athena_users(cloudtrail, since: dt.datetime, until: dt.datetime, *,
                            role_sessions: bool = False) -> dict[str, str]:
    """{query execution ID: user} from CloudTrail's Athena `StartQueryExecution` events (read-only
    LookupEvents, which covers the Region's last 90 days of management events)."""
    users: dict[str, str] = {}
    kwargs = {"LookupAttributes": [{"AttributeKey": "EventName", "AttributeValue": "StartQueryExecution"}],
              "StartTime": since - CLOUDTRAIL_SLACK, "EndTime": until + CLOUDTRAIL_SLACK, "MaxResults": 50}
    while True:
        page = cloudtrail.lookup_events(**kwargs)
        for e in page.get("Events", []):
            if e.get("EventSource") not in (None, "athena.amazonaws.com"):
                continue
            try:
                detail = json.loads(e.get("CloudTrailEvent") or "{}")
            except json.JSONDecodeError:
                continue
            if detail.get("eventSource", "athena.amazonaws.com") != "athena.amazonaws.com":
                continue
            qid = (detail.get("responseElements") or {}).get("queryExecutionId")
            name = identity_name(detail.get("userIdentity") or {}, role_sessions=role_sessions)
            if qid and name:
                users[qid] = name
        if not page.get("NextToken"):
            return users
        kwargs["NextToken"] = page["NextToken"]


def athena_history(session, since: dt.datetime, until: dt.datetime, workgroups: list[str] | None = None,
                   users: str = "cloudtrail", role_sessions: bool = False) -> tuple[list[dict], dict]:
    """The import-format records for Athena's successful read queries, and a summary of what was skipped."""
    if users not in USER_SOURCES:
        raise ValueError(f"users must be one of {USER_SOURCES}")
    athena = session.client("athena")
    workgroups = list(workgroups or athena_workgroups(athena))
    stats: Counter = Counter()
    kept: list[tuple[dict, str]] = []
    for wg in workgroups:
        for qe in athena_executions(athena, wg, since, until, stats):
            stats["executions"] += 1
            if qe["Status"].get("State") != "SUCCEEDED":
                stats["not_succeeded"] += 1
            elif qe.get("StatementType") != "DML":
                stats["not_a_read"] += 1
            elif not (qe.get("Query") or "").strip():
                stats["no_sql"] += 1
            else:
                kept.append((qe, wg))
    by_qid: dict[str, str] = {}
    if users == "cloudtrail" and kept:
        by_qid = cloudtrail_athena_users(session.client("cloudtrail"), since, until, role_sessions=role_sessions)
    records = []
    for qe, wg in kept:
        if users == "cloudtrail":
            user = by_qid.get(qe["QueryExecutionId"])
            if user is None:
                stats["no_cloudtrail_user"] += 1
        else:
            user = wg if users == "workgroup" else None
        records.append(record(qe["Query"].strip(), qe["Status"]["SubmissionDateTime"], user, ATHENA_SOURCE))
    records.sort(key=lambda r: r["timestamp"])
    summary = {"source": ATHENA_SOURCE, "region": session.region_name, "workgroups": workgroups,
               "since": iso(since), "until": iso(until), "users": users, "written": len(records),
               "distinct_users": len({r["user"] for r in records if r["user"]}),
               "skipped": {k: stats[k] for k in ("not_succeeded", "not_a_read", "no_sql") if stats[k]},
               "executions_seen": stats["executions"], "unprocessed_ids": stats["unprocessed"],
               "no_user": sum(1 for r in records if not r["user"])}
    return records, summary


# --- Redshift ----------------------------------------------------------------------------------------------

# Our own statement carries this alias so a later import can drop it from the history.
MARKER = "context_evals_import_history"
REDSHIFT_SQL = f"""SELECT h.query_id, h.start_time, u.usename, t.sequence, t.text AS {MARKER}
FROM sys_query_history h
JOIN sys_query_text t ON t.query_id = h.query_id
LEFT JOIN pg_user u ON u.usesysid = h.user_id
WHERE h.status = 'success' AND h.query_type = 'SELECT' AND h.user_id > 1
  AND h.start_time >= CAST(:since AS TIMESTAMP) AND h.start_time < CAST(:until AS TIMESTAMP)
ORDER BY h.query_id, t.sequence"""
REDSHIFT_TIMEOUT_S = 600.0
POLL_START_S, POLL_MAX_S = 0.5, 5.0


def _field(f: dict):
    if f.get("isNull"):
        return None
    for k in ("stringValue", "longValue", "doubleValue", "booleanValue"):
        if k in f:
            return f[k]
    return None


def _redshift_time(text: str) -> dt.datetime:
    """A Data API timestamp (`2026-11-02 09:14:00.123456`, UTC for the SYS views) as an aware datetime."""
    return parse_time(text.strip().replace(" ", "T", 1))


def redshift_rows(client, target: dict, sql: str, parameters: list[dict], *, timeout_s: float = REDSHIFT_TIMEOUT_S,
                  sleep: Callable[[float], None] = time.sleep,
                  clock: Callable[[], float] = time.monotonic) -> list[list]:
    """Run one read-only statement through the Data API, wait for it, and return every result row."""
    statement = client.execute_statement(Sql=sql, Parameters=parameters, StatementName=MARKER, **target)
    sid, start, wait = statement["Id"], clock(), POLL_START_S
    while True:
        desc = client.describe_statement(Id=sid)
        status = desc["Status"]
        if status == "FINISHED":
            break
        if status in ("FAILED", "ABORTED"):
            raise SystemExit(f"Redshift statement {sid} {status.lower()}: {desc.get('Error', 'no reason given')}")
        if clock() - start >= timeout_s:
            client.cancel_statement(Id=sid)
            raise SystemExit(f"Redshift statement {sid} timed out after {timeout_s:g}s and was cancelled")
        sleep(wait)
        wait = min(wait * 2, POLL_MAX_S)
    rows, kwargs = [], {"Id": sid}
    if not desc.get("HasResultSet", True):
        return rows
    while True:
        page = client.get_statement_result(**kwargs)
        rows += [[_field(f) for f in r] for r in page.get("Records", [])]
        if not page.get("NextToken"):
            return rows
        kwargs["NextToken"] = page["NextToken"]


def redshift_target(cluster_identifier: str | None, workgroup_name: str | None, database: str | None,
                    db_user: str | None, secret_arn: str | None) -> dict:
    """The Data API's connection parameters: a provisioned cluster or a Serverless workgroup, the database,
    and a database user or Secrets Manager secret (neither: the caller's IAM identity)."""
    if bool(cluster_identifier) == bool(workgroup_name):
        raise SystemExit("import-history redshift: pass exactly one of --cluster-identifier or --workgroup-name")
    if not database:
        raise SystemExit("import-history redshift: pass --database")
    if db_user and secret_arn:
        raise SystemExit("import-history redshift: pass --db-user or --secret-arn, not both")
    if db_user and workgroup_name:
        raise SystemExit("import-history redshift: --db-user is for a provisioned cluster; "
                         "a Serverless workgroup takes --secret-arn or the caller's IAM identity")
    target = {"Database": database}
    target.update({"ClusterIdentifier": cluster_identifier} if cluster_identifier else {"WorkgroupName": workgroup_name})
    if db_user:
        target["DbUser"] = db_user
    if secret_arn:
        target["SecretArn"] = secret_arn
    return target


def redshift_history(session, target: dict, since: dt.datetime, until: dt.datetime, **poll) -> tuple[list[dict], dict]:
    """The import-format records for Redshift's successful SELECTs, from SYS_QUERY_HISTORY with the full text
    reassembled from SYS_QUERY_TEXT's 4,000-character chunks and the user name from PG_USER."""
    fmt = "%Y-%m-%d %H:%M:%S"
    params = [{"name": "since", "value": since.astimezone(dt.timezone.utc).strftime(fmt)},
              {"name": "until", "value": until.astimezone(dt.timezone.utc).strftime(fmt)}]
    rows = redshift_rows(session.client("redshift-data"), target, REDSHIFT_SQL, params, **poll)
    queries: dict = {}
    for query_id, start_time, usename, sequence, text in rows:
        q = queries.setdefault(query_id, {"start": start_time, "user": usename, "chunks": {}})
        q["chunks"][int(sequence)] = text or ""
    records, own = [], 0
    for q in queries.values():
        sql = "".join(q["chunks"][i] for i in sorted(q["chunks"])).strip()
        if MARKER in sql:
            own += 1
            continue
        if sql:
            records.append(record(sql, _redshift_time(q["start"]), principal_name((q["user"] or "").strip() or None),
                                  REDSHIFT_SOURCE))
    records.sort(key=lambda r: r["timestamp"])
    where = {k: v for k, v in target.items() if k in ("ClusterIdentifier", "WorkgroupName", "Database")}
    summary = {"source": REDSHIFT_SOURCE, "region": session.region_name, **where, "since": iso(since),
               "until": iso(until), "written": len(records),
               "distinct_users": len({r["user"] for r in records if r["user"]}),
               "skipped": {"own_import_queries": own} if own else {},
               "no_user": sum(1 for r in records if not r["user"])}
    return records, summary


# --- CLI ---------------------------------------------------------------------------------------------------

def add_parser(sub) -> None:
    """`import-history athena|redshift`, added to the CLI's subcommands."""
    h = sub.add_parser("import-history", help="write a customer's Athena or Redshift query history in the "
                                              "query-log import format (read-only AWS calls)")
    src = h.add_subparsers(dest="history_source", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--profile", help="AWS named profile (required; no default)")
    common.add_argument("--region", help="AWS Region (required; no default)")
    common.add_argument("--since", help=f"start of the window, ISO 8601, UTC if no offset "
                                        f"(default: {DEFAULT_DAYS} days before --until)")
    common.add_argument("--until", help="end of the window, exclusive (default: now)")
    common.add_argument("--out", required=True, type=Path, help="JSONL file to write (the build-set --log)")
    a = src.add_parser("athena", parents=[common], help="Athena query executions, users from CloudTrail")
    a.add_argument("--workgroup", action="append", help="workgroup to read (repeatable; default: every enabled one)")
    a.add_argument("--users", choices=USER_SOURCES, default="cloudtrail",
                   help="where each query's user comes from: CloudTrail StartQueryExecution events (default), "
                        "the workgroup name, or none")
    a.add_argument("--role-sessions", action="store_true",
                   help="keep the session name of every assumed role (role/session), for roles people share")
    r = src.add_parser("redshift", parents=[common],
                       help="Redshift query history through the Data API (runs one SELECT on system views)")
    r.add_argument("--cluster-identifier", help="provisioned cluster")
    r.add_argument("--workgroup-name", help="Redshift Serverless workgroup")
    r.add_argument("--database", help="database to connect to (required)")
    r.add_argument("--db-user", help="database user, for a provisioned cluster (temporary credentials)")
    r.add_argument("--secret-arn", help="Secrets Manager secret with the database credentials")
    r.add_argument("--timeout", type=float, default=REDSHIFT_TIMEOUT_S, help="seconds to wait for the statement")


def main(args, session_factory=None) -> dict:
    from context_evals import aws

    make = session_factory or aws.session
    since, until = window(args.since, args.until)
    if args.history_source == "athena":
        session = make(args.profile, args.region, needed_by="import-history athena")
        records, summary = athena_history(session, since, until, args.workgroup, args.users, args.role_sessions)
    else:
        target = redshift_target(args.cluster_identifier, args.workgroup_name, args.database, args.db_user,
                                 args.secret_arn)
        session = make(args.profile, args.region, needed_by="import-history redshift")
        records, summary = redshift_history(session, target, since, until, timeout_s=args.timeout)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out, records)
    summary["out"] = str(args.out)
    return summary


def describe(summary: dict) -> str:
    skipped = ", ".join(f"{n} {k}" for k, n in summary["skipped"].items()) or "none"
    line = (f"wrote {summary['written']} queries from {summary['distinct_users']} users to {summary['out']} "
            f"({summary['since']} to {summary['until']}); skipped: {skipped}")
    if summary["no_user"]:
        line += f"; {summary['no_user']} without a user (build-set counts them as one unknown user)"
    if summary.get("unprocessed_ids"):
        line += f"; {summary['unprocessed_ids']} execution IDs Athena didn't return"
    return line
