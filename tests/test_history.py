# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Query-history adapters (#6): Athena executions and Redshift history to the import format, against
botocore-stubbed responses. No test makes an AWS call."""

import datetime as dt
import json

import pytest

from context_evals import history, querylog
from context_evals.builder import read_query_log

from aws_stubs import ACCOUNT, StubSession

UTC = dt.timezone.utc
SINCE = dt.datetime(2026, 11, 1, tzinfo=UTC)
UNTIL = dt.datetime(2026, 12, 1, tzinfo=UTC)


def at(day, hour=9, minute=0):
    return dt.datetime(2026, 11, day, hour, minute, tzinfo=UTC)


# --- principals --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("given, expected", [
    (f"arn:aws:sts::{ACCOUNT}:assumed-role/DataAnalyst/alice@example.com", "DataAnalyst"),
    (f"arn:aws:sts::{ACCOUNT}:assumed-role/svc-etl-loader/i-0abc", "svc-etl-loader"),
    (f"arn:aws:sts::{ACCOUNT}:assumed-role/AWSReservedSSO_Analyst_0123abcd/alice",
     "AWSReservedSSO_Analyst_0123abcd/alice"),
    (f"arn:aws:iam::{ACCOUNT}:user/team/bob", "bob"),
    (f"arn:aws:sts::{ACCOUNT}:federated-user/carol", "carol"),
    (f"arn:aws:iam::{ACCOUNT}:root", "root"),
    ("IAMR:airflow-runner", "airflow-runner"),
    ("IAM:dave", "dave"),
    ("analyst_erin", "analyst_erin"),
    (None, None),
])
def test_a_principal_is_reduced_to_a_name_the_service_role_patterns_can_match(given, expected):
    assert history.principal_name(given) == expected


def test_role_sessions_keeps_every_assumed_roles_session_name():
    arn = f"arn:aws:sts::{ACCOUNT}:assumed-role/DataAnalyst/alice@example.com"
    assert history.principal_name(arn, role_sessions=True) == "DataAnalyst/alice@example.com"


def test_a_reduced_service_role_is_dropped_by_the_default_patterns():
    user = history.principal_name(f"arn:aws:sts::{ACCOUNT}:assumed-role/svc-etl-loader/i-0abc")
    assert querylog.is_service_role(user, querylog.DEFAULT_SERVICE_ROLE_PATTERNS)


def test_the_window_defaults_to_30_days_to_now_and_reads_naive_times_as_utc():
    now = dt.datetime(2026, 12, 8, 12, tzinfo=UTC)
    assert history.window(None, None, now) == (now - dt.timedelta(days=30), now)
    assert history.window("2026-11-01", "2026-11-02T06:00:00-06:00") == (SINCE, dt.datetime(2026, 11, 2, 12, tzinfo=UTC))
    with pytest.raises(SystemExit, match="must be before"):
        history.window("2026-12-01", "2026-11-01")


# --- Athena ------------------------------------------------------------------------------------------------

def execution(qid, sql, submitted, state="SUCCEEDED", type_="DML", wg="analysts"):
    return {"QueryExecutionId": qid, "Query": sql, "StatementType": type_, "WorkGroup": wg,
            "QueryExecutionContext": {"Database": "sales"},
            "Status": {"State": state, "SubmissionDateTime": submitted}}


def stub_workgroup(stub, wg, pages, more=False):
    """Queue ListQueryExecutions and BatchGetQueryExecution for each page of executions. With `more`, the
    last page says there's another, which the adapter must not read."""
    for i, page in enumerate(pages):
        params = {"WorkGroup": wg, "MaxResults": 50}
        if i:
            params["NextToken"] = f"{wg}-{i}"
        resp = {"QueryExecutionIds": [qe["QueryExecutionId"] for qe in page]}
        if i < len(pages) - 1 or more:
            resp["NextToken"] = f"{wg}-{i + 1}"
        stub.add_response("list_query_executions", resp, params)
        stub.add_response("batch_get_query_execution", {"QueryExecutions": page, "UnprocessedQueryExecutionIds": []},
                          {"QueryExecutionIds": resp["QueryExecutionIds"]})


def trail_event(qid, arn, source="athena.amazonaws.com"):
    detail = {"eventSource": source, "eventName": "StartQueryExecution",
              "userIdentity": {"type": "AssumedRole", "arn": arn},
              "responseElements": {"queryExecutionId": qid}}
    return {"EventId": f"ev-{qid}", "EventName": "StartQueryExecution", "EventSource": source,
            "EventTime": at(2), "CloudTrailEvent": json.dumps(detail)}


def stub_cloudtrail(session, pages):
    stub = session.stub("cloudtrail")
    for i, events in enumerate(pages):
        params = {"LookupAttributes": [{"AttributeKey": "EventName", "AttributeValue": "StartQueryExecution"}],
                  "StartTime": SINCE - history.CLOUDTRAIL_SLACK, "EndTime": UNTIL + history.CLOUDTRAIL_SLACK,
                  "MaxResults": 50}
        if i:
            params["NextToken"] = f"ct-{i}"
        resp = {"Events": events}
        if i < len(pages) - 1:
            resp["NextToken"] = f"ct-{i + 1}"
        stub.add_response("lookup_events", resp, params)


ALICE = f"arn:aws:sts::{ACCOUNT}:assumed-role/AWSReservedSSO_Analyst_0123abcd/alice"
BOB = f"arn:aws:iam::{ACCOUNT}:user/bob"
ETL = f"arn:aws:sts::{ACCOUNT}:assumed-role/svc-etl-loader/i-0abc"


def test_athena_executions_become_import_records_with_users_from_cloudtrail(no_aws):
    session = StubSession()
    stub = session.stub("athena")
    stub.add_response("list_work_groups", {"WorkGroups": [{"Name": "analysts", "State": "ENABLED"},
                                                          {"Name": "retired", "State": "DISABLED"}]}, {})
    stub_workgroup(stub, "analysts", [
        [execution("q5", "  SELECT region, sum(total) FROM orders GROUP BY 1\n", at(20)),
         execution("q4", "CREATE TABLE x AS SELECT 1", at(19), type_="DDL"),
         execution("q3", "SELECT nope FROM orders", at(18), state="FAILED")],
        [execution("q2", "WITH t AS (SELECT 1 AS n) SELECT n FROM t", at(3, 14, 30)),
         execution("q1", "INSERT INTO orders SELECT * FROM staging", at(2)),
         execution("q0", "SELECT 'too old'", dt.datetime(2026, 10, 31, 23, 59, tzinfo=UTC))],
        [execution("q-1", "SELECT 'older still'", dt.datetime(2026, 10, 30, tzinfo=UTC))],
    ], more=True)  # paging stops after the third page, wholly before --since: the fourth isn't read
    stub_cloudtrail(session, [
        [trail_event("q5", ALICE), trail_event("other", ETL, source="logs.amazonaws.com")],
        [trail_event("q2", BOB), trail_event("q1", ETL)],
    ])

    records, summary = history.athena_history(session, SINCE, UNTIL)

    assert records == [
        {"sql": "INSERT INTO orders SELECT * FROM staging", "timestamp": "2026-11-02T09:00:00Z",
         "user": "svc-etl-loader", "nearby_text": None, "source": "athena-query-history"},
        {"sql": "WITH t AS (SELECT 1 AS n) SELECT n FROM t", "timestamp": "2026-11-03T14:30:00Z",
         "user": "bob", "nearby_text": None, "source": "athena-query-history"},
        {"sql": "SELECT region, sum(total) FROM orders GROUP BY 1", "timestamp": "2026-11-20T09:00:00Z",
         "user": "AWSReservedSSO_Analyst_0123abcd/alice", "nearby_text": None, "source": "athena-query-history"},
    ]
    assert summary["workgroups"] == ["analysts"]
    assert summary["skipped"] == {"not_succeeded": 1, "not_a_read": 1}
    assert (summary["written"], summary["distinct_users"], summary["no_user"]) == (3, 3, 0)
    session.assert_no_pending_responses()
    # build-set's own filter then drops the INSERT (DML) and nothing else
    assert [querylog.drop_reason(r, querylog.DEFAULT_SERVICE_ROLE_PATTERNS, "athena") for r in records] == \
        ["service_role", None, None]


def test_athena_without_a_cloudtrail_event_leaves_the_user_empty_and_counts_it(no_aws):
    session = StubSession()
    stub_workgroup(session.stub("athena"), "analysts", [[execution("q1", "SELECT 1", at(5))]])
    stub_cloudtrail(session, [[]])
    records, summary = history.athena_history(session, SINCE, UNTIL, ["analysts"])
    assert records[0]["user"] is None
    assert summary["no_user"] == 1
    session.assert_no_pending_responses()


@pytest.mark.parametrize("users, expected", [("workgroup", "analysts"), ("none", None)])
def test_athena_can_take_the_workgroup_as_the_user_or_none_without_reading_cloudtrail(no_aws, users, expected):
    session = StubSession()
    stub_workgroup(session.stub("athena"), "analysts", [[execution("q1", "SELECT 1", at(5))]])
    session.stub("cloudtrail")  # nothing queued: a LookupEvents call would fail the test
    records, _ = history.athena_history(session, SINCE, UNTIL, ["analysts"], users=users)
    assert records[0]["user"] == expected
    session.assert_no_pending_responses()


def test_athena_queries_after_until_are_left_out(no_aws):
    session = StubSession()
    stub_workgroup(session.stub("athena"), "analysts", [[execution("q2", "SELECT 2", dt.datetime(2026, 12, 1, tzinfo=UTC)),
                                                         execution("q1", "SELECT 1", at(30))]])
    records, _ = history.athena_history(session, SINCE, UNTIL, ["analysts"], users="none")
    assert [r["sql"] for r in records] == ["SELECT 1"]


# --- Redshift ----------------------------------------------------------------------------------------------

TARGET = {"Database": "dev", "WorkgroupName": "analytics"}
PARAMS = [{"name": "since", "value": "2026-11-01 00:00:00"}, {"name": "until", "value": "2026-12-01 00:00:00"}]


def s(v):
    return {"isNull": True} if v is None else {"stringValue": v}


def hist_row(qid, start, user, seq, text):
    return [{"longValue": qid}, s(start), s(user), {"longValue": seq}, s(text)]


def stub_statement(stub, pages, statuses=("STARTED", "FINISHED"), target=TARGET):
    stub.add_response("execute_statement", {"Id": "stmt-1", "CreatedAt": at(1), "Database": target["Database"]},
                      {"Sql": history.REDSHIFT_SQL, "Parameters": PARAMS, "StatementName": history.MARKER, **target})
    for st in statuses:
        resp = {"Id": "stmt-1", "Status": st}
        if st == "FINISHED":
            resp["HasResultSet"] = True
        if st == "FAILED":
            resp["Error"] = "ERROR: permission denied for relation sys_query_history"
        stub.add_response("describe_statement", resp, {"Id": "stmt-1"})
    for i, records in enumerate(pages):
        params = {"Id": "stmt-1"}
        if i:
            params["NextToken"] = f"r-{i}"
        resp = {"Records": records}
        if i < len(pages) - 1:
            resp["NextToken"] = f"r-{i + 1}"
        stub.add_response("get_statement_result", resp, params)


def test_redshift_history_reassembles_each_querys_text_and_names_its_user(no_aws):
    session = StubSession()
    stub = session.stub("redshift-data")
    long_head = "SELECT customer_id, " + "x" * 3980  # a full 4,000-character chunk
    stub_statement(stub, [
        [hist_row(101, "2026-11-03 14:30:00.123456", "IAMR:analyst-role", 0, long_head),
         hist_row(101, "2026-11-03 14:30:00.123456", "IAMR:analyst-role", 1, " FROM orders          ")],
        [hist_row(102, "2026-11-02 09:00:00", "etl_svc", 0, "SELECT 1"),
         hist_row(103, "2026-11-04 08:00:00", None, 0, "SELECT 2"),
         hist_row(104, "2026-11-05 08:00:00", "admin", 0, history.REDSHIFT_SQL)],  # an earlier import's own query
    ])

    records, summary = history.redshift_history(session, TARGET, SINCE, UNTIL, sleep=lambda _: None)

    assert records == [
        {"sql": "SELECT 1", "timestamp": "2026-11-02T09:00:00Z", "user": "etl_svc", "nearby_text": None,
         "source": "redshift-query-history"},
        {"sql": long_head + " FROM orders", "timestamp": "2026-11-03T14:30:00Z", "user": "analyst-role",
         "nearby_text": None, "source": "redshift-query-history"},
        {"sql": "SELECT 2", "timestamp": "2026-11-04T08:00:00Z", "user": None, "nearby_text": None,
         "source": "redshift-query-history"},
    ]
    assert summary["skipped"] == {"own_import_queries": 1}
    assert (summary["written"], summary["distinct_users"], summary["no_user"]) == (3, 2, 1)
    assert summary["WorkgroupName"] == "analytics"
    session.assert_no_pending_responses()


def test_redshift_sql_is_one_read_only_select_on_system_views():
    assert querylog.statement_kind(history.REDSHIFT_SQL.replace(":since", "'a'").replace(":until", "'b'"),
                                   "redshift") == "query"
    lowered = history.REDSHIFT_SQL.lower()
    assert all(v in lowered for v in ("sys_query_history", "sys_query_text", "pg_user"))


def test_a_failed_redshift_statement_stops_with_its_error(no_aws):
    session = StubSession()
    stub_statement(session.stub("redshift-data"), [], statuses=("FAILED",))
    with pytest.raises(SystemExit, match="permission denied"):
        history.redshift_history(session, TARGET, SINCE, UNTIL, sleep=lambda _: None)


def test_a_redshift_statement_over_the_timeout_is_cancelled(no_aws):
    session = StubSession()
    stub = session.stub("redshift-data")
    stub_statement(stub, [], statuses=("STARTED", "STARTED"))
    stub.add_response("cancel_statement", {"Status": True}, {"Id": "stmt-1"})
    now = [0.0]

    def sleep(sec):
        now[0] += sec

    with pytest.raises(SystemExit, match="timed out"):
        history.redshift_history(session, TARGET, SINCE, UNTIL, timeout_s=0.5, sleep=sleep, clock=lambda: now[0])
    session.assert_no_pending_responses()


@pytest.mark.parametrize("kw, message", [
    ({}, "exactly one of"),
    ({"cluster_identifier": "c", "workgroup_name": "w"}, "exactly one of"),
    ({"cluster_identifier": "c", "database": None}, "--database"),
    ({"cluster_identifier": "c", "db_user": "u", "secret_arn": "arn"}, "not both"),
    ({"workgroup_name": "w", "db_user": "u"}, "provisioned"),
])
def test_redshift_needs_one_target_and_a_database(kw, message):
    args = {"cluster_identifier": None, "workgroup_name": None, "database": "dev", "db_user": None,
            "secret_arn": None, **kw}
    with pytest.raises(SystemExit, match=message):
        history.redshift_target(**args)


def test_a_provisioned_target_passes_the_cluster_and_db_user():
    assert history.redshift_target("analytics-cluster", None, "dev", "awsuser", None) == {
        "Database": "dev", "ClusterIdentifier": "analytics-cluster", "DbUser": "awsuser"}


# --- CLI ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("flags", [[], ["--profile", "evals"], ["--region", "us-west-2"]])
@pytest.mark.parametrize("source", [["athena"], ["redshift", "--workgroup-name", "w", "--database", "dev"]])
def test_import_history_refuses_to_run_without_an_explicit_profile_and_region(no_aws, tmp_path, flags, source):
    from context_evals.cli import main

    with pytest.raises(SystemExit, match="--profile and --region"):
        main(["import-history", *source, *flags, "--out", str(tmp_path / "log.jsonl")])
    assert not (tmp_path / "log.jsonl").exists()


def test_import_history_athena_writes_a_query_log_build_set_reads(no_aws, tmp_path, monkeypatch, capsys):
    from context_evals import aws
    from context_evals.cli import main

    session = StubSession()
    stub_workgroup(session.stub("athena"), "analysts", [[execution("q1", "SELECT 1", at(5))]])
    stub_cloudtrail(session, [[trail_event("q1", BOB)]])
    seen = {}

    def fake_session(profile, region, *, needed_by):
        seen.update(profile=profile, region=region)
        return session

    monkeypatch.setattr(aws, "session", fake_session)
    out = tmp_path / "logs" / "athena.jsonl"
    main(["import-history", "athena", "--profile", "evals", "--region", "us-west-2", "--workgroup", "analysts",
          "--since", "2026-11-01", "--until", "2026-12-01", "--out", str(out)])

    assert seen == {"profile": "evals", "region": "us-west-2"}
    assert read_query_log(out) == [{"sql": "SELECT 1", "timestamp": "2026-11-05T09:00:00Z", "user": "bob",
                                    "nearby_text": None, "source": "athena-query-history"}]
    assert "wrote 1 queries from 1 users" in capsys.readouterr().out
    session.assert_no_pending_responses()
