# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Smoke tests for the query-history adapters (#6) against real AWS. Skipped unless a profile and Region are given:

    CONTEXT_EVALS_AWS_PROFILE=<profile> CONTEXT_EVALS_AWS_REGION=<region> uv run pytest tests/test_history_smoke.py

Athena reads the last day of every enabled workgroup (or CONTEXT_EVALS_HISTORY_ATHENA_WORKGROUP) and its
CloudTrail events: ListWorkGroups, ListQueryExecutions, BatchGetQueryExecution and LookupEvents, all
read-only and free.

Redshift runs only when CONTEXT_EVALS_HISTORY_REDSHIFT_DATABASE is set, with one of
CONTEXT_EVALS_HISTORY_REDSHIFT_WORKGROUP (Serverless) or CONTEXT_EVALS_HISTORY_REDSHIFT_CLUSTER (provisioned,
plus CONTEXT_EVALS_HISTORY_REDSHIFT_DB_USER or CONTEXT_EVALS_HISTORY_REDSHIFT_SECRET_ARN). It runs one SELECT
on the system views through the Data API, which a Serverless workgroup bills as compute.
"""

import datetime as dt
import os

import pytest

PROFILE = os.environ.get("CONTEXT_EVALS_AWS_PROFILE")
REGION = os.environ.get("CONTEXT_EVALS_AWS_REGION")
ENV = "CONTEXT_EVALS_HISTORY_"

pytestmark = pytest.mark.skipif(not (PROFILE and REGION),
                                reason="set CONTEXT_EVALS_AWS_PROFILE and CONTEXT_EVALS_AWS_REGION to smoke-test AWS")


@pytest.fixture(scope="module")
def session():
    from context_evals import aws

    return aws.session(PROFILE, REGION, needed_by="the history smoke test")


def last_day():
    until = dt.datetime.now(dt.timezone.utc)
    return until - dt.timedelta(days=1), until


def check_records(records, source):
    from context_evals import querylog

    for r in records:
        assert set(r) == {"sql", "timestamp", "user", "nearby_text", "source"}
        assert r["source"] == source and r["nearby_text"] is None and r["sql"]
        dt.datetime.fromisoformat(r["timestamp"])
        assert not (r["user"] or "").startswith("arn:")
    if records:  # most logged reads should parse; a low share means the text needs unescaping
        dialect = "athena" if source.startswith("athena") else "redshift"
        parsed = sum(querylog.statement_kind(r["sql"], dialect) != "unparseable" for r in records)
        assert parsed / len(records) > 0.8


def test_athena_history_writes_import_records(session):
    from context_evals import history

    since, until = last_day()
    wg = os.environ.get(ENV + "ATHENA_WORKGROUP")
    records, summary = history.athena_history(session, since, until, [wg] if wg else None)
    check_records(records, history.ATHENA_SOURCE)
    assert summary["written"] == len(records)


@pytest.mark.skipif(not os.environ.get(ENV + "REDSHIFT_DATABASE"),
                    reason=f"set {ENV}REDSHIFT_DATABASE and a workgroup or cluster to smoke-test Redshift")
def test_redshift_history_writes_import_records(session):
    from context_evals import history

    target = history.redshift_target(os.environ.get(ENV + "REDSHIFT_CLUSTER"), os.environ.get(ENV + "REDSHIFT_WORKGROUP"),
                                     os.environ[ENV + "REDSHIFT_DATABASE"], os.environ.get(ENV + "REDSHIFT_DB_USER"),
                                     os.environ.get(ENV + "REDSHIFT_SECRET_ARN"))
    since, until = last_day()
    records, summary = history.redshift_history(session, target, since, until)
    check_records(records, history.REDSHIFT_SOURCE)
    assert summary["written"] == len(records)
