# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The Athena SQL engine, against botocore-stubbed Athena responses."""

import pytest

from context_evals.athena import AthenaEngine
from context_evals.backends import SqlError

from aws_stubs import StubSession

QID = "11111111-2222-3333-4444-555555555555"


def col(name, type_):
    return {"Name": name, "Label": name, "Type": type_}


def row(*values):
    return {"Data": [{} if v is None else {"VarCharValue": v} for v in values]}


def start(stub, sql, qid=QID):
    stub.add_response("start_query_execution", {"QueryExecutionId": qid},
                      {"QueryString": sql, "WorkGroup": "tallgrass",
                       "QueryExecutionContext": {"Catalog": "AwsDataCatalog", "Database": "tallgrass"}})


def state(stub, s, qid=QID, reason=None, scanned=None):
    status = {"State": s}
    if reason:
        status["StateChangeReason"] = reason
    qe = {"QueryExecutionId": qid, "Status": status}
    if scanned is not None:
        qe["Statistics"] = {"DataScannedInBytes": scanned}
    stub.add_response("get_query_execution", {"QueryExecution": qe}, {"QueryExecutionId": qid})


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def time(self):
        return self.now

    def sleep(self, s):
        self.now += s


def engine(session, **kw):
    clock = FakeClock()
    kw.setdefault("sleep", clock.sleep)
    kw.setdefault("clock", clock.time)
    return AthenaEngine(session.client("athena"), "tallgrass", "tallgrass", **kw), clock


def test_a_select_waits_for_the_query_then_pages_typed_rows(no_aws):
    session = StubSession()
    stub = session.stub("athena")
    sql = "SELECT branch_id, revenue, opened, is_open, name, note FROM t"
    start(stub, sql)
    state(stub, "QUEUED")
    state(stub, "RUNNING")
    state(stub, "SUCCEEDED", scanned=1234)
    meta = {"ColumnInfo": [col("branch_id", "integer"), col("revenue", "decimal"), col("opened", "date"),
                           col("is_open", "boolean"), col("name", "varchar"), col("note", "varchar")]}
    stub.add_response("get_query_results", {
        "ResultSet": {"Rows": [row("branch_id", "revenue", "opened", "is_open", "name", "note"),
                               row("101", "1234.50", "2025-02-03", "true", "Tulsa", None)],
                      "ResultSetMetadata": meta},
        "NextToken": "page2"}, {"QueryExecutionId": QID, "MaxResults": 1000})
    stub.add_response("get_query_results", {
        "ResultSet": {"Rows": [row("102", "99", "2025-03-01", "false", "Wichita", "x")], "ResultSetMetadata": meta}},
        {"QueryExecutionId": QID, "MaxResults": 1000, "NextToken": "page2"})

    eng, _ = engine(session)
    rs = eng.execute(sql)

    assert rs.columns == ["branch_id", "revenue", "opened", "is_open", "name", "note"]
    assert rs.rows == [[101, 1234.5, "2025-02-03", True, "Tulsa", None], [102, 99.0, "2025-03-01", False, "Wichita", "x"]]
    assert rs.query_id == QID
    assert rs.bytes_scanned == 1234
    session.assert_no_pending_responses()


def test_a_failed_query_is_a_sql_error_carrying_athenas_reason_and_the_query_id(no_aws):
    session = StubSession()
    stub = session.stub("athena")
    start(stub, "SELECT nope FROM t")
    state(stub, "FAILED", reason="COLUMN_NOT_FOUND: line 1:8: Column 'nope' cannot be resolved", scanned=0)
    eng, _ = engine(session)
    with pytest.raises(SqlError, match="COLUMN_NOT_FOUND") as e:
        eng.execute("SELECT nope FROM t")
    assert e.value.query_id == QID
    session.assert_no_pending_responses()


def test_a_query_over_the_timeout_is_stopped_and_is_a_sql_error(no_aws):
    session = StubSession()
    stub = session.stub("athena")
    start(stub, "SELECT 1")
    for _ in range(5):
        state(stub, "RUNNING")
    stub.add_response("stop_query_execution", {}, {"QueryExecutionId": QID})
    eng, clock = engine(session, timeout_s=5.0)
    with pytest.raises(SqlError, match="timed out after 5s") as e:
        eng.execute("SELECT 1")
    assert e.value.query_id == QID
    assert clock.now >= 5.0
    session.assert_no_pending_responses()


@pytest.mark.parametrize("sql", [
    "DROP TABLE t",
    "CREATE TABLE x AS SELECT * FROM t",
    "INSERT INTO t VALUES (1)",
    "DELETE FROM t",
    "UNLOAD (SELECT * FROM t) TO 's3://amzn-s3-demo-bucket/x/' WITH (format = 'PARQUET')",
    "SELECT 1; DROP TABLE t",
    "MSCK REPAIR TABLE t",
])
def test_anything_but_one_read_only_query_is_refused_before_athena_sees_it(no_aws, sql):
    session = StubSession()
    session.stub("athena")  # no responses queued: any call would fail the test
    eng, _ = engine(session)
    with pytest.raises(SqlError, match="read-only"):
        eng.execute(sql)
    session.assert_no_pending_responses()


def test_the_schema_lists_every_table_and_its_columns_from_athenas_table_metadata_once(no_aws):
    session = StubSession()
    stub = session.stub("athena")
    params = {"CatalogName": "AwsDataCatalog", "DatabaseName": "tallgrass", "WorkGroup": "tallgrass"}
    stub.add_response("list_table_metadata", {
        "TableMetadataList": [{"Name": "branch", "Columns": [{"Name": "branch_id", "Type": "int"},
                                                             {"Name": "region_cd", "Type": "string"}]}],
        "NextToken": "t2"}, params)
    stub.add_response("list_table_metadata", {
        "TableMetadataList": [{"Name": "rental_event", "Columns": [{"Name": "event_id", "Type": "bigint"}],
                               "PartitionKeys": [{"Name": "event_month", "Type": "string"}]}]},
        {**params, "NextToken": "t2"})
    eng, _ = engine(session)
    expected = {"branch": ["branch_id", "region_cd"], "rental_event": ["event_id", "event_month"]}
    assert eng.schema() == expected
    assert eng.schema() == expected  # cached: the stub has no more responses
    session.assert_no_pending_responses()


class ScriptedLLM:
    """Calls run_sql with each query in turn (ignoring tool errors), then answers with the last one."""

    def __init__(self, queries):
        self.queries = queries

    def run_agent(self, request, tools):
        from context_evals.llm import AgentResult, ToolError

        run_sql = {t.name: t for t in tools}["run_sql"]
        for q in self.queries:
            try:
                run_sql.handler({"sql": q})
            except ToolError:
                pass
        return AgentResult(output={"answer_status": "answered", "answer": "1", "sql": self.queries[-1]})


def test_a_run_record_counts_athena_queries_and_records_their_ids_and_bytes_scanned(no_aws):
    import dataclasses

    from context_evals.arms import ARMS
    from context_evals.backends import Backends
    from context_evals.runner import run_one

    session = StubSession()
    stub = session.stub("athena")
    meta = {"ColumnInfo": [col("n", "bigint")]}
    stub.add_response("list_table_metadata", {"TableMetadataList": [{"Name": "t", "Columns": [{"Name": "n"}]}]},
                      {"CatalogName": "AwsDataCatalog", "DatabaseName": "tallgrass", "WorkGroup": "tallgrass"})
    start(stub, "SELECT nope", qid="q-failed")
    state(stub, "FAILED", qid="q-failed", reason="COLUMN_NOT_FOUND")
    for qid, scanned in [("q-agent", 2048), ("q-final", 2048)]:  # the agent's query, then the harness's rerun
        start(stub, "SELECT 1 AS n", qid=qid)
        state(stub, "SUCCEEDED", qid=qid, scanned=scanned)
        stub.add_response("get_query_results", {"ResultSet": {"Rows": [row("n"), row("1")], "ResultSetMetadata": meta}},
                          {"QueryExecutionId": qid, "MaxResults": 1000})
    eng, _ = engine(session)
    backends = Backends(sql=eng, llm=ScriptedLLM(["SELECT nope", "SELECT 1 AS n"]))

    rec = run_one({"id": "q1", "text": "how many?"}, ARMS["floor"], "opus", 1, backends)

    assert rec["api_calls"] == {"athena": 2}
    assert rec["sql_errors"] == 1
    assert rec["sql_query_ids"] == ["q-failed", "q-agent"]
    assert rec["sql_bytes_scanned"] == 2048
    assert rec["result_query_id"] == "q-final"  # the harness's own query, not charged to the arm
    assert rec["result"] == {"columns": ["n"], "rows": [[1]]}
    assert rec["aws_cost_usd"] == pytest.approx(2 * 5.0 * 10 / 1024**2)
    session.assert_no_pending_responses()


def test_a_result_over_the_row_cap_is_a_sql_error_not_a_silent_truncation(no_aws):
    session = StubSession()
    stub = session.stub("athena")
    start(stub, "SELECT id FROM t")
    state(stub, "SUCCEEDED")
    meta = {"ColumnInfo": [col("id", "bigint")]}
    stub.add_response("get_query_results", {
        "ResultSet": {"Rows": [row("id"), row("1"), row("2")], "ResultSetMetadata": meta}, "NextToken": "p2"},
        {"QueryExecutionId": QID, "MaxResults": 1000})
    stub.add_response("get_query_results", {
        "ResultSet": {"Rows": [row("3"), row("4")], "ResultSetMetadata": meta}},
        {"QueryExecutionId": QID, "MaxResults": 1000, "NextToken": "p2"})
    eng, _ = engine(session, max_rows=3)
    with pytest.raises(SqlError, match="more than 3 rows"):
        eng.execute("SELECT id FROM t")
    session.assert_no_pending_responses()


def test_a_resume_against_another_athena_database_is_refused(tmp_path, no_aws):
    from context_evals.runner import _extend_config

    session = StubSession()
    first = AthenaEngine(session.client("athena"), "tallgrass", "tallgrass").describe()
    other = AthenaEngine(session.client("athena"), "tallgrass", "tallgrass_staging").describe()
    assert first == {"workgroup": "tallgrass", "database": "tallgrass"}
    config = {"arms": {}, "agent_models": ["opus"], "sql_engine": "athena"}
    assert _extend_config({**config, "sql_target": first}, {**config, "sql_target": first}, tmp_path / "c.json")
    with pytest.raises(SystemExit, match="different configuration"):
        _extend_config({**config, "sql_target": first}, {**config, "sql_target": other}, tmp_path / "c.json")
