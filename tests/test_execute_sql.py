# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""AWS Context's ExecuteSql as the SQL engine every arm shares, with its quirks handled in one place. No AWS calls."""

import pytest

from context_evals.arms import ARMS, Usage
from context_evals.backends import SqlError, make_backends
from context_evals.execute_sql import ExecuteSqlEngine, rewrite
from context_evals.llm import ToolError

from aws_stubs import ACCOUNT, REGION, StubSession, context_arn, stub_agent_context
from conftest import KNOWLEDGE_SOURCES

AC = "ac-test"
SPEC = f"execute-sql:{AC}/tallgrass"
GLUE_CONNECTION = context_arn("connection", "conn-glue")


def arn(table):
    return f"arn:aws:glue:{REGION}:{ACCOUNT}:table/tallgrass/{table}"


ARNS = {t: arn(t) for t in ("orders", "customers")}


@pytest.mark.parametrize("sql, statement, tables", [
    # Unquoted identifiers are lower-cased and every identifier is quoted; tables become their quoted ARN,
    # aliased to the name written.
    ("SELECT status, COUNT(*) AS n FROM orders GROUP BY Status",
     f'SELECT "status", COUNT(*) AS "n" FROM "{arn("orders")}" AS "orders" GROUP BY "status"', ["orders"]),
    ('SELECT o.total FROM "orders" o JOIN customers ON customers.customer_id = o.customer_id',
     f'SELECT "o"."total" FROM "{arn("orders")}" AS "o" JOIN "{arn("customers")}" AS "customers" '
     f'ON "customers"."customer_id" = "o"."customer_id"', ["orders", "customers"]),
    ("SELECT orders.total FROM tallgrass.orders",
     f'SELECT "orders"."total" FROM "{arn("orders")}" AS "orders"', ["orders"]),
    # A CTE's name isn't a table.
    ("WITH big AS (SELECT * FROM orders WHERE total > 1) SELECT COUNT(*) FROM big",
     f'WITH "big" AS (SELECT * FROM "{arn("orders")}" AS "orders" WHERE "total" > 1) SELECT COUNT(*) FROM "big"',
     ["orders"]),
    # A quoted identifier keeps its case.
    ('SELECT "Total" FROM orders', f'SELECT "Total" FROM "{arn("orders")}" AS "orders"', ["orders"]),
])
def test_rewrite_quotes_identifiers_and_references_tables_by_glue_arn(sql, statement, tables):
    assert rewrite(sql, ARNS, "tallgrass") == (statement, [arn(t) for t in tables])


@pytest.mark.parametrize("sql, message", [
    ("SELECT 1", "no known table"),
    ("SELECT * FROM other_db.orders", "no known table"),
    ("SELECT * FROM (", "could not parse"),
])
def test_rewrite_refuses_a_query_it_cant_map(sql, message):
    with pytest.raises(SqlError, match=message):
        rewrite(sql, ARNS, "tallgrass")


def stub_engine(session):
    stub_agent_context(session, AC, kbs={})
    session.stub("glue").add_response("get_tables", {"TableList": [
        {"Name": "orders", "StorageDescriptor": {"Columns": [{"Name": n} for n in
                                                             ("order_id", "customer_id", "status", "total")]}},
        {"Name": "customers", "StorageDescriptor": {"Columns": [{"Name": "customer_id"}, {"Name": "region"}]}}]},
        {"DatabaseName": "tallgrass"})


def stub_execute(session, statement, tables, response=None):
    session.stub("context").add_response("execute_sql", response or {
        "columnMetadata": [{"name": "status", "type": "VARCHAR", "typeName": "varchar", "nullable": True},
                           {"name": "n", "type": "BIGINT", "typeName": "bigint", "nullable": False}],
        "rows": [{"values": [{"stringValue": "paid"}, {"longValue": 3}]}]},
        {"agentContextId": AC, "connectionId": GLUE_CONNECTION,
         "query": {"sql": {"statement": statement, "tables": [{"glueTableArn": arn(t)} for t in tables]}}})


COUNT_SQL = "SELECT status, COUNT(*) AS n FROM orders GROUP BY status"
COUNT_STATEMENT = f'SELECT "status", COUNT(*) AS "n" FROM "{arn("orders")}" AS "orders" GROUP BY "status"'


def test_the_engine_runs_the_rewritten_query_on_the_agent_contexts_glue_connection(no_aws):
    session = StubSession()
    stub_engine(session)
    stub_execute(session, COUNT_STATEMENT, ["orders"])
    engine = make_backends(SPEC, None, aws_session=session).sql
    assert isinstance(engine, ExecuteSqlEngine) and engine.name == "ExecuteSql"
    assert engine.schema() == {"customers": ["customer_id", "region"],
                               "orders": ["order_id", "customer_id", "status", "total"]}
    rs = engine.execute(COUNT_SQL)
    assert (rs.columns, rs.rows) == (["status", "n"], [["paid", 3]])
    assert engine.describe() == {"agent_context_id": AC, "database": "tallgrass", "connection_id": "conn-glue"}
    session.assert_no_pending_responses()


def test_values_are_converted_to_what_the_duckdb_engine_gives(no_aws):
    session = StubSession()
    stub_engine(session)
    statement = f'SELECT "total", "placed_at", "paid", "note" FROM "{arn("orders")}" AS "orders"'
    stub_execute(session, statement, ["orders"], {
        "columnMetadata": [{"name": n, "type": t, "typeName": tn, "nullable": True} for n, t, tn in [
            ("total", "DECIMAL", "decimal(12,2)"), ("placed_at", "TIMESTAMP", "timestamp"),
            ("paid", "BOOLEAN", "boolean"), ("note", "VARCHAR", "varchar")]],
        "rows": [{"values": [{"stringValue": "12.50"}, {"stringValue": "2025-01-31 08:00:00.000"},
                             {"booleanValue": True}, {"nullValue": True}]}]})
    rs = make_backends(SPEC, None, aws_session=session).sql.execute(
        "SELECT total, placed_at, paid, note FROM orders")
    assert rs.rows == [[12.5, "2025-01-31T08:00:00", True, None]]


def test_every_arm_and_the_harness_rerun_send_the_same_sql_through_the_same_quirk_handling(no_aws):
    """ExecuteSql is the run's engine, not an arm's tool: every arm's run_sql, and the harness's rerun of the
    final SQL, make the identical request."""
    from context_evals.runner import run_one

    session = StubSession()
    stub_engine(session)
    arms = ["floor", "catalog", "docs", "context", "agentic"]
    for _ in arms:
        stub_execute(session, COUNT_STATEMENT, ["orders"])
    backends = make_backends(SPEC, None, **KNOWLEDGE_SOURCES, agent_context=AC, aws_session=session)
    for name in arms:
        usage = Usage()
        tools = ARMS[name].tools(backends, usage)
        assert tools[0].name == "run_sql"
        assert tools[0].handler({"sql": COUNT_SQL + ";"})["rows"] == [["paid", 3]]
        assert dict(usage.api_calls) == {"ExecuteSql": 1}
    session.assert_no_pending_responses()

    class Answers:
        def run_agent(self, request, tools):
            from context_evals.llm import AgentResult

            return AgentResult(output={"answer_status": "answered", "answer": "3", "sql": COUNT_SQL})

    import dataclasses

    stub_execute(session, COUNT_STATEMENT, ["orders"])
    rec = run_one({"id": "q1", "text": "q"}, ARMS["context"], "opus", 1, dataclasses.replace(backends, llm=Answers()))
    assert rec["result"] == {"columns": ["status", "n"], "rows": [["paid", 3]]}
    assert rec["api_calls"] == {}  # the rerun is the harness's, not the arm's
    session.assert_no_pending_responses()


def test_anything_but_one_query_is_refused_before_it_reaches_aws_context(no_aws):
    session = StubSession()
    engine = make_backends(SPEC, None, aws_session=session).sql
    for sql in ["DROP TABLE orders", "DELETE FROM orders", "SELECT 1; SELECT 2"]:
        with pytest.raises(SqlError, match="read-only"):
            engine.execute(sql)
    session.assert_no_pending_responses()


def test_a_failed_execute_sql_is_a_sql_error_the_agent_sees_and_is_counted(no_aws):
    session = StubSession()
    stub_engine(session)
    session.stub("context").add_client_error("execute_sql", "ValidationException", "Column STATUS not found")
    backends = make_backends(SPEC, None, aws_session=session)
    usage = Usage()
    with pytest.raises(ToolError, match="STATUS not found"):
        ARMS["floor"].tools(backends, usage)[0].handler({"sql": COUNT_SQL})
    assert dict(usage.api_calls) == {"ExecuteSql": 1} and usage.sql_errors == 1


def test_a_result_over_the_row_cap_is_a_sql_error(no_aws):
    session = StubSession()
    stub_engine(session)
    stub_execute(session, f'SELECT "order_id" FROM "{arn("orders")}" AS "orders"', ["orders"], {
        "columnMetadata": [{"name": "order_id", "type": "BIGINT", "typeName": "bigint", "nullable": False}],
        "rows": [{"values": [{"longValue": i}]} for i in range(4)]})
    engine = make_backends(SPEC, None, aws_session=session).sql
    engine.max_rows = 3
    with pytest.raises(SqlError, match="more than 3 rows"):
        engine.execute("SELECT order_id FROM orders")


@pytest.mark.parametrize("spec", ["execute-sql:", f"execute-sql:{AC}", "execute-sql:/tallgrass", f"execute-sql:{AC}/"])
def test_a_malformed_execute_sql_spec_is_refused(no_aws, spec):
    with pytest.raises(SystemExit, match="execute-sql:<agent-context-id>/<database>"):
        make_backends(spec, None, aws_session=StubSession())


def test_execute_sql_needs_an_explicit_profile_and_region(no_aws):
    with pytest.raises(SystemExit, match="--profile and --region"):
        make_backends(SPEC, None)


def test_the_engine_and_arms_f_and_g_share_one_agent_context_reader(no_aws):
    backends = make_backends(SPEC, None, agent_context=AC, aws_session=StubSession())
    assert backends.sql.agent_context is backends.knowledge.context
