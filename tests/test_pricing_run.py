# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The pricing run (#27): calls of one API per UTC day, rates derived from Cost Explorer, and runs priced at
them. Every AWS call is stubbed."""

import datetime as dt
import json

import pytest

from context_evals import economics, pricing, pricing_run
from context_evals.pricing_run import (AGENTIC_API, EXECUTE_SQL_API, RETRIEVE_API, SEARCH_API, TRAVERSE_API,
                                       derive, run_calls)

from aws_stubs import StubSession, context_arn

UTC = dt.timezone.utc
AC = "ac-test"


class Clock:
    """A fake UTC clock that sleep() advances."""

    def __init__(self, start: dt.datetime) -> None:
        self.now = start

    def __call__(self) -> dt.datetime:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += dt.timedelta(seconds=seconds)


def at(day: str, hh: int = 0, mm: int = 5) -> dt.datetime:
    return dt.datetime.fromisoformat(day).replace(hour=hh, minute=mm, tzinfo=UTC)


def write_calls(run_dir, day, api, n, ok=None):
    run_dir.mkdir(parents=True, exist_ok=True)
    ok = n if ok is None else ok
    with (run_dir / "calls.jsonl").open("a") as f:
        for i in range(n):
            f.write(json.dumps({"api": api, "i": i, "ts": f"{day}T01:00:00+00:00", "day": day, "ok": i < ok,
                                "error": None if i < ok else "ThrottlingException", "latency_ms": 100}) + "\n")


def calls(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


# ---------------------------------------------------------------- calls

def test_search_and_traverse_share_a_billing_operation_so_they_cant_share_a_utc_day(tmp_path):
    run = tmp_path / "pricing" / "pr1"
    clock = Clock(at("2026-12-10"))
    run_calls(run, SEARCH_API, 3, lambda i: [], clock=clock, sleep=clock.sleep)
    with pytest.raises(SystemExit, match=r"refusing to call TraverseAgentContext on UTC day 2026-12-10.*"
                                         r"SearchAgentContext in pricing run pr1 \(both billed as AWS Context "
                                         r"SearchTraverse\)"):
        run_calls(run, TRAVERSE_API, 3, lambda i: [], clock=clock, sleep=clock.sleep)
    # APIs billed under other operations may share the day, and the next day Traverse is fine.
    run_calls(run, AGENTIC_API, 2, lambda i: {}, clock=clock, sleep=clock.sleep)
    run_calls(run, EXECUTE_SQL_API, 2, lambda i: None, clock=clock, sleep=clock.sleep)
    clock.now = at("2026-12-11")
    run_calls(run, TRAVERSE_API, 3, lambda i: [], clock=clock, sleep=clock.sleep)
    assert [c["api"] for c in calls(run / "calls.jsonl")].count(TRAVERSE_API) == 3


def test_bedrock_retrieve_cant_share_a_day_with_agentic_retrieve(tmp_path):
    """AgenticRetrieve retrieves from the mapped knowledge bases, so both claim Bedrock knowledge-base usage."""
    run = tmp_path / "pricing" / "pr1"
    clock = Clock(at("2026-12-10"))
    run_calls(run, AGENTIC_API, 1, lambda i: {}, clock=clock, sleep=clock.sleep)
    with pytest.raises(SystemExit, match="Amazon Bedrock knowledge-base retrieval"):
        run_calls(run, RETRIEVE_API, 1, lambda i: [], clock=clock, sleep=clock.sleep)


def test_another_pricing_run_on_the_same_day_is_refused_even_for_the_same_api(tmp_path):
    clock = Clock(at("2026-12-10"))
    run_calls(tmp_path / "pricing" / "pr1", SEARCH_API, 1, lambda i: [], clock=clock, sleep=clock.sleep)
    with pytest.raises(SystemExit, match="SearchAgentContext in pricing run pr1"):
        run_calls(tmp_path / "pricing" / "pr2", SEARCH_API, 1, lambda i: [], clock=clock, sleep=clock.sleep)
    # The same run may add more calls of the same API that day.
    run_calls(tmp_path / "pricing" / "pr1", SEARCH_API, 1, lambda i: [], clock=clock, sleep=clock.sleep)


def test_a_batch_that_runs_past_midnight_stops_at_a_conflicting_day(tmp_path):
    write_calls(tmp_path / "pricing" / "pr1", "2026-12-11", TRAVERSE_API, 1)
    clock = Clock(at("2026-12-10", 23, 59))
    with pytest.raises(SystemExit, match="2026-12-11"):
        run_calls(tmp_path / "pricing" / "pr1", SEARCH_API, 5, lambda i: [], pace_s=30, clock=clock,
                  sleep=clock.sleep)
    days = [c["day"] for c in calls(tmp_path / "pricing" / "pr1" / "calls.jsonl") if c["api"] == SEARCH_API]
    assert days == ["2026-12-10", "2026-12-10"]


def test_not_before_waits_and_each_call_is_recorded_ok_or_failed(tmp_path):
    from botocore.exceptions import ClientError

    clock = Clock(at("2026-12-09", 23, 50))

    def call(i):
        if i == 1:
            raise ClientError({"Error": {"Code": "AccessDenied",
                                         "Message": "arn:aws:iam::123456789012:role/x is not authorized"}}, "Search")
        return [i]

    seen = []
    done = run_calls(tmp_path / "pricing" / "pr1", SEARCH_API, 3, call, not_before=at("2026-12-10", 0, 1),
                     clock=clock, sleep=clock.sleep, on_result=seen.append)
    assert done["calls"] == 3 and done["errors"] == 1 and seen == [[0], [2]]
    recs = calls(tmp_path / "pricing" / "pr1" / "calls.jsonl")
    assert [r["day"] for r in recs] == ["2026-12-10"] * 3
    assert recs[0]["ts"].startswith("2026-12-10T00:01")
    assert [r["ok"] for r in recs] == [True, False, True]
    assert "123456789012" not in recs[1]["error"] and "<account>" in recs[1]["error"]
    assert set(recs[0]) == {"api", "i", "ts", "day", "ok", "error", "latency_ms"}


def test_a_batch_stops_after_too_many_failures_in_a_row(tmp_path):
    from context_evals.backends import SqlError

    def fail(i):
        raise SqlError("boom")

    clock = Clock(at("2026-12-10"))
    done = run_calls(tmp_path / "pricing" / "pr1", EXECUTE_SQL_API, 50, fail, max_consecutive_errors=3,
                     clock=clock, sleep=clock.sleep)
    assert done["calls"] == 3


def stub_active(session):
    """GetAgentContext only: the Search, Traverse and AgenticRetrieve batches check the Agent Context is ACTIVE
    and read nothing else."""
    session.stub("context").add_response("get_agent_context", {
        "id": AC, "arn": context_arn("agent-context", AC), "name": "tallgrass", "status": "ACTIVE",
        "createdAt": "2026-12-01T00:00:00Z", "updatedAt": "2026-12-01T00:00:00Z", "connectionMappings": [],
        "encryptionConfig": {"encryptionMode": "AWS_OWNED"}}, {"agentContextId": AC})


class RecordingSession(StubSession):
    """A StubSession that keeps the config each client was asked for (its stubbed clients are made first)."""

    def __init__(self) -> None:
        super().__init__()
        self.configs: dict = {}

    def client(self, name, **kwargs):
        if "config" in kwargs:
            self.configs[name] = kwargs["config"]
        return super().client(name, **kwargs)


def test_the_calls_are_the_harnesss_own_against_the_benchmark(no_aws, tmp_path):
    """Search saves the node IDs it finds; Traverse uses them; AgenticRetrieve runs with trace emission off;
    Retrieve asks for 5 passages. One request per call (no SDK retries)."""
    session = RecordingSession()
    ctx = session.stub("context")
    ctx.add_response("list_agent_contexts", {"items": [
        {"id": AC, "name": "tallgrass", "arn": context_arn("agent-context", AC),
         "updatedAt": "2026-12-01T00:00:00Z"}]}, {})
    stub_active(session)
    for i in range(2):
        ctx.add_response("search_agent_context", {"items": [
            {"nodeId": f"n{i}", "entityType": "NODE", "score": 0.9, "properties": {}},
            {"nodeId": "n0", "entityType": "NODE", "score": 0.5, "properties": {}}]},
            {"agentContextId": AC, "query": pricing_run.SEARCH_QUERIES[i], "searchType": "AUTO", "maxResults": 8})
    call = pricing_run.make_call(SEARCH_API, session)
    assert session.configs["context"].retries["total_max_attempts"] == 1
    collector = pricing_run.NodeCollector(tmp_path / "nodes.json", "2026-12-10")
    for i in range(2):
        collector(call(i))
    collector.save()
    nodes = pricing_run.read_nodes(tmp_path / "nodes.json")
    assert nodes == ["n0", "n1"]

    session = StubSession()
    ctx = session.stub("context")
    ctx.add_response("list_agent_contexts", {"items": [{"id": AC, "name": "tallgrass",
                                                         "updatedAt": "2026-12-01T00:00:00Z"}]}, {})
    stub_active(session)
    for node in ["n0", "n1", "n0"]:
        ctx.add_response("traverse_agent_context", {"items": []}, {
            "agentContextId": AC, "nodeId": node, "maxResults": 40,
            "traversalStrategy": {"direction": "BOTH", "maxDepth": 1}})
    call = pricing_run.make_call(TRAVERSE_API, session, nodes)
    for i in range(3):
        call(i)
    session.assert_no_pending_responses()

    session = StubSession()
    ctx = session.stub("context")
    ctx.add_response("list_agent_contexts", {"items": [{"id": AC, "name": "tallgrass",
                                                         "updatedAt": "2026-12-01T00:00:00Z"}]}, {})
    stub_active(session)
    ctx.add_response("agentic_retrieve", {"answer": "a", "retrievedContext": []}, {
        "agentContextId": AC, "messages": [{"role": "USER", "content": pricing_run.QUESTIONS[0]}],
        "analysisConfiguration": {"emitTrace": "DISABLED"}})
    pricing_run.make_call(AGENTIC_API, session)(0)
    session.assert_no_pending_responses()

    session = RecordingSession()
    for stack, outputs in [("TallgrassData", {"AthenaWorkGroupName": "tallgrass", "GlueDatabaseName": "tallgrass"}),
                           ("TallgrassKnowledge", {"KnowledgeBaseId": "KBTEST0001"})]:
        session.stub("cloudformation").add_response("describe_stacks", {"Stacks": [{
            "StackName": stack, "CreationTime": "2026-12-01T00:00:00Z", "StackStatus": "CREATE_COMPLETE",
            "Outputs": [{"OutputKey": k, "OutputValue": v} for k, v in outputs.items()]}]}, {"StackName": stack})
    session.stub("bedrock-agent-runtime").add_response("retrieve", {"retrievalResults": []}, {
        "knowledgeBaseId": "KBTEST0001", "retrievalQuery": {"text": pricing_run.SEARCH_QUERIES[0]},
        "retrievalConfiguration": {"managedSearchConfiguration": {"numberOfResults": 5}}})
    pricing_run.make_call(RETRIEVE_API, session)(0)
    assert session.configs["bedrock-agent-runtime"].retries["total_max_attempts"] == 1
    session.assert_no_pending_responses()


def test_traverse_needs_node_ids_from_an_earlier_search(tmp_path):
    with pytest.raises(SystemExit, match="earlier UTC day"):
        pricing_run.read_nodes(tmp_path / "nodes.json")


def test_the_sql_reads_the_benchmarks_physical_tables_and_columns():
    import sqlglot
    from sqlglot import exp

    from context_evals.execute_sql import rewrite
    from context_evals.synthetic import schema

    tables = {schema.physical(t).name: set(schema.physical(t).column_names) for t in schema.TABLES}
    arns = {t: f"arn:aws:glue:us-west-2:123456789012:table/tallgrass/{t}" for t in tables}
    assert len(set(pricing_run.SQL)) == len(pricing_run.SQL) >= 20
    for sql in pricing_run.SQL:
        tree = sqlglot.parse_one(sql, read="postgres")
        used = {t.name for t in tree.find_all(exp.Table)} - {c.alias_or_name for c in tree.find_all(exp.CTE)}
        assert used <= set(tables), sql
        known = set().union(*(tables[t] for t in used))
        aliases = {a.alias for a in tree.find_all(exp.Alias)}
        for col in tree.find_all(exp.Column):
            assert col.name in known | aliases, (sql, col.name)
        rewrite(sql, arns, "tallgrass")  # what ExecuteSqlEngine sends
    assert len(set(pricing_run.SEARCH_QUERIES)) == len(pricing_run.SEARCH_QUERIES) >= 25
    assert len(set(pricing_run.QUESTIONS)) == len(pricing_run.QUESTIONS) >= 20


# ---------------------------------------------------------------- derive

D1, D2 = "2026-12-10", "2026-12-11"
TRIAL = "USW2-AWS-Context:Consumption-based:Agent-Operation:Trial"


def group(keys, units=0.0, usd=0.0):
    return {"Keys": keys, "Metrics": {"UsageQuantity": {"Amount": str(units), "Unit": "N/A"},
                                      "UnblendedCost": {"Amount": str(usd), "Unit": "USD"}}}


def day(start, groups):
    return {"TimePeriod": {"Start": start, "End": pricing_run._next_day(start)}, "Total": {}, "Groups": groups,
            "Estimated": True}


def stub_billing(ce, context_days, bedrock_days, service_days, start=D1, end="2026-12-12"):
    period = {"Start": start, "End": end}
    by_op_type = [{"Type": "DIMENSION", "Key": "OPERATION"}, {"Type": "DIMENSION", "Key": "USAGE_TYPE"}]
    usage_only = {"Dimensions": {"Key": "RECORD_TYPE", "Values": ["Usage"]}}
    # AWS Context in two pages, to check page tokens are followed (each page is a $0.01 request).
    ce.add_response("get_cost_and_usage", {"ResultsByTime": context_days[:1], "NextPageToken": "p2"}, {
        "TimePeriod": period, "Granularity": "DAILY", "Metrics": ["UsageQuantity", "UnblendedCost"],
        "Filter": {"Dimensions": {"Key": "SERVICE", "Values": ["AWS Context"]}}, "GroupBy": by_op_type})
    ce.add_response("get_cost_and_usage", {"ResultsByTime": context_days[1:]}, {
        "TimePeriod": period, "Granularity": "DAILY", "Metrics": ["UsageQuantity", "UnblendedCost"],
        "Filter": {"Dimensions": {"Key": "SERVICE", "Values": ["AWS Context"]}}, "GroupBy": by_op_type,
        "NextPageToken": "p2"})
    ce.add_response("get_cost_and_usage", {"ResultsByTime": bedrock_days}, {
        "TimePeriod": period, "Granularity": "DAILY", "Metrics": ["UsageQuantity", "UnblendedCost"],
        "Filter": {"And": [{"Dimensions": {"Key": "SERVICE", "Values": ["Amazon Bedrock",
                                                                           "Amazon Bedrock Managed Knowledge Base"]}},
                           usage_only]},
        "GroupBy": by_op_type})
    ce.add_response("get_cost_and_usage", {"ResultsByTime": service_days}, {
        "TimePeriod": period, "Granularity": "DAILY", "Metrics": ["UnblendedCost"], "Filter": usage_only,
        "GroupBy": [{"Type": "DIMENSION", "Key": "SERVICE"}]})


def two_day_run(tmp_path):
    run = tmp_path / "pricing" / "pr-2026-12"
    write_calls(run, D1, SEARCH_API, 200)
    write_calls(run, D1, AGENTIC_API, 50, ok=48)
    write_calls(run, D1, EXECUTE_SQL_API, 200)
    write_calls(run, D2, TRAVERSE_API, 200)
    write_calls(run, D2, RETRIEVE_API, 200)
    return run


def two_day_billing(session):
    stub_billing(
        session.stub("ce"),
        context_days=[
            day(D1, [group(["SearchTraverse", TRIAL], 37.5), group(["AgenticRetrieval", TRIAL], 40.0),
                     group(["GraphCuration", TRIAL], 3.0), group(["GraphStorage", TRIAL], 0.01)]),
            day(D2, [group(["SearchTraverse", TRIAL], 6.0), group(["AgenticRetrieval", TRIAL], 2.0)])],
        bedrock_days=[
            day(D1, [group(["Retrieve", "USW2-KnowledgeBase-Retrieve"], 50, 0.024),
                     group(["InvokeModelInference", "USW2-Claude-input-tokens"], 1e6, 3.0)]),
            day(D2, [group(["Retrieve", "USW2-Knowledge-Base:Consumption-based:Retrieval"], 200, 0.1),
                     # the managed KB's storage is upkeep, not a per-call charge, so it isn't matched
                     group(["Storage", "USW2-Knowledge-Base:Consumption-based:Storage"], 1e-5, 5e-5)])],
        service_days=[day(D1, [group(["AWS Context"], usd=0.0), group(["Amazon Bedrock"], usd=3.024)]),
                      day(D2, [group(["Amazon Bedrock"], usd=0.1)])])


def test_derive_divides_each_operations_units_by_that_days_calls_of_the_one_api_billed_under_it(no_aws, tmp_path):
    run = two_day_run(tmp_path)
    session = StubSession()
    two_day_billing(session)
    rates = derive(run, session.client("ce"), clock=lambda: at("2026-12-13", 12))
    session.assert_no_pending_responses()

    assert (rates["source"], rates["pricing_run"]) == ("pricing-run", "pr-2026-12")
    assert rates["units_per_call"] == {SEARCH_API: 0.1875, AGENTIC_API: pytest.approx(40 / 48),
                                       EXECUTE_SQL_API: 0.0, TRAVERSE_API: 0.03, RETRIEVE_API: 0.0}
    u = rates["usd_per_call"]
    assert u[SEARCH_API] == pytest.approx(0.1875 * 0.04)
    assert u[TRAVERSE_API] == pytest.approx(0.03 * 0.04)
    # AgenticRetrieve: its agent-units over the 48 that succeeded, plus the day's Bedrock knowledge-base usage;
    # the Bedrock model inference doesn't match and isn't charged to it.
    assert u[AGENTIC_API] == pytest.approx((40 * 0.04 + 0.024) / 48)
    assert u[EXECUTE_SQL_API] == 0.0  # no ExecuteSQL usage 60 h after the day: counted as $0, with a warning
    assert u[RETRIEVE_API] == pytest.approx(0.1 / 200)
    assert u["RetrieveKnowledgeBase"] == u[RETRIEVE_API]  # arm F's Retrieve is the same call
    assert rates["trial"] is True and rates["aws_context_billed_usd"] == 0.0
    assert rates["apis"][AGENTIC_API]["errors"] == 2 and rates["apis"][AGENTIC_API]["days"] == [D1]
    assert rates["days"][D1]["bedrock_other"][0]["operation"] == "InvokeModelInference"
    assert [r["operation"] for r in rates["days"][D2]["bedrock_other"]] == ["Storage"]
    assert rates["days"][D1]["services_usd"] == {"Amazon Bedrock": 3.024}
    assert rates["cost_explorer"]["requests"] == 4 and rates["cost_explorer"]["usd"] == 0.04
    assert "athena" in rates["not_measured"] and SEARCH_API not in rates["not_measured"]

    w = "\n".join(rates["warnings"])
    assert f"{D1}: 3 units of GraphCuration" in w
    assert f"{D2}: 2 units of AgenticRetrieval, but no API billed as AgenticRetrieval was called" in w
    assert f"{D1}: 2 of 50 AgenticRetrieve calls failed" in w
    assert f"{D1}: no billed AWS Context ExecuteSQL usage for 200 ExecuteSql calls 60 h after" in w
    assert "AgenticRetrieve: only 48 successful calls" in w
    assert json.loads((run / "rates.json").read_text()) == rates


def test_derive_leaves_an_operation_with_no_usage_yet_pending(no_aws, tmp_path):
    run = tmp_path / "pricing" / "pr1"
    write_calls(run, D1, SEARCH_API, 100)
    write_calls(run, D1, AGENTIC_API, 60)
    session = StubSession()
    stub_billing(session.stub("ce"), [day(D1, [group(["SearchTraverse", TRIAL], 18.75)]), day(D1, [])], [], [],
                 end=D2)
    rates = derive(run, session.client("ce"), clock=lambda: at(D2, 10))
    assert rates["usd_per_call"] == {SEARCH_API: pytest.approx(0.1875 * 0.04)}
    assert rates["apis"][AGENTIC_API]["pending"] == [D1]
    w = "\n".join(rates["warnings"])
    assert f"{D1} ended 10 h ago" in w
    assert f"{D1}: no billed AWS Context AgenticRetrieval usage yet for 60 AgenticRetrieve calls" in w
    assert AGENTIC_API in rates["not_measured"]


def test_derive_refuses_to_split_a_day_two_apis_share(no_aws, tmp_path):
    """calls refuses this; a hand-edited calls.jsonl still can't produce a rate from it."""
    run = tmp_path / "pricing" / "pr1"
    write_calls(run, D1, SEARCH_API, 100)
    write_calls(run, D1, TRAVERSE_API, 100)
    session = StubSession()
    stub_billing(session.stub("ce"), [day(D1, [group(["SearchTraverse", TRIAL], 22.0)]), day(D1, [])], [], [],
                 end=D2)
    rates = derive(run, session.client("ce"), clock=lambda: at("2026-12-13"))
    assert SEARCH_API not in rates["usd_per_call"] and TRAVERSE_API not in rates["usd_per_call"]
    assert any("SearchAgentContext and TraverseAgentContext were both called" in w for w in rates["warnings"])


# ---------------------------------------------------------------- loading the rates

def derived_rates(tmp_path):
    run = two_day_run(tmp_path)
    session = StubSession()
    two_day_billing(session)
    derive(run, session.client("ce"), clock=lambda: at("2026-12-13", 12))
    return run / "rates.json"


def test_the_rates_file_is_what_economics_counts_as_measured(no_aws, tmp_path):
    path = derived_rates(tmp_path)
    rates = pricing.load_rates(path)
    assert economics.aws_rates(rates) == {"source": "pricing-run", "measured": True, "pricing_run": "pr-2026-12"}
    # Priced at the measured rates, falling back to the estimate for an API the run didn't measure.
    assert pricing.aws_cost({SEARCH_API: 2, "athena": 1}, rates) == pytest.approx(
        2 * rates["usd_per_call"][SEARCH_API] + pricing.USD_PER_CALL["athena"])
    assert pricing.aws_cost({SEARCH_API: 2}) == pytest.approx(2 * pricing.USD_PER_CALL[SEARCH_API])
    assert "athena" in pricing.estimated_apis(rates) and SEARCH_API not in pricing.estimated_apis(rates)


@pytest.mark.parametrize("bad, match", [
    ({"source": "estimate", "pricing_run": "x", "usd_per_call": {"ExecuteSql": 0}}, "not a pricing run"),
    ({"source": "pricing-run", "usd_per_call": {"ExecuteSql": 0}}, "not a pricing run"),
    ({"source": "pricing-run", "pricing_run": "x", "usd_per_call": {}}, "empty"),
    ({"source": "pricing-run", "pricing_run": "x", "usd_per_call": {"Nope": 1}}, "doesn't count"),
    ({"source": "pricing-run", "pricing_run": "x", "usd_per_call": {"ExecuteSql": "1"}}, "non-negative"),
])
def test_load_rates_refuses_anything_but_a_pricing_runs_rates(tmp_path, bad, match):
    path = tmp_path / "rates.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match=match):
        pricing.load_rates(path)


def test_run_with_aws_rates_records_them_and_prices_at_them(tmp_path, monkeypatch, no_aws, fixture_backends,
                                                           capsys):
    from context_evals.cli import main

    from conftest import FIXTURE

    path = derived_rates(tmp_path)
    monkeypatch.chdir(tmp_path)
    eval_set = tmp_path / "evalset"
    main(["build-set", "--log", str(FIXTURE / "query_log.jsonl"), "--out", str(eval_set), *fixture_backends])
    args = ["run", "--set", str(eval_set), "--models", "opus", "--trials", "1", "--split-trials", "1",
            *fixture_backends]
    main([*args, "--run-id", "measured", "--aws-rates", str(path)])
    config = json.loads((tmp_path / "results" / "measured" / "run_config.json").read_text())
    assert config["aws_rates"] == json.loads(path.read_text())
    assert economics.aws_rates(config["aws_rates"])["measured"] is True
    assert "didn't measure" in capsys.readouterr().err  # the estimates it falls back to are named
    # The default is unchanged: the estimates' label.
    main([*args, "--run-id", "estimated"])
    config = json.loads((tmp_path / "results" / "estimated" / "run_config.json").read_text())
    assert config["aws_rates"] == pricing.RATES_SOURCE
    # A resume must price at the same rates.
    with pytest.raises(SystemExit, match="different configuration"):
        main([*args, "--run-id", "estimated", "--aws-rates", str(path)])


def test_a_run_record_is_priced_at_the_measured_rate(no_aws, tmp_path):
    import dataclasses

    from context_evals.arms import ARMS
    from context_evals.backends import make_backends
    from context_evals.llm import AgentResult
    from context_evals.runner import run_one

    from conftest import FIXTURE

    rates = pricing.load_rates(derived_rates(tmp_path))
    session = StubSession()
    session.stub("context").add_response("agentic_retrieve", {"answer": "a", "retrievedContext": []}, {
        "agentContextId": AC, "messages": [{"role": "USER", "content": "rule?"}],
        "analysisConfiguration": {"emitTrace": "DISABLED"}})

    class AsksOnce:
        def run_agent(self, request, tools):
            {t.name: t for t in tools}["ask_context"].handler({"question": "rule?"})
            return AgentResult(output={"answer_status": "answered", "answer": "3", "sql": "SELECT 3 AS n"},
                               cost_usd=0.01)

    backends = dataclasses.replace(make_backends(f"duckdb:{FIXTURE / 'seed.sql'}", None, agent_context=AC,
                                                 aws_session=session), llm=AsksOnce())
    rec = run_one({"id": "q1", "text": "q"}, ARMS["agentic"], "opus", 1, backends, rates)
    assert rec["aws_cost_usd"] == pytest.approx(rates["usd_per_call"][AGENTIC_API])


def test_the_report_names_the_pricing_run():
    from context_evals.report import _aws_prices

    line = _aws_prices({"source": "pricing-run", "pricing_run": "pr1", "usd_per_call": {SEARCH_API: 0.01}})
    assert line.startswith("measured in pricing run pr1 for SearchAgentContext; estimated for ")
    assert _aws_prices("estimate: x") == "estimate: x"
