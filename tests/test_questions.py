# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""build-set writes the questions and groups them: what the writer may see, what a question may say,
and each question's primary group."""

import dataclasses
import json

import pytest

from context_evals.backends import Backends, make_backends
from context_evals.builder import build_set
from context_evals.checks import ROUND_TRIP_MODEL
from context_evals.files import read_jsonl
from context_evals.grouping import LlmGrouper
from context_evals.knowledge import FileCatalog
from context_evals.llm import ReplayLLM
from context_evals.querylog import fingerprint

from conftest import FIXTURE

COUNT_BY_STATUS = "SELECT status, COUNT(*) AS n FROM orders GROUP BY status"
NORTH_AVG = ("SELECT AVG(o.total) AS avg_total FROM orders o JOIN customers c ON o.customer_id = c.customer_id "
             "WHERE c.region = 'north'")


class Spy:
    """Passes completions to a replay cassette and keeps every request."""

    def __init__(self, inner):
        self.inner, self.calls = inner, []

    def complete(self, **kw):
        self.calls.append(kw)
        return self.inner.complete(**kw)

    def prompts(self, purpose):
        return [c["prompt"] for c in self.calls if c["purpose"] == purpose]


def record(sql, nearby="", timestamp="2026-11-02T09:00:00Z", user="analyst-a"):
    return {"sql": sql, "timestamp": timestamp, "user": user, "nearby_text": nearby, "source": "test"}


def setup(tmp_path, records, written, capabilities=None, group_model="sonnet", batch_size=25):
    """A query log, and a hand-written cassette: the question written for each logged SQL (`written`), and
    grouper batches giving each logged SQL's capabilities (default single-table)."""
    log = tmp_path / "log.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in records))
    capabilities = capabilities or {}
    sqls = {fingerprint(r["sql"], "duckdb"): r["sql"] for r in records}
    fps = sorted(sqls)
    entries = [{"request": {"kind": "complete", "purpose": "write_question", "model": "sonnet", "subject": sql},
                "response": {"output": {"question": text}, "cost_usd": 0.001}} for sql, text in written.items()]
    # The round trip reproduces each question's logged SQL (test_checks.py covers round trips that fail).
    entries += [{"request": {"kind": "complete", "purpose": "round_trip", "model": ROUND_TRIP_MODEL,
                             "subject": text}, "response": {"output": {"sql": sql}}} for sql, text in written.items()]
    for start in range(0, len(fps), batch_size):
        batch = fps[start:start + batch_size]
        entries.append({
            "request": {"kind": "complete", "purpose": "group", "model": group_model, "subject": "\n".join(batch)},
            "response": {"output": {"items": [
                {"id": i + 1, "capabilities": capabilities.get(sqls[fp], ["single-table"])}
                for i, fp in enumerate(batch)]}, "cost_usd": 0.002}})
    cassette = tmp_path / "cassette.jsonl"
    cassette.write_text("".join(json.dumps(e) + "\n" for e in entries))
    llm = Spy(ReplayLLM(cassette))
    return log, llm, Backends(sql=make_backends(f"duckdb:{FIXTURE / 'seed.sql'}", None).sql, llm=llm)


def with_catalog(tmp_path, backends, catalog):
    """The backends with `catalog` as the knowledge source arm B uses (a FileCatalog, as `--catalog` loads it)."""
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(catalog))
    return dataclasses.replace(backends, knowledge=dataclasses.replace(backends.knowledge, catalog=FileCatalog(path)))


def build(tmp_path, log, llm, backends, catalog=None, **kw):
    out = tmp_path / "set"
    if catalog is not None:
        backends = with_catalog(tmp_path, backends, catalog)
    questions = build_set(log, out, backends, grouper=LlmGrouper(llm), **kw)
    return questions, read_jsonl(out / "build_log.jsonl"), json.loads((out / "build_config.json").read_text())


def test_each_question_gets_its_hardest_capability_as_primary_group_and_the_rest_as_tags(tmp_path, no_aws):
    log, llm, backends = setup(
        tmp_path, [record(COUNT_BY_STATUS), record(NORTH_AVG)],
        {COUNT_BY_STATUS: "How many orders are there in each status?",
         NORTH_AVG: "What's the average order value for customers in the north region?"},
        {NORTH_AVG: ["join", "governed-metric"], COUNT_BY_STATUS: ["single-table"]})
    questions, _, config = build(tmp_path, log, llm, backends)
    by_sql = {q["gold"]["sql"]: q for q in questions}
    assert (by_sql[NORTH_AVG]["primary_group"], by_sql[NORTH_AVG]["secondary_tags"]) == ("governed-metric", ["join"])
    assert (by_sql[COUNT_BY_STATUS]["primary_group"], by_sql[COUNT_BY_STATUS]["secondary_tags"]) == ("single-table", [])
    # Both fingerprints were grouped in one call.
    assert len(llm.prompts("group")) == 1
    assert config["grouper"] == {"kind": "llm", "model": "sonnet", "model_id": "claude-sonnet-5-5", "batch_size": 25}
    assert config["grouping"] == {"calls": 1, "cost_usd": pytest.approx(0.002), "ungrouped": 0}


TOP_SPENDER = ("SELECT customer_id, SUM(total) AS spend FROM orders WHERE status = 'shipped' "
               "GROUP BY customer_id ORDER BY spend DESC LIMIT 1")


@pytest.mark.parametrize("text, name", [
    ("Which customer_id has the highest shipped spend?", "customer_id"),
    ("Which CUSTOMER_ID has the highest shipped spend?", "customer_id"),
    ("What is the top orders.total among shipped orders?", "orders.total"),
])
def test_a_question_naming_a_table_or_column_is_rejected(tmp_path, no_aws, text, name):
    log, llm, backends = setup(tmp_path, [record(COUNT_BY_STATUS), record(TOP_SPENDER)],
                               {COUNT_BY_STATUS: "How many orders are there in each status?", TOP_SPENDER: text})
    questions, build_log, _ = build(tmp_path, log, llm, backends)
    # Ordinary words that happen to be names ("orders", "status") are fine.
    assert [q["text"] for q in questions] == ["How many orders are there in each status?"]
    assert questions[0]["checks"]["question_text"] == {"passed": True}
    rejected = next(e for e in build_log if e["status"] == "excluded")
    assert rejected["reason"] == f"question names a table or column: {name}"


@pytest.mark.parametrize("seed", range(4))
def test_a_rejected_question_is_replaced_by_the_next_in_its_group(tmp_path, no_aws, seed):
    log, llm, backends = setup(tmp_path, [record(COUNT_BY_STATUS), record(TOP_SPENDER)],
                               {COUNT_BY_STATUS: "How many orders are there in each status?",
                                TOP_SPENDER: "Which customer_id spent the most?"})
    questions, _, config = build(tmp_path, log, llm, backends, size=1, seed=seed)
    assert [q["text"] for q in questions] == ["How many orders are there in each status?"]
    assert config["sample"]["shortfall"] == {}


@pytest.mark.parametrize("now", ["CURRENT_DATE", "current_date()", "today()", "now()", "CURRENT_TIMESTAMP"])
def test_the_current_date_in_gold_is_the_day_the_user_ran_the_query(tmp_path, no_aws, now):
    sql = f"SELECT CAST(CAST({now} AS DATE) - INTERVAL 7 DAY AS DATE) AS week_ago, COUNT(*) AS n FROM orders"
    log, llm, backends = setup(tmp_path, [record(sql, timestamp="2026-11-02T09:00:00Z")],
                               {sql: "How many orders were there as of 2026-10-26?"})
    [q], _, _ = build(tmp_path, log, llm, backends)
    # Gold is what the user saw on 2026-11-02, not what the query returns on the day the set is built.
    assert q["gold"]["result"]["rows"] == [["2026-10-26", 6]]
    assert now.lower() not in q["gold"]["sql"].lower()
    assert q["source"]["as_of"] == "2026-11-02"
    # The writer sees the pinned query and the date, so it can write absolute dates.
    [prompt] = llm.prompts("write_question")
    assert now.lower() not in prompt.lower()
    assert "2026-11-02" in prompt


@pytest.mark.parametrize("text, phrase", [
    ("How many orders were placed last month?", "last month"),
    ("How many orders shipped yesterday?", "yesterday"),
    ("How many orders were placed in the past 30 days?", "past 30 days"),
    ("What's our order count this year?", "this year"),
    ("What's revenue year to date?", "year to date"),
    ("How many orders were cancelled 3 weeks ago?", "3 weeks ago"),
    ("How many orders are open today?", "today"),
])
def test_a_question_with_a_relative_date_is_rejected(tmp_path, no_aws, text, phrase):
    log, llm, backends = setup(tmp_path, [record(COUNT_BY_STATUS)], {COUNT_BY_STATUS: text})
    questions, build_log, _ = build(tmp_path, log, llm, backends)
    assert questions == []
    assert build_log[0]["reason"] == f"question has a relative date: {phrase}"


CATALOG = {"database": "shop", "tables": {
    "orders": {"description": "One row per customer order.", "columns": {
        "status": {"type": "VARCHAR", "description": "Fulfilment state: shipped, pending or cancelled."},
        "total": {"type": "DECIMAL", "description": "Order value in USD, after discounts."}}},
    "customers": {"description": "Customer master data.", "columns": {
        "region": {"type": "VARCHAR", "description": "Sales region."}}},
}}


def test_without_nearby_phrasing_the_writer_falls_back_to_the_catalog_for_the_tables_read(tmp_path, no_aws):
    log, llm, backends = setup(tmp_path, [record(COUNT_BY_STATUS)],
                               {COUNT_BY_STATUS: "How many orders are there in each fulfilment state?"})
    [q], _, _ = build(tmp_path, log, llm, backends, catalog=CATALOG)
    assert q["writer_inputs"] == ["sql", "catalog"]
    [prompt] = llm.prompts("write_question")
    assert "Fulfilment state: shipped, pending or cancelled." in prompt
    assert "One row per customer order." in prompt
    assert "Customer master data." not in prompt  # the query doesn't read customers


def test_with_nearby_phrasing_the_writer_doesnt_see_the_catalog(tmp_path, no_aws):
    log, llm, backends = setup(tmp_path, [record(COUNT_BY_STATUS, nearby="orders by status for the ops review")],
                               {COUNT_BY_STATUS: "How many orders are there in each status?"})
    [q], _, _ = build(tmp_path, log, llm, backends, catalog=CATALOG)
    assert q["writer_inputs"] == ["sql", "nearby_text"]
    [prompt] = llm.prompts("write_question")
    assert "orders by status for the ops review" in prompt
    assert "Fulfilment state" not in prompt


@pytest.mark.parametrize("catalog", [None, {"database": "shop", "tables": {"invoices": {
    "description": "Invoices.", "columns": {}}}}])
def test_with_no_catalog_entry_for_the_query_the_writer_sees_the_sql_alone(tmp_path, no_aws, catalog):
    log, llm, backends = setup(tmp_path, [record(COUNT_BY_STATUS)],
                               {COUNT_BY_STATUS: "How many orders are there in each status?"})
    [q], _, _ = build(tmp_path, log, llm, backends, catalog=catalog)
    assert q["writer_inputs"] == ["sql"]
    assert "<catalog>" not in llm.prompts("write_question")[0]


class Tripwire:
    """Stands in for a knowledge source the builder must not use (AWS Context above all). Any use of it (an
    attribute, a call, formatting it) is recorded and fails."""

    MARKER = "CONTEXT-CONTENTS-7f3a"

    def __init__(self):
        object.__setattr__(self, "touched", [])

    def _touch(self, what):
        self.touched.append(what)
        raise AssertionError(f"the eval-set builder used a forbidden knowledge source ({what})")

    def __getattr__(self, name):
        return self._touch(f"attribute {name}")

    def __call__(self, *a, **kw):
        return self._touch("call")

    def __str__(self):
        self.touched.append("str")
        return self.MARKER

    __repr__ = __format__ = lambda self, *a: self.__str__()


def test_the_builder_is_never_given_aws_context_and_uses_no_source_but_the_catalog(tmp_path, no_aws):
    log, llm, backends = setup(
        tmp_path, [record(COUNT_BY_STATUS), record(NORTH_AVG, nearby="north region order value")],
        {COUNT_BY_STATUS: "How many orders are there in each status?",
         NORTH_AVG: "What's the average order value for customers in the north region?"},
        {NORTH_AVG: ["join"]})
    wires = {name: Tripwire() for name in ("context", "documents", "knowledge_base", "metrics")}
    backends = dataclasses.replace(backends, knowledge=dataclasses.replace(backends.knowledge, **wires))
    # for_builder drops AWS Context entirely and keeps the catalog arm B uses.
    stripped = with_catalog(tmp_path, backends, CATALOG).for_builder().knowledge
    assert stripped.context is None and isinstance(stripped.catalog, FileCatalog)
    questions, _, _ = build(tmp_path, log, llm, backends, catalog=CATALOG)
    assert len(questions) == 2
    by_sql = {q["gold"]["sql"]: q for q in questions}
    assert by_sql[COUNT_BY_STATUS]["writer_inputs"] == ["sql", "catalog"]  # the catalog did reach the writer
    assert {name: w.touched for name, w in wires.items()} == {name: [] for name in wires}
    # Neither the writer, the grouper nor the round trip saw anything from them.
    assert llm.calls and not any(Tripwire.MARKER in c["prompt"] for c in llm.calls)
    assert {c["purpose"] for c in llm.calls} == {"group", "write_question", "round_trip"}
    written = "".join(p.read_text() for p in (tmp_path / "set").iterdir())
    assert Tripwire.MARKER not in written


def test_build_set_cli_groups_with_the_llm_and_takes_a_catalog(tmp_path, no_aws, monkeypatch):
    from context_evals import cli

    log, llm, backends = setup(
        tmp_path, [record(COUNT_BY_STATUS), record(NORTH_AVG)],
        {COUNT_BY_STATUS: "How many orders are there in each fulfilment state?",
         NORTH_AVG: "What's the average order value for customers in the north region?"},
        {NORTH_AVG: ["join"]}, group_model="haiku", batch_size=1)
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps(CATALOG))
    # The real knowledge sources from the common flags, with the test's SQL engine and replay LLM.
    monkeypatch.setattr(cli, "make_backends", lambda sql, llm_, **k: dataclasses.replace(
        backends, knowledge=make_backends(None, None, **k).knowledge))
    out = tmp_path / "cli"
    cli.main(["build-set", "--log", str(log), "--out", str(out), "--catalog", str(catalog),
              "--grouper-model", "haiku", "--group-batch-size", "1"])
    config = json.loads((out / "build_config.json").read_text())
    assert config["grouper"] == {"kind": "llm", "model": "haiku", "model_id": "claude-haiku-5-5", "batch_size": 1}
    assert config["grouping"]["calls"] == 2
    # The same catalog arm B gets from --catalog, identified by the same hash its run config records.
    assert config["catalog"]["sha256"] == FileCatalog(catalog).describe()["sha256"]
    questions = {q["gold"]["sql"]: q for q in read_jsonl(out / "questions.jsonl")}
    assert questions[NORTH_AVG]["primary_group"] == "join"
    assert questions[COUNT_BY_STATUS]["writer_inputs"] == ["sql", "catalog"]


def test_build_set_cli_can_skip_grouping(tmp_path, no_aws, monkeypatch):
    from context_evals import cli

    log, llm, backends = setup(tmp_path, [record(COUNT_BY_STATUS)],
                               {COUNT_BY_STATUS: "How many orders are there in each status?"})
    monkeypatch.setattr(cli, "make_backends", lambda sql, llm_, **k: backends)
    cli.main(["build-set", "--log", str(log), "--out", str(tmp_path / "cli"), "--grouper", "none"])
    assert llm.prompts("group") == []
    [q] = read_jsonl(tmp_path / "cli" / "questions.jsonl")
    assert q["primary_group"] is None


def test_absolute_dates_and_data_relative_phrases_are_fine(tmp_path, no_aws):
    text = "As of 2 November 2026, what is the most recent order in each status, from October 2026 on?"
    log, llm, backends = setup(tmp_path, [record(COUNT_BY_STATUS)], {COUNT_BY_STATUS: text})
    questions, _, _ = build(tmp_path, log, llm, backends)
    assert [q["text"] for q in questions] == [text]
