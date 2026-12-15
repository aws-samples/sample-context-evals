# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""build-set's automatic checks on gold (eval-design §2 "Verification", ADR 0002): the gold runs and returns
the same result twice, the result isn't empty or trivially large, the question isn't a duplicate, and an
independent text-to-SQL round trip reproduces the result. A question failing any check is excluded, logged
with the check it failed, and replaced from its group; only a question passing them all is auto-checked.

The cassettes here are hand-written."""

import json

import pytest

from context_evals.backends import Backends, make_backends
from context_evals.builder import build_set
from context_evals.files import read_jsonl
from context_evals.llm import ReplayLLM

from conftest import FIXTURE

ROUND_TRIP_MODEL = "global.anthropic.claude-opus-5-5"
COUNT_BY_STATUS = "SELECT status, COUNT(*) AS n FROM orders GROUP BY status"
COUNT_BY_STATUS_Q = "How many orders are there in each status?"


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


def setup(tmp_path, written, round_trip=None, nearby=None, timestamp="2026-11-02T09:00:00Z"):
    """A query log of the SQL in `written` (logged SQL -> the question written for it), and a hand-written
    cassette: those questions, and the round trip's SQL for each question (`round_trip`, question -> SQL; by
    default the logged SQL itself, so the round trip passes)."""
    nearby = nearby or {}
    log = tmp_path / "log.jsonl"
    log.write_text("".join(json.dumps(record(sql, nearby.get(sql, ""), timestamp)) + "\n" for sql in written))
    round_trip = {**{q: sql for sql, q in written.items()}, **(round_trip or {})}
    entries = [{"request": {"kind": "complete", "purpose": "write_question", "model": "sonnet", "subject": sql},
                "response": {"output": {"question": q}, "cost_usd": 0.001}} for sql, q in written.items()]
    entries += [{"request": {"kind": "complete", "purpose": "round_trip", "model": ROUND_TRIP_MODEL, "subject": q},
                 "response": {"output": {"sql": sql}, "cost_usd": 0.004}} for q, sql in round_trip.items()]
    cassette = tmp_path / "cassette.jsonl"
    cassette.write_text("".join(json.dumps(e) + "\n" for e in entries))
    llm = Spy(ReplayLLM(cassette))
    return log, llm, Backends(sql=make_backends(f"duckdb:{FIXTURE / 'seed.sql'}", None).sql, llm=llm)


def build(tmp_path, log, backends, **kw):
    out = tmp_path / "set"
    questions = build_set(log, out, backends, **kw)
    return questions, read_jsonl(out / "build_log.jsonl"), json.loads((out / "build_config.json").read_text())


def excluded(build_log):
    return {e["check"]: e for e in build_log if e["status"] == "excluded"}


def test_gold_that_returns_a_different_result_the_second_time_is_excluded(tmp_path, no_aws):
    sql = "SELECT random() * 1e9 AS r"  # scaled: results compare at 2 decimal places, so random() alone ties ~1% of the time
    log, _, backends = setup(tmp_path, {COUNT_BY_STATUS: COUNT_BY_STATUS_Q, sql: "Pick a random number?"})
    questions, build_log, _ = build(tmp_path, log, backends)
    assert [q["text"] for q in questions] == [COUNT_BY_STATUS_Q]
    entry = excluded(build_log)["same_result_twice"]
    assert entry["reason"] == "gold returned a different result the second time it ran"


@pytest.mark.parametrize("sql, reason", [
    ("SELECT order_id FROM orders WHERE status = 'returned'", "gold result is empty"),
    # An aggregate over no rows returns one row of NULLs, which is no answer either.
    ("SELECT SUM(total) AS spend FROM orders WHERE status = 'returned'", "gold result is empty (only NULLs)"),
    ("SELECT order_id, total FROM orders", "gold result is trivially large: 6 rows, over the limit of 5"),
])
def test_gold_that_is_empty_or_trivially_large_is_excluded(tmp_path, no_aws, sql, reason):
    log, _, backends = setup(tmp_path, {COUNT_BY_STATUS: COUNT_BY_STATUS_Q, sql: "What did the user ask?"})
    questions, build_log, config = build(tmp_path, log, backends, max_gold_rows=5)
    assert [q["text"] for q in questions] == [COUNT_BY_STATUS_Q]
    assert excluded(build_log)["result_size"]["reason"] == reason
    assert config["checks"]["max_gold_rows"] == 5


SHIPPED = "SELECT COUNT(*) AS n FROM orders WHERE status = 'shipped'"
SHIPPED_AGAIN = "SELECT COUNT(order_id) AS shipped_orders FROM orders WHERE status = 'shipped'"
OVER_TEN = "SELECT COUNT(*) AS n FROM orders WHERE total > 10"  # also 4
PENDING_BY_CUSTOMER = "SELECT customer_id, COUNT(*) AS n FROM orders WHERE status = 'pending' GROUP BY customer_id"


@pytest.mark.parametrize("seed", range(4))
def test_a_near_identical_question_with_the_same_result_is_a_duplicate_and_the_first_drawn_is_kept(
        tmp_path, no_aws, seed):
    # Another query shape with the same result, and a near-identical question.
    written = {SHIPPED: "How many orders have shipped?", SHIPPED_AGAIN: "How many orders have been shipped?"}
    log, _, backends = setup(tmp_path, written)
    questions, build_log, config = build(tmp_path, log, backends, seed=seed)
    [kept] = questions
    entry = excluded(build_log)["not_duplicate"]
    assert entry["reason"] == f"duplicate of {kept['id']}"
    assert {entry["question"], kept["text"]} == set(written.values())
    assert config["checks"]["duplicate_similarity"] == 0.8


def test_the_same_question_with_a_different_result_is_a_duplicate(tmp_path, no_aws):
    # One of them is wrong, or the question is ambiguous; either way the set can't hold both. Both have the
    # same text, so they share a round-trip recording, which reproduces SHIPPED's result only (a round-trip
    # failure keeps a question in the set, so whichever is drawn first stays).
    text = "How many orders have shipped?"
    for seed in range(4):
        log, _, backends = setup(tmp_path, {SHIPPED: text, PENDING_BY_CUSTOMER: text}, round_trip={text: SHIPPED})
        questions, build_log, _ = build(tmp_path, log, backends, seed=seed)
        [kept] = questions
        assert excluded(build_log)["not_duplicate"]["reason"] == f"duplicate of {kept['id']}"


NORTH_SHIPPED = ("SELECT AVG(o.total) AS avg_total FROM orders o JOIN customers c ON o.customer_id = c.customer_id "
                 "WHERE c.region = 'north' AND o.status = 'shipped'")
NORTH_SHIPPED_Q = "What is the average value of shipped orders for customers in the north region?"
NORTH_ALL = ("SELECT ROUND(AVG(o.total), 2) AS avg FROM orders o JOIN customers c USING (customer_id) "
             "WHERE c.region = 'north'")


def test_a_question_whose_round_trip_fails_stays_in_the_set_queued_for_owner_review(tmp_path, no_aws):
    # The round trip's SQL drops the shipped filter. The question may need a rule the round trip couldn't
    # know, which is the kind of question knowledge sources should help with, so it isn't excluded: it stays,
    # isn't auto-checked, and a data owner reviews it.
    log, _, backends = setup(tmp_path, {COUNT_BY_STATUS: COUNT_BY_STATUS_Q, NORTH_SHIPPED: NORTH_SHIPPED_Q},
                             round_trip={NORTH_SHIPPED_Q: NORTH_ALL})
    questions, build_log, config = build(tmp_path, log, backends)
    by_text = {q["text"]: q for q in questions}
    assert set(by_text) == {COUNT_BY_STATUS_Q, NORTH_SHIPPED_Q}
    north, count = by_text[NORTH_SHIPPED_Q], by_text[COUNT_BY_STATUS_Q]
    assert north["verification_status"] == "needs-owner-review"
    assert north["owner_review"] == {"queued": True, "reasons": ["round_trip"]}
    assert north["checks"]["round_trip"]["passed"] is False
    assert north["checks"]["round_trip"]["reason"] == "round trip's result differs from gold"
    assert north["checks"]["round_trip"]["sql"] == NORTH_ALL
    assert (count["verification_status"], count["owner_review"]) == ("auto-checked", {"queued": False, "reasons": []})
    assert config["owner_review_queue"] == [{"id": north["id"], "reasons": ["round_trip"]}]
    assert "round_trip" not in excluded(build_log)
    entry = next(e for e in build_log if e["id"] == north["id"])
    assert (entry["status"], entry["owner_review"], entry["round_trip_cost_usd"]) == ("included", True,
                                                                                     pytest.approx(0.004))


def test_build_config_records_the_round_trip_pass_rate_per_primary_group(tmp_path, no_aws):
    from context_evals.grouping import per_candidate

    log, _, backends = setup(tmp_path, {COUNT_BY_STATUS: COUNT_BY_STATUS_Q, SHIPPED: "How many orders have shipped?",
                                        NORTH_SHIPPED: NORTH_SHIPPED_Q}, round_trip={NORTH_SHIPPED_Q: NORTH_ALL})
    grouper = per_candidate(lambda c: "join" if "JOIN" in c.sql.upper() else "single-table")
    _, _, config = build(tmp_path, log, backends, grouper=grouper)
    assert config["checks"]["round_trip_pass_rate"] == {
        "join": {"run": 1, "passed": 0, "rate": 0.0},
        "single-table": {"run": 2, "passed": 2, "rate": 1.0}}


@pytest.mark.parametrize("sql, reason", [
    ("SELECT status, COUNT(*) AS n FROM no_such_table GROUP BY status", "round trip's SQL failed: "),
    ("DELETE FROM orders", "round trip's SQL isn't a single read-only query (dml)"),
    ("", "round trip wrote no SQL"),
])
def test_a_round_trip_whose_sql_fails_or_isnt_a_query_fails(tmp_path, no_aws, sql, reason):
    log, _, backends = setup(tmp_path, {COUNT_BY_STATUS: COUNT_BY_STATUS_Q}, round_trip={COUNT_BY_STATUS_Q: sql})
    [q], _, _ = build(tmp_path, log, backends)
    assert q["verification_status"] == "needs-owner-review"
    assert q["checks"]["round_trip"]["reason"].startswith(reason)


def test_the_round_trip_reads_the_same_pinned_clock_as_gold(tmp_path, no_aws):
    gold_sql = "SELECT COUNT(*) AS n FROM orders WHERE CURRENT_DATE > DATE '2026-11-01'"
    question = "As of 2 November 2026, how many orders are there?"
    # Unpinned, on any day after 2026-11-02, the round trip's SQL would count no orders and fail.
    rt = "SELECT COUNT(*) AS n FROM orders WHERE CURRENT_DATE < DATE '2026-11-03'"
    log, llm, backends = setup(tmp_path, {gold_sql: question}, round_trip={question: rt},
                               timestamp="2026-11-02T09:00:00Z")
    [q], _, _ = build(tmp_path, log, backends)
    assert q["gold"]["result"]["rows"] == [[6]]
    [prompt] = llm.prompts("round_trip")
    assert "2026-11-02" in prompt


def test_the_round_trip_sees_the_question_and_schema_names_only(tmp_path, no_aws):
    nearby = "avg shipped order value, north, for the board pack"
    log, llm, backends = setup(tmp_path, {NORTH_SHIPPED: NORTH_SHIPPED_Q}, nearby={NORTH_SHIPPED: nearby})
    [q], _, config = build(tmp_path, log, backends)
    [call] = [c for c in llm.calls if c["purpose"] == "round_trip"]
    assert (call["model"], call["subject"]) == (ROUND_TRIP_MODEL, NORTH_SHIPPED_Q)
    prompt = call["prompt"]
    assert NORTH_SHIPPED_Q in prompt
    assert "- customers: customer_id, region" in prompt and "- orders: order_id, customer_id, status, total" in prompt
    # Not the gold SQL, and not the phrasing the writer saw.
    assert "AVG(" not in prompt.upper() and "o.customer_id" not in prompt
    assert nearby not in prompt
    assert q["checks"]["round_trip"]["inputs"] == ["question", "schema"]
    assert config["round_trip_model"] == ROUND_TRIP_MODEL


CATALOG = {"database": "shop", "tables": {
    "orders": {"description": "One row per customer order.", "columns": {
        "status": {"type": "VARCHAR", "description": "Fulfilment state: shipped, pending or cancelled."}}},
    "customers": {"description": "Customer master data.", "columns": {
        "region": {"type": "VARCHAR", "description": "Sales region."}}},
    "invoices": {"description": "Invoices.", "columns": {}},
}}


def test_when_the_writer_used_the_catalog_the_round_trip_sees_the_whole_catalog(tmp_path, no_aws):
    import dataclasses

    from context_evals.knowledge import FileCatalog

    log, llm, backends = setup(tmp_path, {COUNT_BY_STATUS: "How many orders are in each fulfilment state?"})
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(CATALOG))
    backends = dataclasses.replace(backends, knowledge=dataclasses.replace(backends.knowledge,
                                                                           catalog=FileCatalog(path)))
    [q], _, _ = build(tmp_path, log, backends)
    assert q["writer_inputs"] == ["sql", "catalog"]
    assert q["checks"]["round_trip"]["inputs"] == ["question", "schema", "catalog"]
    [prompt] = llm.prompts("round_trip")
    # Every table's entry, not only the ones gold reads, so the catalog doesn't give away the gold's tables.
    for description in ("Fulfilment state: shipped, pending or cancelled.", "Customer master data.", "Invoices."):
        assert description in prompt


def test_a_question_passing_every_check_is_auto_checked_with_each_result_recorded(tmp_path, no_aws):
    log, _, backends = setup(tmp_path, {NORTH_SHIPPED: NORTH_SHIPPED_Q},
                             round_trip={NORTH_SHIPPED_Q: NORTH_ALL.replace("'north'", "'north' AND status = 'shipped'")})
    [q], build_log, _ = build(tmp_path, log, backends)
    assert q["verification_status"] == "auto-checked"
    assert list(q["checks"]) == ["gold_runs", "same_result_twice", "result_size", "question_text",
                                 "not_duplicate", "round_trip"]
    assert all(c["passed"] for c in q["checks"].values())
    assert q["checks"]["result_size"]["rows"] == 1
    assert q["checks"]["round_trip"]["model"] == ROUND_TRIP_MODEL
    assert "status = 'shipped'" in q["checks"]["round_trip"]["sql"]
    assert build_log[0]["round_trip_cost_usd"] == pytest.approx(0.004)


@pytest.mark.parametrize("model, message", [
    ("global.anthropic.claude-sonnet-5-5", "same model family as the question writer"),
    ("opus", "isn't pinned"),
])
def test_the_round_trip_model_is_pinned_and_not_the_writers(tmp_path, no_aws, model, message):
    from context_evals.checks import RoundTripConfigError

    log, llm, backends = setup(tmp_path, {COUNT_BY_STATUS: COUNT_BY_STATUS_Q})
    with pytest.raises(RoundTripConfigError, match=message):
        build(tmp_path, log, backends, round_trip_model=model)
    assert llm.calls == []  # refused before anything ran


def test_build_set_cli_takes_the_round_trip_model_and_the_row_limit(tmp_path, no_aws, monkeypatch):
    from context_evals import cli

    model = "global.anthropic.claude-haiku-5-5"
    log, llm, backends = setup(tmp_path, {COUNT_BY_STATUS: COUNT_BY_STATUS_Q})
    cassette = tmp_path / "cassette.jsonl"
    cassette.write_text(cassette.read_text().replace(ROUND_TRIP_MODEL, model))
    backends.llm.inner = ReplayLLM(cassette)
    monkeypatch.setattr(cli, "make_backends", lambda sql, llm_, **k: backends)
    out = tmp_path / "cli"
    cli.main(["build-set", "--log", str(log), "--out", str(out), "--grouper", "none",
              "--round-trip-model", model, "--max-gold-rows", "3"])
    config = json.loads((out / "build_config.json").read_text())
    assert (config["round_trip_model"], config["checks"]["max_gold_rows"]) == (model, 3)
    [q] = read_jsonl(out / "questions.jsonl")  # three statuses, within the limit
    assert q["checks"]["round_trip"]["model"] == model
    assert [c["model"] for c in llm.calls if c["purpose"] == "round_trip"] == [model]


def test_questions_with_the_same_result_but_different_wording_are_not_duplicates(tmp_path, no_aws):
    # Small results (one count) coincide by chance, so the same result alone isn't a duplicate.
    log, _, backends = setup(tmp_path, {SHIPPED: "How many orders have shipped?",
                                        OVER_TEN: "How many orders are worth more than $10?"})
    questions, _, _ = build(tmp_path, log, backends)
    assert len(questions) == 2
