# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""build-set on a realistic query log: filtering, query fingerprints, traffic share and sampling."""

import json

import pytest

from context_evals.backends import Backends, make_backends
from context_evals.builder import build_set
from context_evals.checks import ROUND_TRIP_MODEL
from context_evals.files import read_jsonl
from context_evals.grouping import per_candidate
from context_evals.llm import ReplayLLM

from conftest import FIXTURE

LOG = FIXTURE.parent / "demand" / "query_log.jsonl"
RECORDS = read_jsonl(LOG)


@pytest.fixture
def backends(tmp_path, no_aws):
    """Local DuckDB plus a replay cassette holding a written question for every SQL in the log, and a round
    trip that reproduces each one's SQL."""
    cassette = tmp_path / "cassette.jsonl"
    sqls = sorted({r["sql"] for r in RECORDS})
    cassette.write_text("".join(json.dumps(e) + "\n" for i, sql in enumerate(sqls) for e in [
        {"request": {"kind": "complete", "purpose": "write_question", "model": "sonnet", "subject": sql},
         "response": {"output": {"question": f"Logged question number {i}?"}}},
        {"request": {"kind": "complete", "purpose": "round_trip", "model": ROUND_TRIP_MODEL,
                     "subject": f"Logged question number {i}?"}, "response": {"output": {"sql": sql}}}]))
    return Backends(sql=make_backends(f"duckdb:{FIXTURE / 'seed.sql'}", None).sql, llm=ReplayLLM(cassette))


@per_candidate
def by_join(candidate):
    """A stand-in for the LLM grouper (test_grouping.py covers that), so these tests need no grouper cassette."""
    return "join" if " JOIN " in candidate.sql.upper() else "single-table"


def gold_sqls(questions):
    return {q["gold"]["sql"] for q in questions}


def test_ddl_dml_and_service_role_queries_are_dropped(tmp_path, backends):
    questions = build_set(LOG, tmp_path / "set", backends)
    kept = gold_sqls(questions)
    for r in RECORDS:
        first_word = r["sql"].split()[0].upper()
        if first_word in {"CREATE", "ALTER", "DROP", "INSERT", "UPDATE", "DELETE", "MERGE"}:
            assert r["sql"] not in kept, r["sql"]
        if r["user"] in {"svc-etl-nightly", "airflow-loader"}:
            assert r["sql"] not in kept, r["sql"]
    config = json.loads((tmp_path / "set" / "build_config.json").read_text())
    assert config["filter"]["dropped"] == {"ddl": 3, "dml": 4, "service_role": 2}


def test_reruns_of_the_same_query_collapse_to_one_question(tmp_path, backends):
    questions = build_set(LOG, tmp_path / "set", backends)
    # Six human fingerprints; the one on a missing table fails its gold and is excluded.
    assert len(questions) == 5
    status_counts = [q for q in questions if "GROUP BY STATUS" in q["gold"]["sql"].upper()]
    assert len(status_counts) == 1  # three runs: reformatted, recased and commented
    assert status_counts[0]["source"]["runs"] == 3
    # A rerun with a different literal is the same fingerprint too.
    assert len([q for q in questions if "COUNT(*) AS n FROM orders WHERE" in q["gold"]["sql"]]) == 1
    # The representative run prefers one with nearby text, then the latest.
    assert status_counts[0]["writer_inputs"] == ["sql", "nearby_text"]


def test_traffic_share_counts_distinct_users_so_a_dashboard_refresh_doesnt_dominate(tmp_path, backends):
    questions = build_set(LOG, tmp_path / "set", backends, grouper=by_join)
    share = json.loads((tmp_path / "set" / "traffic_share.json").read_text())
    groups = {g["primary_group"]: g for g in share["groups"]}
    # Single-table: status counts (2 users), filtered count (2), the dashboard tile (1 user, 12 runs) and
    # the query on a missing table (1); demand counts even when gold fails. Join: 2 + 1.
    assert groups["single-table"]["distinct_users"] == 6
    assert groups["join"]["distinct_users"] == 3
    assert groups["single-table"]["share"] == pytest.approx(6 / 9)
    assert groups["join"]["share"] == pytest.approx(3 / 9)
    # By run count the dashboard alone would be 12 of 22 human runs.
    dashboard = next(q for q in questions if "SUM(total) AS revenue" in q["gold"]["sql"])
    assert (dashboard["source"]["runs"], dashboard["source"]["distinct_users"]) == (12, 1)
    assert {q["primary_group"]: q["traffic_weight"] for q in questions} == {
        "single-table": pytest.approx(6 / 9), "join": pytest.approx(3 / 9)}


def test_query_log_users_are_not_copied_into_the_eval_set(tmp_path, backends):
    build_set(LOG, tmp_path / "set", backends, grouper=by_join)
    written = "".join(p.read_text() for p in (tmp_path / "set").iterdir())
    for user in {r["user"] for r in RECORDS}:
        assert user not in written


def test_records_with_no_user_are_kept_but_counted_and_warned_about(tmp_path, backends, capsys):
    log = tmp_path / "log.jsonl"
    no_user = [{**r, "user": None} for r in RECORDS if r["sql"].upper().startswith("SELECT")][:2]
    log.write_text("".join(json.dumps(r) + "\n" for r in [*RECORDS, *no_user]))
    build_set(log, tmp_path / "set", backends)
    config = json.loads((tmp_path / "set" / "build_config.json").read_text())
    assert config["filter"]["no_user"] == 2
    assert "2 kept records have no user" in capsys.readouterr().err


def sample(tmp_path, backends, size, seed, name="set"):
    questions = build_set(LOG, tmp_path / name, backends, grouper=by_join, size=size, seed=seed)
    return questions, read_jsonl(tmp_path / name / "build_log.jsonl")


def group_counts(questions):
    counts = {}
    for q in questions:
        counts[q["primary_group"]] = counts.get(q["primary_group"], 0) + 1
    return counts


@pytest.mark.parametrize("seed", range(10))
def test_sampling_is_stratified_by_primary_group(tmp_path, backends, seed):
    # Single-table has twice the traffic and more fingerprints, but each group gets an equal share of the sample.
    assert group_counts(sample(tmp_path, backends, size=2, seed=seed)[0]) == {"single-table": 1, "join": 1}
    # A group with too few questions gives the rest of its share to the others.
    assert group_counts(sample(tmp_path, backends, size=5, seed=seed, name="big")[0]) == {
        "single-table": 3, "join": 2}


def test_sampling_is_seeded_and_deterministic(tmp_path, backends):
    first, _ = sample(tmp_path, backends, size=2, seed=7, name="a")
    again, _ = sample(tmp_path, backends, size=2, seed=7, name="b")
    # Gold rows from an unordered GROUP BY can come back in any order (they're graded as a multiset).
    drawn = lambda qs: [(q["id"], q["text"], q["gold"]["sql"], q["primary_group"]) for q in qs]
    assert drawn(first) == drawn(again)
    samples = {tuple(sorted(q["id"] for q in sample(tmp_path, backends, size=2, seed=s, name=f"s{s}")[0]))
               for s in range(10)}
    assert len(samples) > 1  # the seed actually changes which questions are drawn
    config = json.loads((tmp_path / "a" / "build_config.json").read_text())
    assert (config["sample"]["size"], config["sample"]["seed"]) == (2, 7)


def test_a_drawn_question_whose_gold_fails_is_replaced_from_its_group(tmp_path, backends):
    replaced = 0
    for seed in range(10):
        questions, log = sample(tmp_path, backends, size=2, seed=seed, name=f"s{seed}")
        assert group_counts(questions) == {"single-table": 1, "join": 1}
        replaced += any(e["status"] == "excluded" for e in log)
    assert replaced  # some seed drew the query on the missing table first


def test_fingerprints_left_out_of_the_sample_are_logged(tmp_path, backends):
    questions, log = sample(tmp_path, backends, size=2, seed=0)
    statuses = [e["status"] for e in log]
    assert statuses.count("included") == 2
    assert statuses.count("included") + statuses.count("excluded") + statuses.count("not_sampled") == 6


def test_build_set_cli_takes_sample_size_seed_and_service_role_patterns(tmp_path, backends, monkeypatch):
    from context_evals import cli

    monkeypatch.setattr(cli, "make_backends", lambda sql, llm: backends)
    out = tmp_path / "cli"
    cli.main(["build-set", "--log", str(LOG), "--out", str(out), "--size", "3", "--seed", "4", "--grouper", "none",
              "--service-role-pattern", "regional-*", "--service-role-pattern", "svc-*"])
    config = json.loads((out / "build_config.json").read_text())
    assert (config["sample"]["size"], config["sample"]["seed"]) == (3, 4)
    assert config["service_role_patterns"] == ["regional-*", "svc-*"]
    # Replacing the defaults: the dashboard user is now a service role, and airflow-loader no longer is.
    assert config["filter"]["dropped"]["service_role"] == 13
    assert len(read_jsonl(out / "questions.jsonl")) == 3


@pytest.mark.parametrize("a, b", [
    ("SELECT a FROM t WHERE x = 1", "select A\nfrom   T where X=2"),
    ("SELECT a FROM t WHERE s = 'x' -- note", "SELECT a FROM t WHERE s = 'y'"),
    ("SELECT a FROM t WHERE x IN (1, 2)", "SELECT a FROM t WHERE x IN (3, 4, 5)"),
    ("SELECT a FROM t WHERE x > -1", "SELECT a FROM t WHERE x > 7"),
])
def test_fingerprint_ignores_literals_and_formatting(a, b):
    from context_evals.querylog import fingerprint
    assert fingerprint(a) == fingerprint(b)


@pytest.mark.parametrize("a, b", [
    ("SELECT a FROM t WHERE x = 1", "SELECT a FROM t WHERE y = 1"),
    ("SELECT a, b FROM t ORDER BY 1", "SELECT a, b FROM t ORDER BY 2"),
    ("SELECT a FROM t WHERE x IS NULL", "SELECT a FROM t WHERE x IS NOT NULL"),
])
def test_fingerprint_keeps_queries_that_ask_different_things_apart(a, b):
    from context_evals.querylog import fingerprint
    assert fingerprint(a) != fingerprint(b)
