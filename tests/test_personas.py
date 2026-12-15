# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Personas and simulated demand for the synthetic benchmark (issue #18).

Seams under test: the `tallgrass-demand` command (and `personas.write_demand`
behind it), which writes demand/ into a generator output directory, and
`build_set` run on what it writes. Expected values come from the spec in
docs/eval-design.md (the Personas table, section 2's import format), not from
the persona code.
"""

from __future__ import annotations

import ast
import dataclasses
import datetime as dt
import json
import re
import shutil
from pathlib import Path

import pytest
import sqlglot

from context_evals import querylog, writer
from context_evals.checks import ROUND_TRIP_MODEL
from context_evals.backends import DuckDbEngine, SqlError, make_backends
from context_evals.builder import build_set
from context_evals.llm import ReplayLLM
from context_evals.files import read_jsonl
from context_evals.synthetic import generate, naming
from context_evals.synthetic.naming import physical_sql
from context_evals.synthetic.personas import main as demand_main

SEED = 7
SCALE = 0.01

IMPORT_FIELDS = {"sql", "timestamp", "user", "nearby_text", "source"}


@pytest.fixture(scope="session")
def out(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("tallgrass-demand")
    generate(d, seed=SEED, scale=SCALE)
    demand_main(["--generator-out", str(d)])
    return d


@pytest.fixture(scope="session")
def log(out) -> list[dict]:
    return read_jsonl(out / "demand" / "query_log.jsonl")


def test_the_query_log_validates_against_the_import_format(log):
    assert len(log) > 500
    for r in log:
        assert set(r) == IMPORT_FIELDS, r
        assert isinstance(r["sql"], str) and r["sql"].strip()
        assert isinstance(r["user"], str) and r["user"]
        assert isinstance(r["nearby_text"], str)
        assert isinstance(r["source"], str) and r["source"]
        ts = dt.datetime.fromisoformat(r["timestamp"].replace("Z", "+00:00"))
        assert ts.tzinfo is not None
        # Inside the pinned history, so the builder's pinned clock lands on data that exists.
        assert dt.date(2024, 1, 1) <= ts.date() <= dt.date(2026, 12, 31)
    assert [r["timestamp"] for r in log] == sorted(r["timestamp"] for r in log)


def test_same_seed_gives_a_byte_identical_log_and_another_seed_differs(out, tmp_path):
    again = tmp_path / "again"
    again.mkdir()
    shutil.copy(out / "manifest.json", again / "manifest.json")
    demand_main(["--generator-out", str(again)])
    for name in ("query_log.jsonl", "tickets.jsonl", "query_tickets.jsonl", "personas.json"):
        assert (again / "demand" / name).read_bytes() == (out / "demand" / name).read_bytes(), name
    other = tmp_path / "other"
    other.mkdir()
    shutil.copy(out / "manifest.json", other / "manifest.json")
    demand_main(["--generator-out", str(other), "--seed", str(SEED + 1)])
    assert (other / "demand" / "query_log.jsonl").read_bytes() != (out / "demand" / "query_log.jsonl").read_bytes()


CONTEXT_MODULES = {"knowledge", "documents", "corpus", "metrics", "marts", "schema", "distractors", "adjacent",
                   "write", "simulate"}


def test_the_persona_generator_reads_nothing_aws_context_ingests(out, tmp_path, monkeypatch):
    """Its only input is the manifest (for the seed): not the catalog, documents, metrics YAML or hidden/."""
    import builtins
    import io

    import context_evals.synthetic.persona_queries as pq
    import context_evals.synthetic.personas as personas

    for mod in (pq, personas):
        tree = ast.parse(Path(mod.__file__).read_text())
        imported = {a.name.rsplit(".", 1)[-1] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                    and (n.module or "").startswith("context_evals") for a in n.names}
        imported |= {(n.module or "").rsplit(".", 1)[-1] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        assert not imported & CONTEXT_MODULES, (mod.__name__, imported & CONTEXT_MODULES)
    opened = []
    real_open, real_io_open = builtins.open, io.open

    def spy(file, mode="r", *a, **k):
        if "r" in mode and "+" not in mode:
            opened.append(Path(file).resolve())
        return real_io_open(file, mode, *a, **k)

    monkeypatch.setattr(builtins, "open", spy)
    monkeypatch.setattr(io, "open", spy)
    personas.write_demand(out)
    monkeypatch.setattr(builtins, "open", real_open)
    monkeypatch.setattr(io, "open", real_io_open)
    assert opened == [(out / "manifest.json").resolve()]


DIALECT = "duckdb"
# The Personas table in docs/eval-design.md: shares of distinct-user traffic.
DESIGN_SHARES = {"branch_manager": 0.30, "fleet_planner": 0.15, "finance_analyst": 0.15, "sales_ops": 0.15,
                 "credit_collections": 0.10, "regional_vp": 0.10, "new_hire": 0.05}


@pytest.fixture(scope="session")
def roster(out) -> dict:
    return json.loads((out / "demand" / "personas.json").read_text())


@pytest.fixture(scope="session")
def persona_of(roster) -> dict[str, str]:
    return {u["user"]: key for key, p in roster["personas"].items() for u in p["users"]}


def _kept(log):
    return [r for r in log if querylog.drop_reason(r, querylog.DEFAULT_SERVICE_ROLE_PATTERNS, DIALECT) is None]


def test_machine_traffic_is_dropped_by_the_default_filter_and_human_queries_are_not(log, roster, persona_of):
    services = set(roster["service_roles"])
    assert {r["user"] for r in log} == set(persona_of) | services
    for r in log:
        reason = querylog.drop_reason(r, querylog.DEFAULT_SERVICE_ROLE_PATTERNS, DIALECT)
        if r["user"] in services:
            assert reason == "service_role", r
        else:
            # A human's scratch table is DDL; every other human statement is a query the builder keeps.
            assert reason is None or (reason == "ddl" and r["sql"].startswith("CREATE TEMP TABLE")), r
    machine = [r for r in log if r["user"] in services]
    assert 0.3 <= len(machine) / len(log) <= 0.7
    kinds = {querylog.statement_kind(r["sql"], DIALECT) for r in machine}
    assert {"ddl", "dml", "query"} <= kinds


def test_personas_get_their_share_of_distinct_user_traffic(log, persona_of):
    pairs = {(querylog.fingerprint(r["sql"], DIALECT), r["user"]) for r in _kept(log)}
    personas_by_fp: dict[str, set[str]] = {}
    for fp, user in pairs:
        personas_by_fp.setdefault(fp, set()).add(persona_of[user])
    assert all(len(ps) == 1 for ps in personas_by_fp.values())  # no persona asks another's query
    counts: dict[str, int] = {}
    for _, user in pairs:
        counts[persona_of[user]] = counts.get(persona_of[user], 0) + 1
    total = sum(counts.values())
    assert {k: round(v / total, 2) for k, v in counts.items()} == DESIGN_SHARES
    assert len(personas_by_fp) > 200  # enough fingerprints to draw a 250-question set from


def test_the_log_has_reruns_and_queries_several_people_ask(log):
    runs: dict[str, list[str]] = {}
    for r in _kept(log):
        runs.setdefault(querylog.fingerprint(r["sql"], DIALECT), []).append(r["user"])
    assert any(len(us) > len(set(us)) for us in runs.values())  # one user rerunning a query
    assert any(len(set(us)) >= 3 for us in runs.values())  # a query several people ask
    # Some reruns change the literals (another date), and some are retyped (another layout).
    by_user_fp: dict[tuple, set[str]] = {}
    for r in _kept(log):
        by_user_fp.setdefault((r["user"], querylog.fingerprint(r["sql"], DIALECT)), set()).add(r["sql"])
    assert sum(len(s) > 1 for s in by_user_fp.values()) > 50


def _representatives(log) -> dict[str, dict]:
    """One run per fingerprint, the latest, as build-set picks when there's no nearby text."""
    out: dict[str, dict] = {}
    for r in _kept(log):
        out[querylog.fingerprint(r["sql"], DIALECT)] = r
    return out


@pytest.fixture(scope="session")
def executed(out, log) -> dict[str, tuple[dict, object]]:
    """Each fingerprint's representative run, executed with its clock pinned: (record, ResultSet or SqlError)."""
    engine = DuckDbEngine(out / "tallgrass.duckdb")
    results = {}
    for fp, r in _representatives(log).items():
        sql = writer.pin_clock(r["sql"], writer.as_of(r["timestamp"], dt.date(2026, 12, 31)), DIALECT)
        try:
            results[fp] = (r, engine.execute(sql))
        except SqlError as e:
            results[fp] = (r, e)
    return results


def test_human_queries_use_only_physical_names_and_run_on_the_warehouse(out, executed, persona_of):
    clean = set(naming.TABLES)
    for r, _ in executed.values():
        tables = {t.name for t in sqlglot.parse_one(r["sql"], read=DIALECT).find_all(sqlglot.exp.Table)}
        assert not tables & clean, r["sql"]
    failed = [r for r, res in executed.values() if isinstance(res, SqlError)]
    # Only the new hire asks for data the warehouse doesn't hold, and those queries fail.
    assert failed and {persona_of[r["user"]] for r in failed} == {"new_hire"}
    assert len(failed) <= 3
    ran = [res for _, res in executed.values() if not isinstance(res, SqlError)]
    # At scale 0.01 a branch has about 4 units, so narrow lookups (one branch, one customer type) are often
    # empty; at scale 0.1 about 3% are.
    assert sum(1 for res in ran if not res.rows) / len(ran) < 0.2


def _results_with(executed, columns: list[str]):
    """Representative runs whose result has exactly these columns, with their results."""
    return [(r, res) for r, res in executed.values() if not isinstance(res, SqlError) and res.columns == columns]


def _fiscal_year_in(sql: str) -> int:
    m = re.search(r"fsc_yr = (\d{4})", sql)
    assert m, sql
    return int(m.group(1))


def test_experienced_analysts_revenue_agrees_with_the_certified_revenue_table(out, executed):
    """Finance's own revenue query, in invoice currency, matches the certified table on US branches."""
    db = DuckDbEngine(out / "tallgrass.duckdb")
    found = _results_with(executed, ["mix", "curr_cd", "rental_revenue"])
    assert found
    for r, res in found:
        fy = _fiscal_year_in(r["sql"])
        if "rgn_id" in r["sql"]:
            continue  # narrowed to one region
        usd = sum(row[2] for row in res.rows if row[1] == "USD")
        certified = db.execute(
            f"SELECT sum(rental_revenue_usd) FROM fin_rntl_rev_dly r JOIN brnch b ON b.brnch_id = r.brnch_id "
            f"WHERE b.cntry_cd = 'US' AND r.fsc_yr = {fy}").rows[0][0]
        assert usd == pytest.approx(certified, abs=0.05), r["sql"]


def _completed(db, start: str, end: str, house: bool) -> int:
    """Completed contracts closed in the window (status CMP throughout, since R3 was dropped in #3); the house
    reading also drops deleted rows and the training branch."""
    where = " AND del_flg = 'N' AND branch_id <> 900" if house else ""
    return db.execute(physical_sql(
        f"SELECT count(*) FROM rental_contract WHERE status_cd = 'CMP'{where} "
        f"AND closed_date BETWEEN DATE '{start}' AND DATE '{end}'")).rows[0][0]


def test_the_new_hire_counts_completed_contracts_at_the_training_branch(out, executed, persona_of):
    db = DuckDbEngine(out / "tallgrass.duckdb")
    naive = [(r, res) for r, res in executed.values()
             if persona_of[r["user"]] == "new_hire" and not isinstance(res, SqlError)
             and res.columns in (["completed"], ["month", "completed"])]
    assert naive
    more = 0
    for r, res in naive:
        start, end = re.findall(r"DATE '(\d{4}-\d{2}-\d{2})'", r["sql"])
        got = sum(row[-1] for row in res.rows)
        assert got == _completed(db, start, end, house=False)
        more += got > _completed(db, start, end, house=True)
    assert more


def test_experienced_completed_counts_follow_the_house_reading(out, executed, persona_of):
    db = DuckDbEngine(out / "tallgrass.duckdb")
    checked = 0
    for r, res in _results_with(executed, ["fsc_per", "completed_contracts"]):
        assert persona_of[r["user"]] != "new_hire"
        fy = _fiscal_year_in(r["sql"])
        if fy != 2025 or "rgn_id" in r["sql"]:
            continue
        checked += 1
        assert sum(row[1] for row in res.rows) == _completed(db, "2025-02-03", "2026-02-01", house=True)
    assert checked


def test_scorecard_revenue_for_fy2025_moves_revenue_between_branches(out, executed):
    """R6 starts partway through FY2025: scorecard revenue differs from the invoicing branch's, same total."""
    db = DuckDbEngine(out / "tallgrass.duckdb")
    found = [(r, res) for r, res in _results_with(executed, ["brnch_nm", "curr_cd", "scorecard_revenue"])
             if _fiscal_year_in_range(r["sql"]) == ("2025-02-03", "2026-02-01")]
    assert found
    for r, res in found:
        invoicing = {(row[0], row[1]): row[2] for row in db.execute(physical_sql(
            """SELECT b.branch_name, i.currency, sum(il.amount)
            FROM invoice_line il JOIN invoice i ON i.invoice_id = il.invoice_id
            JOIN branch b ON b.branch_id = i.branch_id
            JOIN customer_account a ON a.account_id = i.account_id JOIN customer c ON c.customer_id = a.customer_id
            WHERE il.charge_type IN ('RNT', 'DLV') AND i.del_flg = 'N' AND i.branch_id <> 900
              AND NOT EXISTS (SELECT 1 FROM invoice x WHERE x.ref_invoice_id = i.invoice_id AND x.doc_type = '02')
              AND c.segment_cd <> 'INT' AND a.account_number NOT LIKE 'ZZ%'
              AND i.invoice_date BETWEEN DATE '2025-02-03' AND DATE '2026-02-01'
            GROUP BY 1, 2""")).rows}
        scorecard = {(row[0], row[1]): row[2] for row in res.rows}
        for cur in ("USD", "CAD"):
            assert sum(v for (_, c), v in scorecard.items() if c == cur) == pytest.approx(
                sum(v for (_, c), v in invoicing.items() if c == cur), abs=0.05)
        assert any(abs(scorecard.get(k, 0) - v) > 0.005 for k, v in invoicing.items())


TICKET_FIELDS = {"channel", "request", "reply", "resolution"}
RESOLUTIONS = {"answered", "declined", "clarification_requested"}


@pytest.fixture(scope="session")
def tickets(out) -> list[dict]:
    return read_jsonl(out / "demand" / "tickets.jsonl")


@pytest.fixture(scope="session")
def query_tickets(out) -> list[dict]:
    return read_jsonl(out / "demand" / "query_tickets.jsonl")


def test_tickets_are_threads_not_answered_with_sql_in_the_builders_ticket_format(tickets, persona_of):
    assert tickets
    for t in tickets:
        assert TICKET_FIELDS <= set(t), t
        assert t["channel"] in {"ticket", "chat"} and t["resolution"] in RESOLUTIONS
        assert t["request"].strip() and t["reply"].strip()
        assert t["user"] in persona_of and not t["answered_with_sql"]
    by = {r: [t for t in tickets if t["resolution"] == r] for r in RESOLUTIONS}
    # Some the data team declined or asked to clarify (the issue's acceptance criterion), and policy
    # questions answered by pointing at a document.
    assert len(by["declined"]) >= 10 and len(by["clarification_requested"]) >= 10
    assert by["answered"] and all(t["topic"] == "policy" for t in by["answered"])
    # The vague regional VP is a natural source of clarification requests, the new hire of declines.
    assert {persona_of[t["user"]] for t in by["clarification_requested"]} >= {"regional_vp"}
    assert {persona_of[t["user"]] for t in by["declined"]} >= {"new_hire"}


def test_threads_answered_with_sql_are_the_nearby_text_of_logged_queries(log, query_tickets):
    assert query_tickets
    nearby = {r["nearby_text"] for r in log if r["nearby_text"]}
    for t in query_tickets:
        assert t["resolution"] == "answered" and t["answered_with_sql"]
        assert any(t["request"] in n for n in nearby), t
    assert len(nearby) == len(query_tickets)


def test_tickets_say_whether_they_are_also_corpus_documents(out, tickets, query_tickets):
    corpus = {p: p.read_text() for p in (out / "documents" / "tickets").glob("*.md")}
    assert corpus
    for t in tickets + query_tickets:
        found = [str(p.relative_to(out)) for p, text in corpus.items() if t["request"] in text or t["id"] in text]
        assert t["in_documents"] == bool(found) and t["document"] == (found[0] if found else None), t


def test_build_set_runs_on_the_generated_log_end_to_end(out, log, tmp_path, no_aws):
    """The synthetic demand goes through the same build-set customers use (with a replayed question writer)."""
    cassette = tmp_path / "cassette.jsonl"
    sqls = sorted({r["sql"] for r in log})
    cassette.write_text("".join(json.dumps({
        "request": {"kind": "complete", "purpose": "write_question", "model": "sonnet", "subject": sql},
        "response": {"output": {"question": f"Simulated question number {i}?"}},
    }) + "\n" for i, sql in enumerate(sqls)) + "".join(json.dumps({
        # The round trip (#9) writes no SQL here, so every question stays in, queued for owner review.
        "request": {"kind": "complete", "purpose": "round_trip", "model": ROUND_TRIP_MODEL,
                    "subject": f"Simulated question number {i}?"},
        "response": {"output": {"sql": ""}},
    }) + "\n" for i in range(len(sqls))))
    base = make_backends(f"duckdb:{out / 'tallgrass.duckdb'}", None, catalog=out / "catalog.json")
    backends = dataclasses.replace(base, llm=ReplayLLM(cassette))
    questions = build_set(out / "demand" / "query_log.jsonl", tmp_path / "set", backends, size=40, seed=1)
    assert len(questions) == 40
    config = json.loads((tmp_path / "set" / "build_config.json").read_text())
    dropped = config["filter"]["dropped"]
    assert dropped["service_role"] > 0 and dropped["ddl"] > 0  # machine traffic and scratch tables
    assert config["filter"]["no_user"] == 0
    assert config["filter"]["fingerprints"] == len(_representatives(log))
    assert {q["writer_inputs"][1] for q in questions if len(q["writer_inputs"]) > 1} == {"nearby_text", "catalog"}
    # Questions sourced from a pinned clock record the day the user ran the query.
    assert all(q["source"]["as_of"] <= "2026-12-31" for q in questions)


def _fiscal_year_in_range(sql: str) -> tuple[str, str] | None:
    m = re.search(r"inv_dt BETWEEN DATE '([\d-]+)' AND DATE '([\d-]+)'", sql)
    return (m.group(1), m.group(2)) if m else None
