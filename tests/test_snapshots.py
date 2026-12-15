# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Snapshot pinning and gold drift (#22): offline, with DuckDB and botocore-stubbed Athena."""

import dataclasses
import json

import pytest

from context_evals import snapshots
from context_evals.backends import DuckDbEngine, SqlError
from context_evals.cli import main

from aws_stubs import StubSession
from conftest import FIXTURE
from test_athena import QID, col, engine as athena_engine, row, start, state

REF = {"id": "abc", "engine": "athena", "method": snapshots.METHOD, "catalog": "AwsDataCatalog",
       "database": "tallgrass", "tables": {"orders": 11, "customers": 22}, "unpinned": ["legacy"]}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# --- the rewrite --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("sql, expected", [
    ("SELECT * FROM orders", "SELECT * FROM orders FOR VERSION AS OF 11"),
    ("SELECT o.total FROM tallgrass.orders o", "SELECT o.total FROM tallgrass.orders FOR VERSION AS OF 11 AS o"),
    ('SELECT * FROM "AwsDataCatalog"."tallgrass"."orders"',
     'SELECT * FROM "AwsDataCatalog"."tallgrass"."orders" FOR VERSION AS OF 11'),
    ("SELECT * FROM orders JOIN customers USING (customer_id)",
     "SELECT * FROM orders FOR VERSION AS OF 11 JOIN customers FOR VERSION AS OF 22 USING (customer_id)"),
    ("SELECT * FROM (SELECT customer_id FROM ORDERS) x",
     "SELECT * FROM (SELECT customer_id FROM ORDERS FOR VERSION AS OF 11) AS x"),
])
def test_every_reference_to_a_pinned_table_reads_its_snapshot(sql, expected):
    assert snapshots.pin_sql(sql, REF, "athena") == expected


@pytest.mark.parametrize("sql", [
    "SELECT * FROM legacy",  # not an Iceberg table: not in the snapshot
    "SELECT * FROM other_db.orders",  # another database
    "SELECT 1",
    'SELECT * FROM "tallgrass"."orders$history"',  # a metadata table, not the table
])
def test_tables_outside_the_snapshot_are_left_alone(sql):
    assert snapshots.pin_sql(sql, REF, "athena") == sql


def test_a_cte_named_like_a_table_shadows_it_but_the_table_inside_it_is_pinned():
    out = snapshots.pin_sql("WITH orders AS (SELECT * FROM tallgrass.orders) SELECT count(*) FROM orders",
                            REF, "athena")
    assert out == ("WITH orders AS (SELECT * FROM tallgrass.orders FOR VERSION AS OF 11) "
                   "SELECT COUNT(*) FROM orders")


def test_an_agents_own_as_of_clause_is_refused_so_no_arm_reads_other_data():
    with pytest.raises(SqlError, match="pins every table"):
        snapshots.pin_sql("SELECT * FROM orders FOR TIMESTAMP AS OF TIMESTAMP '2020-01-01 00:00:00'", REF,
                          "athena")


@pytest.mark.parametrize("sql", ["SELECT 1; DROP TABLE orders", "DROP TABLE orders", "SELEC nope"])
def test_anything_but_one_query_is_passed_through_unchanged_for_the_engine_to_refuse(sql):
    assert snapshots.pin_sql(sql, REF, "athena") == sql


# --- Athena -------------------------------------------------------------------------------------------------

LIST = {"CatalogName": "AwsDataCatalog", "DatabaseName": "tallgrass", "WorkGroup": "tallgrass"}
HISTORY_SQL = ("SELECT 'customers' AS table_name, max_by(snapshot_id, made_current_at) AS snapshot_id "
               'FROM "tallgrass"."customers$history" WHERE is_current_ancestor UNION ALL '
               "SELECT 'orders' AS table_name, max_by(snapshot_id, made_current_at) AS snapshot_id "
               'FROM "tallgrass"."orders$history" WHERE is_current_ancestor')


def stub_tables(stub, iceberg=("customers", "orders")):
    def table(name):
        t = {"Name": name, "Columns": [{"Name": "id", "Type": "int"}]}
        if name in iceberg:
            t["Parameters"] = {"table_type": "ICEBERG"}
        return t
    stub.add_response("list_table_metadata", {"TableMetadataList": [table(n) for n in
                                                                    ("customers", "legacy", "orders")]}, LIST)


def finish(stub, columns, rows):
    state(stub, "SUCCEEDED", scanned=0)
    stub.add_response("get_query_results", {"ResultSet": {
        "Rows": [row(*[c["Name"] for c in columns]), *(row(*r) for r in rows)],
        "ResultSetMetadata": {"ColumnInfo": columns}}}, {"QueryExecutionId": QID, "MaxResults": 1000})


def test_athena_reads_each_iceberg_tables_current_snapshot_in_one_read_only_query(no_aws):
    session = StubSession()
    stub = session.stub("athena")
    stub_tables(stub)
    start(stub, HISTORY_SQL)
    finish(stub, [col("table_name", "varchar"), col("snapshot_id", "bigint")],
           [("customers", "7001"), ("orders", "7002")])
    eng, _ = athena_engine(session)

    ref = eng.snapshot()

    assert ref["tables"] == {"customers": 7001, "orders": 7002}
    assert ref["unpinned"] == ["legacy"]  # not Iceberg, so nothing to pin it to
    assert (ref["engine"], ref["method"], ref["database"]) == ("athena", "iceberg_version", "tallgrass")
    assert ref["id"] == snapshots.reference_id(ref["tables"])
    assert snapshots.why_not(eng, ref) is None
    session.assert_no_pending_responses()


def test_athena_with_no_iceberg_table_has_no_snapshot_and_makes_no_query(no_aws):
    session = StubSession()
    stub_tables(session.stub("athena"), iceberg=())
    eng, _ = athena_engine(session)
    assert eng.snapshot() is None
    session.assert_no_pending_responses()


def test_a_pinned_athena_engine_sends_the_as_of_query_and_keeps_its_name_and_prompt(no_aws):
    session = StubSession()
    stub = session.stub("athena")
    start(stub, "SELECT COUNT(*) FROM orders FOR VERSION AS OF 11")
    finish(stub, [col("n", "bigint")], [("6",)])
    eng, _ = athena_engine(session)
    pinned = snapshots.pinned(eng, REF)

    assert pinned.execute("SELECT count(*) FROM orders").rows == [[6]]
    assert (pinned.name, pinned.dialect_notes) == (eng.name, eng.dialect_notes)
    assert "AS OF" not in pinned.dialect_notes
    session.assert_no_pending_responses()


def test_an_engine_without_time_travel_or_on_another_database_cant_pin():
    duck = DuckDbEngine(FIXTURE / "seed.sql")
    assert "no time travel" in snapshots.why_not(duck, REF)
    with pytest.raises(SystemExit, match="no time travel"):
        snapshots.pinned(duck, REF)
    assert snapshots.pinned(duck, None) is duck


# --- a DuckDB engine with time travel, for build-set and run --------------------------------------------------

DRIFT_FROM, DRIFT_TO = "(4, 3, 'shipped',    5.00)", "(4, 3, 'shipped',    7.00)"


def changed_seed(tmp_path):
    """The fixture data after an update: one north-region shipped order's total changed. Only the average
    shipped value for the north region moves; the status counts and the top spender don't."""
    text = (FIXTURE / "seed.sql").read_text()
    assert DRIFT_FROM in text
    path = tmp_path / "changed.sql"
    path.write_text(text.replace(DRIFT_FROM, DRIFT_TO))
    return path


class VersionedDuck:
    """DuckDB with time travel: version 1 is the fixture data, version 2 (current after `update()`) the changed
    data. A query whose tables all carry FOR VERSION AS OF reads that version; one without reads the current.
    Every query it receives is logged."""

    name = "duckdb"
    time_travel = "duckdb"
    dialect_notes = DuckDbEngine.dialect_notes

    def __init__(self, tmp_path):
        self.versions = {1: DuckDbEngine(FIXTURE / "seed.sql"), 2: DuckDbEngine(changed_seed(tmp_path))}
        self.current = 1
        self.received: list[str] = []
        self._schema = self.versions[1].schema()

    def update(self):
        self.current = 2

    def describe(self):
        return {"database": "main"}

    def schema(self):
        return self._schema

    def snapshot(self):
        tables = {t: self.current for t in self.schema()}
        return {"id": snapshots.reference_id(tables), "engine": self.name, "method": snapshots.METHOD,
                "catalog": None, "database": "main", "tables": tables, "unpinned": []}

    def execute(self, sql):
        import sqlglot
        from sqlglot import exp

        self.received.append(sql)
        tree = sqlglot.parse_one(sql, read="duckdb")
        seen = set()
        for t in tree.find_all(exp.Table):
            v = t.args.get("version")
            seen.add(int(v.expression.this) if v is not None else None)
            t.set("version", None)
        if None in seen and len(seen) > 1:
            raise AssertionError(f"a query read pinned and unpinned tables: {sql}")
        version = self.current if seen <= {None} else seen.pop()
        if version not in self.versions:
            raise SqlError(f"snapshot {version} not found")
        return self.versions[version].execute(tree.sql(dialect="duckdb"))


@pytest.fixture
def versioned(tmp_path, monkeypatch):
    """`main` with the fixture's replay LLM and a VersionedDuck engine in place of --sql."""
    import context_evals.cli as cli
    from context_evals.backends import make_backends

    duck = VersionedDuck(tmp_path)
    monkeypatch.setattr(cli, "make_backends", lambda sql, llm, **kw: dataclasses.replace(
        make_backends(None, llm, **kw), sql=duck))
    return duck


REPLAY = ["--llm", f"replay:{FIXTURE / 'cassette.jsonl'}"]
RUN = ["--models", "opus", "--trials", "1", "--split-trials", "1"]


def build(tmp_path, backends):
    eval_set = tmp_path / "evalset"
    main(["build-set", "--log", str(FIXTURE / "query_log.jsonl"), "--out", str(eval_set), *backends])
    return eval_set


def test_build_set_records_the_snapshot_on_every_question_and_freezes_gold_at_it(tmp_path, no_aws, versioned):
    eval_set = build(tmp_path, REPLAY)
    questions = read_jsonl(eval_set / "questions.jsonl")
    ref = json.loads((eval_set / "build_config.json").read_text())["snapshot"]
    assert ref["tables"] == {"customers": 1, "orders": 1}
    assert all(q["snapshot"] == ref for q in questions)
    # The gold SQL is stored as written; only what the engine received carries the AS OF clause.
    assert all("AS OF" not in q["gold"]["sql"] for q in questions)
    assert versioned.received and all("VERSION AS OF 1" in s for s in versioned.received if "FROM" in s
                                      and "information_schema" not in s)


def test_a_pinned_run_reads_the_snapshot_in_every_arm_after_the_data_changed(tmp_path, monkeypatch, no_aws,
                                                                            versioned):
    monkeypatch.chdir(tmp_path)
    eval_set = build(tmp_path, REPLAY)
    versioned.update()  # the tables move on after the set was built
    versioned.received.clear()

    main(["run", "--set", str(eval_set), "--run-id", "pinned", *RUN, *REPLAY])
    run_dir = tmp_path / "results" / "pinned"

    config = json.loads((run_dir / "run_config.json").read_text())
    ref_id = read_jsonl(eval_set / "questions.jsonl")[0]["snapshot"]["id"]
    assert config["snapshot"] == {"pinned": True, "snapshots": [ref_id], "reason": None, "unpinned_questions": 0}
    # Every query the agents' run_sql, the final-SQL rerun and the gold checks sent read the snapshot.
    data_queries = [s for s in versioned.received if "FROM" in s and "information_schema" not in s]
    assert data_queries and all("VERSION AS OF 1" in s for s in data_queries)
    checks = read_jsonl(run_dir / snapshots.DRIFT_FILE)
    assert {c["phase"] for c in checks} == {"start", "end"}
    assert all(c["status"] == "same" and c["pinned"] and c["snapshot"] == ref_id for c in checks)

    main(["grade", "--set", str(eval_set), "--run", str(run_dir), *REPLAY])
    main(["report", "--set", str(eval_set), "--run", str(run_dir), *REPLAY])
    text = (run_dir / "report.txt").read_text()
    assert f"Data snapshot: pinned to {ref_id}" in text
    assert "3 SQL golds re-executed (6 checks" in text and "none drifted" in text


def test_the_agent_never_sees_an_as_of_clause(tmp_path, monkeypatch, no_aws, versioned):
    from context_evals.arms import ARMS
    from context_evals.backends import make_backends

    eval_set = build(tmp_path, REPLAY)
    q = read_jsonl(eval_set / "questions.jsonl")[0]
    backends = dataclasses.replace(make_backends(None, None), sql=versioned)
    pins = snapshots.Pins(versioned, [q])
    pinned = pins.backends(backends, q)
    assert pinned.sql is not versioned  # the question's cells get the pinned engine
    prompt = ARMS["floor"].system_prompt(pinned)
    assert prompt == ARMS["floor"].system_prompt(backends)
    assert "AS OF" not in prompt and "VERSION" not in prompt


def test_a_pinned_run_stops_before_any_cell_when_the_snapshot_cant_be_read(tmp_path, monkeypatch, no_aws,
                                                                          versioned):
    monkeypatch.chdir(tmp_path)
    eval_set = build(tmp_path, REPLAY)
    del versioned.versions[1]  # the table was reloaded, or its snapshots expired
    with pytest.raises(SystemExit, match="pinned data snapshot can't be read"):
        main(["run", "--set", str(eval_set), "--run-id", "gone", *RUN, *REPLAY])
    run_dir = tmp_path / "results" / "gone"
    assert not (run_dir / "runs.jsonl").exists() or not read_jsonl(run_dir / "runs.jsonl")
    assert {c["status"] for c in read_jsonl(run_dir / snapshots.DRIFT_FILE)} == {"failed"}


# --- the no-snapshot path: DuckDB ---------------------------------------------------------------------------


def run_on_changed_data(tmp_path, monkeypatch, build_backends):
    monkeypatch.chdir(tmp_path)
    eval_set = build(tmp_path, build_backends)
    changed = ["--sql", f"duckdb:{changed_seed(tmp_path)}", *REPLAY]
    main(["run", "--set", str(eval_set), "--run-id", "drift", *RUN, *changed])
    run_dir = tmp_path / "results" / "drift"
    main(["grade", "--set", str(eval_set), "--run", str(run_dir), *changed])
    return eval_set, run_dir, changed


def north_average(eval_set):
    return next(q for q in read_jsonl(eval_set / "questions.jsonl") if q["text"].startswith("What is the average"))


def test_without_a_snapshot_gold_is_re_executed_and_the_drifted_question_is_flagged(tmp_path, monkeypatch, no_aws,
                                                                                   fixture_backends, capsys):
    eval_set, run_dir, changed = run_on_changed_data(tmp_path, monkeypatch, fixture_backends)
    assert all(q["snapshot"] is None for q in read_jsonl(eval_set / "questions.jsonl"))
    assert json.loads((eval_set / "build_config.json").read_text())["snapshot"] is None
    config = json.loads((run_dir / "run_config.json").read_text())
    assert config["snapshot"]["pinned"] is False and "no time travel" in config["snapshot"]["reason"]

    drifted = north_average(eval_set)["id"]
    checks = read_jsonl(run_dir / snapshots.DRIFT_FILE)
    assert len(checks) == 6  # 3 SQL golds, at the start and the end
    assert {c["question_id"] for c in checks if c["status"] == "drifted"} == {drifted}
    assert all(not c["pinned"] for c in checks)
    assert "gold drift (start): 1 of 3" in capsys.readouterr().err

    main(["report", "--set", str(eval_set), "--run", str(run_dir), "--keep-drifted", *changed])
    text = (run_dir / "report.txt").read_text()
    assert "Data snapshot: not pinned (the duckdb engine has no time travel)" in text
    assert "1 returned a different result" in text and drifted in text and "flagged only" in text
    data = json.loads((run_dir / "report.json").read_text())["gold_drift"]
    assert data["drifted"] == [drifted] and data["failed"] == [] and data["excluded"] is False
    assert data["questions_checked"] == 3 and data["snapshot"]["pinned"] is False


def test_an_unpinned_report_leaves_drifted_questions_out_of_every_table_by_default(tmp_path, monkeypatch, no_aws,
                                                                                    fixture_backends):
    eval_set, run_dir, changed = run_on_changed_data(tmp_path, monkeypatch, fixture_backends)
    main(["report", "--set", str(eval_set), "--run", str(run_dir), "--keep-drifted", *changed])
    flagged = json.loads((run_dir / "report.json").read_text())
    main(["report", "--set", str(eval_set), "--run", str(run_dir), "--exclude-drifted", *changed])
    excluded = json.loads((run_dir / "report.json").read_text())
    main(["report", "--set", str(eval_set), "--run", str(run_dir), *changed])
    default = json.loads((run_dir / "report.json").read_text())
    assert [c["questions"] for c in flagged["main"]["cells"]] == [3]
    assert [c["questions"] for c in excluded["main"]["cells"]] == [2]
    assert excluded["gold_drift"]["excluded"] is True
    assert default["main"] == excluded["main"] and default["gold_drift"]["excluded"] is True
    assert "left out of every table (the default for a run not pinned" in (run_dir / "report.txt").read_text()


def test_a_pinned_report_keeps_drifted_questions_by_default():
    from context_evals import report as report_mod

    pinned = {"snapshot": {"pinned": True}}
    unpinned = {"snapshot": {"pinned": False}}
    assert report_mod._drift_default(pinned) is False
    assert report_mod._drift_default(unpinned) is True
    assert report_mod._drift_default({}) is True  # a run that predates #22 records no pin


def test_a_set_with_a_snapshot_run_on_an_engine_without_time_travel_falls_back_and_warns(
        tmp_path, monkeypatch, no_aws, versioned, capsys):
    monkeypatch.chdir(tmp_path)
    eval_set = build(tmp_path, REPLAY)
    monkeypatch.undo()  # back to the real make_backends: plain DuckDB on the changed data
    monkeypatch.chdir(tmp_path)
    capsys.readouterr()
    main(["run", "--set", str(eval_set), "--run-id", "fallback", *RUN, "--sql",
          f"duckdb:{changed_seed(tmp_path)}", *REPLAY])
    err = capsys.readouterr().err
    assert "can't pin them (the duckdb engine has no time travel)" in err
    run_dir = tmp_path / "results" / "fallback"
    assert json.loads((run_dir / "run_config.json").read_text())["snapshot"]["pinned"] is False
    checks = read_jsonl(run_dir / snapshots.DRIFT_FILE)
    assert {c["question_id"] for c in checks if c["status"] == "drifted"} == {north_average(eval_set)["id"]}


def test_a_resume_at_another_snapshot_setting_is_refused(tmp_path, monkeypatch, no_aws, versioned):
    monkeypatch.chdir(tmp_path)
    eval_set = build(tmp_path, REPLAY)
    main(["run", "--set", str(eval_set), "--run-id", "r", *RUN, *REPLAY])
    monkeypatch.undo()
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="different configuration"):
        main(["run", "--set", str(eval_set), "--run-id", "r", *RUN, "--sql", f"duckdb:{FIXTURE / 'seed.sql'}",
              *REPLAY])


def test_review_import_refuses_to_refreeze_pinned_gold_on_an_engine_that_cant_read_the_snapshot():
    from context_evals.review import _new_gold

    q = {"id": "q1", "gold": {"kind": "sql", "sql": "SELECT 1", "result": {"columns": ["x"], "rows": [[1]]}},
         "snapshot": REF, "source": {"as_of": "2025-01-31"}}
    _, problems, _ = _new_gold(q, {"gold_sql": "SELECT 2"}, "answer", DuckDbEngine(FIXTURE / "seed.sql"), "duckdb")
    assert problems and "data snapshot abc" in problems[0] and "no time travel" in problems[0]
