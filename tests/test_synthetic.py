# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Property tests on the synthetic generator's output (issue #15, seam 2 in #1).

Tests read only what the generator writes: the DuckDB file (through the
harness's own SQL engine), the Parquet tables, the catalog, the metrics YAML,
the documents and the knowledge map. Expected values come from the spec in
docs/eval-design.md, not from the generator's code.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from context_evals.backends import DuckDbEngine
from context_evals.synthetic import generate
from context_evals.synthetic.naming import physical_sql
from context_evals.synthetic.schema import TABLES

SEED = 7
SCALE = 0.01  # about 4 assets a branch: small enough to run in a few seconds

CORE_TABLES = {
    "region", "branch", "fiscal_calendar",
    "customer", "customer_account", "sales_rep",
    "equipment_class", "asset", "rate_card",
    "rental_contract", "contract_line", "rental_event",
    "invoice", "invoice_line", "payment",
    "damage_claim", "service_work_order", "asset_transfer",
}


@pytest.fixture(scope="session")
def out(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("tallgrass")
    generate(d, seed=SEED, scale=SCALE)
    return d


@pytest.fixture(scope="session")
def names(out) -> dict:
    """The clean-to-physical name mapping. It's hidden: only tests and gold writing use clean names."""
    return json.loads((out / "hidden" / "physical_names.json").read_text())


class CleanNames:
    """The generated warehouse, queried with the clean core's names (translated through hidden/)."""

    def __init__(self, path: Path, names: dict) -> None:
        self.engine = DuckDbEngine(path)
        self.names = names

    def execute(self, sql: str):
        return self.engine.execute(physical_sql(sql, self.names))


@pytest.fixture(scope="session")
def raw(out) -> DuckDbEngine:
    """The warehouse as agents see it: physical (obfuscated) names only."""
    return DuckDbEngine(out / "tallgrass.duckdb")


@pytest.fixture(scope="session")
def db(out, names) -> CleanNames:
    return CleanNames(out / "tallgrass.duckdb", names)


def scalar(db: DuckDbEngine, sql: str):
    return db.execute(sql).rows[0][0]


def test_warehouse_has_only_obfuscated_names_for_the_eighteen_core_tables(raw, names):
    tables = set(raw.schema())
    assert set(names["tables"]) == CORE_TABLES
    physical = set(names["tables"].values())
    assert physical <= tables
    assert not CORE_TABLES & tables
    # The spec's examples: the contract header is ord_hdr and its status column c_stat_cd.
    assert names["tables"]["rental_contract"] == "ord_hdr"
    assert "c_stat_cd" in raw.schema()["ord_hdr"]
    # No core column keeps its clean name, apart from the soft-delete flag.
    clean_columns = {c.name for t in TABLES for c in t.columns} - {"del_flg"}
    for t in physical:
        assert not clean_columns & set(raw.schema()[t]), t


def test_physical_sql_translates_identifiers_but_not_literals_or_parameters(names):
    sql = ("SELECT i.invoice_id, 'invoice_id' AS s FROM invoice i JOIN latest_invoice USING (invoice_id) "
           "WHERE i.invoice_date >= DATE '{{ period_start }}' AND period_start IS NOT NULL")
    assert physical_sql(sql, names) == (
        "SELECT i.inv_id, 'invoice_id' AS s FROM inv_hdr i JOIN latest_invoice USING (inv_id) "
        "WHERE i.inv_dt >= DATE '{{ period_start }}' AND per_strt_dt IS NOT NULL")


def test_profile_has_42_branches_in_6_regions_plus_training_branch_900(db):
    assert scalar(db, "SELECT count(*) FROM region") == 6
    assert scalar(db, "SELECT count(DISTINCT country) FROM region") == 2
    assert scalar(db, "SELECT count(*) FROM branch WHERE branch_id <> 900") == 42
    assert scalar(db, "SELECT count(*) FROM branch WHERE branch_id = 900") == 1
    # Canadian branches bill in CAD, US branches in USD.
    assert db.execute(
        "SELECT DISTINCT country, currency FROM branch ORDER BY 1").rows == [["CA", "CAD"], ["US", "USD"]]


def test_fiscal_calendar_is_4_4_5_starting_the_monday_nearest_feb_1(db):
    assert db.execute("SELECT min(cal_date), max(cal_date), count(*) FROM fiscal_calendar").rows == [
        ["2024-01-01", "2026-12-31", 1096]]

    def fy(d):
        return db.execute(
            f"SELECT fiscal_year, fiscal_period, fiscal_week, period_start, period_end "
            f"FROM fiscal_calendar WHERE cal_date = DATE '{d}'").rows[0]

    # Feb 1 2024 is a Thursday, so FY2024 starts Monday 2024-01-29 (3 days before, not 4 after).
    assert fy("2024-01-28")[0] == 2023
    assert fy("2024-01-29") == [2024, 1, 1, "2024-01-29", "2024-02-25"]
    # 4-4-5: P3 is five weeks.
    assert fy("2024-04-28") == [2024, 3, 13, "2024-03-25", "2024-04-28"]
    # FY2025 starts Monday 2025-02-03, so FY2024 has 53 weeks; the extra week goes in P12.
    assert fy("2025-02-02") == [2024, 12, 53, "2024-12-23", "2025-02-02"]
    assert fy("2025-02-03")[:3] == [2025, 1, 1]
    assert fy("2026-02-02")[:3] == [2026, 1, 1]
    assert db.execute("SELECT DISTINCT day_of_week, is_business_day FROM fiscal_calendar "
                      "WHERE cal_date IN (DATE '2024-01-06', DATE '2024-01-08') ORDER BY 1").rows == [
        ["Mon", True], ["Sat", False]]


def _files(d: Path) -> dict[str, bytes]:
    return {str(p.relative_to(d)): p.read_bytes() for p in sorted(d.rglob("*"))
            if p.is_file() and p.name != "tallgrass.duckdb"}


def _table_digests(db: DuckDbEngine) -> dict[str, list]:
    return {t: db.execute(f"SELECT count(*), md5(string_agg(x::VARCHAR, '|' ORDER BY x::VARCHAR)) "
                          f"FROM {t} x").rows[0] for t in sorted(db.schema())}


def test_same_seed_gives_byte_identical_output(out, raw, tmp_path):
    again = tmp_path / "again"
    generate(again, seed=SEED, scale=SCALE)
    assert _files(again) == _files(out)
    # The .duckdb file's bytes vary run to run; its contents must not.
    assert _table_digests(DuckDbEngine(again / "tallgrass.duckdb")) == _table_digests(raw)


def test_a_different_seed_gives_different_data(out, tmp_path):
    other = tmp_path / "other"
    generate(other, seed=SEED + 1, scale=SCALE)
    a, b = _files(out), _files(other)
    assert a["tables/inv_ln.parquet"] != b["tables/inv_ln.parquet"]
    # Reference data doesn't depend on the seed.
    assert a["tables/fsc_cal_dt.parquet"] == b["tables/fsc_cal_dt.parquet"]


def test_scale_sets_the_size_of_the_fact_tables(db, tmp_path):
    double = generate(tmp_path / "double", seed=SEED, scale=SCALE * 2)["row_counts"]
    ratio = double["inv_ln"] / scalar(db, "SELECT count(*) FROM invoice_line")
    assert 1.6 < ratio < 2.4
    # The spec's "~5M rows in the largest fact table" counts invoice_line and rental_event. Since R2's second
    # rework (#3) added the pickup dispatch, rental_event is the largest, with invoice_line next.
    counts = {t: scalar(db, f"SELECT count(*) FROM {t}") for t in CORE_TABLES}
    assert sorted(counts, key=counts.get)[-2:] == ["invoice_line", "rental_event"]
    assert counts["rental_event"] < 1.4 * counts["invoice_line"]
    assert 1.6 < double["ord_evt"] / counts["rental_event"] < 2.4


def test_manifest_records_seed_scale_and_row_counts(out, db, raw):
    m = json.loads((out / "manifest.json").read_text())
    assert m["seed"] == SEED and m["scale"] == SCALE
    # Row counts are by physical table name, for every table in the warehouse.
    assert m["row_counts"]["inv_ln"] == scalar(db, "SELECT count(*) FROM invoice_line")
    assert set(m["row_counts"]) == set(raw.schema())
    assert m["history"] == {"start": "2024-01-01", "end": "2026-12-31"}


@pytest.mark.parametrize("child, fk, parent, pk", [
    ("branch", "region_id", "region", "region_id"),
    ("customer", "home_branch_id", "branch", "branch_id"),
    ("customer_account", "customer_id", "customer", "customer_id"),
    ("customer_account", "parent_account_id", "customer_account", "account_id"),
    ("sales_rep", "branch_id", "branch", "branch_id"),
    ("asset", "class_id", "equipment_class", "class_id"),
    ("asset", "home_branch_id", "branch", "branch_id"),
    ("rate_card", "class_id", "equipment_class", "class_id"),
    ("rental_contract", "account_id", "customer_account", "account_id"),
    ("rental_contract", "branch_id", "branch", "branch_id"),
    ("rental_contract", "sales_rep_id", "sales_rep", "sales_rep_id"),
    ("contract_line", "contract_id", "rental_contract", "contract_id"),
    ("contract_line", "asset_id", "asset", "asset_id"),
    ("rental_event", "line_id", "contract_line", "line_id"),
    ("invoice", "contract_id", "rental_contract", "contract_id"),
    ("invoice", "ref_invoice_id", "invoice", "invoice_id"),
    ("invoice_line", "invoice_id", "invoice", "invoice_id"),
    ("invoice_line", "contract_line_id", "contract_line", "line_id"),
    ("payment", "invoice_id", "invoice", "invoice_id"),
    ("damage_claim", "line_id", "contract_line", "line_id"),
    ("service_work_order", "asset_id", "asset", "asset_id"),
    ("asset_transfer", "asset_id", "asset", "asset_id"),
    ("asset_transfer", "to_branch_id", "branch", "branch_id"),
])
def test_foreign_keys_resolve_and_child_tables_are_populated(db, child, fk, parent, pk):
    assert scalar(db, f"SELECT count(*) FROM {child} WHERE {fk} IS NOT NULL") > 0
    assert scalar(db, f"SELECT count(*) FROM {child} c LEFT JOIN {parent} p ON c.{fk} = p.{pk} "
                      f"WHERE c.{fk} IS NOT NULL AND p.{pk} IS NULL") == 0


@pytest.mark.parametrize("table, key", [(t.name, t.columns[0].name) for t in TABLES if t.name != "fiscal_calendar"]
                         + [("fiscal_calendar", "cal_date")])
def test_primary_keys_are_unique(db, table, key):
    assert scalar(db, f"SELECT count(*) - count(DISTINCT {key}) FROM {table}") == 0


def test_activity_stays_inside_the_pinned_history(db):
    assert db.execute("SELECT min(event_ts)::DATE >= DATE '2024-01-01', max(event_ts)::DATE <= DATE '2026-12-31' "
                      "FROM rental_event").rows == [[True, True]]
    assert db.execute("SELECT min(invoice_date) >= DATE '2024-01-01', max(invoice_date) <= DATE '2026-12-31' "
                      "FROM invoice").rows == [[True, True]]


def test_an_asset_is_never_on_two_lines_at_once(db):
    # Live (not soft-deleted) lines on one asset don't overlap between on-rent and return.
    overlaps = scalar(db, """
        WITH span AS (
          SELECT l.line_id, l.asset_id,
                 min(e.event_ts) FILTER (WHERE e.event_type = 'ON_RENT') AS s,
                 coalesce(max(e.event_ts) FILTER (WHERE e.event_type = 'RETURN'), TIMESTAMP '2099-01-01') AS f
          FROM contract_line l JOIN rental_event e USING (line_id)
          WHERE l.del_flg = 'N' GROUP BY 1, 2)
        SELECT count(*) FROM span a JOIN span b
          ON a.asset_id = b.asset_id AND a.line_id < b.line_id AND a.s < b.f AND b.s < a.f""")
    assert overlaps == 0


# ---- Rule footprints. Each rule must leave enough rows in the data that a question hinging on it
# ---- gets a different answer when the rule is ignored. Thresholds are for the test scale.

# One row per live, billed RNT line on an original (not rebilled) invoice, with its event dates.
BILLED_LINES = """
    WITH ev AS (
      SELECT line_id,
             min(event_ts) FILTER (WHERE event_type = 'ON_RENT')::DATE AS on_rent,
             min(event_ts) FILTER (WHERE event_type = 'CC1')::DATE AS call_off,
             min(event_ts) FILTER (WHERE event_type = 'SWAP')::DATE AS swap,
             min(event_ts) FILTER (WHERE event_type = 'RETURN')::DATE AS ret
      FROM rental_event GROUP BY 1)
    SELECT il.quantity, ev.*, coalesce(ev.swap, ev.call_off) AS bill_end
    FROM invoice_line il JOIN invoice i USING (invoice_id) JOIN ev ON ev.line_id = il.contract_line_id
    WHERE il.charge_type = 'RNT' AND i.del_flg = 'N' AND i.doc_type = '01'
"""

# Billable days per the handbook, computed independently in SQL: weekdays in [on_rent, end) plus one
# per Saturday/Sunday weekend touched, at least 1.
SPEC_DAYS = """
    greatest(1, (SELECT count(*) FILTER (WHERE isodow(d) < 6)
                        + count(DISTINCT CASE WHEN isodow(d) >= 6 THEN d - (isodow(d) - 6)::INTEGER END)
                 FROM (SELECT g::DATE AS d FROM generate_series(on_rent, bill_end - 1, INTERVAL 1 DAY) t(g))))
"""


def test_r1_weekends_bill_as_one_day(db):
    rows = db.execute(f"SELECT quantity, {SPEC_DAYS} AS spec, bill_end - on_rent AS calendar "
                      f"FROM ({BILLED_LINES}) b").rows
    assert len(rows) > 1000
    assert all(q == spec for q, spec, _ in rows)
    # A rental over a weekend bills fewer days than the calendar says.
    assert sum(1 for q, _, cal in rows if q < cal) > 300


def test_billable_days_worked_examples():
    from datetime import date

    from context_evals.synthetic.simulate import billable_days

    assert billable_days(date(2025, 3, 7), date(2025, 3, 11)) == 3  # Fri, Sat+Sun, Mon
    assert billable_days(date(2025, 3, 8), date(2025, 3, 9)) == 1  # Saturday alone
    assert billable_days(date(2025, 3, 3), date(2025, 3, 17)) == 12  # two full weeks
    assert billable_days(date(2025, 3, 3), date(2025, 3, 3)) == 1  # same-day call-off


def test_r2_call_off_has_an_opaque_code_and_an_advance_notice_does_not_stop_billing(db):
    """R2's rework (#3): the call-off is CC1, named only in the handbook; a CC2 notice often comes first."""
    types = {t for (t,) in db.execute("SELECT DISTINCT event_type FROM rental_event").rows}
    assert types == {"ON_RENT", "CC1", "CC2", "CC3", "RETURN", "SWAP"}
    assert not [t for t in types if "CALL" in t or "OFF" in t]
    lines, noticed = db.execute("""
        SELECT count(DISTINCT line_id), count(DISTINCT line_id) FILTER (WHERE event_type = 'CC2')
        FROM rental_event""").rows[0]
    assert noticed / lines > 0.25  # common enough to matter
    # A notice always comes before the call-off, after the on-rent, and never ends the billing.
    assert scalar(db, """
        SELECT count(*) FROM rental_event n JOIN rental_event c USING (line_id)
        WHERE n.event_type = 'CC2' AND c.event_type IN ('CC1', 'ON_RENT')
          AND ((c.event_type = 'CC1' AND n.event_ts >= c.event_ts)
            OR (c.event_type = 'ON_RENT' AND n.event_ts <= c.event_ts))""") == 0
    noticed_billed = db.execute(f"""
        SELECT count(*), count(*) FILTER (WHERE b.quantity = {SPEC_DAYS})
        FROM ({BILLED_LINES}) b WHERE swap IS NULL
          AND EXISTS (SELECT 1 FROM rental_event n WHERE n.line_id = b.line_id AND n.event_type = 'CC2')""").rows[0]
    assert noticed_billed[0] > 100 and noticed_billed[0] == noticed_billed[1]
    # Lines still accruing at the end of history whose latest event is a notice, not the on-rent.
    assert scalar(db, """
        SELECT count(DISTINCT n.line_id) FROM rental_event n WHERE n.event_type = 'CC2'
          AND NOT EXISTS (SELECT 1 FROM rental_event x WHERE x.line_id = n.line_id
                          AND x.event_type IN ('CC1', 'SWAP'))""") > 0
    # R2's source, the handbook, names the code that stops billing; no other document does.
    from context_evals.synthetic.documents import documents

    assert {rel for rel, (_, text) in documents().items() if re.search(r"\bCC1\b", text)} == {
        "documents/rental-operations-handbook.md"}


def test_r2_billing_stops_at_call_off_not_return(db):
    rows = db.execute(f"SELECT call_off, ret FROM ({BILLED_LINES}) b WHERE swap IS NULL AND ret IS NOT NULL").rows
    assert rows and all(c is not None for c, _ in rows)
    later = sum(1 for c, r in rows if r > c)
    assert later / len(rows) > 0.5  # most units come back after the call-off
    # Billed quantity follows the call-off; billing to the return would differ on many lines.
    to_return = SPEC_DAYS.replace("bill_end", "ret")
    q, by_ret, by_call = db.execute(f"""
        SELECT count(*), count(*) FILTER (WHERE quantity = {to_return}), count(*) FILTER (WHERE quantity = {SPEC_DAYS})
        FROM ({BILLED_LINES}) b WHERE swap IS NULL AND ret IS NOT NULL""").rows[0]
    assert by_call == q
    assert q - by_ret > 0.3 * q


def test_r2_a_pickup_dispatch_comes_between_the_call_off_and_the_return_and_does_not_affect_billing(db):
    """R2's second rework (#3): on most lines the event just before the return is CC3, not the call-off."""
    called_off, dispatched = db.execute("""
        SELECT count(DISTINCT line_id) FILTER (WHERE event_type = 'CC1'),
               count(DISTINCT line_id) FILTER (WHERE event_type = 'CC3') FROM rental_event""").rows[0]
    assert 0.7 < dispatched / called_off < 0.95
    # A dispatch always follows the line's call-off and precedes its return, and only called-off lines have one.
    assert scalar(db, """
        SELECT count(*) FROM rental_event p
        WHERE p.event_type = 'CC3'
          AND (NOT EXISTS (SELECT 1 FROM rental_event c WHERE c.line_id = p.line_id AND c.event_type = 'CC1'
                           AND c.event_ts < p.event_ts)
               OR EXISTS (SELECT 1 FROM rental_event x WHERE x.line_id = p.line_id
                          AND (x.event_type = 'SWAP' OR (x.event_type = 'RETURN' AND x.event_ts <= p.event_ts))))""") == 0
    # On returned lines the event just before the return is usually the dispatch.
    before_return = dict(db.execute("""
        WITH ordered AS (
          SELECT line_id, event_type, lead(event_type) OVER (PARTITION BY line_id ORDER BY event_ts) AS nxt
          FROM rental_event)
        SELECT event_type, count(*) FROM ordered WHERE nxt = 'RETURN' GROUP BY 1""").rows)
    assert before_return["CC3"] > 2 * before_return["CC1"] > 0
    # Billing ignores the dispatch: dispatched lines bill to the call-off like any other.
    n, by_call = db.execute(f"""
        SELECT count(*), count(*) FILTER (WHERE b.quantity = {SPEC_DAYS})
        FROM ({BILLED_LINES}) b WHERE swap IS NULL
          AND EXISTS (SELECT 1 FROM rental_event p WHERE p.line_id = b.line_id AND p.event_type = 'CC3')""").rows[0]
    assert n > 100 and by_call == n
    # At the end of history some units are called off but not yet dispatched: they've stopped billing, though
    # their last event isn't the one before a return.
    assert scalar(db, """
        SELECT count(DISTINCT c.line_id) FROM rental_event c WHERE c.event_type = 'CC1'
          AND NOT EXISTS (SELECT 1 FROM rental_event x WHERE x.line_id = c.line_id
                          AND x.event_type IN ('CC3', 'RETURN'))""") > 0


def test_contract_status_codes_are_the_same_throughout_since_r3_was_dropped(db):
    """R3 was dropped (#3): no legacy status codes, before 2025-07-01 or after, deleted rows included."""
    rows = {s: (n, lo, hi) for s, n, lo, hi in db.execute(
        "SELECT status_cd, count(*), min(closed_date), max(closed_date) FROM rental_contract GROUP BY 1").rows}
    assert set(rows) == {"CMP", "CNL", "OPN"}
    for closed in ("CMP", "CNL"):
        assert rows[closed][0] > 50 and rows[closed][1] < "2025-07-01" < rows[closed][2]
    assert rows["OPN"][1] is None
    # Cancelled contracts never went on rent, and completed ones were billed.
    billed = dict(db.execute("SELECT c.status_cd, count(DISTINCT i.contract_id) FROM rental_contract c "
                             "LEFT JOIN invoice i USING (contract_id) WHERE c.del_flg = 'N' GROUP BY 1").rows)
    n_live = dict(db.execute("SELECT status_cd, count(*) FROM rental_contract WHERE del_flg = 'N' GROUP BY 1").rows)
    assert billed["CMP"] > 0.9 * n_live["CMP"]
    assert scalar(db, "SELECT count(*) FROM rental_contract k JOIN contract_line l USING (contract_id) "
                      "JOIN rental_event e USING (line_id) WHERE k.status_cd = 'CNL'") == 0
    # The first rework's cancellation fees stay as realistic mess: about 30% of cancelled contracts have an
    # invoice for one, a miscellaneous charge that isn't rental revenue (M1 counts RNT and DLV).
    assert 0.15 < billed["CNL"] / n_live["CNL"] < 0.45
    kinds = dict(db.execute("""
        SELECT k.status_cd = 'CNL', string_agg(DISTINCT il.charge_type, ',' ORDER BY il.charge_type)
        FROM rental_contract k JOIN invoice i USING (contract_id) JOIN invoice_line il USING (invoice_id)
        WHERE k.del_flg = 'N' AND i.del_flg = 'N' GROUP BY 1""").rows)
    assert kinds[True] == "MSC"
    assert "MSC" not in kinds[False].split(",")


def test_r3_is_recorded_as_dropped_and_nothing_states_or_probes_it(out, kmap, catalog):
    from context_evals.synthetic import leak_check, rule_probes

    assert "R3" not in kmap["rules"] and kmap["dropped_rules"]["R3"]["dropped"]
    assert sorted(kmap["rules"], key=lambda r: int(r[1:])) == ["R1", "R2"] + [f"R{i}" for i in range(4, 11)]
    assert "R3" not in leak_check.MARKERS and "R3" not in rule_probes.TEMPLATES
    status = catalog["tables"]["ord_hdr"]["columns"]["c_stat_cd"]["description"]
    assert status == "Contract status: OPN open, CMP completed, CNL cancelled."
    # No document says the codes changed.
    for rel, kind in kmap["documents"].items():
        text = (out / rel).read_text()
        assert not re.search(r"codes were changed|recod(e|ed|ing)|\bstatus code[^.]*\bchanged", text, re.I), rel


INTERNAL = """
    SELECT a.account_id, c.segment_cd = 'INT' AS by_segment, a.account_number LIKE 'ZZ%' AS by_prefix
    FROM customer_account a JOIN customer c USING (customer_id)
    WHERE c.segment_cd = 'INT' OR a.account_number LIKE 'ZZ%'
"""


def test_r4_internal_customers_are_segment_int_or_zz_accounts(db):
    by = dict(((seg, zz), n) for seg, zz, n in db.execute(
        f"SELECT i.by_segment, i.by_prefix, count(*) FROM rental_contract r JOIN ({INTERNAL}) i USING (account_id) "
        f"WHERE r.del_flg = 'N' GROUP BY 1, 2").rows)
    # Both halves of the rule matter: some internal rentals are found only by segment, some only by prefix.
    assert by[(True, True)] > 100
    assert by[(True, False)] > 20
    assert by[(False, True)] > 50
    share = scalar(db, f"""
        SELECT sum(il.amount) FILTER (WHERE i.account_id IN (SELECT account_id FROM ({INTERNAL}))) / sum(il.amount)
        FROM invoice_line il JOIN invoice i USING (invoice_id) WHERE il.charge_type = 'RNT' AND i.del_flg = 'N'""")
    assert share > 0.04
    # Internal rentals use the fleet, so utilization includes them.
    assert scalar(db, f"SELECT count(*) FROM contract_line l JOIN rental_contract r USING (contract_id) "
                      f"WHERE r.account_id IN (SELECT account_id FROM ({INTERNAL}))") > 100


def test_r5_branch_900_looks_like_a_real_branch(db):
    n900, total = db.execute("SELECT count(*) FILTER (WHERE branch_id = 900), count(*) FROM rental_contract "
                             "WHERE del_flg = 'N'").rows[0]
    assert n900 / total > 0.015
    assert scalar(db, "SELECT count(*) FROM invoice WHERE branch_id = 900") > 50
    # Nothing in the data marks it as training: real customers, ordinary name.
    assert scalar(db, "SELECT count(*) FROM customer WHERE home_branch_id = 900") == 0
    assert "train" not in scalar(db, "SELECT lower(branch_name) FROM branch WHERE branch_id = 900")
    shared = scalar(db, """
        SELECT count(DISTINCT r.account_id) FROM rental_contract r WHERE r.branch_id = 900
          AND EXISTS (SELECT 1 FROM rental_contract o WHERE o.account_id = r.account_id AND o.branch_id <> 900)""")
    assert shared > 10


def test_r6_transferred_units_rent_at_the_receiving_branch_either_side_of_2025_03_01(db):
    rows = dict(db.execute("""
        SELECT t.transfer_date >= DATE '2025-03-01', count(DISTINCT l.line_id)
        FROM asset_transfer t
        JOIN contract_line l ON l.asset_id = t.asset_id
        JOIN rental_contract r ON r.contract_id = l.contract_id AND r.branch_id = t.to_branch_id
        JOIN rental_event e ON e.line_id = l.line_id AND e.event_type = 'ON_RENT'
        WHERE e.event_ts::DATE BETWEEN t.transfer_date AND t.transfer_date + 29 AND r.del_flg = 'N'
        GROUP BY 1""").rows)
    assert rows[False] > 15 and rows[True] > 30


def test_r7_canadian_branches_bill_in_cad_in_every_fiscal_year(db):
    by_fy = dict(db.execute("""
        SELECT f.fiscal_year, count(*) FROM invoice i JOIN fiscal_calendar f ON f.cal_date = i.invoice_date
        WHERE i.currency = 'CAD' GROUP BY 1""").rows)
    assert set(by_fy) == {2023, 2024, 2025, 2026}
    assert scalar(db, "SELECT count(*) FILTER (WHERE currency = 'CAD') / count(*) FROM invoice") > 0.1
    assert scalar(db, "SELECT count(*) FROM invoice i JOIN branch b USING (branch_id) "
                      "WHERE i.currency <> b.currency") == 0


REBILL = "doc_type = '02'"
CREDIT_NOTE = "doc_type = '05'"


def test_r8_rebills_supersede_originals_in_chains(db):
    n_rebills, n = db.execute(f"SELECT count(*) FILTER (WHERE {REBILL}), count(*) FROM invoice "
                              "WHERE del_flg = 'N'").rows[0]
    assert n_rebills / n > 0.03
    # Every rebill refers to the invoice it replaces, on the same contract.
    assert scalar(db, f"SELECT count(*) FROM invoice b LEFT JOIN invoice a ON a.invoice_id = b.ref_invoice_id "
                      f"WHERE b.{REBILL} AND (a.invoice_id IS NULL OR a.contract_id <> b.contract_id)") == 0
    # Chains: some rebills are themselves rebilled.
    assert scalar(db, f"SELECT count(*) FROM invoice a JOIN invoice b ON b.ref_invoice_id = a.invoice_id "
                      f"WHERE a.{REBILL} AND b.{REBILL}") > 5
    # A rebill changes the amount, so counting both would be wrong.
    assert scalar(db, f"SELECT count(*) FROM invoice a JOIN invoice b ON b.ref_invoice_id = a.invoice_id "
                      f"WHERE b.{REBILL} AND a.total_amount = b.total_amount") == 0
    # Payments go against the latest invoice in the chain, never a replaced one or a credit note.
    assert scalar(db, f"SELECT count(*) FROM payment p WHERE p.invoice_id IN "
                      f"(SELECT ref_invoice_id FROM invoice WHERE {REBILL})") == 0
    assert scalar(db, f"SELECT count(*) FROM payment p JOIN invoice i USING (invoice_id) WHERE i.{CREDIT_NOTE}") == 0


def test_r8_credit_notes_fill_in_the_reference_without_replacing_the_invoice(db):
    """R8's rework (#3): the link is a generic reference, and a filled reference doesn't mean "replaced"."""
    by_type = {t: (n, refs) for t, n, refs in db.execute(
        "SELECT doc_type, count(*), count(ref_invoice_id) FROM invoice WHERE del_flg = 'N' GROUP BY 1").rows}
    assert set(by_type) == {"01", "02", "03", "05"}
    assert by_type["01"][1] == 0
    assert all(by_type[t][0] == by_type[t][1] for t in ("02", "03", "05"))
    # References on credit notes are common enough that "referenced means replaced" is a wrong reading.
    assert by_type["05"][0] > 0.5 * by_type["02"][0]
    # A credit note credits a fee on the latest invoice of its chain, which is still the one that counts and the
    # one that's paid; it never touches rental revenue (RNT, DLV).
    assert scalar(db, f"""
        SELECT count(*) FROM invoice cn JOIN invoice i ON i.invoice_id = cn.ref_invoice_id
        WHERE cn.{CREDIT_NOTE} AND (cn.total_amount >= 0 OR cn.due_date IS NOT NULL OR cn.contract_id <> i.contract_id
          OR EXISTS (SELECT 1 FROM invoice r WHERE r.ref_invoice_id = i.invoice_id AND r.{REBILL}))""") == 0
    assert {c for (c,) in db.execute(f"SELECT DISTINCT il.charge_type FROM invoice_line il JOIN invoice i "
                                     f"USING (invoice_id) WHERE i.{CREDIT_NOTE}").rows} <= {"FUEL", "ENV", "DW"}
    paid_credited = scalar(db, f"""
        SELECT count(DISTINCT p.invoice_id) FROM payment p
        WHERE p.invoice_id IN (SELECT ref_invoice_id FROM invoice WHERE {CREDIT_NOTE})""")
    assert paid_credited > 0


SUPPLEMENT = "doc_type = '03'"


def test_r8_supplementary_invoices_are_positive_references_that_add_to_the_invoice(db, metrics, raw):
    """R8's second rework (#3): a positive document that refers to an invoice isn't always a rebill."""
    n_rebills, n_supplements = db.execute(
        f"SELECT count(*) FILTER (WHERE {REBILL}), count(*) FILTER (WHERE {SUPPLEMENT}) FROM invoice "
        "WHERE del_flg = 'N'").rows[0]
    # Comparable to the rebills, or a bit fewer, so "a positive reference replaces" is a wrong reading that matters.
    assert 0.5 * n_rebills < n_supplements <= 1.1 * n_rebills
    # Positive, with a due date, on the same contract as the latest invoice of its chain, which still counts.
    assert scalar(db, f"""
        SELECT count(*) FROM invoice s JOIN invoice i ON i.invoice_id = s.ref_invoice_id
        WHERE s.{SUPPLEMENT} AND (s.total_amount <= 0 OR s.due_date IS NULL OR s.contract_id <> i.contract_id
          OR EXISTS (SELECT 1 FROM invoice r WHERE r.ref_invoice_id = i.invoice_id AND r.{REBILL}))""") == 0
    # A late fuel charge only: never rental revenue, so M1 is the same whether a reader counts it or not.
    assert {c for (c,) in db.execute(f"SELECT DISTINCT il.charge_type FROM invoice_line il JOIN invoice i "
                                     f"USING (invoice_id) WHERE i.{SUPPLEMENT}").rows} == {"FUEL"}
    # Nothing replaces a supplementary invoice, and it's paid on its own while its invoice is paid too.
    assert scalar(db, f"SELECT count(*) FROM invoice r JOIN invoice s ON s.invoice_id = r.ref_invoice_id "
                      f"WHERE s.{SUPPLEMENT}") == 0
    assert scalar(db, f"SELECT count(DISTINCT p.invoice_id) FROM payment p JOIN invoice s USING (invoice_id) "
                      f"WHERE s.{SUPPLEMENT}") > 0.5 * n_supplements
    assert scalar(db, f"SELECT count(*) FROM payment p WHERE p.invoice_id IN "
                      f"(SELECT ref_invoice_id FROM invoice WHERE {SUPPLEMENT})") > 0
    # The governed M1 keeps both the supplementary invoice and the invoice it adds to.
    assert "doc_typ_cd = '02'" in metrics_sql(metrics, "rental_revenue") and "'03'" not in metrics_sql(
        metrics, "rental_revenue")
    # The catalog explains the code.
    assert "03 supplementary invoice" in _catalog_comment(raw, "inv_hdr", "doc_typ_cd")


def test_house_open_ar_holds_unpaid_supplementary_invoices_as_items_of_their_own(db):
    """The house SQL treats a supplementary invoice as an invoice: it's owed on its own until paid."""
    from context_evals.synthetic.persona_queries import _open_items

    open_items = _open_items("DATE '2026-12-31'", {}, {})
    items = db.execute(f"WITH {open_items} "
                       "SELECT o.invoice_id, o.balance, i.total_amount, i.doc_type FROM open_items o "
                       "JOIN invoice i USING (invoice_id)").rows
    supplements = [(bal, tot) for _, bal, tot, t in items if t == "03"]
    assert supplements and all(0 < bal <= tot for bal, tot in supplements)
    unpaid = scalar(db, f"""
        SELECT count(*) FROM invoice s JOIN customer_account a USING (account_id) JOIN customer c USING (customer_id)
        WHERE s.{SUPPLEMENT} AND s.del_flg = 'N' AND s.branch_id <> 900
          AND c.segment_cd <> 'INT' AND a.account_number NOT LIKE 'ZZ%'
          AND NOT EXISTS (SELECT 1 FROM payment p WHERE p.invoice_id = s.invoice_id)""")
    assert len(supplements) == unpaid


def metrics_sql(metrics: dict, name: str) -> str:
    return next(m for m in metrics["metrics"] if m["name"] == name)["meta"]["sql"]


def _catalog_comment(raw, table: str, column: str) -> str:
    return raw.execute(f"SELECT comment FROM duckdb_columns() WHERE table_name = '{table}' "
                       f"AND column_name = '{column}'").rows[0][0]


def test_r9_damage_claims_with_and_without_the_waiver_exceed_15_percent(db):
    rows = dict(db.execute("""
        SELECT l.damage_waiver, count(*) FILTER (WHERE d.assessed_amount > 0.15 * ec.replacement_cost)
        FROM damage_claim d JOIN contract_line l USING (line_id) JOIN equipment_class ec ON ec.class_id = l.class_id
        GROUP BY 1""").rows)
    # With the waiver the cap binds on these; without it, they're owed in full.
    assert rows[True] > 20 and rows[False] > 20
    assert scalar(db, "SELECT count(*) FROM damage_claim WHERE assessed_amount <= 0.15 * "
                      "(SELECT replacement_cost FROM equipment_class WHERE class_id = "
                      "(SELECT class_id FROM asset WHERE asset_id = damage_claim.asset_id))") > 20


def test_r10_government_customers_return_late_within_their_10_day_grace(db):
    late = """
        SELECT c.segment_cd = 'GOV' AS gov, r.expected_return_date AS due, max(e.event_ts)::DATE AS done,
               (SELECT count(*) FROM fiscal_calendar f WHERE f.is_business_day
                  AND f.cal_date > r.expected_return_date AND f.cal_date <= max(e.event_ts)::DATE) AS bdays
        FROM rental_contract r JOIN customer_account a USING (account_id) JOIN customer c USING (customer_id)
        JOIN contract_line l USING (contract_id) JOIN rental_event e USING (line_id)
        WHERE e.event_type = 'CC1' AND r.del_flg = 'N' GROUP BY r.contract_id, 1, 2"""
    counts = dict(((g, k), n) for g, k, n in db.execute(f"""
        SELECT gov, CASE WHEN bdays <= 2 THEN 'grace' WHEN done - due <= 10 THEN 'gov_grace' ELSE 'over10' END, count(*)
        FROM ({late}) x WHERE done > due GROUP BY 1, 2""").rows)
    # Government: overdue by the default rule but not by theirs, and some past 10 days too.
    assert counts[(True, "gov_grace")] > 40 and counts[(True, "over10")] > 10
    # Everyone else: late but inside 2 business days, and overdue.
    assert counts[(False, "grace")] > 100
    assert counts[(False, "gov_grace")] + counts[(False, "over10")] > 100
    # Contracts still open at the end of history, past their expected return.
    assert scalar(db, "SELECT count(*) FROM rental_contract WHERE status_cd = 'OPN' AND del_flg = 'N' "
                      "AND expected_return_date < DATE '2026-12-31'") > 5


def test_metric_inputs_exist(db):
    # M2: shop visits over and under 3 days.
    wo = dict(db.execute("SELECT closed_date - opened_date > 3, count(*) FROM service_work_order "
                         "WHERE closed_date IS NOT NULL GROUP BY 1").rows)
    assert wo[True] > 50 and wo[False] > 50
    # M3: units bought and sold mid-history, counted pro rata.
    assert scalar(db, "SELECT count(*) FROM asset WHERE acquired_date > DATE '2024-01-01'") > 20
    assert scalar(db, "SELECT count(*) FROM asset WHERE disposed_date BETWEEN DATE '2024-01-01' "
                      "AND DATE '2026-12-31'") > 10
    # M4: child accounts, and subsidiaries whose parent account belongs to another customer.
    assert scalar(db, "SELECT count(DISTINCT r.account_id) FROM rental_contract r JOIN customer_account a "
                      "USING (account_id) WHERE a.parent_account_id IS NOT NULL") > 30
    assert scalar(db, "SELECT count(*) FROM customer_account a JOIN customer_account p "
                      "ON a.parent_account_id = p.account_id WHERE a.customer_id <> p.customer_id") > 3
    # M1: every charge type the governed definition includes or excludes.
    assert {r[0] for r in db.execute("SELECT DISTINCT charge_type FROM invoice_line").rows} == {
        "RNT", "DLV", "DW", "FUEL", "ENV", "MSC"}


@pytest.mark.parametrize("table", ["customer", "customer_account", "asset", "rental_contract", "contract_line",
                                   "invoice"])
def test_soft_deleted_rows_are_present(db, table):
    assert scalar(db, f"SELECT count(*) FROM {table} WHERE del_flg = 'Y'") >= 2
    assert scalar(db, f"SELECT count(*) FROM {table} WHERE del_flg NOT IN ('Y', 'N')") == 0


@pytest.mark.parametrize("table, column", [
    ("rental_contract", "po_number"), ("rental_contract", "job_site"), ("rental_contract", "sales_rep_id"),
    ("customer", "sales_rep_id"), ("customer_account", "credit_limit"), ("customer_account", "parent_account_id"),
])
def test_optional_columns_have_nulls_and_values(db, table, column):
    nulls, n = db.execute(f"SELECT count(*) - count({column}), count(*) FROM {table}").rows[0]
    assert 0 < nulls < n


# ---- Knowledge sources: catalog, documents, metrics YAML, and the knowledge map that says which
# ---- source states which rule.

# Where each rule is stated, from the knowledge-map column in docs/eval-design.md. Current statements
# first. R5, R7 and R8 are also in the metrics YAML, but only implicitly, as logic in M1's SQL with no
# prose; the plan rates themselves aren't there.
EXPECTED_SOURCES = {
    "R1": {"catalog", "handbook"},
    "R2": {"handbook"},
    "R4": {"catalog", "metrics_yaml"},
    "R5": {"ticket", "metrics_yaml"},
    "R6": {"ops_memo"},
    "R7": {"finance_wiki", "metrics_yaml"},
    "R8": {"catalog", "metrics_yaml"},
    "R9": {"credit_policy"},
    "R10": {"handbook"},
}

# A phrase that only a statement of the rule would contain. Matched case-insensitively.
MARKERS = {
    "R1": r"saturday and sunday",
    "R2": r"billing (stops|ends) (at|on) (the )?call-off",
    "R4": r"\bZZ",
    "R5": r"\b900\b",
    "R6": r"sending branch",
    "R7": r"plan[ _]rate",
    "R8": r"supersede|\bdoc_typ_cd = '02'",  # the physical rebill filter carries R8 in M1's SQL
    "R9": r"15\s?%|15 percent",
    "R10": r"10 calendar days",
}

# Stale statements, by document: the 2024 wiki page mentions only the INT segment for R4, and an old
# memo gives government customers 5 days for R10. Each has a phrase only the stale statement contains.
STALE_WIKI = "documents/finance-metric-definitions-2024.md"
STALE_MEMO = "documents/ops-memo-2023-09-government-overdue.md"
EXPECTED_STALE = {"R4": {STALE_WIKI: "finance_wiki"}, "R10": {STALE_MEMO: "ops_memo"}}
STALE_MARKERS = {"R4": r"internal customers \(segment INT\)", "R10": r"\b5 calendar days"}


@pytest.fixture(scope="session")
def kmap(out) -> dict:
    return json.loads((out / "hidden" / "knowledge_map.json").read_text())


def _norm(text: str) -> str:
    return " ".join(text.split())


def _source_texts(out: Path, kmap: dict) -> dict[str, str]:
    """Concatenated text per source kind, current documents only."""
    texts: dict[str, list[str]] = {"catalog": [(out / "catalog.json").read_text()],
                                   "metrics_yaml": [(out / "metrics" / "metrics.yaml").read_text()]}
    for rel, kind in kmap["documents"].items():
        if rel not in kmap["stale_documents"]:
            texts.setdefault(kind, []).append((out / rel).read_text())
    return {k: _norm("\n".join(v)) for k, v in texts.items()}  # whitespace-normalized


def _all_texts(out: Path, kmap: dict) -> dict[str, str]:
    """Text per file: every document, current or stale, plus the catalog and the metrics YAML."""
    paths = [*kmap["documents"], "catalog.json", "metrics/metrics.yaml"]
    return {rel: _norm((out / rel).read_text()) for rel in paths}


def test_catalog_lists_every_column_with_the_same_comments_as_duckdb(out, raw, names):
    catalog = json.loads((out / "catalog.json").read_text())
    assert set(catalog["tables"]) == set(raw.schema())
    rows = raw.execute("SELECT table_name, column_name, coalesce(comment, '') FROM duckdb_columns() "
                       "WHERE NOT internal").rows
    for table, column, comment in rows:
        assert catalog["tables"][table]["columns"][column]["description"] == comment
    # The core is fully commented, under its physical names.
    for t in TABLES:
        entry = catalog["tables"][names["tables"][t.name]]
        assert entry["description"] == t.comment
        assert {k: c["description"] for k, c in entry["columns"].items()} == {
            names["columns"][c.name]: c.comment for c in t.columns}


def test_every_column_comment_fits_glue_255_character_limit(catalog):
    # Glue truncates column comments past 255 characters, which would silently drop rule text.
    long = {f"{t}.{c}": len(e["description"]) for t, te in catalog["tables"].items()
            for c, e in te["columns"].items() if len(e["description"]) > 255}
    assert long == {}


def test_every_document_is_in_the_knowledge_map(out, kmap):
    on_disk = {str(p.relative_to(out)) for p in (out / "documents").rglob("*") if p.is_file()}
    assert on_disk == set(kmap["documents"])
    kinds = set(kmap["documents"].values())
    assert {"handbook", "finance_wiki", "ops_memo", "credit_policy", "ticket"} <= kinds
    assert sum(1 for k in kmap["documents"].values() if k == "ticket") >= 5


@pytest.mark.parametrize("rule", sorted(EXPECTED_SOURCES))
def test_each_rule_is_stated_in_exactly_its_knowledge_map_sources(out, kmap, rule):
    import re

    sources = kmap["rules"][rule]["sources"]
    assert {s["status"] for s in sources} <= {"current", "stale"}
    listed = {s["source"] for s in sources if s["status"] == "current"}
    assert listed == EXPECTED_SOURCES[rule]
    stated_in = {kind for kind, text in _source_texts(out, kmap).items()
                 if re.search(MARKERS[rule], text, re.IGNORECASE)}
    assert stated_in == listed
    # Stale statements: listed by document, found in exactly those documents, and in no current source.
    stale = {s["location"]: s["source"] for s in sources if s["status"] == "stale"}
    assert stale == EXPECTED_STALE.get(rule, {})
    if rule in STALE_MARKERS:
        assert {rel for rel, text in _all_texts(out, kmap).items()
                if re.search(STALE_MARKERS[rule], text, re.IGNORECASE)} == set(stale)
    assert all(s.get("note") for s in sources if s["status"] == "stale")
    implicit = {s["source"] for s in sources if s.get("implicit")}
    assert implicit == ({"metrics_yaml"} if rule in ("R5", "R7", "R8") else set())
    assert kmap["rules"][rule]["statement"] and kmap["rules"][rule]["data_footprint"]


def _prose(node) -> list[str]:
    """Every description and label in the metrics YAML: the prose, as opposed to SQL and filters."""
    if isinstance(node, dict):
        return [v for k, v in node.items() if k in ("description", "label") and isinstance(v, str)] + [
            t for k, v in node.items() if k not in ("description", "label") for t in _prose(v)]
    if isinstance(node, list):
        return [t for v in node for t in _prose(v)]
    return []


@pytest.mark.parametrize("rule", ["R5", "R7", "R8"])
def test_implicit_rules_are_logic_in_m1_sql_with_no_prose_in_the_metrics_yaml(metrics, rule):
    import re

    prose = " ".join(_prose(metrics))
    assert not re.search(MARKERS[rule], prose, re.IGNORECASE)
    assert not re.search({"R5": r"training", "R7": r"plan|budget", "R8": r"rebill"}[rule], prose, re.IGNORECASE)
    m1 = next(m for m in metrics["metrics"] if m["name"] == "rental_revenue")
    assert re.search(MARKERS[rule], m1["meta"]["sql"], re.IGNORECASE)


def test_stale_documents_contradict_the_current_ones_and_state_no_current_rule(out, kmap):
    import re

    assert set(kmap["stale_documents"]) == {STALE_WIKI, STALE_MEMO}
    texts = _all_texts(out, kmap)
    for rel in kmap["stale_documents"]:
        assert not [r for r, m in MARKERS.items() if re.search(m, texts[rel], re.IGNORECASE)], rel
        assert "Certified by Finance" not in texts[rel]
    # The stale wiki's rental revenue is "all invoiced charges", and the knowledge map says so for M1.
    assert "all invoiced charges" in texts[STALE_WIKI]
    m1_stale = [s for s in kmap["metrics"]["M1"]["sources"] if s["status"] == "stale"]
    assert [s["location"] for s in m1_stale] == [STALE_WIKI] and m1_stale[0]["note"]
    # The current wiki page says it replaces earlier versions.
    assert "replaces all earlier versions" in texts["documents/finance-metric-definitions.md"]
    # R10's stale 5-day rule also lives in an unmarked overdue report.
    assert [c["table"] for c in kmap["rules"]["R10"]["conflicting_tables"]] == ["ovrdue_ctrct_rpt"]


def test_document_corpus_is_about_40_markdown_documents_and_60k_tokens(out, kmap):
    docs = kmap["documents"]
    assert 36 <= len(docs) <= 44
    assert all(rel.endswith(".md") for rel in docs)
    assert sum(1 for k in docs.values() if k == "ticket") >= 10
    assert sum(1 for k in docs.values() if k == "ops_memo") >= 6
    # About 60k tokens at roughly 4 characters a token, and under arm C's 100k cap with room to spare.
    tokens = sum(len((out / rel).read_text()) for rel in docs) / 4
    assert 50_000 < tokens < 70_000


def test_documents_do_not_depend_on_the_seed(out, kmap):
    from context_evals.synthetic.documents import documents

    assert {rel: text for rel, (_, text) in documents().items()} == {
        rel: (out / rel).read_text() for rel in kmap["documents"]}


def test_finance_wiki_states_the_plan_rates_in_the_knowledge_map(out, kmap):
    wiki = _source_texts(out, kmap)["finance_wiki"]
    assert "Certified by Finance" in wiki
    texts = _source_texts(out, kmap)
    for fy, rate in kmap["plan_rates_usd_per_cad"].items():
        assert f"FY{fy}" in wiki and f"{rate:.4f}" in wiki
        # The rates themselves live only in the finance wiki.
        assert [k for k, t in texts.items() if f"{rate:.4f}" in t or f"{rate:.3f}" in t] == ["finance_wiki"]


def test_knowledge_map_is_kept_apart_from_what_personas_may_read(out):
    # Everything a persona generator may read is outside hidden/; nothing there points at it.
    assert {p.name for p in (out / "hidden").iterdir()} == {"knowledge_map.json", "physical_names.json"}
    for p in out.rglob("*"):
        if p.is_file() and "hidden" not in p.parts and p.suffix in (".md", ".json", ".yaml"):
            text = p.read_text()
            assert "knowledge_map" not in text and "physical_names" not in text


@pytest.fixture(scope="session")
def metrics(out) -> dict:
    import yaml

    return yaml.safe_load((out / "metrics" / "metrics.yaml").read_text())


def _metric_sql(metric: dict, kmap: dict) -> str:
    """The metric's governed SQL with its parameters at their defaults, and the wiki's plan rates."""
    rates = ", ".join(f"({fy}, {r})" for fy, r in kmap["plan_rates_usd_per_cad"].items())
    sql = metric["meta"]["sql"].replace("{{ plan_rates }}", rates)
    for name, p in metric["meta"].get("parameters", {}).items():
        sql = sql.replace("{{ " + name + " }}", str(p["default"]))
    assert "{{" not in sql
    return sql


def test_metrics_yaml_holds_the_four_governed_definitions(metrics, kmap, db):
    by_name = {m["name"]: m for m in metrics["metrics"]}
    assert set(by_name) == {"rental_revenue", "time_utilization", "dollar_utilization", "active_customers"}
    for m in by_name.values():
        assert m["meta"]["governed"] is True and m["meta"]["certified_by"] == "Finance"
        assert m["description"] and m["label"]
        # The governed SQL runs on the generated data and returns one positive number.
        rows = db.execute(_metric_sql(m, kmap)).rows
        assert len(rows) == 1 and rows[0][0] > 0
    assert {k: v for k, v in kmap["metrics"].items()} and set(kmap["metrics"]) == {"M1", "M2", "M3", "M4"}
    for m in kmap["metrics"].values():
        assert {s["source"] for s in m["sources"] if s["status"] == "current"} == {"finance_wiki", "metrics_yaml"}
        assert m["metric_name"] in by_name


def test_every_measure_and_metric_a_metric_references_resolves(metrics):
    """Like a dbt semantic layer: simple and ratio metrics name semantic-model measures, and a derived
    metric's expr uses only the metrics and measures it lists."""
    import re

    measures = {ms["name"] for sm in metrics["semantic_models"] for ms in sm.get("measures", [])}
    names = {m["name"] for m in metrics["metrics"]}
    for m in metrics["metrics"]:
        p = m["type_params"]
        refs = {"simple": lambda: {p["measure"]}, "ratio": lambda: {p["numerator"], p["denominator"]},
                "derived": lambda: {r["name"] for r in p.get("measures", [])}}[m["type"]]()
        assert refs <= measures, (m["name"], refs - measures)
        if m["type"] == "derived":
            used = {r["name"] for r in p.get("metrics", [])}
            assert used <= names - {m["name"]}, (m["name"], used - names)
            assert set(re.findall(r"[a-z_]\w*", p["expr"])) == refs | used, m["name"]


def test_rental_revenue_matches_an_independent_reading_of_m1(metrics, kmap, db):
    """M1 for all history, written from the spec: rental and delivery lines on the latest invoice in each
    rebill chain, CAD at the fiscal-year plan rate, no internal customers, no branch 900, no deletes."""
    rates = kmap["plan_rates_usd_per_cad"]
    case = " ".join(f"WHEN {fy} THEN {r}" for fy, r in rates.items())
    expected = scalar(db, f"""
        SELECT sum(il.amount * CASE WHEN i.currency = 'CAD' THEN CASE f.fiscal_year {case} END ELSE 1 END)
        FROM invoice_line il
        JOIN invoice i USING (invoice_id)
        JOIN fiscal_calendar f ON f.cal_date = i.invoice_date
        JOIN customer_account a ON a.account_id = i.account_id
        JOIN customer c ON c.customer_id = a.customer_id
        WHERE il.charge_type IN ('RNT', 'DLV') AND i.del_flg = 'N' AND i.branch_id <> 900
          AND NOT EXISTS (SELECT 1 FROM invoice nxt WHERE nxt.ref_invoice_id = i.invoice_id AND nxt.doc_type = '02')
          AND c.segment_cd <> 'INT' AND a.account_number NOT LIKE 'ZZ%'""")
    m1 = next(m for m in metrics["metrics"] if m["name"] == "rental_revenue")
    assert db.execute(_metric_sql(m1, kmap)).rows[0][0] == pytest.approx(expected, rel=1e-9)
    # Ignoring the rules gives a materially different number.
    naive = scalar(db, "SELECT sum(amount) FROM invoice_line")
    assert abs(naive - expected) / expected > 0.2


def test_m4_states_its_13_period_window_in_the_yaml_and_the_wiki(metrics, out, kmap):
    m4 = next(m for m in metrics["metrics"] if m["name"] == "active_customers")
    window = "the fiscal period containing the as-of date and the 12 periods before it"
    assert window in " ".join(m4["description"].split())
    assert window in _source_texts(out, kmap)["finance_wiki"]


# ---- Governed and conflicting metric tables (#17). Governed status is marked as a real company would:
# ---- a `certified` catalog tag on the governed table. The conflicting marts are unmarked.

GOVERNED = {"M1", "M2", "M3", "M4"}


@pytest.fixture(scope="session")
def catalog(out) -> dict:
    return json.loads((out / "catalog.json").read_text())


def _governed_tables(kmap: dict) -> set:
    """Every metric's governed table. M3 has none since #3."""
    assert kmap["metrics"]["M3"]["governed_table"] is None and kmap["metrics"]["M3"]["governed_table_note"]
    return {kmap["metrics"][m]["governed_table"] for m in GOVERNED} - {None}


def test_certified_tag_marks_exactly_the_governed_tables(catalog, kmap):
    governed = _governed_tables(kmap)
    certified = {t for t, e in catalog["tables"].items() if "certified" in e.get("tags", [])}
    assert certified == governed
    conflicting = {c["table"] for m in GOVERNED for c in kmap["metrics"][m]["conflicting_tables"]}
    # The spec's conflicting definitions, each in its own table, none certified.
    assert {"fin_rev_daily", "fleet_kpi_v2"} <= conflicting
    assert all(m in kmap["metrics"] and kmap["metrics"][m]["conflicting_tables"] for m in GOVERNED)
    assert not conflicting & certified
    assert conflicting <= set(catalog["tables"])


def _governed(metrics: dict, name: str, kmap: dict, **params) -> float:
    m = next(m for m in metrics["metrics"] if m["name"] == name)
    sql = m["meta"]["sql"]
    for k, v in params.items():
        sql = sql.replace("{{ " + k + " }}", v)
    return _metric_sql({**m, "meta": {**m["meta"], "sql": sql}}, kmap)


def test_certified_revenue_table_sums_to_governed_m1(metrics, kmap, raw, db):
    t = kmap["metrics"]["M1"]["governed_table"]
    governed = scalar(raw, _governed(metrics, "rental_revenue", kmap))
    assert scalar(raw, f"SELECT sum(rental_revenue_usd) FROM {t}") == pytest.approx(governed, rel=1e-9)
    # One fiscal period at a time too.
    jun = scalar(raw, _governed(metrics, "rental_revenue", kmap, period_start="2025-05-05", period_end="2025-06-01"))
    assert scalar(raw, f"SELECT sum(rental_revenue_usd) FROM {t} WHERE inv_dt BETWEEN DATE '2025-05-05' "
                       f"AND DATE '2025-06-01'") == pytest.approx(jun, rel=1e-9)


def test_fin_rev_daily_includes_the_damage_waiver(kmap, raw, db):
    t = kmap["metrics"]["M1"]["governed_table"]
    certified = scalar(raw, f"SELECT sum(rental_revenue_usd) FROM {t}")
    with_dw = scalar(raw, "SELECT sum(rev_usd) FROM fin_rev_daily")
    # The difference is the damage waiver: 12% of the rental charge on waivered lines, so a few percent.
    assert 1.02 < with_dw / certified < 1.12


def test_certified_utilization_table_matches_governed_m2(metrics, kmap, raw):
    t = kmap["metrics"]["M2"]["governed_table"]
    # FY2025 P4 runs 2025-05-05 to 2025-06-01.
    period = dict(period_start="2025-05-05", period_end="2025-06-01")
    m2 = scalar(raw, _governed(metrics, "time_utilization", kmap, **period))
    row = raw.execute(f"SELECT time_util FROM {t} WHERE fsc_yr = 2025 AND fsc_per = 4").rows
    assert row == [[pytest.approx(m2, rel=1e-9)]]


def test_no_table_publishes_dollar_utilization_or_its_inputs(raw, kmap):
    """M3's rework (#3): the utilization table published dollar_util with its revenue and OEC-days, and
    revenue * 364 / oec_days gave the formula away. M3 is now only in the metrics YAML and the finance wiki."""
    t = kmap["metrics"]["M2"]["governed_table"]
    assert set(raw.schema()[t]) == {"fsc_yr", "fsc_per", "per_strt_dt", "per_end_dt", "on_rent_days",
                                    "avail_days", "time_util"}
    # Outside the asset table and its copies, the only OEC or dollar-utilization column anywhere is the
    # conflicting v2 mart's, which uses book value and 365 days.
    suspects = {(table, col) for table, cols in raw.schema().items() for col in cols
                if re.search(r"oec|dollar|dlr", col) and not table.startswith(("ast_mstr", "stg_ast_mstr"))}
    assert suspects == {("fleet_kpi_v2", "dlr_util")}


def _fiscal_periods(raw, fy: int) -> list[tuple]:
    return raw.execute(f"SELECT fsc_per, CAST(min(cal_dt) AS VARCHAR), CAST(max(cal_dt) AS VARCHAR) "
                       f"FROM fsc_cal_dt WHERE fsc_yr = {fy} GROUP BY 1 ORDER BY 1").rows


def test_fleet_dashboard_and_kpi_v2_disagree_with_the_governed_utilization(metrics, kmap, raw):
    t = kmap["metrics"]["M2"]["governed_table"]
    rows = raw.execute(f"""
        SELECT c.fsc_per, c.time_util, d.time_util, k.dlr_util
        FROM {t} c JOIN fleet_dash_util_vw d USING (fsc_yr, fsc_per) JOIN fleet_kpi_v2 k USING (fsc_yr, fsc_per)
        WHERE c.fsc_yr = 2025 ORDER BY 1""").rows
    assert len(rows) == 12
    # Owned days are a bigger denominator and call-off comes before return, so the dashboard reads low.
    assert all(dash < cert for _, cert, dash, _ in rows)
    # Book value is below OEC, so dollar utilization on book value reads high.
    governed = {p: scalar(raw, _governed(metrics, "dollar_utilization", kmap, period_start=s, period_end=e))
                for p, s, e in _fiscal_periods(raw, 2025)}
    assert all(v2 > governed[p] for p, _, _, v2 in rows)


def test_house_dollar_utilization_matches_governed_m3(metrics, kmap, raw):
    """No table publishes M3 now, so the persona generator's house SQL computes it; it must agree."""
    from context_evals.synthetic.persona_queries import _DOLLAR_UTIL

    house = dict(raw.execute(physical_sql(
        f"WITH {_DOLLAR_UTIL} SELECT fiscal_period, dollar_util FROM dollar WHERE fiscal_year = 2025")).rows)
    for p, s, e in _fiscal_periods(raw, 2025):
        governed = scalar(raw, _governed(metrics, "dollar_utilization", kmap, period_start=s, period_end=e))
        assert house[p] == pytest.approx(governed, rel=1e-9), p


def test_certified_active_customers_match_governed_m4_and_the_sales_mart_counts_more(metrics, kmap, raw):
    t = kmap["metrics"]["M4"]["governed_table"]
    governed = scalar(raw, _governed(metrics, "active_customers", kmap))
    assert scalar(raw, f"SELECT active_customers FROM {t} WHERE as_of = DATE '2026-12-31'") == governed
    # Child accounts counted separately: more than the parent-level count.
    sales = scalar(raw, "SELECT actv_cust_cnt FROM sls_cust_actv_mart WHERE as_of_dt = DATE '2026-12-31'")
    assert sales > governed


# ---- Growth to 200+ tables: about 60 distractors of the core, about 130 adjacent-domain tables.

def test_warehouse_grows_past_200_tables_and_the_knowledge_map_gives_each_a_role(raw, kmap, names):
    tables = set(raw.schema())
    assert len(tables) >= 200
    roles = kmap["tables"]
    assert set(roles) == tables
    by_role: dict[str, set] = {}
    for t, r in roles.items():
        by_role.setdefault(r["role"], set()).add(t)
    assert by_role["core"] == set(names["tables"].values())
    assert by_role["governed"] == _governed_tables(kmap)
    distractors = by_role["distractor"] | by_role["conflicting"]
    assert 50 <= len(distractors) <= 70
    assert 120 <= len(by_role["adjacent"]) <= 140
    # Each distractor of a core table says which one it copies.
    for t in by_role["distractor"]:
        assert roles[t]["of"] in names["tables"].values() and roles[t]["kind"]
    # The spec's own examples of versions, backups and staging copies.
    kinds = {roles[t]["kind"] for t in by_role["distractor"]}
    assert {"version", "backup", "staging"} <= kinds
    assert {"ord_hdr_v2", "stg_ord_hdr"} <= by_role["distractor"]
    assert any(t.startswith("ord_hdr_bkp_") for t in by_role["distractor"])
    adjacent_domains = {roles[t]["domain"] for t in by_role["adjacent"]}
    assert {"hr", "marketing", "procurement", "it_tickets"} <= adjacent_domains


def test_distractor_copies_differ_from_the_core_table_they_copy(raw, kmap):
    copies = [t for t, r in kmap["tables"].items() if r["role"] == "distractor"]
    differ = 0
    for t in copies:
        of = kmap["tables"][t]["of"]
        n_copy, n_core = scalar(raw, f"SELECT count(*) FROM {t}"), scalar(raw, f"SELECT count(*) FROM {of}")
        differ += n_copy != n_core or raw.schema()[t] != raw.schema()[of]
        assert n_copy > 0, t
    # A copy identical to its source would be harmless; nearly all of them are traps.
    assert differ >= 0.8 * len(copies)


def test_adjacent_and_distractor_tables_are_thinly_commented(catalog, kmap):
    def described(t):
        e = catalog["tables"][t]
        return bool(e["description"]), sum(1 for c in e["columns"].values() if c["description"]) / len(e["columns"])

    adjacent = [t for t, r in kmap["tables"].items() if r["role"] == "adjacent"]
    assert sum(1 for t in adjacent if not described(t)[0]) >= 0.4 * len(adjacent)
    assert sum(described(t)[1] for t in adjacent) / len(adjacent) < 0.25
    copies = [t for t, r in kmap["tables"].items() if r["role"] == "distractor"]
    assert all(described(t)[1] == 0 for t in copies)


def test_adjacent_tables_have_data(raw, kmap):
    for t, r in kmap["tables"].items():
        if r["role"] == "adjacent":
            assert scalar(raw, f"SELECT count(*) FROM {t}") > 0, t


def test_utilization_is_in_a_plausible_band(tmp_path):
    """M2 about 65-70% and M3 about 55-60% a year. Small pools turn away more demand, so this runs at
    3x the test scale, and the bands are loose."""
    import yaml

    d = tmp_path / "util"
    generate(d, seed=SEED, scale=SCALE * 3)
    db = DuckDbEngine(d / "tallgrass.duckdb")
    kmap = json.loads((d / "hidden" / "knowledge_map.json").read_text())
    by_name = {m["name"]: m for m in yaml.safe_load((d / "metrics" / "metrics.yaml").read_text())["metrics"]}
    m2 = db.execute(_metric_sql(by_name["time_utilization"], kmap)).rows[0][0]
    m3 = db.execute(_metric_sql(by_name["dollar_utilization"], kmap)).rows[0][0]
    assert 0.60 < m2 < 0.75
    assert 0.48 < m3 < 0.65


def test_cli_writes_output_the_harness_can_use_as_its_sql_engine(tmp_path, monkeypatch, capsys, no_aws):
    from context_evals.backends import make_backends
    from context_evals.synthetic.cli import main

    monkeypatch.chdir(tmp_path)
    main(["--seed", "3", "--scale", "0.005"])
    out = tmp_path / "results" / "synthetic" / "tallgrass-seed3-scale0.005"
    assert "inv_ln" in capsys.readouterr().out
    # The same flag the harness commands take: --sql duckdb:<path>.
    engine = make_backends(f"duckdb:{out / 'tallgrass.duckdb'}", None).require_sql()
    manifest = json.loads((out / "manifest.json").read_text())
    assert set(engine.schema()) == set(manifest["row_counts"])
    assert {"ord_hdr", "inv_ln"} <= set(engine.schema())
    assert manifest["seed"] == 3

    main(["--seed", "3", "--scale", "0.005", "--out", str(tmp_path / "elsewhere")])
    assert (tmp_path / "elsewhere" / "tables" / "inv_ln.parquet").exists()


def test_the_knowledge_map_says_which_arm_reads_every_source_and_keeps_the_metrics_yaml_from_arm_d():
    from context_evals.synthetic.knowledge import knowledge_map

    km = knowledge_map()
    used = {s["source"] for entry in [*km["rules"].values(), *km["metrics"].values()] for s in entry["sources"]}
    assert used <= set(km["sources"])
    assert "kb" not in km["sources"]["metrics_yaml"]["arms"]
    assert km["sources"]["catalog"]["arms"] == ["catalog"]
    assert all(km["sources"][k]["arms"] == ["docs", "kb"] for k in used - {"catalog", "metrics_yaml"})


def test_every_catalog_column_type_has_an_athena_type(out):
    """The infra loader maps catalog types to Athena/Iceberg types; DuckDB's HUGEINT (from SUM over integers)
    has none, and a full-scale load failed on it. Keep this list in step with infra's `load._ATHENA_TYPES`."""
    allowed = {"INTEGER", "BIGINT", "SMALLINT", "VARCHAR", "DATE", "TIMESTAMP", "BOOLEAN", "DOUBLE"}
    catalog = json.loads((out / "catalog.json").read_text())
    tables = catalog["tables"] if "tables" in catalog else catalog
    bad = sorted((t, c, v["type"]) for t, e in tables.items() for c, v in e["columns"].items()
                 if v["type"].upper() not in allowed and not re.match(r"^DECIMAL\(\d+,\s*\d+\)$", v["type"].upper()))
    assert bad == []
