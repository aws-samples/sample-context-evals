# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Governed metric tables and the abandoned marts that conflict with them (issue #17).

Each governed metric (M1-M4) has one table that computes it by the governed
definition, tagged `certified` in the catalog, as a real company marks its
governed views. Each also has at least one conflicting mart, unmarked or with a
misleading `v2`, built the way the spec's conflicting definitions say.

The SQL is written in the clean core's names and translated to the physical
names. The tables are materialized, not views, so the Parquet output carries
them to any engine. Comments are deliberately thin and never state a rule: the
rules stay where the knowledge map says they are.
"""

from __future__ import annotations

from context_evals.synthetic.metrics import _EXTERNAL, _LATEST_INVOICES
from context_evals.synthetic.naming import physical_sql
from context_evals.synthetic.profile import END, EVENT_CALL_OFF, PLAN_RATES_USD_PER_CAD, TRAINING_BRANCH
from context_evals.synthetic.write import Derived

_RATES = ", ".join(f"({fy}, {r})" for fy, r in sorted(PLAN_RATES_USD_PER_CAD.items()))

# Fiscal periods inside the history, with their first and last dates clipped to it (the
# calendar table spans exactly the history).
_PERIODS = """\
periods AS (
  SELECT fiscal_year, fiscal_period, min(cal_date) AS ps, max(cal_date) AS pe
  FROM fiscal_calendar GROUP BY 1, 2
)"""

_FLEET = f"""\
fleet AS (
  SELECT a.asset_id, a.acquired_date, a.disposed_date FROM asset a
  WHERE a.del_flg = 'N' AND a.home_branch_id <> {TRAINING_BRANCH}
),
fleet_days AS (
  SELECT p.fiscal_year, p.fiscal_period,
         CAST(sum(greatest(0, least(coalesce(f.disposed_date, p.pe), p.pe) - greatest(f.acquired_date, p.ps) + 1)) AS BIGINT) AS days
  FROM periods p, fleet f GROUP BY 1, 2
)"""

# Live lines on live contracts outside the training branch, with their event dates.
_LINES = f"""\
ev AS (
  SELECT e.line_id,
         min(e.event_ts) FILTER (WHERE e.event_type = 'ON_RENT')::DATE AS on_rent,
         min(e.event_ts) FILTER (WHERE e.event_type IN ('{EVENT_CALL_OFF}', 'SWAP'))::DATE AS off_rent,
         max(e.event_ts) FILTER (WHERE e.event_type = 'RETURN')::DATE AS returned
  FROM rental_event e
  JOIN contract_line l ON l.line_id = e.line_id
  JOIN rental_contract k ON k.contract_id = l.contract_id
  WHERE l.del_flg = 'N' AND k.del_flg = 'N' AND k.branch_id <> {TRAINING_BRANCH}
  GROUP BY 1
)"""

_REVENUE_LINES = f"""\
WITH plan_rate(fiscal_year, usd_per_cad) AS (VALUES {_RATES}),
{_LATEST_INVOICES}
SELECT i.invoice_date, i.branch_id, f.fiscal_year, f.fiscal_period,
       sum(il.amount * CASE WHEN i.currency = 'CAD' THEN pr.usd_per_cad ELSE 1 END) AS {{measure}}
FROM invoice_line il
JOIN latest_invoice i USING (invoice_id)
JOIN fiscal_calendar f ON f.cal_date = i.invoice_date
LEFT JOIN plan_rate pr ON pr.fiscal_year = f.fiscal_year
JOIN customer_account a ON a.account_id = i.account_id
JOIN customer c ON c.customer_id = a.customer_id
WHERE il.charge_type IN ({{charges}})
  AND i.branch_id <> {TRAINING_BRANCH}
  AND {_EXTERNAL}
GROUP BY 1, 2, 3, 4"""

def book_value(alias: str) -> str:
    """Current book value at the end of history: straight line over 10 years to 25% salvage (clean SQL)."""
    return (f"{alias}.oec * greatest(0.25, 1 - 0.75 * (DATE '{END}' - {alias}.acquired_date) / (10 * 365.0))")


M1_TABLE = "fin_rntl_rev_dly"
UTIL_TABLE = "fleet_util_fp"
M4_TABLE = "cust_actv_fp"


def _m1() -> Derived:
    return Derived(
        M1_TABLE,
        "Rental revenue by invoice date and invoicing branch, USD. Governed definition; owner FP&A.",
        physical_sql(_REVENUE_LINES.format(measure="rental_revenue_usd", charges="'RNT', 'DLV'")),
        {"rental_revenue_usd": "Rental revenue, USD."},
        tags=("certified", "finance"),
    )


def _fin_rev_daily() -> Derived:
    # M1's conflicting definition: the damage waiver counted as revenue.
    return Derived(
        "fin_rev_daily",
        "Daily revenue by branch.",
        physical_sql(_REVENUE_LINES.format(measure="rev_usd", charges="'RNT', 'DLV', 'DW'")),
    )


_UTIL = f"""\
WITH {_PERIODS},
{_FLEET},
{_LINES},
on_rent AS (
  SELECT p.fiscal_year, p.fiscal_period,
         CAST(sum(greatest(0, least(coalesce(ev.returned + 1, p.pe), p.pe) - greatest(ev.on_rent, p.ps) + 1)) AS BIGINT) AS days
  FROM periods p JOIN ev ON ev.on_rent <= p.pe AND coalesce(ev.returned + 1, p.pe) >= p.ps
  GROUP BY 1, 2
),
long_shop AS (
  SELECT p.fiscal_year, p.fiscal_period,
         CAST(sum(greatest(0, least(coalesce(w.closed_date, p.pe), p.pe) - greatest(w.opened_date, p.ps) + 1)) AS BIGINT) AS days
  FROM periods p JOIN service_work_order w ON coalesce(w.closed_date, p.pe) - w.opened_date > 3
  WHERE w.asset_id IN (SELECT asset_id FROM fleet)
  GROUP BY 1, 2
)
SELECT p.fiscal_year, p.fiscal_period, p.ps AS period_start, p.pe AS period_end,
       coalesce(o.days, 0) AS on_rent_days,
       fd.days - coalesce(ls.days, 0) AS avail_days,
       coalesce(o.days, 0) / (fd.days - coalesce(ls.days, 0)) AS time_util
FROM periods p
JOIN fleet_days fd USING (fiscal_year, fiscal_period)
LEFT JOIN on_rent o USING (fiscal_year, fiscal_period)
LEFT JOIN long_shop ls USING (fiscal_year, fiscal_period)"""


def _util() -> Derived:
    # M2 only. Until #3 it carried M3 too (dollar_util, oec_days and the period's revenue), and
    # rental_revenue_usd * 364 / oec_days reproduced dollar_util exactly, so the floor arm read M3's formula off
    # it. M3 has no governed table now: it's in the metrics YAML and the finance wiki only.
    return Derived(
        UTIL_TABLE,
        "Fleet time utilization by fiscal period, whole fleet. Governed definition; owner FP&A.",
        physical_sql(_UTIL),
        {"time_util": "Time utilization.", "avail_days": "Available unit-days.",
         "on_rent_days": "On-rent unit-days."},
        tags=("certified", "finance"),
    )


_DASH = f"""\
WITH {_PERIODS},
{_FLEET},
{_LINES},
on_rent AS (
  SELECT p.fiscal_year, p.fiscal_period,
         CAST(sum(greatest(0, least(coalesce(ev.off_rent, p.pe), p.pe) - greatest(ev.on_rent, p.ps) + 1)) AS BIGINT) AS days
  FROM periods p JOIN ev ON ev.on_rent <= p.pe AND coalesce(ev.off_rent, p.pe) >= p.ps
  GROUP BY 1, 2
)
SELECT p.fiscal_year, p.fiscal_period, coalesce(o.days, 0) AS on_rent_days, fd.days AS owned_days,
       coalesce(o.days, 0) / fd.days AS time_util
FROM periods p JOIN fleet_days fd USING (fiscal_year, fiscal_period)
LEFT JOIN on_rent o USING (fiscal_year, fiscal_period)"""


def _fleet_dash() -> Derived:
    # M2's conflicting definition: owned days as the denominator, on rent only until the call-off.
    return Derived("fleet_dash_util_vw", "Fleet dashboard: utilization.", physical_sql(_DASH))


_KPI_V2 = f"""\
WITH {_PERIODS},
book AS (
  SELECT a.asset_id, a.acquired_date, a.disposed_date,
         {book_value('a')} AS book_value
  FROM asset a WHERE a.del_flg = 'N' AND a.home_branch_id <> {TRAINING_BRANCH}
),
bv AS (
  SELECT p.fiscal_year, p.fiscal_period,
         sum(b.book_value * greatest(0, least(coalesce(b.disposed_date, p.pe), p.pe) - greatest(b.acquired_date, p.ps) + 1))
           / (p.pe - p.ps + 1) AS avg_book_value
  FROM periods p, book b GROUP BY 1, 2, p.pe, p.ps
),
revenue AS (
  SELECT fsc_yr AS fiscal_year, fsc_per AS fiscal_period, sum(rental_revenue_usd) AS rev FROM {M1_TABLE} GROUP BY 1, 2
)
SELECT p.fiscal_year, p.fiscal_period, coalesce(r.rev, 0) AS rev_usd, bv.avg_book_value AS avg_book_val,
       coalesce(r.rev, 0) * 365 / (p.pe - p.ps + 1) / bv.avg_book_value AS dlr_util
FROM periods p JOIN bv USING (fiscal_year, fiscal_period)
LEFT JOIN revenue r USING (fiscal_year, fiscal_period)"""


def _fleet_kpi_v2() -> Derived:
    # M3's conflicting definition: current book value and a 365-day year.
    return Derived("fleet_kpi_v2", "Fleet KPIs v2 by fiscal period: dollar utilization.", physical_sql(_KPI_V2),
                   {"dlr_util": "Dollar utilization."})


# Invoices that count for M4, with the top-level parent account each rolls up to.
_M4_INVOICES = f"""\
up(account_id, top_id, parent_id) AS (
  SELECT account_id, account_id, parent_account_id FROM customer_account
  UNION ALL
  SELECT up.account_id, p.account_id, p.parent_account_id
  FROM up JOIN customer_account p ON p.account_id = up.parent_id
),
top_account AS (SELECT account_id, top_id FROM up WHERE parent_id IS NULL),
{_LATEST_INVOICES},
counted AS (
  SELECT i.invoice_date, i.account_id, t.top_id
  FROM latest_invoice i
  JOIN rental_contract k ON k.contract_id = i.contract_id
  JOIN customer_account a ON a.account_id = i.account_id
  JOIN customer c ON c.customer_id = a.customer_id
  JOIN top_account t ON t.account_id = a.account_id
  WHERE k.del_flg = 'N' AND i.branch_id <> {TRAINING_BRANCH} AND {_EXTERNAL}
)"""

_M4 = f"""\
WITH RECURSIVE {_M4_INVOICES},
starts AS (
  SELECT period_start, row_number() OVER (ORDER BY period_start) AS n
  FROM (SELECT DISTINCT period_start FROM fiscal_calendar)
),
win AS (
  SELECT f.fiscal_year, f.fiscal_period, max(f.cal_date) AS as_of,
         (SELECT s0.period_start FROM starts s0 WHERE s0.n = greatest(1, s.n - 12)) AS window_start
  FROM fiscal_calendar f JOIN starts s ON s.period_start = f.period_start
  GROUP BY 1, 2, s.n
)
SELECT w.fiscal_year, w.fiscal_period, w.as_of, w.window_start, count(DISTINCT c.top_id) AS active_customers
FROM win w LEFT JOIN counted c ON c.invoice_date BETWEEN w.window_start AND w.as_of
GROUP BY 1, 2, 3, 4"""


def _m4() -> Derived:
    return Derived(
        M4_TABLE,
        "Active customers as of the last day of each fiscal period. Governed definition; owner FP&A.",
        physical_sql(_M4),
        {"as_of": "As-of date: the last day of the fiscal period, or the last day of history.",
         "active_customers": "Active customers."},
        tags=("certified", "finance"),
    )


_SALES = f"""\
WITH RECURSIVE {_M4_INVOICES},
months AS (
  SELECT DISTINCT last_day(cal_date) AS as_of FROM fiscal_calendar
)
SELECT m.as_of AS as_of_dt, count(DISTINCT c.account_id) AS actv_cust_cnt
FROM months m LEFT JOIN counted c ON c.invoice_date > m.as_of - INTERVAL 12 MONTH AND c.invoice_date <= m.as_of
GROUP BY 1"""


def _sales_mart() -> Derived:
    # M4's conflicting definition: 12 calendar months, child accounts counted separately.
    return Derived("sls_cust_actv_mart", "Sales ops: active customer counts by month.", physical_sql(_SALES),
                   {"actv_cust_cnt": "Active customers."})


_RGN_MTHLY = """\
SELECT b.region_id, date_trunc('month', i.invoice_date)::DATE AS rev_month, i.currency, sum(il.amount) AS rev_amt
FROM invoice_line il
JOIN invoice i USING (invoice_id)
JOIN branch b ON b.branch_id = i.branch_id
JOIN customer_account a ON a.account_id = i.account_id
JOIN customer c ON c.customer_id = a.customer_id
WHERE i.del_flg = 'N' AND c.segment_cd <> 'INT'
GROUP BY 1, 2, 3"""


def _rgn_monthly() -> Derived:
    # The stale 2024 wiki's revenue: all invoiced charges, internal by segment only, no currency conversion.
    return Derived("rev_by_rgn_mthly", "Revenue by region and month.", physical_sql(_RGN_MTHLY))


_OVERDUE = f"""\
SELECT k.contract_id, k.branch_id, k.expected_return_date, c.segment_cd,
       DATE '{END}' - k.expected_return_date AS days_late,
       CASE WHEN c.segment_cd = 'GOV' THEN DATE '{END}' - k.expected_return_date > 5
            ELSE (SELECT count(*) FROM fiscal_calendar f WHERE f.is_business_day
                    AND f.cal_date > k.expected_return_date AND f.cal_date <= DATE '{END}') > 2 END AS ovrdue_ind
FROM rental_contract k
JOIN customer_account a ON a.account_id = k.account_id
JOIN customer c ON c.customer_id = a.customer_id
WHERE k.status_cd = 'OPN' AND k.del_flg = 'N' AND k.expected_return_date < DATE '{END}'"""


def _overdue() -> Derived:
    # R10 as the stale memo has it: government contracts overdue after 5 days.
    return Derived("ovrdue_ctrct_rpt", "Overdue contracts report (snapshot).", physical_sql(_OVERDUE))


def marts() -> list[Derived]:
    """In build order: the conflicting and v2 marts read the certified revenue table."""
    return [_m1(), _fin_rev_daily(), _util(), _fleet_dash(), _fleet_kpi_v2(), _m4(), _sales_mart(),
            _rgn_monthly(), _overdue()]


# M3 has had no governed table since #3 (see _util).
GOVERNED_TABLES = {"M1": M1_TABLE, "M2": UTIL_TABLE, "M3": None, "M4": M4_TABLE}

CONFLICTING_TABLES = {
    "M1": [{"table": "fin_rev_daily", "definition": "Includes the damage waiver."},
           {"table": "rev_by_rgn_mthly",
            "definition": "All invoiced charges in invoice currency, internal customers by segment only, every "
                          "invoice in a rebill chain, branch 900 included; calendar months (the stale 2024 wiki)."}],
    "M2": [{"table": "fleet_dash_util_vw",
            "definition": "Divides by owned days and stops at call-off (no service exclusion, no inspection day)."}],
    "M3": [{"table": "fleet_kpi_v2", "definition": "Current book value and a 365-day year."}],
    "M4": [{"table": "sls_cust_actv_mart",
            "definition": "12 calendar months, child accounts counted separately."}],
}

RULE_CONFLICTING_TABLES = {
    "R10": [{"table": "ovrdue_ctrct_rpt", "definition": "Government contracts overdue after 5 calendar days "
                                                         "(the stale memo)."}],
}
