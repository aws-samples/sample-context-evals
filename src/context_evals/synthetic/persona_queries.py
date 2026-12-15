# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""What each persona asks: query templates in the clean core's names, and how they'd phrase the ask.

Every template belongs to one persona. A template has structural options (what
to group by, which measure, a list or a count, the clock or a typed date); each
combination is one query shape, so one query fingerprint, and the literals a
run fills in (dates, branch numbers, fiscal years) don't change it. `sql` is
written in clean names; the generator translates it with `naming.physical_sql`.

Experienced personas write their queries the way the company's analysts do:
they drop soft-deleted rows, leave out the training branch and internal
customers, count only the latest invoice in a chain, credit transferred units' revenue
the way branch scorecards do, cap damage liability under the waiver, and use
the certified metric tables for governed metrics. That is house knowledge an
analyst carries, written here as code; nothing is read from the catalog, the
documents, the metrics YAML or the knowledge map. The new-hire analyst
sometimes writes the naive version of a query, and sometimes asks for things
the warehouse doesn't hold.

The asks (ticket and chat phrasing) are plain business language: goals,
vocabulary and metric names, never how a metric or rule is computed.
"""

from __future__ import annotations

import datetime as dt
import itertools
from dataclasses import dataclass, field
from random import Random
from typing import Callable

from context_evals.synthetic import profile

# House knowledge, as the company's experienced analysts apply it.
_TRAINING = 900
_LIVE_K = f"k.del_flg = 'N' AND k.branch_id <> {_TRAINING}"
_EXTERNAL = "c.segment_cd <> 'INT' AND a.account_number NOT LIKE 'ZZ%'"
_LATEST_INVOICE = f"""\
latest_invoice AS (
  SELECT i.* FROM invoice i
  WHERE i.del_flg = 'N'
    AND NOT EXISTS (SELECT 1 FROM invoice r
                    WHERE r.ref_invoice_id = i.invoice_id AND r.doc_type = '{profile.DOC_REBILL}')
)"""
_CREDIT_NOTE = profile.DOC_CREDIT_NOTE  # a credit note isn't an invoice; it reduces the one it credits
# A supplementary invoice (doc type 03) is an invoice in its own right: its own due date, its own payments, and it
# replaces nothing, so the latest-invoice filter keeps it and the house SQL counts it like any invoice.
_RENTAL_CHARGES = "il.charge_type IN ('RNT', 'DLV')"
_COMPLETED = "k.status_cd = 'CMP'"
_CANCELLED = "k.status_cd = 'CNL'"
_SCORECARD_CREDIT_FROM = "2025-03-01"

_LINE_EVENTS = f"""\
ev AS (
  SELECT line_id,
         CAST(min(event_ts) FILTER (WHERE event_type = 'ON_RENT') AS DATE) AS on_rent,
         CAST(min(event_ts) FILTER (WHERE event_type IN ('{profile.EVENT_CALL_OFF}', 'SWAP')) AS DATE) AS off_rent,
         CAST(max(event_ts) FILTER (WHERE event_type = 'RETURN') AS DATE) AS returned
  FROM rental_event GROUP BY line_id
)"""

# M3 by fiscal period, whole fleet: the certified revenue table's revenue annualized on the 364-day fiscal year,
# over OEC-days (period-average OEC, units in the fleet part of the period counted pro rata). No table publishes
# it since #3, so the house SQL computes it from the core.
_DOLLAR_UTIL = f"""\
fp AS (
  SELECT fiscal_year, fiscal_period, min(cal_date) AS ps, max(cal_date) AS pe FROM fiscal_calendar GROUP BY 1, 2
),
fleet_oec AS (
  SELECT fp.fiscal_year, fp.fiscal_period,
         CAST(sum(s.oec * greatest(0, date_diff('day', greatest(s.acquired_date, fp.ps),
                                                least(coalesce(s.disposed_date, fp.pe), fp.pe)) + 1)) AS DOUBLE)
           AS oec_days
  FROM fp, asset s WHERE s.del_flg = 'N' AND s.home_branch_id <> {_TRAINING} GROUP BY 1, 2
),
fp_rev AS (
  SELECT fiscal_year, fiscal_period, CAST(sum(rental_revenue_usd) AS DOUBLE) AS rev
  FROM fin_rntl_rev_dly GROUP BY 1, 2
),
dollar AS (
  SELECT o.fiscal_year, o.fiscal_period, coalesce(r.rev, 0) AS rev, o.oec_days,
         coalesce(r.rev, 0) * 364 / o.oec_days AS dollar_util
  FROM fleet_oec o LEFT JOIN fp_rev r ON r.fiscal_year = o.fiscal_year AND r.fiscal_period = o.fiscal_period
)"""


def _overdue_test(o: str, asof: str) -> str:
    return (f"CASE WHEN {o}.segment_cd = 'GOV' THEN date_diff('day', {o}.expected_return_date, {asof}) > 10 "
            f"ELSE (SELECT count(*) FROM fiscal_calendar f WHERE f.is_business_day "
            f"AND f.cal_date > {o}.expected_return_date AND f.cal_date <= {asof}) > 2 END")


# ---------------------------------------------------------------- literals

BRANCHES = [b for b in profile.branches() if b[0] != _TRAINING]  # the branches anyone would name
BRANCH = {b[0]: b for b in BRANCHES}
REGIONS = {r: name for r, name, _ in profile.REGIONS}
CLASSES = {c[0]: c for c in profile.EQUIPMENT_CLASSES}
CATEGORIES = sorted({c[2] for c in profile.EQUIPMENT_CLASSES})


def _periods() -> dict[tuple[int, int], tuple[dt.date, dt.date]]:
    out: dict[tuple[int, int], list[dt.date]] = {}
    for d, fy, _q, p, *_ in profile.fiscal_calendar():
        out.setdefault((fy, p), []).append(d)
    return {k: (min(v), max(v)) for k, v in out.items()}


PERIODS = _periods()
FISCAL_YEARS = sorted({fy for fy, _ in PERIODS if profile.fiscal_year_start(fy) >= profile.START})


def date_lit(d: dt.date) -> str:
    return f"DATE '{d.isoformat()}'"


def nice_date(d: dt.date) -> str:
    return f"{d:%B} {d.day}, {d.year}"


@dataclass
class Ctx:
    """What a run's literals are drawn from: the run's date and the asker's own branch or region."""

    rng: Random
    when: dt.date
    branch: int | None = None
    region: int | None = None

    def recent_date(self) -> dt.date:
        return self.when - dt.timedelta(days=self.rng.randint(1, 120))

    def period(self) -> tuple[int, int]:
        """A fiscal period that had ended by the run date, usually a recent one."""
        done = [k for k, (_, e) in PERIODS.items() if e < self.when]
        back = min(len(done) - 1, int(self.rng.expovariate(0.35)))
        return sorted(done)[-1 - back]

    def fiscal_year(self, complete: bool = False) -> int:
        """A fiscal year that had started (or, with complete, ended) by the run date; usually the latest."""
        years = [fy for fy in FISCAL_YEARS
                 if (profile.fiscal_year_start(fy + 1) <= self.when if complete
                     else profile.fiscal_year_start(fy) <= self.when)]
        return years[-1] if self.rng.random() < 0.7 or len(years) == 1 else self.rng.choice(years[:-1])

    def date_range(self) -> tuple[dt.date, dt.date]:
        days = self.rng.choice([7, 14, 28, 30, 31, 90])
        end = self.when - dt.timedelta(days=self.rng.randint(1, 60))
        return end - dt.timedelta(days=days - 1), end

    def region_of_choice(self) -> int:
        return self.region or self.rng.choice(sorted(REGIONS))


def _fy_bounds(fy: int) -> tuple[dt.date, dt.date]:
    return profile.fiscal_year_start(fy), profile.fiscal_year_start(fy + 1) - dt.timedelta(days=1)


def _asof(v: dict, L: dict) -> str:
    return "CURRENT_DATE" if v.get("asof") == "today" else date_lit(L["d"])


def _asof_words(v: dict, L: dict) -> str:
    return "right now" if v.get("asof") == "today" else f"as of {nice_date(L['d'])}"


# ---------------------------------------------------------------- templates


@dataclass(frozen=True)
class Template:
    key: str
    persona: str
    options: dict[str, list[str]]
    literals: Callable[[Ctx], dict]
    sql: Callable[[dict, dict], str]
    asks: Callable[[dict, dict], list[str]]
    subject: str = ""
    naive: bool = False  # the naive version of a query an experienced analyst writes differently
    fails: bool = False  # asks for something the warehouse doesn't hold, so the query errors
    tags: tuple[str, ...] = field(default=())
    exclude: Callable[[dict], bool] = lambda v: False  # option combinations that make no sense

    def variants(self) -> list[dict]:
        keys = sorted(self.options)
        combos = [dict(zip(keys, combo)) for combo in itertools.product(*(self.options[k] for k in keys))]
        return [v for v in combos if not self.exclude(v)]


TEMPLATES: list[Template] = []

# Two narrowing options many templates take: one region's branches (`scope`) and one customer type (`seg`).
SCOPE = {"scope": ["all", "region"]}
SEG = {"seg": ["all", "one"]}
_SEGMENTS = {"CON": "contractor", "IND": "industrial", "GOV": "government", "HOM": "homeowner"}


def scope(v: dict, L: dict, branch_col: str) -> str:
    """` AND <branch_col> is in the chosen region`, when the variant narrows to one region."""
    if v.get("scope") != "region":
        return ""
    return f" AND {branch_col} IN (SELECT branch_id FROM branch WHERE region_id = {L['scope_rg']})"


def seg(v: dict, L: dict, account_col: str) -> str:
    """` AND <account_col> belongs to the chosen customer type`, when the variant narrows to one."""
    if v.get("seg") != "one":
        return ""
    return (f" AND {account_col} IN (SELECT a2.account_id FROM customer_account a2 JOIN customer c2 "
            f"ON c2.customer_id = a2.customer_id WHERE c2.segment_cd = '{L['seg_cd']}')")


def template(**kw):
    def deco(fn):
        literals, asks = kw.pop("literals"), kw.pop("asks")

        def lits(c: Ctx) -> dict:
            L = literals(c)
            if "scope" in kw["options"]:
                L["scope_rg"] = c.region_of_choice()
            if "seg" in kw["options"]:
                L["seg_cd"] = c.rng.choice(sorted(_SEGMENTS))
            return L

        def narrowed_asks(v: dict, L: dict) -> list[str]:
            tail = ""
            if v.get("scope") == "region":
                tail += f" Just the {REGIONS[L['scope_rg']]} region."
            if v.get("seg") == "one":
                tail += f" Only {_SEGMENTS[L['seg_cd']]} customers."
            return [a + tail for a in asks(v, L)]

        TEMPLATES.append(Template(sql=fn, literals=lits, asks=narrowed_asks, **kw))
        return fn
    return deco


def _branch_lits(c: Ctx) -> dict:
    b = c.branch or c.rng.choice(BRANCHES)[0]
    return {"b": b, "branch_name": BRANCH[b][1], "d": c.recent_date()}


# ---- branch manager: lookups at their own branch


@template(key="bm_on_rent", persona="branch_manager",
          options={"shape": ["count", "by_category", "by_class", "list"], "asof": ["today", "date"], **SEG},
          literals=_branch_lits, subject="Units on rent",
          asks=lambda v, L: [
              {"count": f"How many units do we have out on rent at {L['branch_name']} {_asof_words(v, L)}?",
               "by_category": f"Units on rent at {L['branch_name']} {_asof_words(v, L)}, by equipment category?",
               "by_class": f"Can I get a count of what's on rent at {L['branch_name']} {_asof_words(v, L)} "
                           "by equipment class?",
               "list": f"Need the list of units on rent at {L['branch_name']} {_asof_words(v, L)} with the "
                       "customer and when each went out."}[v["shape"]]])
def _bm_on_rent(v, L):
    asof = _asof(v, L)
    select, tail, cust = {
        "count": ("count(*) AS units_on_rent", "", ""),
        "by_category": ("q.category, count(*) AS units", "GROUP BY q.category ORDER BY units DESC", ""),
        "by_class": ("q.class_name, count(*) AS units", "GROUP BY q.class_name ORDER BY units DESC", ""),
        "list": ("k.contract_no, c.customer_name, q.class_name, ev.on_rent",
                 "ORDER BY ev.on_rent, k.contract_no, q.class_name", "yes"),
    }[v["shape"]]
    joins = ("JOIN customer_account a ON a.account_id = k.account_id\n"
             "JOIN customer c ON c.customer_id = a.customer_id\n") if cust else ""
    return f"""WITH {_LINE_EVENTS}
SELECT {select}
FROM ev
JOIN contract_line l ON l.line_id = ev.line_id
JOIN rental_contract k ON k.contract_id = l.contract_id
JOIN equipment_class q ON q.class_id = l.class_id
{joins}WHERE k.branch_id = {L['b']} AND k.del_flg = 'N' AND l.del_flg = 'N'{seg(v, L, 'k.account_id')}
  AND ev.on_rent <= {asof} AND (ev.off_rent IS NULL OR ev.off_rent > {asof})
{tail}"""


@template(key="bm_overdue", persona="branch_manager",
          options={"shape": ["count", "list", "by_segment"], "asof": ["today", "date"], **SEG},
          literals=_branch_lits, subject="Overdue contracts",
          asks=lambda v, L: [
              {"count": f"How many overdue contracts does {L['branch_name']} have {_asof_words(v, L)}?",
               "list": f"Pull the overdue list for {L['branch_name']} {_asof_words(v, L)} so I can start "
                       "calling customers.",
               "by_segment": f"Overdue contracts at {L['branch_name']} {_asof_words(v, L)}, split by "
                             "customer type?"}[v["shape"]]])
def _bm_overdue(v, L):
    asof = _asof(v, L)
    select, tail = {
        "count": ("count(*) AS overdue_contracts", ""),
        "list": ("contract_no, customer_name, expected_return_date", "ORDER BY expected_return_date, contract_no"),
        "by_segment": ("segment_cd, count(*) AS overdue_contracts", "GROUP BY segment_cd ORDER BY segment_cd"),
    }[v["shape"]]
    return f"""WITH {_LINE_EVENTS},
still_out AS (
  SELECT DISTINCT k.contract_id, k.contract_no, k.expected_return_date, c.customer_name, c.segment_cd
  FROM ev
  JOIN contract_line l ON l.line_id = ev.line_id
  JOIN rental_contract k ON k.contract_id = l.contract_id
  JOIN customer_account a ON a.account_id = k.account_id
  JOIN customer c ON c.customer_id = a.customer_id
  WHERE k.branch_id = {L['b']} AND k.del_flg = 'N' AND l.del_flg = 'N'{seg(v, L, 'k.account_id')}
    AND ev.on_rent <= {asof} AND (ev.off_rent IS NULL OR ev.off_rent > {asof})
    AND k.expected_return_date < {asof}
)
SELECT {select}
FROM still_out o
WHERE {_overdue_test('o', asof)}
{tail}"""


def _bm_range_lits(c: Ctx) -> dict:
    L = _branch_lits(c)
    L["start"], L["end"] = c.date_range()
    return L


@template(key="bm_contracts_written", persona="branch_manager",
          options={"shape": ["count", "by_week", "by_rep", "by_segment"], **SEG},
          literals=_bm_range_lits, subject="Contracts written",
          asks=lambda v, L: [
              f"How many contracts did {L['branch_name']} write between {nice_date(L['start'])} and "
              f"{nice_date(L['end'])}" + {"count": "?", "by_week": ", week by week?",
                                          "by_rep": ", by sales rep?", "by_segment": ", by customer type?"}[v["shape"]]])
def _bm_contracts_written(v, L):
    select, joins, tail = {
        "count": ("count(*) AS contracts", "", ""),
        "by_week": ("date_trunc('week', k.opened_date) AS week, count(*) AS contracts", "",
                    "GROUP BY 1 ORDER BY 1"),
        "by_rep": ("coalesce(s.rep_name, 'Walk-in') AS rep, count(*) AS contracts",
                   "LEFT JOIN sales_rep s ON s.sales_rep_id = k.sales_rep_id\n", "GROUP BY 1 ORDER BY 2 DESC, 1"),
        "by_segment": ("c.segment_cd, count(*) AS contracts",
                       "JOIN customer_account a ON a.account_id = k.account_id\n"
                       "JOIN customer c ON c.customer_id = a.customer_id\n", "GROUP BY 1 ORDER BY 1"),
    }[v["shape"]]
    return f"""SELECT {select}
FROM rental_contract k
{joins}WHERE k.branch_id = {L['b']} AND k.del_flg = 'N'{seg(v, L, 'k.account_id')}
  AND k.opened_date BETWEEN {date_lit(L['start'])} AND {date_lit(L['end'])}
{tail}"""


@template(key="bm_fleet", persona="branch_manager",
          options={"shape": ["by_category", "by_class", "count", "class_list"]},
          literals=lambda c: {**_branch_lits(c), "cls": c.rng.choice(sorted(CLASSES))}, subject="Our fleet",
          asks=lambda v, L: [
              {"by_category": f"What does {L['branch_name']}'s fleet look like by category?",
               "by_class": f"How many units of each class does {L['branch_name']} own?",
               "count": f"How many units are in the {L['branch_name']} fleet?",
               "class_list": f"Serial numbers for every {CLASSES[L['cls']][1]} at {L['branch_name']}?"}[v["shape"]]])
def _bm_fleet(v, L):
    select, where, tail = {
        "by_category": ("q.category, count(*) AS units", "", "GROUP BY 1 ORDER BY 1"),
        "by_class": ("q.class_name, count(*) AS units", "", "GROUP BY 1 ORDER BY 1"),
        "count": ("count(*) AS units", "", ""),
        "class_list": ("s.serial_no, s.acquired_date", f"  AND s.class_id = {L['cls']}\n", "ORDER BY 1"),
    }[v["shape"]]
    return f"""SELECT {select}
FROM asset s
JOIN equipment_class q ON q.class_id = s.class_id
WHERE s.home_branch_id = {L['b']} AND s.del_flg = 'N' AND s.disposed_date IS NULL
{where}{tail}"""


@template(key="bm_in_shop", persona="branch_manager",
          options={"shape": ["by_type", "list"], "asof": ["today", "date"]},
          literals=_branch_lits, subject="Units in the shop",
          asks=lambda v, L: [
              {"by_type": f"How many units are in the shop at {L['branch_name']} {_asof_words(v, L)}, by "
                          "type of work?",
               "list": f"Which units are sitting in the {L['branch_name']} shop {_asof_words(v, L)}, and "
                       "since when?"}[v["shape"]]])
def _bm_in_shop(v, L):
    asof = _asof(v, L)
    select, tail = {
        "by_type": ("w.wo_type, count(*) AS work_orders", "GROUP BY 1 ORDER BY 1"),
        "list": ("s.serial_no, q.class_name, w.wo_type, w.opened_date", "ORDER BY w.opened_date, s.serial_no"),
    }[v["shape"]]
    return f"""SELECT {select}
FROM service_work_order w
JOIN asset s ON s.asset_id = w.asset_id
JOIN equipment_class q ON q.class_id = s.class_id
WHERE w.branch_id = {L['b']} AND w.opened_date <= {asof}
  AND (w.closed_date IS NULL OR w.closed_date > {asof})
{tail}"""


@template(key="bm_pickups", persona="branch_manager",
          options={"shape": ["count", "list"], "asof": ["today", "date"], **SEG},
          literals=_branch_lits, subject="Pickups",
          asks=lambda v, L: [
              {"count": f"How many units have customers finished with but we haven't picked up yet at "
                        f"{L['branch_name']} {_asof_words(v, L)}?",
               "list": f"List of units waiting for pickup at {L['branch_name']} {_asof_words(v, L)}, with the "
                       "customer?"}[v["shape"]]])
def _bm_pickups(v, L):
    asof = _asof(v, L)
    select, tail = {
        "count": ("count(*) AS awaiting_pickup", ""),
        "list": ("k.contract_no, c.customer_name, k.job_site, ev.off_rent", "ORDER BY ev.off_rent, k.contract_no"),
    }[v["shape"]]
    return f"""WITH {_LINE_EVENTS}
SELECT {select}
FROM ev
JOIN contract_line l ON l.line_id = ev.line_id
JOIN rental_contract k ON k.contract_id = l.contract_id
JOIN customer_account a ON a.account_id = k.account_id
JOIN customer c ON c.customer_id = a.customer_id
WHERE k.branch_id = {L['b']} AND k.del_flg = 'N' AND l.del_flg = 'N'{seg(v, L, 'k.account_id')}
  AND ev.off_rent <= {asof} AND (ev.returned IS NULL OR ev.returned > {asof})
{tail}"""


def _bm_fy_lits(c: Ctx) -> dict:
    return {**_branch_lits(c), "fy": c.fiscal_year()}


@template(key="bm_top_customers", persona="branch_manager",
          options={"by": ["contracts", "units", "billed"]},
          literals=_bm_fy_lits, subject="Top customers",
          asks=lambda v, L: [
              f"Who were {L['branch_name']}'s top 10 customers in FY{L['fy']} by "
              + {"contracts": "number of contracts?", "units": "units rented?", "billed": "rental revenue?"}[v["by"]]])
def _bm_top_customers(v, L):
    start, end = _fy_bounds(L["fy"])
    if v["by"] == "billed":
        return f"""WITH {_LATEST_INVOICE}
SELECT c.customer_name, i.currency, sum(il.amount) AS rental_revenue
FROM invoice_line il
JOIN latest_invoice i ON i.invoice_id = il.invoice_id
JOIN customer_account a ON a.account_id = i.account_id
JOIN customer c ON c.customer_id = a.customer_id
WHERE i.branch_id = {L['b']} AND {_RENTAL_CHARGES} AND {_EXTERNAL}
  AND i.invoice_date BETWEEN {date_lit(start)} AND {date_lit(end)}
GROUP BY 1, 2
ORDER BY rental_revenue DESC
LIMIT 10"""
    measure = "count(DISTINCT k.contract_id) AS contracts" if v["by"] == "contracts" else "count(*) AS units"
    line_join = "" if v["by"] == "contracts" else "JOIN contract_line l ON l.contract_id = k.contract_id AND l.del_flg = 'N'\n"
    order = "contracts" if v["by"] == "contracts" else "units"
    return f"""SELECT c.customer_name, {measure}
FROM rental_contract k
{line_join}JOIN customer_account a ON a.account_id = k.account_id
JOIN customer c ON c.customer_id = a.customer_id
WHERE k.branch_id = {L['b']} AND k.del_flg = 'N' AND {_EXTERNAL}
  AND k.opened_date BETWEEN {date_lit(start)} AND {date_lit(end)}
GROUP BY 1
ORDER BY {order} DESC
LIMIT 10"""


def _spanning_year(c: Ctx) -> dict:
    """A window across the middle of calendar 2025."""
    start = dt.date(2025, c.rng.choice([1, 2, 3, 4]), 1)
    end = dt.date(2025, c.rng.choice([10, 11, 12]), 28)
    return {"start": start, "end": min(end, c.when - dt.timedelta(days=1))}


@template(key="bm_completed", persona="branch_manager",
          options={"shape": ["completed_by_month", "completed_total", "cancelled_by_month"]},
          literals=lambda c: {**_branch_lits(c), **_spanning_year(c)}, subject="Completed contracts",
          asks=lambda v, L: [
              {"completed_by_month": f"How many contracts did {L['branch_name']} complete each month from "
                                     f"{nice_date(L['start'])} to {nice_date(L['end'])}?",
               "completed_total": f"Total contracts completed at {L['branch_name']} between "
                                  f"{nice_date(L['start'])} and {nice_date(L['end'])}?",
               "cancelled_by_month": f"Cancelled contracts at {L['branch_name']} by month, "
                                     f"{nice_date(L['start'])} to {nice_date(L['end'])}?"}[v["shape"]]])
def _bm_completed(v, L):
    status = _CANCELLED if v["shape"] == "cancelled_by_month" else _COMPLETED
    if v["shape"] == "completed_total":
        select, tail = "count(*) AS contracts", ""
    else:
        select, tail = "date_trunc('month', k.closed_date) AS month, count(*) AS contracts", "GROUP BY 1 ORDER BY 1"
    return f"""SELECT {select}
FROM rental_contract k
WHERE k.branch_id = {L['b']} AND k.del_flg = 'N' AND {status}
  AND k.closed_date BETWEEN {date_lit(L['start'])} AND {date_lit(L['end'])}
{tail}"""


# ---- fleet planner: utilization, transfers, joins


@template(key="fp_utilization", persona="fleet_planner",
          options={"shape": ["time_by_period", "time_and_dollar_by_period", "time_by_quarter", "year_total"]},
          literals=lambda c: {"fy": c.fiscal_year()}, subject="Fleet utilization",
          asks=lambda v, L: [
              {"time_by_period": f"Time utilization by fiscal period for FY{L['fy']}?",
               "time_and_dollar_by_period": f"Time and dollar utilization for each period of FY{L['fy']}.",
               "time_by_quarter": f"What was time utilization each quarter of FY{L['fy']}?",
               "year_total": f"Overall time utilization for FY{L['fy']}?"}[v["shape"]]])
def _fp_utilization(v, L):
    if v["shape"] == "time_by_quarter":
        return f"""SELECT (fiscal_period - 1) / 3 + 1 AS fiscal_quarter, sum(on_rent_days) / sum(avail_days) AS time_util
FROM fleet_util_fp
WHERE fiscal_year = {L['fy']}
GROUP BY 1 ORDER BY 1"""
    if v["shape"] == "year_total":
        return f"""SELECT sum(on_rent_days) / sum(avail_days) AS time_util
FROM fleet_util_fp
WHERE fiscal_year = {L['fy']}"""
    if v["shape"] == "time_by_period":
        return f"""SELECT fiscal_period, time_util
FROM fleet_util_fp
WHERE fiscal_year = {L['fy']}
ORDER BY fiscal_period"""
    return f"""WITH {_DOLLAR_UTIL}
SELECT u.fiscal_period, u.time_util, d.dollar_util
FROM fleet_util_fp u
JOIN dollar d ON d.fiscal_year = u.fiscal_year AND d.fiscal_period = u.fiscal_period
WHERE u.fiscal_year = {L['fy']}
ORDER BY u.fiscal_period"""


def _fp_range_lits(c: Ctx) -> dict:
    s, e = c.date_range()
    rg = c.region_of_choice()
    return {"start": s, "end": e, "rg": rg, "region_name": REGIONS[rg]}


@template(key="fp_transfers", persona="fleet_planner",
          options={"shape": ["region_to_region", "by_class", "by_month", "into_region"], **SCOPE},
          exclude=lambda v: v["shape"] == "into_region" and v["scope"] == "region",
          literals=_fp_range_lits, subject="Transfers",
          asks=lambda v, L: [
              {"region_to_region": f"Transfers between regions from {nice_date(L['start'])} to "
                                   f"{nice_date(L['end'])}: from where to where?",
               "by_class": f"Which equipment classes did we transfer the most between {nice_date(L['start'])} "
                           f"and {nice_date(L['end'])}?",
               "by_month": f"Transfers per month, {nice_date(L['start'])} to {nice_date(L['end'])}?",
               "into_region": f"How many units moved into {L['region_name']} branches between "
                              f"{nice_date(L['start'])} and {nice_date(L['end'])}, by branch?"}[v["shape"]]])
def _fp_transfers(v, L):
    rng = (f"t.transfer_date BETWEEN {date_lit(L['start'])} AND {date_lit(L['end'])}"
           + scope(v, L, "t.to_branch_id"))
    if v["shape"] == "region_to_region":
        return f"""SELECT fr.region_id AS from_region, tr.region_id AS to_region, count(*) AS transfers
FROM asset_transfer t
JOIN branch fr ON fr.branch_id = t.from_branch_id
JOIN branch tr ON tr.branch_id = t.to_branch_id
WHERE {rng}
GROUP BY 1, 2 ORDER BY 3 DESC, 1, 2"""
    if v["shape"] == "by_class":
        return f"""SELECT q.class_name, count(*) AS transfers
FROM asset_transfer t
JOIN asset s ON s.asset_id = t.asset_id
JOIN equipment_class q ON q.class_id = s.class_id
WHERE {rng}
GROUP BY 1 ORDER BY 2 DESC, 1"""
    if v["shape"] == "by_month":
        return f"""SELECT date_trunc('month', t.transfer_date) AS month, count(*) AS transfers
FROM asset_transfer t
WHERE {rng}
GROUP BY 1 ORDER BY 1"""
    return f"""SELECT b.branch_name, count(*) AS units_received
FROM asset_transfer t
JOIN branch b ON b.branch_id = t.to_branch_id
WHERE {rng} AND b.region_id = {L['rg']}
GROUP BY 1 ORDER BY 2 DESC, 1"""


@template(key="fp_idle", persona="fleet_planner",
          options={"shape": ["by_branch", "by_class"], "asof": ["today", "date"]},
          literals=lambda c: {**_fp_range_lits(c), "d": c.recent_date()}, subject="Idle units",
          asks=lambda v, L: [
              f"Which {L['region_name']} units haven't gone out on rent in the 30 days before "
              f"{'today' if v['asof'] == 'today' else nice_date(L['d'])}? "
              + {"by_branch": "Count by branch.", "by_class": "Count by class."}[v["shape"]]])
def _fp_idle(v, L):
    asof = _asof(v, L)
    dim = "b.branch_name" if v["shape"] == "by_branch" else "q.class_name"
    return f"""SELECT {dim}, count(*) AS idle_units
FROM asset s
JOIN branch b ON b.branch_id = s.home_branch_id
JOIN equipment_class q ON q.class_id = s.class_id
WHERE b.region_id = {L['rg']} AND s.del_flg = 'N'
  AND s.acquired_date <= {asof} AND (s.disposed_date IS NULL OR s.disposed_date > {asof})
  AND NOT EXISTS (
    SELECT 1 FROM contract_line l JOIN rental_event e ON e.line_id = l.line_id
    WHERE l.asset_id = s.asset_id AND l.del_flg = 'N' AND e.event_type = 'ON_RENT'
      AND CAST(e.event_ts AS DATE) BETWEEN {asof} - INTERVAL '30' DAY AND {asof})
GROUP BY 1 ORDER BY 2 DESC, 1"""


@template(key="fp_billed_days", persona="fleet_planner",
          options={"dim": ["category", "class"], "scope": ["company", "region"]},
          literals=lambda c: {**_fp_range_lits(c), "fy": c.fiscal_year()}, subject="Billed days",
          asks=lambda v, L: [
              f"How many billable rental days did we bill in FY{L['fy']} by equipment {v['dim']}"
              + (f" in {L['region_name']}?" if v["scope"] == "region" else "?")])
def _fp_billed_days(v, L):
    dim = "q.category" if v["dim"] == "category" else "q.class_name"
    region = f"\n  AND b.region_id = {L['rg']}" if v["scope"] == "region" else ""
    region_join = "JOIN branch b ON b.branch_id = i.branch_id\n" if v["scope"] == "region" else ""
    return f"""WITH {_LATEST_INVOICE}
SELECT {dim}, sum(il.quantity) AS billed_days
FROM invoice_line il
JOIN latest_invoice i ON i.invoice_id = il.invoice_id
JOIN contract_line l ON l.line_id = il.contract_line_id
JOIN equipment_class q ON q.class_id = l.class_id
JOIN fiscal_calendar f ON f.cal_date = i.invoice_date
{region_join}WHERE il.charge_type = 'RNT' AND i.branch_id <> {_TRAINING} AND f.fiscal_year = {L['fy']}{region}
GROUP BY 1 ORDER BY 2 DESC, 1"""


@template(key="fp_pickup_lag", persona="fleet_planner",
          options={"shape": ["avg_by_branch", "distribution"], **SCOPE},
          exclude=lambda v: v["shape"] == "avg_by_branch" and v["scope"] == "region",
          literals=lambda c: {**_fp_range_lits(c), "fy": c.fiscal_year()}, subject="Pickup lag",
          asks=lambda v, L: [
              {"avg_by_branch": f"On average, how many days does it take {L['region_name']} branches to get a "
                                f"unit back after the customer says they're done with it, FY{L['fy']}?",
               "distribution": f"How long are units waiting at job sites for pickup in FY{L['fy']}? A "
                               "count by number of days would help."}[v["shape"]]])
def _fp_pickup_lag(v, L):
    start, end = _fy_bounds(L["fy"])
    base = f"""WITH {_LINE_EVENTS}
SELECT {{select}}
FROM ev
JOIN contract_line l ON l.line_id = ev.line_id
JOIN rental_contract k ON k.contract_id = l.contract_id
JOIN branch b ON b.branch_id = k.branch_id
WHERE {_LIVE_K} AND l.del_flg = 'N' AND ev.returned IS NOT NULL
  AND ev.off_rent BETWEEN {date_lit(start)} AND {date_lit(end)}{scope(v, L, 'k.branch_id')}{{where}}
{{tail}}"""
    if v["shape"] == "avg_by_branch":
        return base.format(select="b.branch_name, avg(date_diff('day', ev.off_rent, ev.returned)) AS avg_days",
                           where=f" AND b.region_id = {L['rg']}", tail="GROUP BY 1 ORDER BY 2 DESC, 1")
    return base.format(select="date_diff('day', ev.off_rent, ev.returned) AS days_waiting, count(*) AS units",
                       where="", tail="GROUP BY 1 ORDER BY 1")


@template(key="fp_fleet_age", persona="fleet_planner",
          options={"dim": ["category", "branch"], **SCOPE},
          exclude=lambda v: v["dim"] == "branch" and v["scope"] == "region",
          literals=_fp_range_lits, subject="Fleet age",
          asks=lambda v, L: [
              {"category": "Average fleet age in years and total original cost, by equipment category?",
               "branch": f"Average age of the fleet at each {L['region_name']} branch?"}[v["dim"]]])
def _fp_fleet_age(v, L):
    if v["dim"] == "category":
        return f"""SELECT q.category, avg(date_diff('day', s.acquired_date, DATE '2026-12-31')) / 365.25 AS avg_age_years,
       sum(s.oec) AS total_oec
FROM asset s
JOIN equipment_class q ON q.class_id = s.class_id
WHERE s.del_flg = 'N' AND s.disposed_date IS NULL AND s.home_branch_id <> 900{scope(v, L, 's.home_branch_id')}
GROUP BY 1 ORDER BY 1"""
    return f"""SELECT b.branch_name, avg(date_diff('day', s.acquired_date, DATE '2026-12-31')) / 365.25 AS avg_age_years
FROM asset s
JOIN branch b ON b.branch_id = s.home_branch_id
WHERE s.del_flg = 'N' AND s.disposed_date IS NULL AND b.region_id = {L['rg']}{scope(v, L, 's.home_branch_id')}
GROUP BY 1 ORDER BY 1"""


@template(key="fp_shop_days", persona="fleet_planner",
          options={"dim": ["type", "branch"], **SCOPE},
          exclude=lambda v: v["dim"] == "branch" and v["scope"] == "region",
          literals=lambda c: {**_fp_range_lits(c), "fy": c.fiscal_year(complete=False)}, subject="Shop time",
          asks=lambda v, L: [
              {"type": f"How many days did units spend in the shop in FY{L['fy']}, by type of work?",
               "branch": f"Shop days by {L['region_name']} branch for FY{L['fy']}?"}[v["dim"]]])
def _fp_shop_days(v, L):
    start, end = _fy_bounds(L["fy"])
    dim, join, where = (("w.wo_type", "", "") if v["dim"] == "type" else
                        ("b.branch_name", "JOIN branch b ON b.branch_id = w.branch_id\n",
                         f" AND b.region_id = {L['rg']}"))
    return f"""SELECT {dim}, sum(date_diff('day', w.opened_date, coalesce(w.closed_date, DATE '2026-12-31'))) AS shop_days
FROM service_work_order w
{join}WHERE w.opened_date BETWEEN {date_lit(start)} AND {date_lit(end)} AND w.branch_id <> 900{where}{scope(v, L, 'w.branch_id')}
GROUP BY 1 ORDER BY 2 DESC, 1"""


# ---- finance analyst: revenue, governed metrics, fiscal periods


@template(key="fa_revenue", persona="finance_analyst",
          options={"grain": ["period", "quarter", "year"], "dim": ["total", "region", "country", "branch"], **SCOPE},
          literals=lambda c: {"fy": c.fiscal_year(), "fy0": c.fiscal_year(complete=True)}, subject="Rental revenue",
          asks=lambda v, L: [
              "Rental revenue "
              + {"period": f"by fiscal period for FY{L['fy']}", "quarter": f"by fiscal quarter for FY{L['fy']}",
                 "year": f"by fiscal year, FY{min(L['fy0'], L['fy'])} through FY{L['fy']}"}[v["grain"]]
              + {"total": "", "region": ", by region", "country": ", US and Canada separately",
                 "branch": ", by branch"}[v["dim"]] + ", for the monthly close deck."])
def _fa_revenue(v, L):
    grain = {"period": "r.fiscal_period", "quarter": "f.fiscal_quarter", "year": "r.fiscal_year"}[v["grain"]]
    dim = {"total": "", "region": "g.region_name", "country": "b.country", "branch": "b.branch_name"}[v["dim"]]
    joins = ""
    if v["grain"] == "quarter":
        joins += "JOIN fiscal_calendar f ON f.cal_date = r.invoice_date\n"
    if v["dim"] != "total":
        joins += "JOIN branch b ON b.branch_id = r.branch_id\n"
    if v["dim"] == "region":
        joins += "JOIN region g ON g.region_id = b.region_id\n"
    where = (f"r.fiscal_year BETWEEN {min(L['fy0'], L['fy'])} AND {L['fy']}" if v["grain"] == "year"
             else f"r.fiscal_year = {L['fy']}")
    where += scope(v, L, "r.branch_id")
    keys = ", ".join(x for x in (grain, dim) if x)
    n = 2 if dim else 1
    return f"""SELECT {keys}, sum(r.rental_revenue_usd) AS rental_revenue_usd
FROM fin_rntl_rev_dly r
{joins}WHERE {where}
GROUP BY {", ".join(str(i) for i in range(1, n + 1))} ORDER BY {", ".join(str(i) for i in range(1, n + 1))}"""


@template(key="fa_revenue_mix", persona="finance_analyst",
          options={"dim": ["segment", "category", "charge"], **SCOPE},
          literals=lambda c: {"fy": c.fiscal_year()}, subject="Revenue mix",
          asks=lambda v, L: [
              f"Rental revenue mix for FY{L['fy']} by "
              + {"segment": "customer type", "category": "equipment category",
                 "charge": "rental versus delivery"}[v["dim"]] + ", in each billing currency."])
def _fa_revenue_mix(v, L):
    dim, join = {"segment": ("c.segment_cd", ""),
                 "category": ("coalesce(q.category, 'Contract-level')",
                              "LEFT JOIN contract_line l ON l.line_id = il.contract_line_id\n"
                              "LEFT JOIN equipment_class q ON q.class_id = l.class_id\n"),
                 "charge": ("il.charge_type", "")}[v["dim"]]
    return f"""WITH {_LATEST_INVOICE}
SELECT {dim} AS mix, i.currency, sum(il.amount) AS rental_revenue
FROM invoice_line il
JOIN latest_invoice i ON i.invoice_id = il.invoice_id
JOIN fiscal_calendar f ON f.cal_date = i.invoice_date
JOIN customer_account a ON a.account_id = i.account_id
JOIN customer c ON c.customer_id = a.customer_id
{join}WHERE {_RENTAL_CHARGES} AND i.branch_id <> {_TRAINING} AND {_EXTERNAL} AND f.fiscal_year = {L['fy']}{scope(v, L, 'i.branch_id')}
GROUP BY 1, 2 ORDER BY 2, 3 DESC"""


def _scorecard_fy(c: Ctx) -> dict:
    years = [fy for fy in FISCAL_YEARS if fy >= 2025 and profile.fiscal_year_start(fy) <= c.when]
    return {"fy": years[0] if c.rng.random() < 0.6 else c.rng.choice(years)}


@template(key="fa_scorecard_revenue", persona="finance_analyst",
          options={"shape": ["by_branch", "by_region", "moved"]},
          literals=_scorecard_fy, subject="Branch scorecard revenue",
          asks=lambda v, L: [
              {"by_branch": f"Branch scorecard revenue for every branch, FY{L['fy']}?",
               "by_region": f"Regional revenue report numbers for FY{L['fy']}, as the scorecards show them.",
               "moved": f"For FY{L['fy']}, how much scorecard revenue did each branch get from units it sent "
                        "to other branches?"}[v["shape"]]])
def _fa_scorecard_revenue(v, L):
    start, end = _fy_bounds(L["fy"])
    head = f"""WITH {_LATEST_INVOICE},
{_LINE_EVENTS},
lines AS (
  SELECT il.invoice_line_id, il.amount, i.currency, i.branch_id, l.asset_id, ev.on_rent
  FROM invoice_line il
  JOIN latest_invoice i ON i.invoice_id = il.invoice_id
  JOIN customer_account a ON a.account_id = i.account_id
  JOIN customer c ON c.customer_id = a.customer_id
  LEFT JOIN contract_line l ON l.line_id = il.contract_line_id
  LEFT JOIN ev ON ev.line_id = l.line_id
  WHERE {_RENTAL_CHARGES} AND i.branch_id <> {_TRAINING} AND {_EXTERNAL}
    AND i.invoice_date BETWEEN {date_lit(start)} AND {date_lit(end)}
),
credit AS (
  SELECT x.invoice_line_id, t.from_branch_id,
         row_number() OVER (PARTITION BY x.invoice_line_id ORDER BY t.transfer_date DESC, t.transfer_id DESC) AS rn
  FROM lines x
  JOIN asset_transfer t ON t.asset_id = x.asset_id AND t.to_branch_id = x.branch_id
  WHERE t.transfer_date >= DATE '{_SCORECARD_CREDIT_FROM}'
    AND date_diff('day', t.transfer_date, x.on_rent) BETWEEN 0 AND 29
),
scored AS (
  SELECT x.amount, x.currency, x.branch_id AS invoicing_branch_id,
         coalesce(cr.from_branch_id, x.branch_id) AS scorecard_branch_id
  FROM lines x LEFT JOIN credit cr ON cr.invoice_line_id = x.invoice_line_id AND cr.rn = 1
)"""
    if v["shape"] == "by_branch":
        return head + """
SELECT b.branch_name, s.currency, sum(s.amount) AS scorecard_revenue
FROM scored s JOIN branch b ON b.branch_id = s.scorecard_branch_id
GROUP BY 1, 2 ORDER BY 1, 2"""
    if v["shape"] == "by_region":
        return head + """
SELECT g.region_name, s.currency, sum(s.amount) AS scorecard_revenue
FROM scored s JOIN branch b ON b.branch_id = s.scorecard_branch_id JOIN region g ON g.region_id = b.region_id
GROUP BY 1, 2 ORDER BY 1, 2"""
    return head + """
SELECT b.branch_name, s.currency, sum(s.amount) AS revenue_from_units_sent
FROM scored s JOIN branch b ON b.branch_id = s.scorecard_branch_id
WHERE s.scorecard_branch_id <> s.invoicing_branch_id
GROUP BY 1, 2 ORDER BY 3 DESC, 1"""


@template(key="fa_completed", persona="finance_analyst",
          options={"dim": ["period", "region"], **SCOPE},
          literals=lambda c: {"fy": 2025 if c.when > dt.date(2026, 2, 1) or c.rng.random() < 0.5
                              else c.fiscal_year()}, subject="Completed contracts",
          asks=lambda v, L: [
              {"period": f"Number of contracts completed in each fiscal period of FY{L['fy']}?",
               "region": f"Completed contracts by region for FY{L['fy']}?"}[v["dim"]]])
def _fa_completed(v, L):
    start, end = _fy_bounds(L["fy"])
    if v["dim"] == "period":
        return f"""SELECT f.fiscal_period, count(*) AS completed_contracts
FROM rental_contract k
JOIN fiscal_calendar f ON f.cal_date = k.closed_date
WHERE {_LIVE_K} AND {_COMPLETED} AND f.fiscal_year = {L['fy']}{scope(v, L, 'k.branch_id')}
GROUP BY 1 ORDER BY 1"""
    return f"""SELECT g.region_name, count(*) AS completed_contracts
FROM rental_contract k
JOIN branch b ON b.branch_id = k.branch_id
JOIN region g ON g.region_id = b.region_id
WHERE {_LIVE_K} AND {_COMPLETED} AND k.closed_date BETWEEN {date_lit(start)} AND {date_lit(end)}{scope(v, L, 'k.branch_id')}
GROUP BY 1 ORDER BY 1"""


@template(key="fa_waiver_income", persona="finance_analyst",
          options={"dim": ["period", "region"], **SCOPE},
          literals=lambda c: {"fy": c.fiscal_year()}, subject="Damage waiver income",
          asks=lambda v, L: [
              f"Damage waiver income for FY{L['fy']} "
              + {"period": "by fiscal period", "region": "by region"}[v["dim"]] + ", in billing currency?"])
def _fa_waiver_income(v, L):
    dim, join = (("f.fiscal_period", "") if v["dim"] == "period" else
                 ("g.region_name", "JOIN branch b ON b.branch_id = i.branch_id\nJOIN region g ON g.region_id = b.region_id\n"))
    return f"""WITH {_LATEST_INVOICE}
SELECT {dim}, i.currency, sum(il.amount) AS waiver_income
FROM invoice_line il
JOIN latest_invoice i ON i.invoice_id = il.invoice_id
JOIN fiscal_calendar f ON f.cal_date = i.invoice_date
JOIN customer_account a ON a.account_id = i.account_id
JOIN customer c ON c.customer_id = a.customer_id
{join}WHERE il.charge_type = 'DW' AND i.branch_id <> {_TRAINING} AND {_EXTERNAL} AND f.fiscal_year = {L['fy']}{scope(v, L, 'i.branch_id')}
GROUP BY 1, 2 ORDER BY 1, 2"""


@template(key="fa_calendar", persona="finance_analyst",
          options={"shape": ["periods", "business_days"]},
          literals=lambda c: {"fy": c.fiscal_year()}, subject="Fiscal calendar",
          asks=lambda v, L: [
              {"periods": f"What are the start and end dates of each fiscal period in FY{L['fy']}?",
               "business_days": f"How many business days are in each fiscal period of FY{L['fy']}?"}[v["shape"]]])
def _fa_calendar(v, L):
    if v["shape"] == "periods":
        return f"""SELECT fiscal_period, min(period_start) AS period_start, min(period_end) AS period_end
FROM fiscal_calendar
WHERE fiscal_year = {L['fy']}
GROUP BY 1 ORDER BY 1"""
    return f"""SELECT fiscal_period, count(*) FILTER (WHERE is_business_day) AS business_days
FROM fiscal_calendar
WHERE fiscal_year = {L['fy']}
GROUP BY 1 ORDER BY 1"""


@template(key="fa_period_compare", persona="finance_analyst",
          options={"dim": ["total", "region"], **SCOPE},
          literals=lambda c: dict(zip(("fy", "p"), _period_with_prior(c))), subject="Period versus last year",
          asks=lambda v, L: [
              f"Rental revenue for P{L['p']} FY{L['fy']} against P{L['p']} of the year before"
              + (", by region?" if v["dim"] == "region" else "?")])
def _fa_period_compare(v, L):
    if v["dim"] == "total":
        return f"""SELECT r.fiscal_year, sum(r.rental_revenue_usd) AS rental_revenue_usd
FROM fin_rntl_rev_dly r
WHERE r.fiscal_period = {L['p']} AND r.fiscal_year IN ({L['fy'] - 1}, {L['fy']}){scope(v, L, 'r.branch_id')}
GROUP BY 1 ORDER BY 1"""
    return f"""SELECT g.region_name, r.fiscal_year, sum(r.rental_revenue_usd) AS rental_revenue_usd
FROM fin_rntl_rev_dly r
JOIN branch b ON b.branch_id = r.branch_id
JOIN region g ON g.region_id = b.region_id
WHERE r.fiscal_period = {L['p']} AND r.fiscal_year IN ({L['fy'] - 1}, {L['fy']}){scope(v, L, 'r.branch_id')}
GROUP BY 1, 2 ORDER BY 1, 2"""


def _period_with_prior(c: Ctx) -> tuple[int, int]:
    for _ in range(50):
        fy, p = c.period()
        if (fy - 1, p) in PERIODS and profile.fiscal_year_start(fy - 1) >= profile.START:
            return fy, p
    return 2025, 6


# ---- sales ops: customer and rep metrics, active customers


@template(key="so_active", persona="sales_ops",
          options={"shape": ["by_period", "latest", "quarter_ends"]},
          literals=lambda c: {"fy": c.fiscal_year(), "fp": c.period()}, subject="Active customers",
          asks=lambda v, L: [
              {"by_period": f"Active customers at the end of each fiscal period of FY{L['fy']}?",
               "latest": f"How many active customers did we have at the end of P{L['fp'][1]} FY{L['fp'][0]}?",
               "quarter_ends": f"Active customer count at each quarter end in FY{L['fy']}."}[v["shape"]]])
def _so_active(v, L):
    if v["shape"] == "latest":
        return f"""SELECT active_customers
FROM cust_actv_fp
WHERE fiscal_year = {L['fp'][0]} AND fiscal_period = {L['fp'][1]}"""
    where = " AND fiscal_period IN (3, 6, 9, 12)" if v["shape"] == "quarter_ends" else ""
    return f"""SELECT fiscal_period, active_customers
FROM cust_actv_fp
WHERE fiscal_year = {L['fy']}{where}
ORDER BY fiscal_period"""


@template(key="so_rep_revenue", persona="sales_ops",
          options={"shape": ["top", "region", "with_contracts"], **SCOPE, **SEG},
          exclude=lambda v: v["shape"] == "region" and v["scope"] == "region",
          literals=lambda c: {"fy": c.fiscal_year(), "rg": c.region_of_choice()}, subject="Rep leaderboard",
          asks=lambda v, L: [
              {"top": f"Top 10 sales reps by rental revenue in FY{L['fy']}?",
               "region": f"Rental revenue by rep for {REGIONS[L['rg']]} reps, FY{L['fy']}?",
               "with_contracts": f"For each rep, FY{L['fy']} rental revenue and number of contracts."}[v["shape"]]])
def _so_rep_revenue(v, L):
    start, end = _fy_bounds(L["fy"])
    extra, where, tail = {
        "top": ("", "", "ORDER BY rental_revenue DESC\nLIMIT 10"),
        "region": ("", f"  AND b.region_id = {L['rg']}\n", "ORDER BY rental_revenue DESC, s.rep_name"),
        "with_contracts": (", count(DISTINCT k.contract_id) AS contracts", "", "ORDER BY s.rep_name, i.currency"),
    }[v["shape"]]
    return f"""WITH {_LATEST_INVOICE}
SELECT s.rep_name, i.currency, sum(il.amount) AS rental_revenue{extra}
FROM invoice_line il
JOIN latest_invoice i ON i.invoice_id = il.invoice_id
JOIN rental_contract k ON k.contract_id = i.contract_id
JOIN sales_rep s ON s.sales_rep_id = k.sales_rep_id
JOIN branch b ON b.branch_id = s.branch_id
JOIN customer_account a ON a.account_id = i.account_id
JOIN customer c ON c.customer_id = a.customer_id
WHERE {_RENTAL_CHARGES} AND i.branch_id <> {_TRAINING} AND {_EXTERNAL}
  AND i.invoice_date BETWEEN {date_lit(start)} AND {date_lit(end)}{scope(v, L, 'i.branch_id')}{seg(v, L, 'i.account_id')}
{where}GROUP BY s.rep_name, i.currency
{tail}"""


_EXTERNAL_CUSTOMER = ("c.del_flg = 'N' AND c.segment_cd <> 'INT' AND NOT EXISTS (SELECT 1 FROM customer_account z "
                      "WHERE z.customer_id = c.customer_id AND z.account_number LIKE 'ZZ%')")


@template(key="so_new_customers", persona="sales_ops",
          options={"dim": ["month", "segment", "region"], **SCOPE},
          exclude=lambda v: v["dim"] == "region" and v["scope"] == "region",
          literals=lambda c: dict(zip(("start", "end"), (c.when - dt.timedelta(days=c.rng.choice([365, 540, 730])),
                                                         c.when - dt.timedelta(days=1)))),
          subject="New customers",
          asks=lambda v, L: [
              f"New customers set up between {nice_date(L['start'])} and {nice_date(L['end'])}, by "
              + {"month": "month", "segment": "customer type", "region": "region"}[v["dim"]] + "?"])
def _so_new_customers(v, L):
    dim, join = {"month": ("date_trunc('month', c.created_date)", ""),
                 "segment": ("c.segment_cd", ""),
                 "region": ("g.region_name", "JOIN branch b ON b.branch_id = c.home_branch_id\n"
                                             "JOIN region g ON g.region_id = b.region_id\n")}[v["dim"]]
    return f"""SELECT {dim} AS grp, count(*) AS new_customers
FROM customer c
{join}WHERE {_EXTERNAL_CUSTOMER}
  AND c.created_date BETWEEN {date_lit(L['start'])} AND {date_lit(L['end'])}{scope(v, L, 'c.home_branch_id')}
GROUP BY 1 ORDER BY 1"""


@template(key="so_customer_base", persona="sales_ops",
          options={"dim": ["segment", "region"]},
          literals=lambda c: {}, subject="Customer base",
          asks=lambda v, L: [
              {"segment": "How many customers do we have in each customer type?",
               "region": "Customer count by region, based on each customer's home branch?"}[v["dim"]]])
def _so_customer_base(v, L):
    if v["dim"] == "segment":
        return f"""SELECT c.segment_cd, count(*) AS customers
FROM customer c
WHERE {_EXTERNAL_CUSTOMER}
GROUP BY 1 ORDER BY 1"""
    return f"""SELECT g.region_name, count(*) AS customers
FROM customer c
JOIN branch b ON b.branch_id = c.home_branch_id
JOIN region g ON g.region_id = b.region_id
WHERE {_EXTERNAL_CUSTOMER} AND b.branch_id <> {_TRAINING}
GROUP BY 1 ORDER BY 1"""


@template(key="so_unassigned", persona="sales_ops",
          options={"shape": ["count", "list"], **SCOPE},
          literals=lambda c: {"fy": c.fiscal_year()}, subject="Unassigned accounts",
          asks=lambda v, L: [
              {"count": f"How many customers with no assigned rep rented from us in FY{L['fy']}?",
               "list": f"Which customers without a rep spent the most with us in FY{L['fy']}? Top 20, "
                       "so we can assign them."}[v["shape"]]])
def _so_unassigned(v, L):
    start, end = _fy_bounds(L["fy"])
    base = f"""WITH {_LATEST_INVOICE}
SELECT {{select}}
FROM invoice_line il
JOIN latest_invoice i ON i.invoice_id = il.invoice_id
JOIN customer_account a ON a.account_id = i.account_id
JOIN customer c ON c.customer_id = a.customer_id
WHERE c.sales_rep_id IS NULL AND c.segment_cd <> 'HOM' AND {_RENTAL_CHARGES} AND i.branch_id <> {_TRAINING}
  AND {_EXTERNAL} AND i.invoice_date BETWEEN {date_lit(start)} AND {date_lit(end)}{scope(v, L, 'i.branch_id')}
{{tail}}"""
    if v["shape"] == "count":
        return base.format(select="count(DISTINCT c.customer_id) AS customers", tail="")
    return base.format(select="c.customer_name, i.currency, sum(il.amount) AS rental_revenue",
                       tail="GROUP BY 1, 2\nORDER BY rental_revenue DESC\nLIMIT 20")


@template(key="so_reps", persona="sales_ops",
          options={"shape": ["by_branch", "hired"]},
          literals=lambda c: {"year": c.rng.randint(2016, 2023)},
          subject="Sales rep roster",
          asks=lambda v, L: [
              {"by_branch": "How many active sales reps does each branch have?",
               "hired": f"Which reps did we hire in {L['year']}, and where are they based?"}[v["shape"]]])
def _so_reps(v, L):
    if v["shape"] == "by_branch":
        return f"""SELECT b.branch_name, count(*) AS reps
FROM sales_rep s JOIN branch b ON b.branch_id = s.branch_id
WHERE s.term_date IS NULL AND b.branch_id <> {_TRAINING}
GROUP BY 1 ORDER BY 1"""
    return f"""SELECT s.rep_name, b.branch_name, s.hire_date
FROM sales_rep s JOIN branch b ON b.branch_id = s.branch_id
WHERE s.hire_date BETWEEN DATE '{L['year']}-01-01' AND DATE '{L['year']}-12-31' AND b.branch_id <> {_TRAINING}
ORDER BY s.hire_date, s.rep_name"""


@template(key="so_segment_contracts", persona="sales_ops",
          options={"grain": ["quarter", "period"], **SCOPE},
          literals=lambda c: {"fy": c.fiscal_year()}, subject="Contracts by customer type",
          asks=lambda v, L: [f"Contracts written by customer type for each fiscal {v['grain']} of FY{L['fy']}?"])
def _so_segment_contracts(v, L):
    grain = "f.fiscal_quarter" if v["grain"] == "quarter" else "f.fiscal_period"
    return f"""SELECT {grain}, c.segment_cd, count(*) AS contracts
FROM rental_contract k
JOIN fiscal_calendar f ON f.cal_date = k.opened_date
JOIN customer_account a ON a.account_id = k.account_id
JOIN customer c ON c.customer_id = a.customer_id
WHERE {_LIVE_K} AND {_EXTERNAL} AND f.fiscal_year = {L['fy']}{scope(v, L, 'k.branch_id')}
GROUP BY 1, 2 ORDER BY 1, 2"""


# ---- credit and collections: AR, payments, damage claims


def _open_items(asof: str, v: dict, L: dict) -> str:
    return f"""{_LATEST_INVOICE},
paid AS (
  SELECT p.invoice_id, sum(p.amount) AS paid FROM payment p WHERE p.payment_date <= {asof} GROUP BY 1
),
credited AS (
  SELECT r.ref_invoice_id AS invoice_id, sum(r.total_amount) AS credited FROM invoice r
  WHERE r.doc_type = '{_CREDIT_NOTE}' AND r.del_flg = 'N' AND r.invoice_date <= {asof} GROUP BY 1
),
open_items AS (
  SELECT i.invoice_id, i.account_id, a.account_name, i.currency, i.due_date,
         i.total_amount + coalesce(cr.credited, 0) - coalesce(pd.paid, 0) AS balance
  FROM latest_invoice i
  JOIN customer_account a ON a.account_id = i.account_id
  JOIN customer c ON c.customer_id = a.customer_id
  LEFT JOIN paid pd ON pd.invoice_id = i.invoice_id
  LEFT JOIN credited cr ON cr.invoice_id = i.invoice_id
  WHERE i.invoice_date <= {asof} AND i.doc_type <> '{_CREDIT_NOTE}' AND i.branch_id <> {_TRAINING} AND {_EXTERNAL}{scope(v, L, 'i.branch_id')}{seg(v, L, 'i.account_id')}
    AND i.total_amount + coalesce(cr.credited, 0) - coalesce(pd.paid, 0) > 0.005
)"""


@template(key="cc_open_ar", persona="credit_collections",
          options={"shape": ["by_currency", "aging", "top_accounts"], "asof": ["today", "date"], **SCOPE, **SEG},
          literals=lambda c: {"d": c.recent_date()}, subject="Open receivables",
          asks=lambda v, L: [
              {"by_currency": f"What's our total open AR {_asof_words(v, L)}, in each currency?",
               "aging": f"AR aging {_asof_words(v, L)}: current, 1-30, 31-60, 61-90 and over 90 days past due.",
               "top_accounts": f"Top 15 accounts by open balance {_asof_words(v, L)}?"}[v["shape"]]])
def _cc_open_ar(v, L):
    asof = _asof(v, L)
    head = f"WITH {_open_items(asof, v, L)}\n"
    if v["shape"] == "by_currency":
        return head + "SELECT currency, sum(balance) AS open_ar FROM open_items GROUP BY 1 ORDER BY 1"
    if v["shape"] == "aging":
        return head + f"""SELECT currency,
       CASE WHEN date_diff('day', due_date, {asof}) <= 0 THEN 'current'
            WHEN date_diff('day', due_date, {asof}) <= 30 THEN '1-30'
            WHEN date_diff('day', due_date, {asof}) <= 60 THEN '31-60'
            WHEN date_diff('day', due_date, {asof}) <= 90 THEN '61-90'
            ELSE '90+' END AS bucket,
       sum(balance) AS open_ar
FROM open_items GROUP BY 1, 2 ORDER BY 1, 2"""
    return head + """SELECT account_name, currency, sum(balance) AS open_balance
FROM open_items GROUP BY 1, 2
ORDER BY open_balance DESC
LIMIT 15"""


@template(key="cc_payments", persona="credit_collections",
          options={"dim": ["method", "month"], **SCOPE, **SEG},
          literals=lambda c: dict(zip(("start", "end"), c.date_range())), subject="Payments received",
          asks=lambda v, L: [
              f"Payments received from {nice_date(L['start'])} to {nice_date(L['end'])} by "
              + {"method": "payment method", "month": "month"}[v["dim"]] + "?"])
def _cc_payments(v, L):
    dim = "p.method" if v["dim"] == "method" else "date_trunc('month', p.payment_date)"
    return f"""SELECT {dim} AS grp, p.currency, count(*) AS payments, sum(p.amount) AS received
FROM payment p
JOIN invoice i ON i.invoice_id = p.invoice_id
WHERE p.payment_date BETWEEN {date_lit(L['start'])} AND {date_lit(L['end'])} AND i.branch_id <> {_TRAINING}{scope(v, L, 'i.branch_id')}{seg(v, L, 'p.account_id')}
GROUP BY 1, 2 ORDER BY 1, 2"""


@template(key="cc_damage", persona="credit_collections",
          options={"shape": ["by_branch", "top_claims", "by_claim_state"], **SCOPE, **SEG},
          literals=lambda c: dict(zip(("start", "end"), (c.when - dt.timedelta(days=c.rng.choice([90, 180, 365])),
                                                         c.when - dt.timedelta(days=1)))),
          subject="Damage recovery",
          asks=lambda v, L: [
              {"by_branch": f"How much can we bill customers for damage found between {nice_date(L['start'])} "
                            f"and {nice_date(L['end'])}, by branch?",
               "top_claims": f"Biggest 20 damage bills we can send customers for claims from "
                             f"{nice_date(L['start'])} to {nice_date(L['end'])}?",
               "by_claim_state": f"What do customers owe us for damage, open versus closed claims, "
                                 f"{nice_date(L['start'])} to {nice_date(L['end'])}?"}[v["shape"]]])
def _cc_damage(v, L):
    head = f"""WITH liability AS (
  SELECT d.claim_id, k.branch_id, d.status AS claim_state, d.assessed_amount,
         CASE WHEN l.damage_waiver THEN least(d.assessed_amount, 0.15 * q.replacement_cost)
              ELSE d.assessed_amount END AS customer_liability
  FROM damage_claim d
  JOIN contract_line l ON l.line_id = d.line_id
  JOIN rental_contract k ON k.contract_id = l.contract_id
  JOIN asset s ON s.asset_id = d.asset_id
  JOIN equipment_class q ON q.class_id = s.class_id
  WHERE {_LIVE_K} AND d.claim_date BETWEEN {date_lit(L['start'])} AND {date_lit(L['end'])}{scope(v, L, 'k.branch_id')}{seg(v, L, 'k.account_id')}
)
"""
    if v["shape"] == "by_branch":
        return head + """SELECT b.branch_name, sum(x.customer_liability) AS billable_damage
FROM liability x JOIN branch b ON b.branch_id = x.branch_id
GROUP BY 1 ORDER BY 2 DESC, 1"""
    if v["shape"] == "top_claims":
        return head + """SELECT claim_id, assessed_amount, customer_liability
FROM liability
ORDER BY customer_liability DESC, claim_id
LIMIT 20"""
    return head + """SELECT claim_state, count(*) AS claims, sum(customer_liability) AS billable_damage
FROM liability GROUP BY 1 ORDER BY 1"""


@template(key="cc_over_limit", persona="credit_collections",
          options={"shape": ["count", "list"], **SEG},
          literals=lambda c: {"d": c.recent_date()}, subject="Accounts over limit",
          asks=lambda v, L: [
              {"count": f"How many accounts were over their credit limit as of {nice_date(L['d'])}?",
               "list": f"Accounts over their credit limit as of {nice_date(L['d'])}, with balance and "
                       "limit?"}[v["shape"]]])
def _cc_over_limit(v, L):
    asof = date_lit(L["d"])
    head = f"""WITH {_open_items(asof, v, L)},
balances AS (
  SELECT o.account_id, o.account_name, o.currency, sum(o.balance) AS balance
  FROM open_items o GROUP BY 1, 2, 3
)
"""
    if v["shape"] == "count":
        return head + """SELECT count(*) AS accounts_over_limit
FROM balances x JOIN customer_account a ON a.account_id = x.account_id
WHERE a.credit_limit IS NOT NULL AND x.balance > a.credit_limit"""
    return head + """SELECT x.account_name, x.currency, x.balance, a.credit_limit
FROM balances x JOIN customer_account a ON a.account_id = x.account_id
WHERE a.credit_limit IS NOT NULL AND x.balance > a.credit_limit
ORDER BY x.balance - a.credit_limit DESC, x.account_name"""


@template(key="cc_days_to_pay", persona="credit_collections",
          options={"dim": ["segment", "region"], **SCOPE},
          literals=lambda c: {"fy": c.fiscal_year()}, subject="Days to pay",
          asks=lambda v, L: [
              f"Average days from invoice to payment in FY{L['fy']}, by "
              + {"segment": "customer type", "region": "region"}[v["dim"]] + "?"])
def _cc_days_to_pay(v, L):
    start, end = _fy_bounds(L["fy"])
    dim, join = (("c.segment_cd", "") if v["dim"] == "segment" else
                 ("g.region_name", "JOIN branch b ON b.branch_id = i.branch_id\nJOIN region g ON g.region_id = b.region_id\n"))
    return f"""WITH {_LATEST_INVOICE}
SELECT {dim}, avg(date_diff('day', i.invoice_date, p.payment_date)) AS avg_days_to_pay
FROM payment p
JOIN latest_invoice i ON i.invoice_id = p.invoice_id
JOIN customer_account a ON a.account_id = i.account_id
JOIN customer c ON c.customer_id = a.customer_id
{join}WHERE i.branch_id <> {_TRAINING} AND {_EXTERNAL} AND p.payment_date BETWEEN {date_lit(start)} AND {date_lit(end)}{scope(v, L, 'i.branch_id')}
GROUP BY 1 ORDER BY 1"""


# ---- regional VP: board-level metrics for their region


def _rvp_lits(c: Ctx) -> dict:
    rg = c.region_of_choice()
    years = [fy for fy in FISCAL_YEARS if profile.fiscal_year_start(fy) <= c.when and fy - 1 in FISCAL_YEARS]
    fy = years[-1] if c.rng.random() < 0.7 else c.rng.choice(years)
    return {"rg": rg, "region_name": REGIONS[rg], "fy": fy, "d": c.recent_date()}


@template(key="rvp_revenue_yoy", persona="regional_vp",
          options={"shape": ["total", "by_branch", "by_quarter"]},
          literals=_rvp_lits, subject="Region revenue",
          asks=lambda v, L: [
              {"total": f"{L['region_name']} rental revenue, FY{L['fy']} against FY{L['fy'] - 1}?",
               "by_branch": f"How did each {L['region_name']} branch do on rental revenue in FY{L['fy']} "
                            f"versus FY{L['fy'] - 1}?",
               "by_quarter": f"{L['region_name']} rental revenue by quarter, FY{L['fy'] - 1} and "
                             f"FY{L['fy']}."}[v["shape"]]])
def _rvp_revenue_yoy(v, L):
    keys, join = {"total": ("r.fiscal_year", ""),
                  "by_branch": ("b.branch_name, r.fiscal_year", ""),
                  "by_quarter": ("r.fiscal_year, f.fiscal_quarter",
                                 "JOIN fiscal_calendar f ON f.cal_date = r.invoice_date\n")}[v["shape"]]
    n = keys.count(",") + 1
    cols = ", ".join(str(i) for i in range(1, n + 1))
    return f"""SELECT {keys}, sum(r.rental_revenue_usd) AS rental_revenue_usd
FROM fin_rntl_rev_dly r
JOIN branch b ON b.branch_id = r.branch_id
{join}WHERE b.region_id = {L['rg']} AND r.fiscal_year IN ({L['fy'] - 1}, {L['fy']})
GROUP BY {cols} ORDER BY {cols}"""


@template(key="rvp_utilization", persona="regional_vp",
          options={"measure": ["time", "dollar"], "grain": ["year", "period"]},
          literals=_rvp_lits, subject="Utilization trend",
          asks=lambda v, L: [f"{v['measure'].capitalize()} utilization by fiscal year for the board pack?"
                             if v["grain"] == "year" else
                             f"{v['measure'].capitalize()} utilization for each period of FY{L['fy']} against "
                             f"FY{L['fy'] - 1}?"])
def _rvp_utilization(v, L):
    if v["grain"] == "period":
        if v["measure"] == "time":
            return f"""SELECT fiscal_period, fiscal_year, time_util
FROM fleet_util_fp WHERE fiscal_year IN ({L['fy'] - 1}, {L['fy']}) ORDER BY 1, 2"""
        return f"""WITH {_DOLLAR_UTIL}
SELECT fiscal_period, fiscal_year, dollar_util
FROM dollar WHERE fiscal_year IN ({L['fy'] - 1}, {L['fy']}) ORDER BY 1, 2"""
    if v["measure"] == "time":
        return """SELECT fiscal_year, sum(on_rent_days) / sum(avail_days) AS time_util
FROM fleet_util_fp GROUP BY 1 ORDER BY 1"""
    return f"""WITH {_DOLLAR_UTIL}
SELECT fiscal_year, sum(rev) * 364 / sum(oec_days) AS dollar_util
FROM dollar GROUP BY 1 ORDER BY 1"""


@template(key="rvp_active", persona="regional_vp",
          options={"shape": ["year_ends", "versus_last_year"]},
          literals=lambda c: {**_rvp_lits(c), "fp": c.period()}, subject="Active customers",
          asks=lambda v, L: [
              {"year_ends": "Active customers at each fiscal year end?",
               "versus_last_year": f"Active customers at P{L['fp'][1]} FY{L['fp'][0]} compared with a year "
                                   "earlier?"}[v["shape"]]])
def _rvp_active(v, L):
    if v["shape"] == "year_ends":
        return """SELECT fiscal_year, active_customers
FROM cust_actv_fp WHERE fiscal_period = 12 ORDER BY 1"""
    fy, p = L["fp"]
    return f"""SELECT fiscal_year, active_customers
FROM cust_actv_fp WHERE fiscal_period = {p} AND fiscal_year IN ({fy - 1}, {fy}) ORDER BY 1"""


@template(key="rvp_branch_ranking", persona="regional_vp",
          options={"by": ["contracts", "units"]},
          literals=_rvp_lits, subject="Branch ranking",
          asks=lambda v, L: [f"Rank the {L['region_name']} branches by {v['by']} written in FY{L['fy']}."])
def _rvp_branch_ranking(v, L):
    start, end = _fy_bounds(L["fy"])
    measure, join = (("count(*) AS contracts", "") if v["by"] == "contracts" else
                     ("count(l.line_id) AS units", "JOIN contract_line l ON l.contract_id = k.contract_id AND l.del_flg = 'N'\n"))
    return f"""SELECT b.branch_name, {measure}
FROM rental_contract k
{join}JOIN branch b ON b.branch_id = k.branch_id
WHERE {_LIVE_K} AND b.region_id = {L['rg']} AND k.opened_date BETWEEN {date_lit(start)} AND {date_lit(end)}
GROUP BY 1 ORDER BY 2 DESC, 1"""


@template(key="rvp_overdue", persona="regional_vp",
          options={"asof": ["today", "date"]},
          literals=_rvp_lits, subject="Overdue by branch",
          asks=lambda v, L: [f"How many overdue contracts does each {L['region_name']} branch have "
                             f"{_asof_words(v, L)}?"])
def _rvp_overdue(v, L):
    asof = _asof(v, L)
    return f"""WITH {_LINE_EVENTS},
still_out AS (
  SELECT DISTINCT k.contract_id, k.branch_id, k.expected_return_date, c.segment_cd
  FROM ev
  JOIN contract_line l ON l.line_id = ev.line_id
  JOIN rental_contract k ON k.contract_id = l.contract_id
  JOIN customer_account a ON a.account_id = k.account_id
  JOIN customer c ON c.customer_id = a.customer_id
  JOIN branch b ON b.branch_id = k.branch_id
  WHERE b.region_id = {L['rg']} AND {_LIVE_K} AND l.del_flg = 'N'
    AND ev.on_rent <= {asof} AND (ev.off_rent IS NULL OR ev.off_rent > {asof})
    AND k.expected_return_date < {asof}
)
SELECT b.branch_name, count(*) AS overdue_contracts
FROM still_out o JOIN branch b ON b.branch_id = o.branch_id
WHERE {_overdue_test('o', asof)}
GROUP BY 1 ORDER BY 2 DESC, 1"""


@template(key="rvp_fleet", persona="regional_vp",
          options={"dim": ["branch", "category"]},
          literals=_rvp_lits, subject="Region fleet",
          asks=lambda v, L: [f"How big is the {L['region_name']} fleet, by "
                             f"{'branch' if v['dim'] == 'branch' else 'equipment category'}, in units and "
                             "original cost?"])
def _rvp_fleet(v, L):
    dim, join = (("b.branch_name", "") if v["dim"] == "branch" else
                 ("q.category", "JOIN equipment_class q ON q.class_id = s.class_id\n"))
    return f"""SELECT {dim}, count(*) AS units, sum(s.oec) AS total_oec
FROM asset s
JOIN branch b ON b.branch_id = s.home_branch_id
{join}WHERE s.del_flg = 'N' AND s.disposed_date IS NULL AND b.region_id = {L['rg']}
GROUP BY 1 ORDER BY 1"""


@template(key="rvp_waiver_take_rate", persona="regional_vp",
          options={"dim": ["branch", "segment"]},
          literals=_rvp_lits, subject="Damage waiver take rate",
          asks=lambda v, L: [f"What share of units rented in {L['region_name']} in FY{L['fy']} had the damage "
                             f"waiver, by {'branch' if v['dim'] == 'branch' else 'customer type'}?"])
def _rvp_waiver_take_rate(v, L):
    start, end = _fy_bounds(L["fy"])
    dim, join = (("b.branch_name", "") if v["dim"] == "branch" else
                 ("c.segment_cd", "JOIN customer_account a ON a.account_id = k.account_id\n"
                                  "JOIN customer c ON c.customer_id = a.customer_id\n"))
    return f"""SELECT {dim}, avg(CASE WHEN l.damage_waiver THEN 1.0 ELSE 0.0 END) AS waiver_share
FROM contract_line l
JOIN rental_contract k ON k.contract_id = l.contract_id
JOIN branch b ON b.branch_id = k.branch_id
{join}WHERE {_LIVE_K} AND l.del_flg = 'N' AND b.region_id = {L['rg']}
  AND k.opened_date BETWEEN {date_lit(start)} AND {date_lit(end)}
GROUP BY 1 ORDER BY 1"""


# ---- new hire analyst: naive versions, and things the warehouse doesn't hold


@template(key="nh_revenue", persona="new_hire", naive=True,
          options={"dim": ["year", "month", "branch"]},
          literals=lambda c: {"year": c.rng.choice([y for y in (2024, 2025, 2026) if y < c.when.year] or [2024])},
          subject="Revenue",
          asks=lambda v, L: [
              {"year": "What was our revenue each year?",
               "month": f"Revenue by month for {L['year']}?",
               "branch": f"Revenue by branch for {L['year']}?"}[v["dim"]]])
def _nh_revenue(v, L):
    if v["dim"] == "year":
        return "SELECT year(invoice_date) AS yr, sum(total_amount) AS revenue FROM invoice GROUP BY 1 ORDER BY 1"
    dim = "month(invoice_date)" if v["dim"] == "month" else "branch_id"
    return f"""SELECT {dim} AS grp, sum(total_amount) AS revenue
FROM invoice
WHERE invoice_date BETWEEN DATE '{L['year']}-01-01' AND DATE '{L['year']}-12-31'
GROUP BY 1 ORDER BY 1"""


@template(key="nh_completed", persona="new_hire", naive=True,
          options={"shape": ["by_month", "total"]},
          literals=lambda c: _spanning_year(c), subject="Completed contracts",
          asks=lambda v, L: [
              {"by_month": f"How many rentals were completed each month between {nice_date(L['start'])} and "
                           f"{nice_date(L['end'])}?",
               "total": f"Total completed rentals from {nice_date(L['start'])} to {nice_date(L['end'])}?"}[v["shape"]]])
def _nh_completed(v, L):
    if v["shape"] == "total":
        return f"""SELECT count(*) AS completed FROM rental_contract
WHERE status_cd = 'CMP' AND closed_date BETWEEN {date_lit(L['start'])} AND {date_lit(L['end'])}"""
    return f"""SELECT date_trunc('month', closed_date) AS month, count(*) AS completed
FROM rental_contract
WHERE status_cd = 'CMP' AND closed_date BETWEEN {date_lit(L['start'])} AND {date_lit(L['end'])}
GROUP BY 1 ORDER BY 1"""


@template(key="nh_active", persona="new_hire", naive=True,
          options={"shape": ["count", "by_segment"]},
          literals=lambda c: {"d": c.recent_date()}, subject="Active customers",
          asks=lambda v, L: [
              {"count": f"How many active customers did we have as of {nice_date(L['d'])}?",
               "by_segment": f"Active customers as of {nice_date(L['d'])} by customer type?"}[v["shape"]]])
def _nh_active(v, L):
    d = date_lit(L["d"])
    if v["shape"] == "count":
        return f"""SELECT count(DISTINCT a.customer_id) AS active_customers
FROM invoice i JOIN customer_account a ON a.account_id = i.account_id
WHERE i.invoice_date > {d} - INTERVAL '12' MONTH AND i.invoice_date <= {d}"""
    return f"""SELECT c.segment_cd, count(DISTINCT a.account_id) AS active_customers
FROM invoice i
JOIN customer_account a ON a.account_id = i.account_id
JOIN customer c ON c.customer_id = a.customer_id
WHERE i.invoice_date > {d} - INTERVAL '12' MONTH AND i.invoice_date <= {d}
GROUP BY 1 ORDER BY 1"""


@template(key="nh_on_rent", persona="new_hire", naive=True,
          options={"shape": ["by_branch"]},
          literals=lambda c: {}, subject="On rent",
          asks=lambda v, L: ["How many contracts are open at each branch?"])
def _nh_on_rent(v, L):
    return """SELECT branch_id, count(*) AS open_contracts
FROM rental_contract WHERE status_cd = 'OPN' GROUP BY 1 ORDER BY 1"""


@template(key="nh_missing", persona="new_hire", fails=True,
          options={"what": ["engine_hours", "nps", "fuel_level"]},
          literals=lambda c: {}, subject="Data request",
          asks=lambda v, L: [
              {"engine_hours": "Which units have the most engine hours?",
               "nps": "What's our average customer satisfaction score by branch?",
               "fuel_level": "How full is the fuel tank on units when they come back?"}[v["what"]]])
def _nh_missing(v, L):
    return {"engine_hours": "SELECT serial_no, engine_hours FROM asset ORDER BY engine_hours DESC LIMIT 20",
            "nps": "SELECT home_branch_id, avg(nps_score) AS nps FROM customer GROUP BY 1",
            "fuel_level": "SELECT avg(fuel_level_pct) AS avg_fuel FROM rental_event WHERE event_type = 'RETURN'"}[v["what"]]


@template(key="nh_lookups", persona="new_hire",
          options={"shape": ["branches_per_region", "classes"]},
          literals=lambda c: {}, subject="Getting oriented",
          asks=lambda v, L: [
              {"branches_per_region": "How many branches are there in each region?",
               "classes": "What equipment classes do we rent, and in which categories?"}[v["shape"]]])
def _nh_lookups(v, L):
    if v["shape"] == "branches_per_region":
        return """SELECT g.region_name, count(*) AS branches
FROM branch b JOIN region g ON g.region_id = b.region_id GROUP BY 1 ORDER BY 1"""
    return "SELECT category, class_name FROM equipment_class ORDER BY 1, 2"


@template(key="nh_customers", persona="new_hire", naive=True,
          options={"dim": ["segment", "branch"]},
          literals=lambda c: {}, subject="Customer count",
          asks=lambda v, L: [f"How many customers do we have by {'customer type' if v['dim'] == 'segment' else 'branch'}?"])
def _nh_customers(v, L):
    dim = "segment_cd" if v["dim"] == "segment" else "home_branch_id"
    return f"SELECT {dim}, count(*) AS customers FROM customer GROUP BY 1 ORDER BY 1"


@template(key="nh_fleet", persona="new_hire", naive=True,
          options={"shape": ["by_branch"]},
          literals=lambda c: {}, subject="Fleet size",
          asks=lambda v, L: ["How many units does each branch have?"])
def _nh_fleet(v, L):
    return "SELECT home_branch_id, count(*) AS units FROM asset GROUP BY 1 ORDER BY 1"


# ---- more of the long tail


@template(key="bm_swaps", persona="branch_manager",
          options={"shape": ["by_class", "list"]},
          literals=_bm_range_lits, subject="Swaps",
          asks=lambda v, L: [f"How many swaps did {L['branch_name']} do between {nice_date(L['start'])} and "
                             f"{nice_date(L['end'])}" + (", by class?" if v["shape"] == "by_class" else
                                                         "? List them with the contract.")])
def _bm_swaps(v, L):
    select, tail = (("q.class_name, count(*) AS swaps", "GROUP BY 1 ORDER BY 2 DESC, 1") if v["shape"] == "by_class"
                    else ("k.contract_no, q.class_name, CAST(e.event_ts AS DATE) AS swap_date", "ORDER BY 3, 1"))
    return f"""SELECT {select}
FROM rental_event e
JOIN contract_line l ON l.line_id = e.line_id
JOIN rental_contract k ON k.contract_id = l.contract_id
JOIN equipment_class q ON q.class_id = l.class_id
WHERE e.event_type = 'SWAP' AND k.branch_id = {L['b']} AND k.del_flg = 'N' AND l.del_flg = 'N'
  AND CAST(e.event_ts AS DATE) BETWEEN {date_lit(L['start'])} AND {date_lit(L['end'])}
{tail}"""


@template(key="bm_damage_found", persona="branch_manager",
          options={"shape": ["count", "list"]},
          literals=lambda c: {**_branch_lits(c), "fy": c.fiscal_year()}, subject="Damage found",
          asks=lambda v, L: [f"Damage found on returns at {L['branch_name']} in FY{L['fy']}: "
                             + ("how many claims and how much in total?" if v["shape"] == "count"
                                else "list each claim with what was damaged.")])
def _bm_damage_found(v, L):
    start, end = _fy_bounds(L["fy"])
    select, tail = (("count(*) AS claims, sum(d.assessed_amount) AS assessed", "") if v["shape"] == "count"
                    else ("d.claim_date, s.serial_no, d.description, d.assessed_amount", "ORDER BY 1, 2"))
    return f"""SELECT {select}
FROM damage_claim d
JOIN contract_line l ON l.line_id = d.line_id
JOIN rental_contract k ON k.contract_id = l.contract_id
JOIN asset s ON s.asset_id = d.asset_id
WHERE k.branch_id = {L['b']} AND k.del_flg = 'N' AND d.claim_date BETWEEN {date_lit(start)} AND {date_lit(end)}
{tail}"""


@template(key="bm_rates", persona="branch_manager",
          options={"by": ["class", "rep"]},
          literals=lambda c: {**_branch_lits(c), "fy": c.fiscal_year()}, subject="Rates",
          asks=lambda v, L: [f"Average day rate we actually got at {L['branch_name']} in FY{L['fy']}, by "
                             f"{'equipment class, next to list' if v['by'] == 'class' else 'sales rep'}?"])
def _bm_rates(v, L):
    start, end = _fy_bounds(L["fy"])
    if v["by"] == "class":
        return f"""SELECT q.class_name, avg(l.day_rate) AS avg_day_rate, max(rc.day_rate) AS list_day_rate
FROM contract_line l
JOIN rental_contract k ON k.contract_id = l.contract_id
JOIN equipment_class q ON q.class_id = l.class_id
LEFT JOIN rate_card rc ON rc.class_id = l.class_id AND rc.currency = k.currency
  AND rc.effective_from <= k.opened_date AND (rc.effective_to IS NULL OR rc.effective_to >= k.opened_date)
WHERE k.branch_id = {L['b']} AND k.del_flg = 'N' AND l.del_flg = 'N'
  AND k.opened_date BETWEEN {date_lit(start)} AND {date_lit(end)}
GROUP BY 1 ORDER BY 1"""
    return f"""SELECT coalesce(s.rep_name, 'Walk-in') AS rep, avg(l.day_rate) AS avg_day_rate
FROM contract_line l
JOIN rental_contract k ON k.contract_id = l.contract_id
LEFT JOIN sales_rep s ON s.sales_rep_id = k.sales_rep_id
WHERE k.branch_id = {L['b']} AND k.del_flg = 'N' AND l.del_flg = 'N'
  AND k.opened_date BETWEEN {date_lit(start)} AND {date_lit(end)}
GROUP BY 1 ORDER BY 1"""


@template(key="fp_class_demand", persona="fleet_planner",
          options={"grain": ["month", "period"], **SCOPE},
          literals=lambda c: {"fy": c.fiscal_year()}, subject="Demand by class",
          asks=lambda v, L: [f"Units rented out by equipment category for each {'month' if v['grain'] == 'month' else 'fiscal period'} "
                             f"of FY{L['fy']}?"])
def _fp_class_demand(v, L):
    grain = "date_trunc('month', k.opened_date)" if v["grain"] == "month" else "f.fiscal_period"
    return f"""SELECT {grain} AS grp, q.category, count(*) AS units_rented
FROM contract_line l
JOIN rental_contract k ON k.contract_id = l.contract_id
JOIN equipment_class q ON q.class_id = l.class_id
JOIN fiscal_calendar f ON f.cal_date = k.opened_date
WHERE {_LIVE_K} AND l.del_flg = 'N' AND f.fiscal_year = {L['fy']}{scope(v, L, 'k.branch_id')}
GROUP BY 1, 2 ORDER BY 1, 2"""


@template(key="fp_fleet_changes", persona="fleet_planner",
          options={"what": ["acquired", "disposed"], **SCOPE},
          literals=lambda c: {}, subject="Fleet changes",
          asks=lambda v, L: [f"How many units did we {'buy' if v['what'] == 'acquired' else 'sell or scrap'} each "
                             "year, by equipment category, and at what original cost?"])
def _fp_fleet_changes(v, L):
    col = "s.acquired_date" if v["what"] == "acquired" else "s.disposed_date"
    return f"""SELECT year({col}) AS yr, q.category, count(*) AS units, sum(s.oec) AS total_oec
FROM asset s
JOIN equipment_class q ON q.class_id = s.class_id
WHERE s.del_flg = 'N' AND {col} >= DATE '2024-01-01' AND s.home_branch_id <> {_TRAINING}{scope(v, L, 's.home_branch_id')}
GROUP BY 1, 2 ORDER BY 1, 2"""


@template(key="fa_invoices", persona="finance_analyst",
          options={"grain": ["period", "quarter"], **SCOPE},
          literals=lambda c: {"fy": c.fiscal_year()}, subject="Invoice volume",
          asks=lambda v, L: [f"How many invoices did we issue in each fiscal {v['grain']} of FY{L['fy']}, and "
                             "what was the average invoice, by currency?"])
def _fa_invoices(v, L):
    grain = "f.fiscal_period" if v["grain"] == "period" else "f.fiscal_quarter"
    return f"""WITH {_LATEST_INVOICE}
SELECT {grain} AS grp, i.currency, count(*) AS invoices, avg(i.total_amount) AS avg_invoice
FROM latest_invoice i
JOIN fiscal_calendar f ON f.cal_date = i.invoice_date
JOIN customer_account a ON a.account_id = i.account_id
JOIN customer c ON c.customer_id = a.customer_id
WHERE i.doc_type <> '{_CREDIT_NOTE}' AND i.branch_id <> {_TRAINING} AND {_EXTERNAL} AND f.fiscal_year = {L['fy']}{scope(v, L, 'i.branch_id')}
GROUP BY 1, 2 ORDER BY 1, 2"""


@template(key="so_account_tree", persona="sales_ops",
          options={"shape": ["top_parents", "by_segment"]},
          literals=lambda c: {}, subject="Account structure",
          asks=lambda v, L: [{"top_parents": "Which customers have the most job or site accounts? Top 15.",
                              "by_segment": "How many job and site accounts do we have under each customer "
                                            "type?"}[v["shape"]]])
def _so_account_tree(v, L):
    if v["shape"] == "top_parents":
        return f"""SELECT c.customer_name, count(*) AS child_accounts
FROM customer_account a JOIN customer c ON c.customer_id = a.customer_id
WHERE a.parent_account_id IS NOT NULL AND a.del_flg = 'N' AND {_EXTERNAL_CUSTOMER}
GROUP BY 1 ORDER BY 2 DESC, 1
LIMIT 15"""
    return f"""SELECT c.segment_cd, count(*) AS child_accounts
FROM customer_account a JOIN customer c ON c.customer_id = a.customer_id
WHERE a.parent_account_id IS NOT NULL AND a.del_flg = 'N' AND {_EXTERNAL_CUSTOMER}
GROUP BY 1 ORDER BY 1"""


@template(key="so_segment_trend", persona="sales_ops",
          options={"grain": ["quarter", "year"], **SCOPE},
          literals=lambda c: {"fy": c.fiscal_year()}, subject="Revenue by customer type",
          asks=lambda v, L: [f"Rental revenue by customer type {'for each quarter of FY' + str(L['fy']) if v['grain'] == 'quarter' else 'by fiscal year'}, "
                             "in each billing currency?"])
def _so_segment_trend(v, L):
    grain = "f.fiscal_quarter" if v["grain"] == "quarter" else "f.fiscal_year"
    where = f" AND f.fiscal_year = {L['fy']}" if v["grain"] == "quarter" else " AND f.fiscal_year >= 2024"
    return f"""WITH {_LATEST_INVOICE}
SELECT {grain} AS grp, c.segment_cd, i.currency, sum(il.amount) AS rental_revenue
FROM invoice_line il
JOIN latest_invoice i ON i.invoice_id = il.invoice_id
JOIN fiscal_calendar f ON f.cal_date = i.invoice_date
JOIN customer_account a ON a.account_id = i.account_id
JOIN customer c ON c.customer_id = a.customer_id
WHERE {_RENTAL_CHARGES} AND i.branch_id <> {_TRAINING} AND {_EXTERNAL}{where}{scope(v, L, 'i.branch_id')}
GROUP BY 1, 2, 3 ORDER BY 1, 2, 3"""


@template(key="rvp_top_customers", persona="regional_vp",
          options={**SEG},
          literals=_rvp_lits, subject="Top customers in the region",
          asks=lambda v, L: [f"Who were the top 10 customers in {L['region_name']} in FY{L['fy']} by rental revenue?"])
def _rvp_top_customers(v, L):
    start, end = _fy_bounds(L["fy"])
    return f"""WITH {_LATEST_INVOICE}
SELECT c.customer_name, i.currency, sum(il.amount) AS rental_revenue
FROM invoice_line il
JOIN latest_invoice i ON i.invoice_id = il.invoice_id
JOIN branch b ON b.branch_id = i.branch_id
JOIN customer_account a ON a.account_id = i.account_id
JOIN customer c ON c.customer_id = a.customer_id
WHERE {_RENTAL_CHARGES} AND b.region_id = {L['rg']} AND {_EXTERNAL}
  AND i.invoice_date BETWEEN {date_lit(start)} AND {date_lit(end)}{seg(v, L, 'i.account_id')}
GROUP BY 1, 2
ORDER BY rental_revenue DESC
LIMIT 10"""


@template(key="rvp_completed", persona="regional_vp",
          options={"shape": ["by_branch", "by_quarter"]},
          literals=_rvp_lits, subject="Completed contracts in the region",
          asks=lambda v, L: [f"Completed contracts in {L['region_name']} for FY{L['fy']}, by "
                             f"{'branch' if v['shape'] == 'by_branch' else 'quarter'}?"])
def _rvp_completed(v, L):
    dim = "b.branch_name" if v["shape"] == "by_branch" else "f.fiscal_quarter"
    return f"""SELECT {dim}, count(*) AS completed_contracts
FROM rental_contract k
JOIN branch b ON b.branch_id = k.branch_id
JOIN fiscal_calendar f ON f.cal_date = k.closed_date
WHERE {_LIVE_K} AND {_COMPLETED} AND b.region_id = {L['rg']} AND f.fiscal_year = {L['fy']}
GROUP BY 1 ORDER BY 1"""


def by_persona() -> dict[str, list[Template]]:
    out: dict[str, list[Template]] = {}
    for t in TEMPLATES:
        out.setdefault(t.persona, []).append(t)
    return out
