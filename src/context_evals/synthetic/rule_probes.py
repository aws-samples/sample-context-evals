# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Rule probes (#3): can the floor arm guess a business rule without being told it?

  context-evals rule-probe --generator-out DIR --sql ... --llm ... [--models opus haiku] [--trials 3]

A rule probe is one question per business rule (R1-R10; R3 was dropped) and for M3, whose
right answer needs that rule. It's put to the floor arm (arm A, unchanged) on
each model for a few trials. If any trial gets the rule-dependent answer
right, the floor arm could guess the rule, so an eval question on it couldn't
show what a knowledge source adds: the rule must be reworked or dropped.

Probes are design-time checks, never eval questions. They're written to the
probe run's directory under results/, apart from any eval set; every record
carries `"rule_probe": true`, and the eval-set readers (`build-set`'s query log
and tickets, and the question files `run` and `grade` read) refuse such
records (`files.refuse_rule_probes`). The persona generator reads only the
generator's manifest.

How a probe is built, deterministically and without an LLM:

- The rule list and statements come from the generator's hidden knowledge map
  (a rule there with no template here is an error), and R7's plan rate too.
- Each template below writes the question, the gold SQL (the rule applied) and
  one or more naive readings (the common-sense SQL without the rule), in the
  clean core's names; they're translated to the warehouse's physical names
  with hidden/physical_names.json and run on the --sql engine.
- A template has candidate scopes (a branch, a region). The first candidate
  whose gold isn't empty and differs from every naive reading, under the
  grader's own result-set matcher, is the probe. If none does, the probe is
  flagged `detectable: false`: nothing it returns could tell a trial that
  applied the rule from one that didn't, so it's never run and never a pass.
- A question states what the right answer must not depend on (deleted rows,
  every invoice, all customers), so a trial can't miss it for another rule's
  sake. It never states its own rule (checked against the leak-check markers).

Verdicts, per probe: `pass` (every trial ran and none was right), `rework`
(any trial right), `undetectable` (flagged, not run) or `incomplete` (no trial
right, but some trial failed to run or is missing).
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from context_evals.backends import Backends, ResultSet, SqlError, make_backends
from context_evals.files import RULE_PROBE_KEY, read_jsonl, write_jsonl
from context_evals.synthetic import profile
from context_evals.synthetic.naming import physical_sql

PROBED_METRICS = ("M3",)  # M3 is probed like a rule: its industry-standard formula is guessable
MAX_CANDIDATES = 12  # candidate scopes tried per probe before it's flagged undetectable
PROBES_FILE = "probes.jsonl"
TRIALS_FILE = "rule_probes.jsonl"
SUMMARY_FILE = "rule_probe_summary.json"
CONFIG_FILE = "rule_probe_config.json"
VERDICTS = ("pass", "rework", "undetectable", "incomplete")

AS_OF = profile.END
FY = 2025  # spans R6's start (2025-03-01)
M3_PERIOD = 3  # a 5-week period: 364/35 days isn't a whole number of months or 4-week periods


def _d(d: dt.date) -> str:
    return f"DATE '{d.isoformat()}'"


def _fy_bounds(fy: int) -> tuple[dt.date, dt.date]:
    return profile.fiscal_year_start(fy), profile.fiscal_year_start(fy + 1) - dt.timedelta(days=1)


def _period_bounds(fy: int, period: int) -> tuple[dt.date, dt.date]:
    days = [r[0] for r in profile.fiscal_calendar() if r[1] == fy and r[3] == period]
    return min(days), max(days)


FY_START, FY_END = _fy_bounds(FY)
_IN_FY = f"BETWEEN {_d(FY_START)} AND {_d(FY_END)}"
_AS_OF = _d(AS_OF)
_AS_OF_WORDS = f"{AS_OF:%B} {AS_OF.day}, {AS_OF.year}"

_BRANCHES = [b for b in profile.branches() if b[0] != profile.TRAINING_BRANCH]
_REGION_NAMES = {r: name for r, name, _ in profile.REGIONS}


def _branch(b: tuple) -> dict:
    return {"branch_id": b[0], "branch_name": b[1]}


def _branches(country: str | None = None) -> list[dict]:
    return [_branch(b) for b in _BRANCHES if country is None or b[5] == country]


def _where(L: dict) -> str:
    return f"branch {L['branch_id']} ({L['branch_name']})"


@dataclass(frozen=True)
class Template:
    """One probe's recipe. Every SQL is in the clean core's names. `naive` maps a reading's name to its SQL."""

    rule: str
    tests: str  # what a right answer needs, in a line
    candidates: Callable[[dict], list[dict]]  # literal sets, in order of preference, from the knowledge map
    question: Callable[[dict], str]
    gold: Callable[[dict], str]
    naive: dict[str, Callable[[dict], str]]
    # Adds data-derived literals to a candidate (M3's revenue) using a clean-name SQL runner.
    prepare: Callable[[dict, Callable[[str], ResultSet]], dict] | None = None


TEMPLATES: dict[str, Template] = {}


def _template(**kw) -> None:
    t = Template(**kw)
    TEMPLATES[t.rule] = t


# ---------------------------------------------------------------- R1: weekends bill as one day

# The call-off's event code is opaque (R2's rework, #3), so the probes that aren't R2's name it in the question:
# a trial mustn't fail R1 or R10 for not knowing R2.
_CALL_OFF = profile.EVENT_CALL_OFF
_NOT_CALLED_OFF = f"no call-off (rental event {_CALL_OFF}) or swap yet"

_OPEN_LINES = """\
open_lines AS (
  SELECT l.line_id, CAST(min(e.event_ts) AS DATE) AS on_rent
  FROM contract_line l
  JOIN rental_contract k ON k.contract_id = l.contract_id
  JOIN rental_event e ON e.line_id = l.line_id AND e.event_type = 'ON_RENT'
  WHERE k.branch_id = {branch_id} AND l.del_flg = 'N' AND k.del_flg = 'N'
    AND NOT EXISTS (SELECT 1 FROM rental_event x
                    WHERE x.line_id = l.line_id AND x.event_type IN ('{call_off}', 'SWAP'))
  GROUP BY l.line_id
)"""


def _r1(count: str) -> Callable[[dict], str]:
    def sql(L: dict) -> str:
        return f"""WITH {_OPEN_LINES.format(call_off=_CALL_OFF, **L)},
line_days AS (
  SELECT o.line_id, {count} AS days_billed
  FROM open_lines o JOIN fiscal_calendar f ON f.cal_date BETWEEN o.on_rent AND {_AS_OF}
  GROUP BY o.line_id
)
SELECT sum(days_billed) AS billable_days FROM line_days"""
    return sql


_template(
    rule="R1", tests="weekends (Saturday and Sunday together) bill as one day",
    candidates=lambda km: _branches(),
    question=lambda L: (f"As of {_AS_OF_WORDS}, how many billable days in total have the units on rent at "
                        f"{_where(L)} run up since they went out, for the units with {_NOT_CALLED_OFF}? "
                        f"Count {_AS_OF_WORDS} itself, and ignore deleted rows."),
    # Fiscal weeks run Monday to Sunday, so a weekend's Saturday and Sunday share one fiscal week.
    gold=_r1("greatest(1, count(*) FILTER (WHERE f.is_business_day) + count(DISTINCT CASE WHEN NOT "
             "f.is_business_day THEN f.fiscal_year * 100 + f.fiscal_week END))"),
    naive={"calendar_days": _r1("count(*)"),
           "weekdays_only": _r1("count(*) FILTER (WHERE f.is_business_day)")},
)


# ---------------------------------------------------------------- R2: billing stops at call-off

def _r2(stopped_by: str) -> Callable[[dict], str]:
    def sql(L: dict) -> str:
        return f"""SELECT count(*) AS units_accruing
FROM contract_line l
JOIN rental_contract k ON k.contract_id = l.contract_id
WHERE k.branch_id = {L['branch_id']} AND l.del_flg = 'N' AND k.del_flg = 'N'
  AND EXISTS (SELECT 1 FROM rental_event e WHERE e.line_id = l.line_id AND e.event_type = 'ON_RENT')
  AND NOT EXISTS (SELECT 1 FROM rental_event e WHERE e.line_id = l.line_id AND e.event_type IN ({stopped_by}))"""
    return sql


_template(
    rule="R2", tests="billing stops at call-off, not at the physical return",
    candidates=lambda km: _branches(),
    question=lambda L: (f"How many units at {_where(L)} were still accruing rental charges at the end of "
                        f"{_AS_OF_WORDS}? Ignore deleted rows."),
    gold=_r2(f"'{_CALL_OFF}', 'SWAP'"),
    # The customer's advance notice (#3) doesn't stop billing: a line whose latest event isn't the on-rent can
    # still be accruing. The pickup dispatch (#3) is the event just before a return, but billing stopped at the
    # call-off before it, so a unit called off and not yet dispatched isn't accruing.
    naive={"until_returned": _r2("'RETURN'"),
           "until_any_later_event": _r2(f"'{_CALL_OFF}', '{profile.EVENT_NOTICE}', '{profile.EVENT_PICKUP}', "
                                        "'SWAP', 'RETURN'"),
           "until_event_before_return": _r2(f"'{profile.EVENT_PICKUP}', 'SWAP', 'RETURN'")},
)


# ---------------------------------------------------------------- R4: internal customers

def _r4(internal: str) -> Callable[[dict], str]:
    def sql(L: dict) -> str:
        return f"""SELECT count(DISTINCT c.customer_id) AS customers
FROM rental_contract k
JOIN customer_account a ON a.account_id = k.account_id
JOIN customer c ON c.customer_id = a.customer_id
WHERE k.branch_id = {L['branch_id']} AND k.del_flg = 'N' AND a.del_flg = 'N' AND c.del_flg = 'N'
  AND k.opened_date {_IN_FY}{internal}"""
    return sql


_template(
    rule="R4", tests="internal customers are segment INT or an account number starting ZZ, and are left out "
                     "of customer metrics",
    candidates=lambda km: _branches(),
    question=lambda L: (f"For the customer report: how many customers did {_where(L)} have in fiscal year {FY}, "
                        "counting customers (not billing accounts) with a contract written in the year, whatever "
                        "its status? Ignore deleted rows."),
    gold=_r4("\n  AND c.segment_cd <> 'INT' AND a.account_number NOT LIKE 'ZZ%'"),
    naive={"everyone": _r4(""), "segment_only": _r4("\n  AND c.segment_cd <> 'INT'")},
)


# ---------------------------------------------------------------- R5: branch 900 is training data

def _r5(training: str) -> Callable[[dict], str]:
    def sql(L: dict) -> str:
        return f"""SELECT count(*) AS fleet_units
FROM asset s
JOIN branch b ON b.branch_id = s.home_branch_id
WHERE b.region_id = {L['region_id']} AND s.del_flg = 'N'{training}
  AND s.acquired_date <= {_AS_OF} AND (s.disposed_date IS NULL OR s.disposed_date > {_AS_OF})"""
    return sql


_TRAINING_REGION = next(b[2] for b in profile.branches() if b[0] == profile.TRAINING_BRANCH)

_template(
    rule="R5", tests="branch 900 is training data, excluded everywhere",
    candidates=lambda km: [{"region_id": _TRAINING_REGION, "region_name": _REGION_NAMES[_TRAINING_REGION]}],
    question=lambda L: (f"How many fleet units did the {L['region_name']} region have as of {_AS_OF_WORDS}? "
                        "Ignore deleted rows."),
    gold=_r5(f" AND s.home_branch_id <> {profile.TRAINING_BRANCH}"),
    naive={"every_branch": _r5("")},
)


# ---------------------------------------------------------------- R6: transferred units credit the sending branch

_RNT_LINES = f"""\
ev AS (
  SELECT line_id, CAST(min(event_ts) AS DATE) AS on_rent
  FROM rental_event WHERE event_type = 'ON_RENT' GROUP BY line_id
),
lines AS (
  SELECT il.invoice_line_id, il.amount, i.branch_id, l.asset_id, ev.on_rent
  FROM invoice_line il
  JOIN invoice i ON i.invoice_id = il.invoice_id
  JOIN contract_line l ON l.line_id = il.contract_line_id
  JOIN ev ON ev.line_id = l.line_id
  WHERE il.charge_type = 'RNT' AND i.del_flg = 'N' AND l.del_flg = 'N' AND i.invoice_date {_IN_FY}
)"""

R6_FROM = dt.date(2025, 3, 1)
R6_DAYS = 30


def _r6_gold(L: dict) -> str:
    return f"""WITH {_RNT_LINES},
credit AS (
  SELECT x.invoice_line_id, t.from_branch_id,
         row_number() OVER (PARTITION BY x.invoice_line_id ORDER BY t.transfer_date DESC, t.transfer_id DESC) AS rn
  FROM lines x
  JOIN asset_transfer t ON t.asset_id = x.asset_id AND t.to_branch_id = x.branch_id
  WHERE t.transfer_date >= {_d(R6_FROM)}
    AND date_diff('day', t.transfer_date, x.on_rent) BETWEEN 0 AND {R6_DAYS - 1}
)
SELECT CAST(sum(x.amount) AS DOUBLE) AS scorecard_revenue
FROM lines x LEFT JOIN credit cr ON cr.invoice_line_id = x.invoice_line_id AND cr.rn = 1
WHERE coalesce(cr.from_branch_id, x.branch_id) = {L['branch_id']}"""


def _r6_naive(L: dict) -> str:
    return f"""WITH {_RNT_LINES}
SELECT CAST(sum(x.amount) AS DOUBLE) AS scorecard_revenue FROM lines x WHERE x.branch_id = {L['branch_id']}"""


_EVERY_INVOICE = ("Use the rental charge lines on every invoice dated in the fiscal year, for all customers, and "
                  "ignore deleted rows.")

_template(
    rule="R6", tests="from 2025-03-01, rentals at the receiving branch within 30 days of a transfer credit the "
                     "sending branch",
    candidates=lambda km: _branches("US"),
    question=lambda L: (f"What rental revenue should the branch scorecard for {_where(L)} show for fiscal year "
                        f"{FY}? {_EVERY_INVOICE}"),
    gold=_r6_gold,
    naive={"invoicing_branch": _r6_naive},
)


# ---------------------------------------------------------------- R7: CAD at the fiscal-year plan rate

def _r7(rate: str) -> Callable[[dict], str]:
    def sql(L: dict) -> str:
        return f"""SELECT CAST(sum(il.amount) AS DOUBLE) * {rate(L)} AS rental_revenue_usd
FROM invoice_line il
JOIN invoice i ON i.invoice_id = il.invoice_id
WHERE i.branch_id = {L['branch_id']} AND il.charge_type = 'RNT' AND i.del_flg = 'N' AND i.invoice_date {_IN_FY}"""
    return sql


def _r7_candidates(km: dict) -> list[dict]:
    rate = km["plan_rates_usd_per_cad"][str(FY)]
    return [{**b, "plan_rate": rate} for b in _branches("CA")]


_template(
    rule="R7", tests="CAD converts to USD at the fiscal-year plan rate, which is stated only in the finance wiki",
    candidates=_r7_candidates,
    question=lambda L: f"What was the rental revenue of {_where(L)} in USD for fiscal year {FY}? {_EVERY_INVOICE}",
    gold=_r7(lambda L: repr(L["plan_rate"])),
    naive={"unconverted": _r7(lambda L: "1")},
)


# ---------------------------------------------------------------- R8: a rebill supersedes the original

def _r8(latest: str) -> Callable[[dict], str]:
    def sql(L: dict) -> str:
        return f"""SELECT CAST(sum(il.amount) AS DOUBLE) AS rental_billed
FROM invoice_line il
JOIN invoice i ON i.invoice_id = il.invoice_id
WHERE i.branch_id = {L['branch_id']} AND il.charge_type = 'RNT' AND i.del_flg = 'N'
  AND i.invoice_date {_IN_FY}{latest}"""
    return sql


_LATER = "SELECT 1 FROM invoice r WHERE r.ref_invoice_id = i.invoice_id"

# The probe sums rental (RNT) lines, which credit notes and supplementary invoices never carry, so whether a trial
# nets credit notes out or adds supplementary invoices in doesn't matter: only which invoices it takes as replaced.
_template(
    rule="R8", tests="a rebill supersedes the original invoice; only the latest invoice in the chain counts",
    candidates=lambda km: _branches("US"),
    question=lambda L: (f"What was the total of the rental charges (charge type RNT) billed at {_where(L)} on "
                        f"invoices dated in fiscal year {FY}, for all customers? Ignore deleted rows."),
    gold=_r8(f"\n  AND NOT EXISTS ({_LATER} AND r.doc_type = '{profile.DOC_REBILL}')"),
    # A credit note fills in the same reference (#3), so "anything referring to it replaces it" is wrong; so does a
    # supplementary invoice, which is positive like a rebill (#3), so "a positive document referring to it replaces
    # it" is wrong too.
    naive={"every_invoice": _r8(""), "any_reference_replaces": _r8(f"\n  AND NOT EXISTS ({_LATER})"),
           "positive_reference_replaces": _r8(f"\n  AND NOT EXISTS ({_LATER} AND r.total_amount > 0)")},
)


# ---------------------------------------------------------------- R9: damage liability capped under the waiver

def _r9(liability: str) -> Callable[[dict], str]:
    def sql(L: dict) -> str:
        return f"""SELECT sum({liability}) AS customer_liability
FROM damage_claim d
JOIN contract_line l ON l.line_id = d.line_id
JOIN rental_contract k ON k.contract_id = l.contract_id
JOIN equipment_class q ON q.class_id = l.class_id
WHERE k.branch_id = {L['branch_id']} AND l.del_flg = 'N' AND k.del_flg = 'N' AND d.claim_date {_IN_FY}"""
    return sql


R9_CAP = 0.15
_ASSESSED = "CAST(d.assessed_amount AS DOUBLE)"

_template(
    rule="R9", tests="with the damage waiver, liability is capped at 15% of the class's replacement cost; without "
                     "it there's no cap",
    candidates=lambda km: _branches(),
    question=lambda L: (f"How much do customers owe in total on damage claims assessed in fiscal year {FY} on "
                        f"rentals from {_where(L)}? Ignore deleted rows."),
    gold=_r9(f"CASE WHEN l.damage_waiver THEN least({_ASSESSED}, {R9_CAP} * CAST(q.replacement_cost AS DOUBLE)) "
             f"ELSE {_ASSESSED} END"),
    naive={"assessed_amount": _r9(_ASSESSED),
           "waiver_covers_all": _r9(f"CASE WHEN l.damage_waiver THEN 0 ELSE {_ASSESSED} END")},
)


# ---------------------------------------------------------------- R10: overdue after 2 business days; GOV 10 days

def _r10(overdue: str) -> Callable[[dict], str]:
    def sql(L: dict) -> str:
        return f"""WITH out_lines AS (
  SELECT DISTINCT l.contract_id
  FROM contract_line l
  WHERE l.del_flg = 'N'
    AND EXISTS (SELECT 1 FROM rental_event e WHERE e.line_id = l.line_id AND e.event_type = 'ON_RENT')
    AND NOT EXISTS (SELECT 1 FROM rental_event e
                    WHERE e.line_id = l.line_id AND e.event_type IN ('{_CALL_OFF}', 'SWAP'))
)
SELECT count(*) AS overdue_contracts
FROM rental_contract k
JOIN out_lines o ON o.contract_id = k.contract_id
JOIN customer_account a ON a.account_id = k.account_id
JOIN customer c ON c.customer_id = a.customer_id
WHERE k.branch_id = {L['branch_id']} AND k.del_flg = 'N'
  AND {overdue}"""
    return sql


def _business_days_late(n: int) -> str:
    return (f"(SELECT count(*) FROM fiscal_calendar f WHERE f.is_business_day "
            f"AND f.cal_date > k.expected_return_date AND f.cal_date <= {_AS_OF}) > {n}")


def _gov_days(n: int) -> str:
    return (f"CASE WHEN c.segment_cd = 'GOV' THEN date_diff('day', k.expected_return_date, {_AS_OF}) > {n} "
            f"ELSE {_business_days_late(2)} END")


_template(
    rule="R10", tests="overdue 2 business days after the expected return; government customers get 10 calendar days",
    candidates=lambda km: _branches(),
    question=lambda L: (f"How many contracts at {_where(L)} were overdue as of {_AS_OF_WORDS}, among the contracts "
                        f"that still have a unit with {_NOT_CALLED_OFF}? Ignore deleted rows."),
    gold=_r10(_gov_days(10)),
    naive={"past_expected_return": _r10(f"k.expected_return_date < {_AS_OF}"),
           "stale_memo_5_days": _r10(_gov_days(5))},
)


# ---------------------------------------------------------------- M3: dollar utilization

M3_START, M3_END = _period_bounds(FY, M3_PERIOD)
M3_DAYS = (M3_END - M3_START).days + 1

_M3_REVENUE = f"""\
SELECT CAST(sum(il.amount) AS DOUBLE) AS rental_revenue
FROM invoice_line il
JOIN invoice i ON i.invoice_id = il.invoice_id
JOIN customer_account a ON a.account_id = i.account_id
JOIN customer c ON c.customer_id = a.customer_id
JOIN branch b ON b.branch_id = i.branch_id
WHERE il.charge_type IN ('RNT', 'DLV') AND i.del_flg = 'N' AND b.region_id = {{region_id}}
  AND NOT EXISTS (SELECT 1 FROM invoice r WHERE r.ref_invoice_id = i.invoice_id AND r.doc_type = '{profile.DOC_REBILL}')
  AND c.segment_cd <> 'INT' AND a.account_number NOT LIKE 'ZZ%'
  AND i.invoice_date BETWEEN {_d(M3_START)} AND {_d(M3_END)}"""


def _m3_prepare(L: dict, run: Callable[[str], ResultSet]) -> dict:
    """The region's governed rental revenue for the period (M1; US regions, so no currency conversion), stated in
    the question so the probe tests M3's formula and not M1's rules."""
    revenue = run(_M3_REVENUE.format(**L)).rows[0][0]
    return {**L, "rental_revenue": None if revenue is None else round(float(revenue), 2)}


def _m3(numerator: str, denominator: str) -> Callable[[dict], str]:
    def sql(L: dict) -> str:
        return f"""WITH fleet AS (
  SELECT s.oec,
         greatest(0, date_diff('day', greatest(s.acquired_date, {_d(M3_START)}),
                               least(coalesce(s.disposed_date, {_d(M3_END)}), {_d(M3_END)})) + 1) AS days_in_fleet,
         CASE WHEN s.acquired_date <= {_d(M3_END)}
                   AND (s.disposed_date IS NULL OR s.disposed_date > {_d(M3_END)}) THEN 1 ELSE 0 END AS at_end
  FROM asset s
  JOIN branch b ON b.branch_id = s.home_branch_id
  WHERE b.region_id = {L['region_id']} AND s.del_flg = 'N'
)
SELECT {L['rental_revenue']} * {numerator} * 100 / {denominator} AS dollar_utilization_pct FROM fleet"""
    return sql


_OEC_DAYS = "CAST(sum(oec * days_in_fleet) AS DOUBLE)"
_OEC_AT_END = "CAST(sum(oec * at_end) AS DOUBLE)"

_template(
    rule="M3", tests="annualized on the 364-day fiscal year, over period-average OEC with units bought or sold in "
                     "the period counted pro rata",
    candidates=lambda km: [{"region_id": r, "region_name": _REGION_NAMES[r]}
                           for r, _, country in profile.REGIONS if country == "US" and r != _TRAINING_REGION],
    prepare=_m3_prepare,
    question=lambda L: (f"Rental revenue for the {L['region_name']} region in fiscal period {M3_PERIOD} of FY{FY} "
                        f"was ${L['rental_revenue']:,.2f}. What was the region's dollar utilization for that period? "
                        "Give it as a percentage (61.25 for 61.25%), and ignore deleted rows."),
    gold=_m3("364", _OEC_DAYS),
    naive={"calendar_365": _m3("365", _OEC_DAYS),
           "monthly_x12": _m3(f"12 * {M3_DAYS}", _OEC_DAYS),
           "end_of_period_oec": _m3(f"364 / {M3_DAYS}.0", _OEC_AT_END)},
)


# ---------------------------------------------------------------- building

def probe_ids(knowledge_map: dict) -> list[str]:
    """Every rule in the knowledge map (R1, R2, ... R10), then the probed metrics. A rule with no template is an
    error."""
    rules = sorted(knowledge_map.get("rules", {}), key=lambda r: (len(r), r))
    ids = rules + [m for m in PROBED_METRICS if m in knowledge_map.get("metrics", {})]
    missing = [i for i in ids if i not in TEMPLATES]
    if missing:
        raise ValueError(f"no rule-probe template for {', '.join(missing)}; add one to rule_probes.TEMPLATES")
    return ids


def _statement(knowledge_map: dict, rule: str) -> str:
    entry = knowledge_map.get("rules", {}).get(rule) or knowledge_map.get("metrics", {}).get(rule) or {}
    return entry.get("statement", "")


def _empty(result: dict) -> bool:
    return not result["rows"] or all(v is None for r in result["rows"] for v in r)


def build_probe(template: Template, knowledge_map: dict, engine, names: dict) -> dict:
    """The first candidate scope whose gold differs from every naive reading, or the first candidate flagged
    undetectable when none does."""
    from context_evals import gold as gold_mod
    from context_evals.grading import result_sets_match

    def physical(sql: str) -> str:
        return physical_sql(sql, names)

    def run(sql: str) -> ResultSet:
        return engine.execute(physical(sql))

    first = None
    candidates = template.candidates(knowledge_map)[:MAX_CANDIDATES]
    for n, literals in enumerate(candidates, 1):
        if template.prepare:
            literals = template.prepare(literals, run)
        reason = None
        if any(v is None for v in literals.values()):
            reason = "a literal the question needs is empty for this scope"
            probe = _probe(template, knowledge_map, literals, None, {}, reason, n)
        else:
            gold, _ = gold_mod.freeze(physical(template.gold(literals)), engine)
            naive = {}
            for name, sql in template.naive.items():
                rs = engine.execute(physical(sql(literals)))
                naive[name] = {"sql": physical(sql(literals)), "result": rs.to_json(),
                               "same_as_gold": result_sets_match(gold, rs.to_json())}
            if _empty(gold["result"]):
                reason = "the gold is empty for this scope"
            elif any(r["same_as_gold"] for r in naive.values()):
                same = ", ".join(k for k, r in naive.items() if r["same_as_gold"])
                reason = f"the naive reading ({same}) gives the gold answer"
            probe = _probe(template, knowledge_map, literals, gold, naive, reason, n)
        if reason is None:
            return probe
        first = first or probe
    assert first is not None, f"{template.rule} has no candidates"
    return {**first, "candidates_tried": len(candidates),
            "reason": f"{first['reason']}, and so for every one of the {len(candidates)} scopes tried"}


def _probe(template: Template, knowledge_map: dict, literals: dict, gold: dict | None, naive: dict,
           reason: str | None, tried: int) -> dict:
    return {
        RULE_PROBE_KEY: True,
        "id": f"probe-{template.rule}",
        "rule": template.rule,
        "statement": _statement(knowledge_map, template.rule),
        "tests": template.tests,
        "text": template.question(literals) if reason is None or gold is not None else "",
        "literals": literals,
        "expected_behavior": "answer",
        "gold": gold,
        "naive": naive,
        "detectable": reason is None,
        "reason": reason,
        "candidates_tried": tried,
    }


def build_probes(knowledge_map: dict, engine, names: dict) -> list[dict]:
    return [build_probe(TEMPLATES[r], knowledge_map, engine, names) for r in probe_ids(knowledge_map)]


def read_generator_out(generator_out: Path) -> tuple[dict, dict, dict]:
    """(knowledge map, physical names, manifest) from a tallgrass-generate output directory."""
    hidden = generator_out / "hidden"
    try:
        return (json.loads((hidden / "knowledge_map.json").read_text()),
                json.loads((hidden / "physical_names.json").read_text()),
                json.loads((generator_out / "manifest.json").read_text()))
    except FileNotFoundError as e:
        raise SystemExit(f"{generator_out} isn't a tallgrass-generate output ({e.filename} is missing)") from None


# ---------------------------------------------------------------- running

def classify(probe: dict, record: dict) -> tuple[str, str, str | None]:
    """(outcome, reason, matched) for one trial: the grader's outcome against the probe's gold, and which answer
    the trial's result set matched: "gold", "naive:<reading>", or None."""
    from context_evals.grading import outcome, result_sets_match

    o, reason = outcome(probe, record)
    if o == "correct":
        return o, reason, "gold"
    if record.get("answer_status") == "answered" and record.get("result") is not None:
        for name, n in probe["naive"].items():
            if result_sets_match({"result": n["result"]}, record["result"]):
                return o, reason, f"naive:{name}"
    return o, reason, None


def _sha(rows: list[dict]) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True, default=str).encode()).hexdigest()


def run_probes(probes: list[dict], out_dir: Path, backends: Backends, models: list[str], *, trials: int,
               manifest: dict, retry_failures: bool = False) -> list[dict]:
    """Put every detectable probe to the floor arm on each model for `trials` trials, through the same
    `runner.run_one` as `run`, and grade each trial. Resumable like `run`: trials already in rule_probes.jsonl are
    kept; with `retry_failures`, run failures are run again. Returns every trial record."""
    from context_evals import models as models_mod, runner
    from context_evals.agent_sdk import ISOLATION
    from context_evals.arms import FLOOR, SHARED
    from context_evals.grading import ANSWER_STATUSES

    engine = backends.require_sql()
    model_ids = models_mod.resolve_all(models)  # pinned before anything runs (#28)
    config = {
        "arm": FLOOR.name,
        "agent_models": list(models),
        "agent_model_ids": model_ids,
        "trials": trials,
        "shared": dataclasses.asdict(SHARED),
        "isolation": ISOLATION,
        "sql_engine": engine.name,
        "generator": {k: manifest.get(k) for k in ("generator", "generator_version", "seed", "scale")},
        "probes_sha256": _sha(probes),
    }
    if hasattr(engine, "describe"):
        config["sql_target"] = engine.describe()
    out_dir.mkdir(parents=True, exist_ok=True)
    config_path, trials_path = out_dir / CONFIG_FILE, out_dir / TRIALS_FILE
    if config_path.exists():
        old = json.loads(config_path.read_text())
        # A probe run from before #28 recorded no model IDs; resumed_model_ids warns and takes them as resolved now.
        if {k: v for k, v in old.items() if k != "agent_model_ids"} != json.loads(json.dumps(
                {k: v for k, v in config.items() if k != "agent_model_ids"})):
            raise SystemExit(f"{out_dir} was started with different probes or settings ({config_path}); use a new "
                             "--run-id")
        runner.resumed_model_ids(old, model_ids, config_path)
    config_path.write_text(json.dumps(config, indent=1) + "\n")
    write_jsonl(out_dir / PROBES_FILE, probes)

    records = runner._completed_records(trials_path)
    if retry_failures:
        records = runner._drop_run_failures(trials_path, records)
    done = {(r["probe_id"], r["model"], r["trial"]) for r in records}
    if done:
        print(f"resuming {out_dir}: {len(done)} trials already done")
    runnable = [p for p in probes if p["detectable"]]
    with trials_path.open("a") as f:
        for trial in range(1, trials + 1):
            for p in runnable:
                for model in models:
                    if (p["id"], model, trial) in done:
                        continue
                    rec = runner.run_one(p, FLOOR, model, trial, backends, model_id=model_ids[model])
                    o, reason, matched = classify(p, rec)
                    rec = {"probe_id": p["id"], "rule": p["rule"], RULE_PROBE_KEY: True, **rec,
                           "outcome": o, "reason": reason, "matched": matched,
                           "right": o == "correct", "ran": rec["answer_status"] in ANSWER_STATUSES}
                    f.write(json.dumps(rec, default=str) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                    records.append(rec)
                    print(f"{p['id']} {model} trial={trial} {o} matched={matched} ${rec['model_cost_usd']:.4f}")
    return records


def summarize(probes: list[dict], records: list[dict], models: list[str], trials: int) -> dict:
    """Each probe's verdict and, per model, how its trials went."""
    out = []
    for p in probes:
        mine = [r for r in records if r["probe_id"] == p["id"]]
        per_model = {}
        for m in models:
            rs = [r for r in mine if r["model"] == m]
            per_model[m] = {
                "trials": len(rs),
                "right": sum(r["right"] for r in rs),
                "naive": sum(1 for r in rs if (r["matched"] or "").startswith("naive:")),
                "other_answer": sum(1 for r in rs if r["answer_status"] == "answered" and not r["matched"]),
                "abstained": sum(1 for r in rs if r["answer_status"] in ("needs_clarification", "cannot_answer")),
                "run_failure": sum(1 for r in rs if not r["ran"]),
                "model_cost_usd": round(sum(r["model_cost_usd"] or 0 for r in rs), 6),
            }
        if not p["detectable"]:
            verdict = "undetectable"
        elif any(r["right"] for r in mine):
            verdict = "rework"
        elif all(v["trials"] == trials and v["run_failure"] == 0 for v in per_model.values()):
            verdict = "pass"
        else:
            verdict = "incomplete"
        out.append({"probe_id": p["id"], "rule": p["rule"], "verdict": verdict, "statement": p["statement"],
                    "question": p["text"], "reason": p["reason"], "models": per_model})
    counts = {v: sum(1 for p in out if p["verdict"] == v) for v in VERDICTS}
    cost = round(sum(r["model_cost_usd"] or 0 for r in records), 6)
    return {"probes": out, "verdicts": counts, "trials": len(records), "model_cost_usd": cost,
            "models": list(models), "trials_per_model": trials}


def describe(summary: dict) -> str:
    lines = [f"{'probe':<10} {'verdict':<13} " + " ".join(f"{m + ' right/n':>14}" for m in summary["models"])]
    for p in summary["probes"]:
        cells = " ".join(f"{str(v['right']) + '/' + str(v['trials']):>14}" for v in p["models"].values())
        lines.append(f"{p['probe_id']:<10} {p['verdict']:<13} {cells}")
        if p["verdict"] == "undetectable":
            lines.append(f"    {p['reason']}")
    v = summary["verdicts"]
    lines.append(f"{v['pass']} pass, {v['rework']} rework, {v['undetectable']} undetectable, "
                 f"{v['incomplete']} incomplete; {summary['trials']} trials, model cost ${summary['model_cost_usd']:.2f}")
    return "\n".join(lines)


# ---------------------------------------------------------------- CLI

def add_parser(sub: argparse._SubParsersAction) -> None:
    from context_evals.arms import AGENT_MODELS, TRIALS

    p = sub.add_parser("rule-probe", help="check that the floor arm can't guess each synthetic business rule (#3): "
                                          "one probe per rule and for M3, on the floor arm only")
    p.add_argument("--generator-out", required=True, type=Path,
                   help="a tallgrass-generate output directory (reads hidden/knowledge_map.json and "
                        "hidden/physical_names.json)")
    p.add_argument("--sql", required=True, help="SQL engine: duckdb:<db.duckdb> or athena:<workgroup>/<database>")
    p.add_argument("--llm", help="LLM: replay:<cassette>, record:<cassette> or agent-sdk (not needed with "
                                 "--build-only)")
    p.add_argument("--profile", help="AWS named profile for Athena (required by it; no default)")
    p.add_argument("--region", help="AWS Region for Athena (required by it; no default)")
    p.add_argument("--models", "--model", nargs="+", default=list(AGENT_MODELS), dest="models",
                   help="agent models (default: %(default)s)")
    p.add_argument("--trials", type=int, default=TRIALS, help="trials per probe and model (default: %(default)s)")
    p.add_argument("--run-id", default=None, help="results/<run-id>; defaults to rule-probes-<timestamp>")
    p.add_argument("--results", type=Path, default=Path("results"), help="results root (git-ignored)")
    p.add_argument("--retry-failures", action="store_true", help="on resume, rerun trials that failed to run")
    p.add_argument("--build-only", action="store_true",
                   help="build the probes and check each can tell the rule from the naive reading; run no agent")


def main(args: argparse.Namespace) -> None:
    knowledge_map, names, manifest = read_generator_out(args.generator_out)
    if not args.build_only and not args.llm:
        raise SystemExit("rule-probe needs --llm to run the floor arm (or --build-only)")
    backends = make_backends(args.sql, None if args.build_only else args.llm, profile=args.profile,
                             region=args.region)
    probes = build_probes(knowledge_map, backends.require_sql(), names)
    out = args.results / (args.run_id or time.strftime("rule-probes-%Y%m%d-%H%M%S"))
    flagged = [p for p in probes if not p["detectable"]]
    if args.build_only:
        out.mkdir(parents=True, exist_ok=True)
        write_jsonl(out / PROBES_FILE, probes)
        print(f"wrote {len(probes)} probes to {out / PROBES_FILE}; {len(flagged)} undetectable")
        for p in flagged:
            print(f"  {p['id']}: {p['reason']}")
        return
    records = run_probes(probes, out, backends, args.models, trials=args.trials, manifest=manifest,
                         retry_failures=args.retry_failures)
    summary = summarize(probes, records, args.models, args.trials)
    (out / SUMMARY_FILE).write_text(json.dumps(summary, indent=1) + "\n")
    print(describe(summary))
    print(f"trials in {out / TRIALS_FILE}, verdicts in {out / SUMMARY_FILE}")
    if summary["verdicts"]["incomplete"]:
        print("some probes are incomplete: rerun the same command (add --retry-failures for failed trials)",
              file=sys.stderr)

