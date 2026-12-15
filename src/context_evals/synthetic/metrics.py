# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The metrics YAML (arm E's knowledge source), in the style of dbt MetricFlow.

It holds only the governed definitions of M1-M4. Each metric also carries
`meta.sql`: a reference DuckDB query that computes it, with `{{ name }}`
parameters. The SQL is written here in the clean core's names and emitted in
the warehouse's physical names (naming.py), as are the semantic models' refs and
expressions. `{{ plan_rates }}` is a VALUES list of
(fiscal_year, usd_per_cad) that the caller supplies from the Finance wiki.

R5, R7 and R8 appear here only as logic in the SQL and filters (the branch
900 filter, the plan-rate join, the rebill filter). No description or label
explains them, and the rates aren't here, so the YAML doesn't state those rules
in prose.
"""

from __future__ import annotations

import re

import yaml

from context_evals.synthetic import naming
from context_evals.synthetic.naming import physical_sql
from context_evals.synthetic.profile import DOC_REBILL, END, START, TRAINING_BRANCH

_PERIOD = {
    "period_start": {"type": "date", "default": START.isoformat(), "description": "First day of the period."},
    "period_end": {"type": "date", "default": END.isoformat(), "description": "Last day of the period."},
}

# Invoices that count: live, and not superseded by a rebill. A credit note or a supplementary invoice refers to an
# invoice too, but doesn't replace it. Both count; neither carries a charge M1 takes (RNT, DLV), though a
# supplementary invoice's RNT or DLV line would count like any live invoice's.
_LATEST_INVOICES = f"""\
latest_invoice AS (
  SELECT i.* FROM invoice i
  WHERE i.del_flg = 'N'
    AND NOT EXISTS (SELECT 1 FROM invoice r WHERE r.ref_invoice_id = i.invoice_id AND r.doc_type = '{DOC_REBILL}')
)"""

_EXTERNAL = "c.segment_cd <> 'INT' AND a.account_number NOT LIKE 'ZZ%'"

_RENTAL_REVENUE_SQL = f"""\
WITH plan_rate(fiscal_year, usd_per_cad) AS (VALUES {{{{ plan_rates }}}}),
{_LATEST_INVOICES}
SELECT sum(il.amount * CASE WHEN i.currency = 'CAD' THEN pr.usd_per_cad ELSE 1 END) AS rental_revenue_usd
FROM invoice_line il
JOIN latest_invoice i USING (invoice_id)
JOIN fiscal_calendar f ON f.cal_date = i.invoice_date
LEFT JOIN plan_rate pr ON pr.fiscal_year = f.fiscal_year
JOIN customer_account a ON a.account_id = i.account_id
JOIN customer c ON c.customer_id = a.customer_id
WHERE il.charge_type IN ('RNT', 'DLV')
  AND i.branch_id <> {TRAINING_BRANCH}
  AND {_EXTERNAL}
  AND i.invoice_date BETWEEN DATE '{{{{ period_start }}}}' AND DATE '{{{{ period_end }}}}'"""

_FLEET_DAYS = f"""\
p AS (SELECT DATE '{{{{ period_start }}}}' AS ps, DATE '{{{{ period_end }}}}' AS pe),
fleet AS (
  SELECT a.asset_id, a.oec,
         greatest(0, least(coalesce(a.disposed_date, p.pe), p.pe) - greatest(a.acquired_date, p.ps) + 1) AS days
  FROM asset a, p
  WHERE a.del_flg = 'N' AND a.home_branch_id <> {TRAINING_BRANCH}
)"""

_TIME_UTILIZATION_SQL = f"""\
WITH {_FLEET_DAYS},
ev AS (
  SELECT line_id,
         min(event_ts) FILTER (WHERE event_type = 'ON_RENT')::DATE AS on_rent,
         max(event_ts) FILTER (WHERE event_type = 'RETURN')::DATE AS returned
  FROM rental_event GROUP BY line_id
),
on_rent AS (
  SELECT sum(greatest(0, least(coalesce(ev.returned + 1, p.pe), p.pe) - greatest(ev.on_rent, p.ps) + 1)) AS days
  FROM ev
  JOIN contract_line l USING (line_id)
  JOIN rental_contract k ON k.contract_id = l.contract_id, p
  WHERE ev.on_rent IS NOT NULL AND l.del_flg = 'N' AND k.del_flg = 'N' AND k.branch_id <> {TRAINING_BRANCH}
),
long_shop AS (
  SELECT sum(greatest(0, least(coalesce(w.closed_date, p.pe), p.pe) - greatest(w.opened_date, p.ps) + 1)) AS days
  FROM service_work_order w JOIN fleet USING (asset_id), p
  WHERE coalesce(w.closed_date, p.pe) - w.opened_date > 3
)
SELECT on_rent.days / ((SELECT sum(days) FROM fleet) - coalesce(long_shop.days, 0)) AS time_utilization
FROM on_rent, long_shop"""

_DOLLAR_UTILIZATION_SQL = f"""\
WITH revenue AS (
{_RENTAL_REVENUE_SQL}
),
{_FLEET_DAYS}
SELECT (SELECT rental_revenue_usd FROM revenue) * 364 / sum(oec * days) AS dollar_utilization
FROM fleet"""

_ACTIVE_CUSTOMERS_SQL = f"""\
WITH RECURSIVE up(account_id, top_id, parent_id) AS (
  SELECT account_id, account_id, parent_account_id FROM customer_account
  UNION ALL
  SELECT up.account_id, p.account_id, p.parent_account_id
  FROM up JOIN customer_account p ON p.account_id = up.parent_id
),
top_account AS (SELECT account_id, top_id FROM up WHERE parent_id IS NULL),
{_LATEST_INVOICES},
periods AS (
  SELECT DISTINCT period_start FROM fiscal_calendar WHERE period_start <= DATE '{{{{ as_of }}}}'
  ORDER BY period_start DESC LIMIT 13
)
SELECT count(DISTINCT t.top_id) AS active_customers
FROM latest_invoice i
JOIN rental_contract k ON k.contract_id = i.contract_id
JOIN customer_account a ON a.account_id = i.account_id
JOIN customer c ON c.customer_id = a.customer_id
JOIN top_account t ON t.account_id = a.account_id
WHERE k.del_flg = 'N' AND i.branch_id <> {TRAINING_BRANCH}
  AND {_EXTERNAL}
  AND i.invoice_date BETWEEN (SELECT min(period_start) FROM periods) AND DATE '{{{{ as_of }}}}'"""


def _meta(sql: str, parameters: dict) -> dict:
    return {"governed": True, "certified_by": "Finance", "parameters": parameters, "sql": sql}


METRICS = {
    "version": 2,
    "semantic_models": [
        {
            "name": "invoice_lines",
            "description": "Invoice lines.",
            "model": "ref('invoice_line')",
            "defaults": {"agg_time_dimension": "invoice_date"},
            "entities": [
                {"name": "invoice_line", "type": "primary", "expr": "invoice_line_id"},
                {"name": "invoice", "type": "foreign", "expr": "invoice_id"},
                {"name": "account", "type": "foreign", "expr": "invoice.account_id"},
                {"name": "branch", "type": "foreign", "expr": "invoice.branch_id"},
            ],
            "dimensions": [
                {"name": "invoice_date", "type": "time", "type_params": {"time_granularity": "day"},
                 "expr": "invoice.invoice_date"},
                {"name": "charge_type", "type": "categorical", "expr": "charge_type"},
                {"name": "currency", "type": "categorical", "expr": "invoice.currency"},
            ],
            "measures": [
                {"name": "rental_revenue_usd", "agg": "sum",
                 "description": "RNT and DLV amounts, in USD.",
                 "expr": "amount * CASE WHEN invoice.currency = 'CAD' THEN plan_rate.usd_per_cad ELSE 1 END",
                 "filter": "charge_type IN ('RNT', 'DLV')"},
            ],
        },
        {
            "name": "fleet_days",
            "description": "One row per fleet unit and day it was in the fleet.",
            "model": "ref('asset')",
            "entities": [{"name": "asset", "type": "primary", "expr": "asset_id"}],
            "dimensions": [{"name": "home_branch_id", "type": "categorical", "expr": "home_branch_id"}],
            "measures": [
                {"name": "available_days", "agg": "sum",
                 "description": "Days in the fleet, less days in service work orders longer than 3 days."},
                {"name": "oec_days", "agg": "sum", "description": "OEC times days in the fleet (pro rata OEC)."},
            ],
        },
        {
            "name": "rental_days",
            "description": "One row per contract line and day it was on rent.",
            "model": "ref('contract_line')",
            "entities": [
                {"name": "contract_line", "type": "primary", "expr": "line_id"},
                {"name": "contract", "type": "foreign", "expr": "contract_id"},
                {"name": "asset", "type": "foreign", "expr": "asset_id"},
            ],
            "measures": [
                {"name": "on_rent_days", "agg": "sum",
                 "description": "Days from on-rent through the return, plus one inspection day."},
            ],
        },
        {
            "name": "invoices",
            "description": "Invoices.",
            "model": "ref('invoice')",
            "defaults": {"agg_time_dimension": "invoice_date"},
            "entities": [
                {"name": "invoice", "type": "primary", "expr": "invoice_id"},
                {"name": "contract", "type": "foreign", "expr": "contract_id"},
                {"name": "account", "type": "foreign", "expr": "account_id"},
                {"name": "branch", "type": "foreign", "expr": "branch_id"},
            ],
            "dimensions": [
                {"name": "invoice_date", "type": "time", "type_params": {"time_granularity": "day"},
                 "expr": "invoice_date"},
            ],
            "measures": [
                {"name": "active_parent_accounts", "agg": "count_distinct",
                 "description": "Distinct top-level parent accounts with an invoiced contract."},
            ],
        },
    ],
    "metrics": [
        {
            "name": "rental_revenue",
            "label": "Rental revenue",
            "description": (
                "Rental-charge invoice lines including delivery, excluding damage waiver, fuel and "
                "environmental fees, in USD. Excludes internal customers (segment INT or an account number "
                "starting with ZZ)."),
            "type": "simple",
            "type_params": {"measure": "rental_revenue_usd"},
            "filter": ("{{ Dimension('invoice__del_flg') }} = 'N' AND {{ Dimension('branch__branch_id') }} <> 900 "
                       "AND {{ Dimension('customer__segment_cd') }} <> 'INT' "
                       "AND {{ Dimension('account__account_number') }} NOT LIKE 'ZZ%'"),
            "meta": _meta(_RENTAL_REVENUE_SQL, dict(_PERIOD)),
        },
        {
            "name": "time_utilization",
            "label": "Time utilization",
            "description": (
                "On-rent days divided by available days. On-rent days run from on-rent through the "
                "return plus one inspection day. Available days are days in the fleet, excluding days "
                "in a service work order that lasted longer than 3 days. Internal rentals are included."),
            "type": "ratio",
            "type_params": {"numerator": "on_rent_days", "denominator": "available_days"},
            "meta": _meta(_TIME_UTILIZATION_SQL, dict(_PERIOD)),
        },
        {
            "name": "dollar_utilization",
            "label": "Dollar utilization",
            "description": (
                "Rental revenue annualized on the 364-day fiscal year, divided by period-average "
                "original equipment cost (OEC). Units bought or sold during the period count pro rata."),
            "type": "derived",
            "type_params": {"expr": "rental_revenue * 364 / oec_days",
                            "metrics": [{"name": "rental_revenue"}], "measures": [{"name": "oec_days"}]},
            "meta": _meta(_DOLLAR_UTILIZATION_SQL, dict(_PERIOD)),
        },
        {
            "name": "active_customers",
            "label": "Active customers",
            "description": (
                "Customers with at least one invoiced contract in the last 13 fiscal periods: the fiscal "
                "period containing the as-of date and the 12 periods before it. Counted at the top-level "
                "parent account. Excludes internal customers (segment INT or an account number starting "
                "with ZZ)."),
            "type": "simple",
            "type_params": {"measure": "active_parent_accounts"},
            "meta": _meta(_ACTIVE_CUSTOMERS_SQL, {
                "as_of": {"type": "date", "default": END.isoformat(), "description": "As-of date."}}),
        },
    ],
}


def _physical(node, key: str | None = None):
    """The YAML with SQL, expressions and model refs in the warehouse's physical names."""
    if isinstance(node, dict):
        return {k: _physical(v, k) for k, v in node.items()}
    if isinstance(node, list):
        return [_physical(v, key) for v in node]
    if isinstance(node, str) and key in ("sql", "expr"):
        return physical_sql(node)
    if isinstance(node, str) and key == "model":
        return re.sub(r"ref\('(\w+)'\)", lambda m: f"ref('{naming.table(m.group(1))}')", node)
    return node


def metrics_yaml() -> str:
    return yaml.safe_dump(_physical(METRICS), sort_keys=False, width=110, allow_unicode=True)
