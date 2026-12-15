# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Distractor copies of the core tables: backups, staging copies, versions, test samples (issue #17).

Every core table gets a backup snapshot and a staging copy; ten get a version
(`_v2`, `_old`, ...) that changed something a careless reader would miss, and
eight get a sampled test copy. None carries column comments, as real copies
don't, so none states a rule. The conflicting metric marts are in marts.py.

The SQL is written in clean names and translated, like the marts.
"""

from __future__ import annotations

import datetime as dt

from context_evals.synthetic.marts import book_value
from context_evals.synthetic.naming import physical_sql
from context_evals.synthetic.naming import table as phys
from context_evals.synthetic.profile import END
from context_evals.synthetic.schema import TABLES
from context_evals.synthetic.write import Derived

# Each core table's own date, or how to reach one through its parent; None for timeless reference data.
_DATE_FILTER = {
    "region": None,
    "branch": "opened_date",
    "fiscal_calendar": "cal_date",
    "customer": "created_date",
    "customer_account": "opened_date",
    "sales_rep": "hire_date",
    "equipment_class": None,
    "asset": "acquired_date",
    "rate_card": "effective_from",
    "rental_contract": "opened_date",
    "contract_line": "contract_id IN (SELECT contract_id FROM rental_contract WHERE opened_date {op} {d})",
    "rental_event": "event_ts::DATE",
    "invoice": "invoice_date",
    "invoice_line": "invoice_id IN (SELECT invoice_id FROM invoice WHERE invoice_date {op} {d})",
    "payment": "payment_date",
    "damage_claim": "claim_date",
    "service_work_order": "opened_date",
    "asset_transfer": "transfer_date",
}

# Dimensions load in full every night; facts load incrementally.
_FACTS = {"rental_contract", "contract_line", "rental_event", "invoice", "invoice_line", "payment",
          "damage_claim", "service_work_order", "asset_transfer"}

_BACKUP_DATES = [dt.date(2024, 6, 30), dt.date(2024, 12, 31), dt.date(2025, 6, 30), dt.date(2025, 12, 31)]
STAGING_DAYS = 45


def _where(clean: str, op: str, d: dt.date) -> str | None:
    f = _DATE_FILTER[clean]
    if f is None:
        return None
    lit = f"DATE '{d.isoformat()}'"
    return f.format(op=op, d=lit) if "{op}" in f else f"{f} {op} {lit}"


def _backup(i: int, clean: str) -> tuple[Derived, dict]:
    d = _BACKUP_DATES[i % len(_BACKUP_DATES)]
    where = _where(clean, "<=", d)
    sql = f"SELECT * FROM {clean}" + (f" WHERE {where}" if where else "")
    if clean == "equipment_class":  # taken before the last replacement-cost update
        sql = "SELECT class_id, class_name, category, round(replacement_cost * 0.94, 2) AS replacement_cost " \
              "FROM equipment_class"
    name = f"{phys(clean)}_bkp_{d:%Y%m%d}"
    return Derived(name, "" if i % 3 else "Backup.", physical_sql(sql)), {"kind": "backup", "as_of": d.isoformat()}


def _staging(clean: str) -> tuple[Derived, dict]:
    t = next(t for t in TABLES if t.name == clean)
    cols = ", ".join(f"CAST({c.name} AS VARCHAR) AS {c.name}" for c in t.columns)
    since = END - dt.timedelta(days=STAGING_DAYS - 1)
    where = _where(clean, ">=", since) if clean in _FACTS else None
    sql = (f"SELECT {cols}, TIMESTAMP '{END.isoformat()} 02:00:00' AS load_ts, 'RMS' AS src_sys_cd FROM {clean}"
           + (f" WHERE {where}" if where else ""))
    return (Derived(f"stg_{phys(clean)}", "Staging: nightly load from the rental system.", physical_sql(sql)),
            {"kind": "staging"})


# (name, copies, comment, clean SQL, what changed)
_VERSIONS = [
    ("ord_hdr_v2", "rental_contract", "Contracts v2 (migration).",
     "SELECT contract_id, contract_no, account_id, branch_id, sales_rep_id, opened_date, expected_return_date, "
     "status_cd, closed_date, currency, del_flg FROM rental_contract WHERE opened_date <= DATE '2025-09-30'",
     "Migration stopped at 2025-09-30, so later contracts are missing; no PO or job site."),
    ("inv_hdr_v2", "invoice", "Invoices v2.",
     "SELECT invoice_id, invoice_no, contract_id, account_id, branch_id, invoice_date, due_date, currency, "
     "total_amount FROM invoice",
     "No rebill link and no delete flag: every invoice in a chain, and deleted ones, look live."),
    ("cust_mstr_v2", "customer", "Customer master v2.",
     "SELECT customer_id, customer_name, CASE segment_cd WHEN 'CON' THEN 'CONTRACTOR' WHEN 'IND' THEN 'INDUSTRIAL' "
     "WHEN 'GOV' THEN 'GOVERNMENT' WHEN 'HOM' THEN 'HOMEOWNER' ELSE 'OTHER' END AS segment_cd, home_branch_id, "
     "sales_rep_id, created_date FROM customer WHERE del_flg = 'N'",
     "Long segment names; the internal segment is folded into OTHER."),
    ("ast_mstr_v2", "asset", "Fleet v2.",
     f"SELECT asset_id, serial_no, class_id, home_branch_id, acquired_date, oec, "
     f"round({book_value('asset')}, 2) AS book_val "
     f"FROM asset WHERE disposed_date IS NULL AND del_flg = 'N'",
     "Current fleet only (disposed units dropped), with a book value."),
    ("inv_ln_usd_v1", "invoice_line", "Invoice lines in USD.",
     "SELECT il.invoice_line_id, il.invoice_id, il.charge_type, "
     "round(il.amount * CASE WHEN i.currency = 'CAD' THEN 0.75 ELSE 1 END, 2) AS amt_usd "
     "FROM invoice_line il JOIN invoice i USING (invoice_id)",
     "CAD converted at a flat 0.75."),
    ("ord_evt_v2", "rental_event", "Rental events v2.",
     "SELECT * FROM rental_event WHERE event_type IN ('ON_RENT', 'RETURN')",
     "Only on-rent and return events: no call-offs, notices, pickups or swaps."),
    ("brnch_old", "branch", "",
     "SELECT * FROM branch WHERE opened_date < DATE '2015-01-01'",
     "Branches opened before 2015 only."),
    ("rt_crd_2024", "rate_card", "Rate card.",
     "SELECT * FROM rate_card WHERE effective_from < DATE '2025-01-01'",
     "2024 rates only."),
    ("cust_acct_v2", "customer_account", "Accounts (flattened).",
     "SELECT a.account_id, a.account_number, a.customer_id, p.account_number AS parent_account_no, a.account_name, "
     "a.currency, a.credit_limit FROM customer_account a LEFT JOIN customer_account p "
     "ON p.account_id = a.parent_account_id WHERE a.del_flg = 'N'",
     "Parent account number instead of the parent key; only one level of the hierarchy."),
    ("svc_wo_v2", "service_work_order", "Work orders v2.",
     "SELECT work_order_id, asset_id, branch_id, wo_type, opened_date, closed_date, "
     "closed_date - opened_date AS dur_days FROM service_work_order WHERE closed_date IS NOT NULL",
     "Closed work orders only."),
]

# Sampled test copies: every 7th row by key.
_TEST_COPIES = ["rental_contract", "contract_line", "invoice", "invoice_line", "customer", "asset",
                "rental_event", "payment"]


def distractors() -> list[tuple[Derived, dict]]:
    """Each copy with its knowledge-map entry (role, kind, the core table it copies)."""
    out: list[tuple[Derived, dict]] = []
    for i, t in enumerate(TABLES):
        for d, info in (_backup(i, t.name), _staging(t.name)):
            out.append((d, {**info, "of": phys(t.name)}))
    for name, clean, comment, sql, change in _VERSIONS:
        out.append((Derived(name, comment, physical_sql(sql)),
                    {"kind": "version", "of": phys(clean), "change": change}))
    for clean in _TEST_COPIES:
        key = next(t for t in TABLES if t.name == clean).columns[0].name
        out.append((Derived(f"{phys(clean)}_test", "", physical_sql(f"SELECT * FROM {clean} WHERE {key} % 7 = 0")),
                    {"kind": "test_sample", "of": phys(clean)}))
    return [(d, {"role": "distractor", **info}) for d, info in out]
