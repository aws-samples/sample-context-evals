# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Obfuscated physical names for the clean core (issue #17).

The warehouse holds only the physical names (`ord_hdr`, `c_stat_cd`), as a
legacy rental system would. The clean names are what the spec, the simulation
and the tests use. The mapping is written to `hidden/physical_names.json`, out
of the persona generator's sight, and `physical_sql` turns clean-name SQL into
SQL that runs on the warehouse, for the metrics YAML, the distractor and
governed tables, tests and gold writing.

Column names map the same way in every table (one legacy abbreviation per
concept), so translation needs no table context. `contract_line_id` and
`line_id` both become `ord_ln_id`: they never appear in the same table.
"""

from __future__ import annotations

import re

TABLES = {
    "region": "rgn",
    "branch": "brnch",
    "fiscal_calendar": "fsc_cal_dt",
    "customer": "cust_mstr",
    "customer_account": "cust_acct",
    "sales_rep": "slsrep",
    "equipment_class": "eqp_cls",
    "asset": "ast_mstr",
    "rate_card": "rt_crd",
    "rental_contract": "ord_hdr",
    "contract_line": "ord_ln",
    "rental_event": "ord_evt",
    "invoice": "inv_hdr",
    "invoice_line": "inv_ln",
    "payment": "ar_pmt",
    "damage_claim": "dmg_clm",
    "service_work_order": "svc_wo",
    "asset_transfer": "ast_xfer",
}

COLUMNS = {
    "region_id": "rgn_id", "region_name": "rgn_nm", "country": "cntry_cd",
    "branch_id": "brnch_id", "branch_name": "brnch_nm", "city": "city_nm", "state_prov": "st_prov_cd",
    "currency": "curr_cd", "opened_date": "open_dt",
    "cal_date": "cal_dt", "fiscal_year": "fsc_yr", "fiscal_quarter": "fsc_qtr", "fiscal_period": "fsc_per",
    "fiscal_week": "fsc_wk", "period_start": "per_strt_dt", "period_end": "per_end_dt",
    "day_of_week": "dow_cd", "is_business_day": "bus_day_ind",
    "customer_id": "cust_id", "customer_name": "cust_nm", "segment_cd": "seg_cd",
    "home_branch_id": "home_brnch_id", "sales_rep_id": "slsrep_id", "created_date": "crt_dt",
    "account_id": "acct_id", "account_number": "acct_no", "parent_account_id": "prnt_acct_id",
    "account_name": "acct_nm", "credit_limit": "cr_lmt",
    "rep_name": "rep_nm", "hire_date": "hire_dt", "term_date": "term_dt",
    "class_id": "cls_id", "class_name": "cls_nm", "category": "cat_cd", "replacement_cost": "repl_cst",
    "asset_id": "ast_id", "serial_no": "srl_no", "acquired_date": "acq_dt", "disposed_date": "disp_dt",
    "oec": "oec_amt",
    "rate_card_id": "rt_crd_id", "day_rate": "dy_rt", "week_rate": "wk_rt", "month_rate": "mo_rt",
    "effective_from": "eff_from_dt", "effective_to": "eff_to_dt",
    "contract_id": "ord_id", "contract_no": "ord_no", "expected_return_date": "exp_rtn_dt",
    "status_cd": "c_stat_cd", "closed_date": "clsd_dt", "po_number": "cust_po_no", "job_site": "job_site_txt",
    "line_id": "ord_ln_id", "line_no": "ln_seq", "damage_waiver": "dw_ind",
    "event_id": "evt_id", "event_type": "evt_typ_cd", "event_ts": "evt_ts",
    "invoice_id": "inv_id", "invoice_no": "inv_no", "invoice_date": "inv_dt", "due_date": "due_dt",
    "total_amount": "inv_tot_amt", "doc_type": "doc_typ_cd", "ref_invoice_id": "ref_inv_id",
    "invoice_line_id": "inv_ln_id", "contract_line_id": "ord_ln_id", "charge_type": "chrg_typ_cd",
    "quantity": "qty", "unit_price": "unit_prc", "amount": "amt",
    "payment_id": "pmt_id", "payment_date": "pmt_dt", "method": "pmt_mthd_cd",
    "claim_id": "clm_id", "claim_date": "clm_dt", "assessed_amount": "assd_amt", "status": "clm_stat_cd",
    "description": "dmg_desc",
    "work_order_id": "wo_id", "wo_type": "wo_typ_cd", "labor_hours": "lbr_hrs",
    "transfer_id": "xfer_id", "from_branch_id": "from_brnch_id", "to_branch_id": "to_brnch_id",
    "transfer_date": "xfer_dt", "received_date": "rcv_dt",
    "del_flg": "del_flg",
}


def names() -> dict:
    """The mapping as written to hidden/physical_names.json."""
    return {"tables": dict(TABLES), "columns": dict(COLUMNS)}


# Quoted strings and {{ parameters }} pass through untouched; everything else is translated word by word.
_PROTECTED = re.compile(r"('(?:[^']|'')*'|\{\{.*?\}\})")
_WORD = re.compile(r"\b[a-z_][a-z0-9_]*\b")


def physical_sql(sql: str, mapping: dict | None = None) -> str:
    """Rewrite clean core table and column names in `sql` to their physical names."""
    m = mapping or names()
    lookup = {**m["columns"], **m["tables"]}
    parts = _PROTECTED.split(sql)
    for i in range(0, len(parts), 2):
        parts[i] = _WORD.sub(lambda w: lookup.get(w.group(0), w.group(0)), parts[i])
    return "".join(parts)


def table(clean: str) -> str:
    return TABLES[clean]


def column(clean: str) -> str:
    return COLUMNS[clean]
