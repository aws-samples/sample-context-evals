# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Adjacent-domain tables: HR, marketing, procurement and IT tickets (issue #17).

About 130 tables that share the warehouse with the rental domain but that no
question targets. They're thinly commented or not at all, as such tables are in
real warehouses, and a few have names that invite confusion with the rental
core (`prc_po_hdr`, `mkt_cust_seg_v1`).

The schema and comments are fixed (they don't depend on the seed, so the
catalog doesn't either). The rows depend on the seed, a small fixed number per
table that doesn't grow with the scale.
"""

from __future__ import annotations

import datetime as dt
import random

from context_evals.synthetic.profile import END, branches
from context_evals.synthetic.schema import Column, Table

DOMAINS: dict[str, tuple[str, str, list[str]]] = {
    # domain: (table prefix, short label for comments, entities)
    "hr": ("hr", "HR", [
        "emp_mstr", "emp_job_hist", "emp_addr", "emp_cntct", "emp_emrg_cntct", "dept", "job_cd", "pay_grd",
        "payroll_run", "payroll_dtl", "pay_stub", "tax_wh", "pto_req", "pto_bal", "pto_policy", "benefits_plan",
        "benefits_enrl", "dep_enrl", "perf_rvw", "perf_goal", "trng_course", "trng_cmpl", "cert_lic",
        "safety_incdnt", "osha_log", "recruit_req", "applicant", "intrvw", "offer", "onbrd_task", "term_rsn",
        "org_chart_snap", "comp_chg"]),
    "marketing": ("mkt", "Marketing", [
        "campaign", "campaign_chnl", "campaign_spend", "lead", "lead_src", "lead_score", "contact", "email_send",
        "email_open", "email_click", "web_sess", "web_pgvw", "form_sbmt", "event", "event_reg", "promo_cd",
        "promo_rdmpt", "cust_seg_v1", "survey", "survey_resp", "nps_resp", "social_post", "social_eng", "ad_grp",
        "ad_kw", "ad_perf_dly", "attrib_touch", "lp_variant", "ab_test", "ab_assign", "list_mbr", "unsub",
        "brand_asset"]),
    "procurement": ("prc", "Procurement", [
        "vndr_mstr", "vndr_site", "vndr_cntct", "po_hdr", "po_ln", "po_rcpt", "po_chg", "req_hdr", "req_ln",
        "ap_inv_hdr", "ap_inv_ln", "ap_pmt", "vndr_contract", "catalog_item", "item_price", "rfq_hdr", "rfq_resp",
        "bid_eval", "vndr_scorecard", "ship_notice", "freight_bill", "capex_req", "capex_aprv", "fleet_purch_plan",
        "dealer_quote", "parts_inv", "parts_issue", "parts_xfer", "tax_exempt_cert", "ins_cert", "w9_doc",
        "spend_cat", "budget_line"]),
    "it_tickets": ("it", "IT", [
        "tkt_hdr", "tkt_cmnt", "tkt_stat_hist", "tkt_asgn", "tkt_cat", "tkt_sla", "chg_req", "chg_aprv", "incdnt",
        "prblm", "asset_hw", "asset_sw", "lic_entl", "user_acct", "user_grp", "grp_mbr", "access_req", "pwd_reset",
        "vpn_sess", "device_enrl", "patch_job", "backup_job", "job_run_log", "etl_job", "etl_run", "dq_check",
        "dq_rslt", "rpt_usage", "dash_view_log", "svc_acct", "kb_article"]),
}

# Column pools per domain: (name, type). Each table takes its key plus a fixed draw from its pool.
_POOL = {
    "hr": [("emp_id", "INTEGER"), ("dept_cd", "VARCHAR"), ("job_cd", "VARCHAR"), ("brnch_id", "INTEGER"),
           ("eff_dt", "DATE"), ("end_dt", "DATE"), ("stat_cd", "VARCHAR"), ("hrs", "DECIMAL(6,1)"),
           ("gross_amt", "DECIMAL(12,2)"), ("mgr_emp_id", "INTEGER"), ("full_nm", "VARCHAR"), ("note_txt", "VARCHAR"),
           ("actv_flg", "VARCHAR"), ("crt_ts", "TIMESTAMP"), ("seq_no", "INTEGER")],
    "marketing": [("campaign_id", "INTEGER"), ("chnl_cd", "VARCHAR"), ("seg_cd", "VARCHAR"), ("brnch_id", "INTEGER"),
                  ("evt_dt", "DATE"), ("evt_ts", "TIMESTAMP"), ("spend_amt", "DECIMAL(12,2)"), ("cnt", "INTEGER"),
                  ("email_hash", "VARCHAR"), ("src_cd", "VARCHAR"), ("score", "INTEGER"), ("stat_cd", "VARCHAR"),
                  ("url_txt", "VARCHAR"), ("optin_flg", "VARCHAR"), ("rgn_cd", "VARCHAR")],
    "procurement": [("vndr_id", "INTEGER"), ("po_no", "VARCHAR"), ("brnch_id", "INTEGER"), ("item_cd", "VARCHAR"),
                    ("qty", "DECIMAL(10,2)"), ("unit_cst", "DECIMAL(10,2)"), ("ext_amt", "DECIMAL(12,2)"),
                    ("curr_cd", "VARCHAR"), ("ord_dt", "DATE"), ("due_dt", "DATE"), ("stat_cd", "VARCHAR"),
                    ("aprv_emp_id", "INTEGER"), ("gl_acct", "VARCHAR"), ("note_txt", "VARCHAR"),
                    ("crt_ts", "TIMESTAMP")],
    "it_tickets": [("tkt_id", "INTEGER"), ("user_id", "INTEGER"), ("grp_cd", "VARCHAR"), ("prty_cd", "VARCHAR"),
                   ("stat_cd", "VARCHAR"), ("opn_ts", "TIMESTAMP"), ("cls_ts", "TIMESTAMP"), ("cat_cd", "VARCHAR"),
                   ("sys_nm", "VARCHAR"), ("dur_sec", "INTEGER"), ("rows_cnt", "INTEGER"), ("subj_txt", "VARCHAR"),
                   ("host_nm", "VARCHAR"), ("ok_flg", "VARCHAR"), ("run_dt", "DATE")],
}

_CODES = ["A", "B", "C", "D", "N", "P", "R", "X", "OPEN", "CLOSED", "PEND", "HOLD", "NEW", "WIP", "DONE"]
_WORDS = ["alpha", "bravo", "north", "south", "yard", "shop", "q3", "promo", "renewal", "audit", "patch",
          "review", "vendor", "fleet", "portal", "export", "import", "nightly", "manual", "retry"]
_TERSE_COLUMN = ["Code.", "See source system.", "Flag.", "Legacy.", "Do not use.", "Amount.", "Date.", "Key."]

_LO = dt.date(2022, 1, 1)


def _spec_rng(name: str) -> random.Random:
    return random.Random(f"tallgrass-adjacent-schema:{name}")


def tables() -> list[tuple[Table, str]]:
    """(table spec, domain) for every adjacent table, in a fixed order."""
    out = []
    for domain, (prefix, label, entities) in DOMAINS.items():
        for entity in entities:
            name = f"{prefix}_{entity}"
            r = _spec_rng(name)
            key = f"{entity}_id"
            pool = [c for c in _POOL[domain] if c[0] != key]
            picked = sorted(r.sample(range(len(pool)), r.randint(4, 9)))
            cols = [Column(key, "INTEGER", "Key." if r.random() < 0.3 else "")]
            for i in picked:
                n, typ = pool[i]
                cols.append(Column(n, typ, r.choice(_TERSE_COLUMN) if r.random() < 0.12 else ""))
            comment = f"{label}: {entity.replace('_', ' ')}." if r.random() < 0.5 else ""
            out.append((Table(name, comment, tuple(cols)), domain))
    return out


def _value(r: random.Random, col: Column, branch_ids: list[int]):
    n, t = col.name, col.type
    if r.random() < 0.05 and not n.endswith("_id"):
        return None
    if n == "brnch_id":
        return r.choice(branch_ids)
    if t == "INTEGER":
        return r.randint(1, 5000)
    if t == "DATE":
        return _LO + dt.timedelta(days=r.randint(0, (END - _LO).days))
    if t == "TIMESTAMP":
        d = _LO + dt.timedelta(days=r.randint(0, (END - _LO).days))
        return dt.datetime(d.year, d.month, d.day, r.randint(6, 20), r.randint(0, 59))
    if t.startswith("DECIMAL"):
        return round(r.uniform(1, 25000), 2)
    if n.endswith("_flg"):
        return r.choice("YN")
    if n == "curr_cd":
        return r.choice(["USD", "CAD"])
    if n.endswith("_cd"):
        return r.choice(_CODES)
    return f"{r.choice(_WORDS)}-{r.randint(100, 999)}"


def rows(seed: int, spec: Table):
    r = random.Random(f"{seed}:{spec.name}")
    branch_ids = [b[0] for b in branches()]
    for k in range(1, r.randint(20, 400) + 1):
        yield (k, *(_value(r, c, branch_ids) for c in spec.columns[1:]))
