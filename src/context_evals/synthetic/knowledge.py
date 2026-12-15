# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The knowledge map and the data catalog export.

The knowledge map records, for each rule and metric, which knowledge sources
state it and whether each statement is current or stale. It is written to
`hidden/` because the persona generator must never see it. Catalog locations
use the warehouse's physical names (table.column).
"""

from __future__ import annotations

from context_evals.synthetic import adjacent, distractors, marts, naming
from context_evals.synthetic.documents import STALE_MEMO_PATH, STALE_WIKI_PATH, documents
from context_evals.synthetic.profile import PLAN_RATES_USD_PER_CAD

HANDBOOK = "documents/rental-operations-handbook.md"
WIKI = "documents/finance-metric-definitions.md"
MEMO = "documents/ops-memo-2025-02-transfer-revenue-credit.md"
CREDIT = "documents/credit-policy.md"
TICKET_900 = "documents/tickets/TKT-2207.md"
YAML = "metrics/metrics.yaml"


def _src(source: str, location: str, status: str = "current") -> dict:
    return {"source": source, "location": location, "status": status}


def _stale(source: str, location: str, note: str) -> dict:
    return {**_src(source, location, "stale"), "note": note}


def _col(table: str, column: str) -> str:
    return f"{naming.table(table)}.{naming.column(column)}"


def _implicit_in_m1_sql() -> dict:
    return {**_src("metrics_yaml", YAML), "implicit": True,
            "note": "implicit in M1's SQL only, no prose"}


RULES = {
    "R1": {
        "statement": "Saturday and Sunday together count as one billable rental day.",
        "sources": [_src("catalog", _col("invoice_line", "quantity")), _src("handbook", HANDBOOK)],
        "data_footprint": "RNT invoice_line.quantity = weekdays plus one per weekend between on-rent and call-off; "
                          "lower than calendar days whenever a rental spans a weekend.",
    },
    "R2": {
        "statement": "Billing stops at call-off (the customer phones it in), not at physical return.",
        "sources": [_src("handbook", HANDBOOK)],
        "data_footprint": "The call-off has the opaque rental_event code CC1 (named only in the handbook) and "
                          "precedes RETURN by 0-7 days; RNT quantity runs to the call-off date (or SWAP date), "
                          "exclusive. About 40% of lines also carry a CC2 notice between the on-rent and the call-off, "
                          "which doesn't stop billing, so some lines still accruing at the end of history have "
                          "a latest event other than ON_RENT. On about 85% of called-off lines a CC3 pickup "
                          "dispatch falls after the call-off and before RETURN (on the return day or the day "
                          "before), so the event just before a return is usually CC3, not the call-off; units "
                          "called off but not yet dispatched at the end of history have stopped billing.",
    },
    "R4": {
        "statement": "Internal customers (segment INT or account number prefix ZZ) are excluded from revenue and "
                     "customer metrics but included in utilization.",
        # The full statement is on the customer table's description (Glue's 255-character column comment
        # limit); the account-number column states the ZZ half.
        "sources": [_src("catalog", f"{naming.table('customer')} (table description); "
                                    f"{_col('customer_account', 'account_number')}"),
                    _src("metrics_yaml", YAML),
                    _stale("finance_wiki", STALE_WIKI_PATH,
                           "The 2024 wiki page excludes internal customers by segment INT only; no ZZ prefix.")],
        "data_footprint": "One INT service-department customer per region (region 4's has non-ZZ accounts) and two "
                          "ZZ-account customers with segment IND/CON; about 10% of contracts.",
    },
    "R5": {
        "statement": "Branch 900 is training data and is excluded everywhere.",
        "sources": [_src("ticket", TICKET_900), _implicit_in_m1_sql()],
        "data_footprint": "Branch 900 (Salina, Great Plains) has a full fleet and contracts on real customers' "
                          "accounts, about 2% of contracts; nothing in the data marks it as training.",
    },
    "R6": {
        "statement": "From 2025-03-01, revenue on a transferred asset credits the sending branch for 30 days after "
                     "the transfer.",
        "sources": [_src("ops_memo", MEMO)],
        "data_footprint": "asset_transfer rows before and after 2025-03-01; received units rent out first at the "
                          "receiving branch, so many go on rent within 30 days of transfer_date.",
    },
    "R7": {
        "statement": "CAD converts to USD at the fiscal-year plan rate, not the daily rate. The rates live only in "
                     "the finance wiki.",
        "sources": [_src("finance_wiki", WIKI), _implicit_in_m1_sql()],
        "data_footprint": "Canadian branches (regions 5 and 6) invoice and take payment in CAD.",
    },
    "R8": {
        "statement": "A rebill supersedes the original invoice; only the latest invoice in the chain counts.",
        "sources": [_src("catalog", _col("invoice", "ref_invoice_id")), _implicit_in_m1_sql()],
        "data_footprint": "About 5% of invoices are rebilled, some more than once; each rebill changes the total, and "
                          "payments are made against the latest invoice. The link is a generic reference "
                          "(invoice.ref_invoice_id) that two other document types fill in too, and neither replaces "
                          "the invoice it refers to: about 6% of billed contracts get a credit note (doc type 05) "
                          "on their latest invoice, crediting a fuel, environmental or damage-waiver charge, and "
                          "about 5% get a supplementary invoice (doc type 03), a positive late fuel charge with "
                          "its own due date and payment. Rebills are doc type 02; the codes are explained only in "
                          "the catalog.",
    },
    "R9": {
        "statement": "With the damage waiver, the customer's damage liability is capped at 15% of replacement cost; "
                     "without it, there's no cap.",
        "sources": [_src("credit_policy", CREDIT)],
        "data_footprint": "damage_claim.assessed_amount ranges up to 60% of equipment_class.replacement_cost, on lines "
                          "with and without contract_line.damage_waiver.",
    },
    "R10": {
        "statement": "A contract is overdue 2 business days after its expected return; government customers get 10 "
                     "calendar days.",
        "sources": [_src("handbook", HANDBOOK),
                    _stale("ops_memo", STALE_MEMO_PATH, "A 2023 memo says government customers get 5 calendar days.")],
        "conflicting_tables": marts.RULE_CONFLICTING_TABLES["R10"],
        "data_footprint": "GOV customers call off 3-9 days late on about a third of contracts and 11-25 days late on "
                          "15%; others are late less often. Open contracts past expected return at the end of history.",
    },
}

METRICS = {
    "M1": {"metric_name": "rental_revenue", "label": "Rental revenue",
           "statement": "Rental-charge invoice lines including delivery, excluding damage waiver, fuel and "
                        "environmental fees. Rebill-aware (R8), plan-rate USD (R7), excludes internal customers (R4) "
                        "and branch 900 (R5)."},
    "M2": {"metric_name": "time_utilization", "label": "Time utilization",
           "statement": "On-rent days / available days; available days exclude assets in a service work order longer "
                        "than 3 days; on-rent runs to return + 1 inspection day."},
    "M3": {"metric_name": "dollar_utilization", "label": "Dollar utilization",
           "statement": "Rental revenue annualized on the 364-day fiscal year / period-average OEC, with assets bought "
                        "or sold mid-period counted pro rata."},
    "M4": {"metric_name": "active_customers", "label": "Active customer",
           "statement": "At least one invoiced contract in the last 13 fiscal periods (the fiscal period "
                        "containing the as-of date and the 12 periods before it), rolled up to the parent "
                        "account, excluding internal customers."},
}


# Rules dropped after a probe run (#3). They keep their numbers, so the other rules aren't renumbered, but they
# aren't rules any more: no source states them, and no probe or leak marker covers them.
DROPPED_RULES = {
    "R3": {
        "statement": "Before 2025-07-01, contract status X = completed and C = cancelled; from then on, CMP / CNL.",
        "dropped": "Opus 5.5 mapped the old codes to the new ones in 3 of 3 probe trials, and no data footprint "
                   "could hide the recode without breaking R1, R2, M1 and M2. Contract status is OPN, CMP or CNL "
                   "throughout.",
    },
}


_METRIC_STALE = {
    "M1": [_stale("finance_wiki", STALE_WIKI_PATH,
                  "The 2024 wiki page says all invoiced charges (damage waiver, fuel and fees included), "
                  "internal customers by segment only.")],
}


# A certified table's data can already apply rules that nothing in the catalog states, so an arm can get
# the metric right from the table alone. That isn't a statement of the rule, so it isn't a rule source.
_GOVERNED_NOTES = {
    "M1": "The certified table's data already applies R4, R5, R7 and R8; no comment states them, so it "
          "isn't a source for those rules, but arm B can get M1 right from it alone.",
    "M3": "No governed table (#3): the utilization table published dollar utilization with its revenue and "
          "OEC-days, which gave the formula away, so M3 is only in the finance wiki and the metrics YAML.",
}


_DOCUMENTS = {"arms": ["docs", "kb"], "aws_context": "tallgrass-documents connection (S3 prefix documents/)"}

# Which arm reads each source kind in `RULES[...]["sources"]`, and how AWS Context reaches it. Each document kind
# is a file under documents/, so arms C and D both see it; the metrics YAML never reaches arm D (#29).
SOURCES = {
    "catalog": {"arms": ["catalog"], "aws_context": "Glue connection (database tallgrass)"},
    "metrics_yaml": {"arms": ["metrics"], "aws_context": "tallgrass-metrics connection (S3 key metrics/metrics.yaml.txt)",
                     "never_arms": ["kb"]},
    **{kind: _DOCUMENTS for kind in ("handbook", "finance_wiki", "ops_memo", "credit_policy", "ticket")},
}


def knowledge_map() -> dict:
    return {
        "note": "Hidden from the persona generator and the question writer.",
        "sources": SOURCES,
        "rules": RULES,
        "dropped_rules": DROPPED_RULES,
        "metrics": {k: {**v, "sources": [_src("finance_wiki", WIKI), _src("metrics_yaml", YAML),
                                         *_METRIC_STALE.get(k, [])],
                        "governed_table": marts.GOVERNED_TABLES[k],
                        "conflicting_tables": marts.CONFLICTING_TABLES[k],
                        **({"governed_table_note": _GOVERNED_NOTES[k]} if k in _GOVERNED_NOTES else {})}
                    for k, v in METRICS.items()},
        "plan_rates_usd_per_cad": {str(fy): r for fy, r in sorted(PLAN_RATES_USD_PER_CAD.items())},
        "documents": {path: kind for path, (kind, _) in documents().items()},
        "stale_documents": [STALE_WIKI_PATH, STALE_MEMO_PATH],
        "tables": table_roles(),
    }


def table_roles() -> dict:
    """Every warehouse table's role: core, governed, conflicting, distractor (a copy of a core table) or
    adjacent (another domain)."""
    roles = {phys: {"role": "core", "clean_name": clean} for clean, phys in naming.TABLES.items()}
    for m, t in marts.GOVERNED_TABLES.items():
        if t is None:
            continue
        roles.setdefault(t, {"role": "governed", "metrics": []})["metrics"].append(m)
    for key, conflicts in [*marts.CONFLICTING_TABLES.items(), *marts.RULE_CONFLICTING_TABLES.items()]:
        for c in conflicts:
            roles[c["table"]] = {"role": "conflicting", "conflicts_with": key, "definition": c["definition"]}
    for d, info in distractors.distractors():
        roles[d.name] = info
    for t, domain in adjacent.tables():
        roles[t.name] = {"role": "adjacent", "domain": domain}
    return roles

