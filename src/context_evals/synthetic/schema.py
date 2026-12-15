# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The clean core's 18 tables: columns, types and catalog comments.

The comments here are the data catalog (arm B's knowledge source, and part of
what AWS Context ingests). Per the knowledge map, only R1, R4 and R8 are
stated in the catalog (R3, dropped in #3, was too); the other rules must not
appear here. Column comments stay within Glue's 255-character limit; longer statements go on the table.

These are the clean names. The warehouse holds the physical names from
naming.py (`physical()`).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    comment: str


@dataclass(frozen=True)
class Table:
    name: str
    comment: str
    columns: tuple[Column, ...]

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]


def _t(name: str, comment: str, *cols: tuple[str, str, str]) -> Table:
    return Table(name, comment, tuple(Column(*c) for c in cols))


DEL_FLG = ("del_flg", "VARCHAR", "Soft-delete flag: 'Y' means the row was deleted and should be ignored; 'N' otherwise.")

TABLES: tuple[Table, ...] = (
    _t("region", "Operating regions.",
       ("region_id", "INTEGER", "Region key."),
       ("region_name", "VARCHAR", "Region name."),
       ("country", "VARCHAR", "Country code, US or CA.")),
    _t("branch", "Rental branches (yards).",
       ("branch_id", "INTEGER", "Branch number."),
       ("branch_name", "VARCHAR", "Branch name."),
       ("region_id", "INTEGER", "Region the branch reports to."),
       ("city", "VARCHAR", "City."),
       ("state_prov", "VARCHAR", "State or province code."),
       ("country", "VARCHAR", "Country code, US or CA."),
       ("currency", "VARCHAR", "Currency the branch bills in, USD or CAD."),
       ("opened_date", "DATE", "Date the branch opened.")),
    _t("fiscal_calendar", "One row per calendar date with its fiscal period. 4-4-5 calendar.",
       ("cal_date", "DATE", "Calendar date."),
       ("fiscal_year", "INTEGER", "Fiscal year, named for the calendar year in which it starts."),
       ("fiscal_quarter", "INTEGER", "Fiscal quarter, 1-4."),
       ("fiscal_period", "INTEGER", "Fiscal period (month), 1-12."),
       ("fiscal_week", "INTEGER", "Week of the fiscal year, 1-53."),
       ("period_start", "DATE", "First date of the fiscal period."),
       ("period_end", "DATE", "Last date of the fiscal period."),
       ("day_of_week", "VARCHAR", "Day name, Mon-Sun."),
       ("is_business_day", "BOOLEAN", "True Monday to Friday.")),
    # Glue caps column comments at 255 characters, so R4's full statement is on the table.
    _t("customer", "Customers (legal entities). Internal customers are excluded from revenue and customer "
       "metrics but included in utilization. Internal customers are segment INT or have an account number "
       "starting with ZZ.",
       ("customer_id", "INTEGER", "Customer key."),
       ("customer_name", "VARCHAR", "Customer name."),
       ("segment_cd", "VARCHAR",
        "Customer segment: CON contractor, IND industrial, GOV government, HOM homeowner, "
        "INT internal (Tallgrass's own service department)."),
       ("home_branch_id", "INTEGER", "Branch that owns the relationship."),
       ("sales_rep_id", "INTEGER", "Assigned sales rep; null for unassigned accounts."),
       ("created_date", "DATE", "Date the customer was set up."),
       DEL_FLG),
    _t("customer_account", "Billing accounts. A customer has one parent account and may have child "
       "(job or site) accounts; a subsidiary's parent account can roll up to another customer's parent.",
       ("account_id", "INTEGER", "Account key."),
       ("account_number", "VARCHAR",
        "Account number. Accounts whose number starts with ZZ are internal, whatever the customer's "
        "segment; exclude them from revenue and customer metrics."),
       ("customer_id", "INTEGER", "Customer the account belongs to."),
       ("parent_account_id", "INTEGER", "Parent billing account; null for a top-level account."),
       ("account_name", "VARCHAR", "Account name."),
       ("currency", "VARCHAR", "Billing currency, USD or CAD."),
       ("credit_limit", "DECIMAL(12,2)", "Credit limit; null for cash accounts."),
       ("opened_date", "DATE", "Date the account was opened."),
       DEL_FLG),
    _t("sales_rep", "Sales representatives.",
       ("sales_rep_id", "INTEGER", "Sales rep key."),
       ("rep_name", "VARCHAR", "Name."),
       ("branch_id", "INTEGER", "Branch the rep works from."),
       ("hire_date", "DATE", "Hire date."),
       ("term_date", "DATE", "Termination date; null if still employed.")),
    _t("equipment_class", "Equipment classes (catalog of rentable equipment types).",
       ("class_id", "INTEGER", "Class key."),
       ("class_name", "VARCHAR", "Class name."),
       ("category", "VARCHAR", "Category."),
       ("replacement_cost", "DECIMAL(12,2)", "Current replacement cost of one unit, USD.")),
    _t("asset", "Fleet units. One row per physical unit.",
       ("asset_id", "INTEGER", "Asset key."),
       ("serial_no", "VARCHAR", "Manufacturer serial number."),
       ("class_id", "INTEGER", "Equipment class."),
       ("home_branch_id", "INTEGER", "Branch that currently owns the unit."),
       ("acquired_date", "DATE", "Date the unit joined the fleet."),
       ("disposed_date", "DATE", "Date the unit was sold or scrapped; null if still in the fleet."),
       ("oec", "DECIMAL(12,2)", "Original equipment cost, USD."),
       DEL_FLG),
    _t("rate_card", "List rental rates by class and currency.",
       ("rate_card_id", "INTEGER", "Rate card key."),
       ("class_id", "INTEGER", "Equipment class."),
       ("currency", "VARCHAR", "USD or CAD."),
       ("day_rate", "DECIMAL(10,2)", "List rate per billable day."),
       ("week_rate", "DECIMAL(10,2)", "List rate per week."),
       ("month_rate", "DECIMAL(10,2)", "List rate per four weeks."),
       ("effective_from", "DATE", "First date the rate applies."),
       ("effective_to", "DATE", "Last date the rate applies; null if current.")),
    _t("rental_contract", "Rental contracts. A contract has one or more lines (units).",
       ("contract_id", "INTEGER", "Contract key."),
       ("contract_no", "VARCHAR", "Contract number."),
       ("account_id", "INTEGER", "Billing account."),
       ("branch_id", "INTEGER", "Branch that wrote the contract."),
       ("sales_rep_id", "INTEGER", "Sales rep; null for walk-in business."),
       ("opened_date", "DATE", "Date the contract was written."),
       ("expected_return_date", "DATE", "Date the customer said the equipment would come back."),
       ("status_cd", "VARCHAR", "Contract status: OPN open, CMP completed, CNL cancelled."),
       ("closed_date", "DATE", "Date the contract was completed or cancelled; null while open."),
       ("currency", "VARCHAR", "Contract currency, USD or CAD."),
       ("po_number", "VARCHAR", "Customer purchase order number; optional."),
       ("job_site", "VARCHAR", "Job site description; optional."),
       DEL_FLG),
    _t("contract_line", "One asset on one contract.",
       ("line_id", "INTEGER", "Line key."),
       ("contract_id", "INTEGER", "Contract."),
       ("line_no", "INTEGER", "Line number within the contract."),
       ("asset_id", "INTEGER", "Asset rented."),
       ("class_id", "INTEGER", "Equipment class."),
       ("day_rate", "DECIMAL(10,2)", "Agreed rate per billable day, contract currency."),
       ("damage_waiver", "BOOLEAN", "True if the customer bought the damage waiver."),
       DEL_FLG),
    _t("rental_event", "Lifecycle events on a contract line.",
       ("event_id", "INTEGER", "Event key."),
       ("line_id", "INTEGER", "Contract line."),
       ("event_type", "VARCHAR",
        "ON_RENT unit left the yard. CC1 customer called to say they are done with it. CC2 customer gave "
        "notice of the day they expect to be done. CC3 driver sent to pick it up. RETURN unit back in "
        "the yard. SWAP unit exchanged; the replacement is a new line."),
       ("event_ts", "TIMESTAMP", "When the event happened.")),
    _t("invoice", "Customer invoices, rebills, supplementary invoices and credit notes.",
       ("invoice_id", "INTEGER", "Invoice key."),
       ("invoice_no", "VARCHAR", "Invoice number."),
       ("contract_id", "INTEGER", "Contract billed."),
       ("account_id", "INTEGER", "Account billed."),
       ("branch_id", "INTEGER", "Branch that issued the invoice."),
       ("invoice_date", "DATE", "Invoice date."),
       ("due_date", "DATE", "Payment due date; null on a credit note."),
       ("currency", "VARCHAR", "USD or CAD."),
       ("total_amount", "DECIMAL(12,2)", "Document total, invoice currency; negative on a credit note."),
       ("doc_type", "VARCHAR",
        "Document type: 01 invoice, 02 rebill, 03 supplementary invoice (a late charge added to an invoice), "
        "05 credit note."),
       ("ref_invoice_id", "INTEGER",
        "Referenced invoice. On a rebill, the invoice it replaces: a rebill supersedes the original, and "
        "only the latest invoice in a rebill chain counts. On a supplementary invoice or a credit note, the "
        "invoice it adds to or credits, which still counts."),
       DEL_FLG),
    _t("invoice_line", "Invoice lines.",
       ("invoice_line_id", "INTEGER", "Invoice line key."),
       ("invoice_id", "INTEGER", "Invoice."),
       ("contract_line_id", "INTEGER", "Contract line charged; null for contract-level charges."),
       ("charge_type", "VARCHAR",
        "RNT rental, DLV delivery, DW damage waiver, FUEL fuel, ENV environmental fee, MSC "
        "miscellaneous charge (a cancellation fee)."),
       ("quantity", "DECIMAL(10,2)",
        "Quantity billed. For RNT, billable days: Saturday and Sunday together count as one billable day."),
       ("unit_price", "DECIMAL(10,2)", "Price per unit, invoice currency."),
       ("amount", "DECIMAL(12,2)", "quantity x unit_price, invoice currency.")),
    _t("payment", "Customer payments applied to invoices.",
       ("payment_id", "INTEGER", "Payment key."),
       ("invoice_id", "INTEGER", "Invoice paid."),
       ("account_id", "INTEGER", "Paying account."),
       ("payment_date", "DATE", "Date received."),
       ("amount", "DECIMAL(12,2)", "Amount, invoice currency."),
       ("currency", "VARCHAR", "USD or CAD."),
       ("method", "VARCHAR", "ACH, CHECK or CARD.")),
    _t("damage_claim", "Damage found on return.",
       ("claim_id", "INTEGER", "Claim key."),
       ("line_id", "INTEGER", "Contract line the damage happened on."),
       ("asset_id", "INTEGER", "Damaged asset."),
       ("claim_date", "DATE", "Date the damage was assessed."),
       ("assessed_amount", "DECIMAL(12,2)", "Assessed cost of the damage, USD."),
       ("status", "VARCHAR", "OPEN or CLOSED."),
       ("description", "VARCHAR", "What was damaged.")),
    _t("service_work_order", "Shop work orders on fleet units.",
       ("work_order_id", "INTEGER", "Work order key."),
       ("asset_id", "INTEGER", "Asset serviced."),
       ("branch_id", "INTEGER", "Branch shop."),
       ("wo_type", "VARCHAR", "PM preventive maintenance, REPAIR, or DAMAGE."),
       ("opened_date", "DATE", "Date the unit went into the shop."),
       ("closed_date", "DATE", "Date the unit came out; null if still in the shop."),
       ("labor_hours", "DECIMAL(6,1)", "Labor hours booked.")),
    _t("asset_transfer", "Moves of a unit from one branch to another.",
       ("transfer_id", "INTEGER", "Transfer key."),
       ("asset_id", "INTEGER", "Asset moved."),
       ("from_branch_id", "INTEGER", "Branch the unit left."),
       ("to_branch_id", "INTEGER", "Branch the unit went to."),
       ("transfer_date", "DATE", "Date the unit left the branch it was transferred from."),
       ("received_date", "DATE", "Date the unit arrived at the receiving branch.")),
)

BY_NAME = {t.name: t for t in TABLES}


def physical(t: Table) -> Table:
    """The table as the warehouse holds it: obfuscated table and column names, same comments."""
    from context_evals.synthetic import naming

    return Table(naming.table(t.name), t.comment,
                 tuple(Column(naming.column(c.name), c.type, c.comment) for c in t.columns))
