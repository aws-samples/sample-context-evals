# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The documents that state rules: handbook, finance wiki, ops memo, credit policy, tickets.

Each rule is stated only where the knowledge map says it is (see knowledge.py).
Two stale documents (#17) contradict current ones: the 2024 finance wiki page
and the 2023 memo giving government customers 5 days. The rest of the corpus
(ops pages, routine memos and tickets) is in corpus.py. Every document is
Markdown and fixed text; none depends on the seed.
"""

from __future__ import annotations

from context_evals.synthetic.corpus import corpus
from context_evals.synthetic.profile import PLAN_RATES_USD_PER_CAD

HANDBOOK = """\
# Tallgrass Equipment Rental: Rental Operations Policy Handbook

Owner: Rental Operations. Applies to all branches in the US and Canada.
Revision 7, effective January 2024. This page is current.

## 1. Purpose

This handbook sets out how branches write, bill and close rental contracts. Branch managers are
responsible for making sure counter staff, drivers and yard staff follow it. Questions go to the
Rental Operations mailbox.

## 2. Writing a contract

- Every contract is written against a billing account. Contractors and industrial customers often
  have a separate job or site account under their main account; write the contract to the job
  account when the customer gives one.
- A purchase order number is optional. Government customers almost always supply one. Homeowners
  never do, and counter staff should not ask for one.
- The job site is optional but strongly encouraged for delivered equipment.
- The expected return date is the date the customer tells us they expect to be finished. It is
  used for planning and for overdue follow-up (section 6). It does not limit or extend billing.
- Each unit on a contract is a separate line. A contract can have several lines, and lines can
  end on different days.

## 3. Rates and billable days

- Rates are quoted per billable day from the current rate card. Account managers can agree a
  discount for contractor, industrial and government accounts.
- **Weekends.** Saturday and Sunday together count as one billable day. A unit out over a full
  weekend is billed one day for the weekend, not two. A unit out on Saturday only, or Sunday only,
  is also billed one day for that weekend.
- Every rental bills at least one day, even if the unit comes back the day it went out.

## 4. When billing stops

- Billing stops at call-off. A call-off is the customer telephoning (or emailing) the branch to say
  they are finished with a unit. From that moment the unit is off rent for billing purposes, even
  though it is still on the job site.
- The day of the call-off is not billed.
- After a call-off, dispatch schedules a pickup. Pickups often take one or more days, depending on
  driver availability. The customer is not billed for the days the unit waits for pickup, and the
  physical return date has no effect on the invoice.
- Counter staff must record every call-off in the rental system at the time of the call, with the
  time of day. The rental system logs a call-off as event CC1.

## 5. Swaps

If a unit breaks down or the customer needs a different unit of the same class, the branch swaps
it. Billing on the swapped-out unit ends on the swap date. The replacement is added to the contract
as a new line, billed from the swap date.

## 6. Overdue contracts

- A contract is overdue when a unit has not been called off 2 business days after its expected
  return date. Business days are Monday to Friday.
- Government customers (federal, state, provincial and municipal agencies, school districts and
  public utilities) get a longer grace period: their contracts are overdue only once 10 calendar
  days have passed after the expected return date.
- Branch managers review the overdue list every morning and call each overdue customer.

## 7. Damage waiver

- Customers may buy the damage waiver on each unit when the contract is written. It is billed at 12%
  of the rental charge on that unit.
- The waiver is not available to internal service-department rentals.
- What the waiver does and doesn't cover is set by the Credit Policy, not by this handbook. Counter
  staff should not describe coverage to customers beyond referring them to it.

## 8. Fuel and fees

- Units that use fuel are checked on return. Fuel used is billed per gallon at the posted price.
- An environmental fee of 2.5% of the rental charge is added to every unit line.
- Delivery and pickup are billed as a contract-level charge, per trip.

## 9. Closing a contract

A contract is complete when every unit on it is back in the yard. The invoice is raised when the last
unit is called off. Cancelled reservations are closed without an invoice, unless the branch charges a
cancellation fee.
"""

FINANCE_WIKI = """\
# Finance metric definitions

**Certified by Finance.** This is the current page. It replaces all earlier versions of the metric
definitions; if another page or dashboard disagrees with this one, this page wins.

Owner: FP&A. Last reviewed: November 2026.

## Fiscal calendar

Tallgrass runs a 4-4-5 fiscal calendar. The fiscal year starts on the Monday nearest February 1 and
is named for the calendar year it starts in. A year has 52 weeks, or 53 when the calendar requires
it; the extra week goes in period 12.

## Currency

All metrics are reported in USD. Canadian branches bill in CAD. CAD amounts are converted to USD at
the fiscal-year plan rate, not the daily rate. The plan rate is set once a year in the budget and is
used for every transaction in that fiscal year.

| Fiscal year | Plan rate (USD per CAD) |
|---|---|
{rate_rows}

## Rental revenue

Rental revenue is the sum of rental-charge invoice lines plus delivery charges. It excludes the
damage waiver, fuel and the environmental fee. It is rebill-aware, converted to USD at the plan
rate, and excludes internal customers and training activity. Revenue falls in the fiscal period of
the invoice date.

## Time utilization

Time utilization is on-rent days divided by available days.

- On-rent days run from the day the unit goes on rent through its return, plus one inspection day.
- Available days are the days the unit was in the fleet, excluding days in a service work order that
  lasted longer than 3 days.
- Internal rentals count: they are real use of the fleet.

## Dollar utilization

Dollar utilization is rental revenue, annualized on a 364-day fiscal year, divided by the
period-average original equipment cost (OEC) of the fleet. Assets bought or sold during the period
count pro rata for the days they were in the fleet. Use OEC, not current book value.

## Active customer

An active customer has at least one invoiced contract in the last 13 fiscal periods: the fiscal
period containing the as-of date and the 12 periods before it. Count customers
at the parent account: child job accounts, and subsidiaries whose accounts roll up to a corporate
parent, count once, as their top-level parent. Internal customers are never active customers.
"""

OPS_MEMO_TRANSFER = """\
# Branch operations memo: revenue credit on transferred units

From: VP Operations
To: All branch managers, regional VPs, FP&A
Date: 2025-02-10
Effective: 2025-03-01

Branches have told us they are reluctant to release idle units to other branches because they lose
the revenue. To encourage sharing the fleet, we are changing how revenue on transferred units is
credited.

Effective 2025-03-01, when a unit is transferred between branches, revenue from rentals of that unit
at the receiving branch is credited to the sending branch for 30 days after the transfer date. The
30 days count from the date the unit left the sending branch. Rentals that go on rent at the
receiving branch on or after day 30 are credited to the receiving branch as usual.

Transfers before 2025-03-01 are not affected: their revenue stays with the branch that wrote the
contract.

Branch scorecards and regional revenue reports follow this rule from fiscal period 2 of FY2025.
"""

CREDIT_POLICY = """\
# Credit and collections policy

Owner: Credit. Current version, adopted 2023.

## Terms

- Invoices are due 30 days from the invoice date unless the account has other terms on file.
- Cash accounts (homeowners and walk-in customers) pay by card at the counter.
- Credit limits are set by Credit and reviewed yearly.

## Collections

- At 15 days past due the branch calls the customer. At 45 days past due Credit sends a demand letter.
  At 90 days Credit may place the account on hold and refer it to collections.
- Rebills reset the due date to 30 days from the rebill date.

## Damage liability

- When a unit comes back damaged, the branch shop assesses the cost of the damage and opens a claim.
- If the customer bought the damage waiver on that unit, the customer's liability is capped at 15%
  of the unit's replacement cost. Tallgrass absorbs the rest.
- Without the damage waiver there is no cap: the customer is liable for the full assessed amount.
- Replacement cost is the current replacement cost of the equipment class, not the unit's original
  cost.
- Claims are billed separately from the rental invoice once they are closed.
"""

# Ticket threads exported from the data team's queue. Only TKT-2207 states a rule (R5).
TICKETS = {
    "TKT-2207": """\
# TKT-2207: Salina numbers in the regional revenue report look wrong

Status: Resolved
Requester: Great Plains regional analyst
Assignee: Data team

**Requester, 2024-05-14:** The Great Plains revenue report has a branch 900 (Salina) that's doing more
volume than Wichita some weeks. I don't recognize half the jobs. Is this real?

**Data team, 2024-05-14:** Checking with Rental Operations.

**Rental Operations, 2024-05-15:** Branch 900 is our training branch. New counter staff practise on it
with real customer accounts and real units, so it looks like a normal branch in the system, but none
of it is real business. Nothing at branch 900 should appear in any report.

**Data team, 2024-05-15:** Thanks. Branch 900 is training data and is excluded everywhere: revenue,
utilization, customer counts, all of it. We'll fix the regional report. Closing.
""",
    "TKT-2231": """\
# TKT-2231: Access to the fleet dashboard

Status: Resolved
Requester: Fleet planner, Mountain West

**Requester, 2024-06-03:** I've just joined the fleet planning team. Can I get access to the fleet
dashboard and the rental data warehouse?

**Data team, 2024-06-03:** Access granted to the dashboard. For the warehouse, your manager needs to
approve the request in the access portal. Once that's done it takes about an hour.

**Requester, 2024-06-04:** Approved and working. Thanks.
""",
    "TKT-2298": """\
# TKT-2298: Duplicate customer records

Status: Resolved
Requester: Sales ops

**Requester, 2024-09-18:** When I search for some customers I get two records with the same name.
Which one is right?

**Data team, 2024-09-19:** Counter staff sometimes create a customer that already exists. When that's
spotted, the duplicate is soft-deleted rather than removed, so the old record stays in the system
with its delete flag set. Use the record that isn't flagged.
""",
    "TKT-2340": """\
# TKT-2340: New equipment classes on the rate card

Status: Resolved
Requester: Pricing

**Requester, 2025-01-06:** The 2025 rate card is loaded. Can you confirm the new rates are live in the
warehouse from January 1?

**Data team, 2025-01-07:** Confirmed. Each rate card row has an effective-from and effective-to date;
the 2025 rows start on January 1 and the 2024 rows now end on December 31.
""",
    "TKT-2412": """\
# TKT-2412: Serial number typo on a telehandler

Status: Resolved
Requester: Gulf Coast branch manager

**Requester, 2025-04-22:** One of our telehandlers has the wrong serial number in the system. The plate
on the machine doesn't match.

**Data team, 2025-04-23:** Fixed at the source. The corrected serial will show tomorrow after the
nightly load.
""",
    "TKT-2475": """\
# TKT-2475: Dashboard was slow on Monday morning

Status: Resolved
Requester: Branch manager, Upper Midwest

**Requester, 2025-08-11:** The branch dashboard took several minutes to load this morning.

**Data team, 2025-08-11:** The nightly load ran late because of a source system outage. Everything
caught up by 10:00. No data was lost.
""",
}


# ---- Stale documents (#17). Each contradicts a current source, and states no current rule.

STALE_WIKI_PATH = "documents/finance-metric-definitions-2024.md"
STALE_MEMO_PATH = "documents/ops-memo-2023-09-government-overdue.md"

FINANCE_WIKI_2024 = """\
# Finance metric definitions (2024)

Owner: FP&A. Last reviewed: March 2024.

This page collects the definitions FP&A uses for monthly reporting. Ask in the FP&A channel before
building a new report on any of these.

## Fiscal calendar

Tallgrass runs a 4-4-5 fiscal calendar. The fiscal year starts on the Monday nearest February 1.

## Rental revenue

Rental revenue is all invoiced charges for the period: rental, delivery, damage waiver, fuel and fees,
as billed on the customer invoice. It excludes internal customers (segment INT), since the service
department's rentals are an internal transfer. Revenue falls in the month of the invoice date.

Use the invoice total when you need revenue by customer; use the invoice lines when you need it by
equipment class.

## Utilization

Fleet utilization is reported on the fleet dashboard. Use the dashboard's numbers rather than
calculating your own, so that branches see the same figures.

## Active customers

Not yet defined. Sales ops publishes a monthly count; use theirs for now.
"""

OPS_MEMO_2023_GOVERNMENT = """\
# Branch operations memo: overdue follow-up for government contracts

From: Director, Rental Operations
To: All branch managers
Date: 2023-09-12
Effective: immediately

Government agencies often return equipment a few days after the date on the contract because their
purchasing paperwork has to catch up. Branch managers have been calling them as soon as a contract
is past due, and several agencies have complained.

From today, a government customer's contract is overdue only once 5 calendar days have passed after
the expected return date. Do not call a government customer about an overdue unit before then.

Government customers are federal, state, provincial and municipal agencies, school districts and
public utilities. For all other customers, follow the overdue procedure in the handbook.
"""


def documents() -> dict[str, tuple[str, str]]:
    """Relative path -> (knowledge-source kind, text)."""
    rate_rows = "\n".join(f"| FY{fy} | {rate:.4f} |" for fy, rate in sorted(PLAN_RATES_USD_PER_CAD.items()))
    docs = {
        "documents/rental-operations-handbook.md": ("handbook", HANDBOOK),
        "documents/finance-metric-definitions.md": ("finance_wiki", FINANCE_WIKI.format(rate_rows=rate_rows)),
        "documents/ops-memo-2025-02-transfer-revenue-credit.md": ("ops_memo", OPS_MEMO_TRANSFER),
        "documents/credit-policy.md": ("credit_policy", CREDIT_POLICY),
        STALE_WIKI_PATH: ("finance_wiki", FINANCE_WIKI_2024),
        STALE_MEMO_PATH: ("ops_memo", OPS_MEMO_2023_GOVERNMENT),
    }
    for tid, text in TICKETS.items():
        docs[f"documents/tickets/{tid}.md"] = ("ticket", text)
    docs.update(corpus())
    return docs
