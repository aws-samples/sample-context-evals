# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Fixed reference data for Tallgrass: regions, branches, fiscal calendar, classes.

None of this depends on the seed or the scale.
"""

from __future__ import annotations

import datetime as dt

START = dt.date(2024, 1, 1)
END = dt.date(2026, 12, 31)  # history is pinned; this is also the as-of date for open contracts
TRAINING_BRANCH = 900

# Legacy codes the rule reworks in #3 rely on. The call-off, the customer's advance notice of a finish date and
# the pickup's dispatch carry opaque rental-event codes, so the data alone doesn't say which one stops billing
# (R2); only the handbook names the call-off's code. Invoices carry a document type, and a reference that rebills,
# supplementary invoices and credit notes all fill in (R8); only a rebill replaces what it refers to. A cancelled contract's cancellation fee is a miscellaneous charge.
EVENT_CALL_OFF = "CC1"
EVENT_NOTICE = "CC2"
EVENT_PICKUP = "CC3"  # pickup dispatched: after the call-off, before the return (R2's second rework, #3)
DOC_INVOICE = "01"
DOC_REBILL = "02"
DOC_SUPPLEMENT = "03"  # a supplementary invoice: a late charge added to an invoice (R8's second rework, #3)
DOC_CREDIT_NOTE = "05"
CHARGE_CANCEL_FEE = "MSC"

REGIONS = [
    (1, "Great Plains", "US"),
    (2, "Upper Midwest", "US"),
    (3, "Gulf Coast", "US"),
    (4, "Mountain West", "US"),
    (5, "Prairie Provinces", "CA"),
    (6, "Ontario", "CA"),
]

# (branch_id, name/city, state_prov); region is branch_id // 100.
_BRANCH_CITIES = {
    1: [("Wichita", "KS"), ("Topeka", "KS"), ("Hays", "KS"), ("Omaha", "NE"), ("Lincoln", "NE"),
        ("Grand Island", "NE"), ("Tulsa", "OK"), ("Oklahoma City", "OK"), ("Enid", "OK")],
    2: [("Minneapolis", "MN"), ("Rochester", "MN"), ("Duluth", "MN"), ("Des Moines", "IA"),
        ("Cedar Rapids", "IA"), ("Madison", "WI"), ("Green Bay", "WI"), ("Fargo", "ND"), ("Bismarck", "ND")],
    3: [("Houston North", "TX"), ("Houston Ship Channel", "TX"), ("Beaumont", "TX"), ("Corpus Christi", "TX"),
        ("San Antonio", "TX"), ("Baton Rouge", "LA"), ("Lake Charles", "LA"), ("Lafayette", "LA")],
    4: [("Denver", "CO"), ("Colorado Springs", "CO"), ("Grand Junction", "CO"), ("Salt Lake City", "UT"),
        ("Ogden", "UT"), ("Casper", "WY"), ("Billings", "MT"), ("Great Falls", "MT")],
    5: [("Calgary", "AB"), ("Edmonton", "AB"), ("Red Deer", "AB"), ("Regina", "SK"), ("Winnipeg", "MB")],
    6: [("Toronto West", "ON"), ("Hamilton", "ON"), ("Sudbury", "ON")],
}


def branches() -> list[tuple]:
    """Rows for `branch`: (branch_id, branch_name, region_id, city, state_prov, country, currency, opened_date)."""
    country = {r: c for r, _, c in REGIONS}
    rows = []
    for region_id, cities in _BRANCH_CITIES.items():
        for i, (city, st) in enumerate(cities, start=1):
            c = country[region_id]
            opened = dt.date(2004 + (region_id * 3 + i * 2) % 18, 1 + (i * 5) % 12, 1)
            town = city.removesuffix(" North").removesuffix(" Ship Channel").removesuffix(" West")
            rows.append((region_id * 100 + i, city, region_id, town, st, c, "CAD" if c == "CA" else "USD", opened))
    # The training branch looks like any other branch in the data.
    rows.append((TRAINING_BRANCH, "Salina", 1, "Salina", "KS", "US", "USD", dt.date(2019, 6, 1)))
    return rows


def fiscal_year_start(year: int) -> dt.date:
    """The Monday nearest February 1 of `year`."""
    feb1 = dt.date(year, 2, 1)
    back = feb1.weekday()  # days since the previous Monday
    return feb1 - dt.timedelta(days=back) if back <= 3 else feb1 + dt.timedelta(days=7 - back)


_PERIOD_WEEKS = [4, 4, 5] * 4
_DAY = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def fiscal_calendar() -> list[tuple]:
    rows = []
    for fy in range(START.year - 1, END.year + 1):
        start, nxt = fiscal_year_start(fy), fiscal_year_start(fy + 1)
        weeks = (nxt - start).days // 7
        period_weeks = list(_PERIOD_WEEKS)
        period_weeks[-1] += weeks - 52  # a 53rd week goes in P12
        p_start = start
        week0 = 0
        for p, n in enumerate(period_weeks, start=1):
            p_end = p_start + dt.timedelta(days=7 * n - 1)
            for k in range(7 * n):
                d = p_start + dt.timedelta(days=k)
                if START <= d <= END:
                    rows.append((d, fy, (p - 1) // 3 + 1, p, week0 + k // 7 + 1, p_start, p_end,
                                 _DAY[d.weekday()], d.weekday() < 5))
            week0 += n
            p_start = p_end + dt.timedelta(days=1)
    return rows


def fiscal_year_of(d: dt.date) -> int:
    return d.year if d >= fiscal_year_start(d.year) else d.year - 1


# (class_id, class_name, category, replacement_cost_usd, base_day_rate_usd, demand_weight)
EQUIPMENT_CLASSES = [
    (1, "Scissor lift 19 ft electric", "Aerial", 21500, 95, 10),
    (2, "Scissor lift 26 ft rough terrain", "Aerial", 49500, 165, 6),
    (3, "Boom lift 45 ft articulating", "Aerial", 119500, 310, 5),
    (4, "Boom lift 60 ft telescopic", "Aerial", 166500, 420, 4),
    (5, "Boom lift 80 ft telescopic", "Aerial", 273000, 690, 2),
    (6, "Skid steer loader", "Earthmoving", 67500, 245, 7),
    (7, "Compact track loader", "Earthmoving", 96000, 320, 5),
    (8, "Mini excavator 3.5 t", "Earthmoving", 79500, 285, 6),
    (9, "Excavator 20 t", "Earthmoving", 257500, 780, 2),
    (10, "Backhoe loader", "Earthmoving", 145500, 410, 3),
    (11, "Telehandler 10k lb", "Material handling", 153500, 455, 4),
    (12, "Forklift 5k lb warehouse", "Material handling", 44000, 150, 4),
    (13, "Generator 45 kVA towable", "Power", 37500, 175, 5),
    (14, "Generator 150 kVA towable", "Power", 86000, 360, 2),
    (15, "Light tower LED", "Power", 19000, 70, 6),
    (16, "Air compressor 185 cfm", "Air", 30000, 120, 4),
    (17, "Indirect-fired heater 400k BTU", "Climate", 25500, 140, 4),
    (18, "Trench shoring box 8x20", "Trench safety", 27500, 155, 3),
    (19, "Plate compactor", "Compaction", 4000, 45, 6),
    (20, "Ride-on roller 66 in", "Compaction", 75500, 290, 2),
    (21, "Water truck 2,000 gal", "Trucks", 125000, 480, 1),
    (22, "Dump truck 10 yd", "Trucks", 174000, 560, 1),
    (23, "Concrete saw walk-behind", "Concrete", 9000, 85, 3),
    (24, "Pressure washer hot water", "General", 12500, 95, 3),
]

CAD_RATE_MARKUP = 1.36  # CAD list rates relative to USD list rates

# Plan USD-per-CAD rates by fiscal year (R7). They are stated only in the finance wiki.
PLAN_RATES_USD_PER_CAD = {2023: 0.7450, 2024: 0.7380, 2025: 0.7210, 2026: 0.7290}
