# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Day-by-day simulation of Tallgrass's rental business.

Every branch has a pool of free units per equipment class. Each day, units
come back from rentals and the shop, some idle units are transferred or go in
for preventive maintenance, and new contracts take units from the pools. A
contract is billed and written out once its last unit is back (or at the end
of history if it's still open). Everything comes from one seeded
`random.Random`, consumed in a fixed order, so a seed gives the same rows.

The rules in docs/eval-design.md are encoded here:

- R1/R2: an RNT line bills `billable_days(on_rent, call_off)`. The call-off has an opaque event code,
  and an advance notice, under another opaque code, often comes before it and doesn't stop billing. A pickup
  dispatch, under a third, comes after it and before the return on most lines.
- R3 was dropped (#3): contract status codes are OPN, CMP and CNL throughout. About 30% of cancelled
  contracts are still invoiced a cancellation fee, as realistic mess.
- R4: internal customers are segment INT, or have ZZ account numbers.
- R5: branch 900 runs like any branch, on real customers' accounts.
- R6: units are transferred between branches before and after 2025-03-01, and
  received units go to the front of the pool, so they rent out soon.
- R7: Canadian branches bill in CAD.
- R8: some invoices are rebilled, sometimes more than once. A rebill, a supplementary invoice (a late fuel
  charge) and a credit note all fill in the invoice's reference; only a rebill replaces the invoice it
  refers to.
- R9: damage claims land on lines with and without the damage waiver.
- R10: government customers return late more often, mostly within 10 days.
"""

from __future__ import annotations

import datetime as dt
import heapq
import math
import random
from bisect import bisect_right
from itertools import accumulate

from context_evals.synthetic import profile
from context_evals.synthetic.profile import (CHARGE_CANCEL_FEE, DOC_CREDIT_NOTE, DOC_INVOICE, DOC_REBILL,
                                             DOC_SUPPLEMENT, END,
                                             EVENT_CALL_OFF, EVENT_NOTICE, EVENT_PICKUP, START, TRAINING_BRANCH)
from context_evals.synthetic.write import TableSink

DAY = dt.timedelta(days=1)
FULL_SCALE_ASSETS_PER_BRANCH = 1100
TARGET_UTILIZATION = 0.54  # demand per unit; M2 lands near 0.68 at full scale

WAIVER_RATE = 0.12  # damage waiver charge, share of the rental charge
ENV_FEE_RATE = 0.025
FUEL_PRICE = {"USD": 4.35, "CAD": 5.95}
NO_FUEL_CLASSES = {1, 12, 18, 23}  # electric or unpowered
STATE_PREFIX_INTERNAL = "ZZ"
NOTICE_RATE = 0.4  # R2: lines whose customer gives notice of a finish date before the call-off
PICKUP_RATE = 0.85  # R2: called-off lines whose pickup dispatch is logged (the rest are walk-in returns)
CANCEL_FEE_RATE = 0.3  # cancelled contracts invoiced a cancellation fee (not rental revenue)
CREDIT_NOTE_RATE = 0.06  # R8: billed contracts whose latest invoice gets a credit note
SUPPLEMENT_RATE = 0.06  # R8: billed contracts with a fuel-using unit whose latest invoice gets a late fuel charge


def billable_days(on_rent: dt.date, end: dt.date) -> int:
    """Billable days from on-rent up to (not including) the call-off date (R1, R2).

    Weekdays count one each; a Saturday and Sunday together count as one day,
    and so does either of them alone. At least one day is billed.
    """
    days = (end - on_rent).days
    if days <= 0:
        return 1
    weekdays = 0
    weekends = set()
    for k in range(days):
        d = on_rent + dt.timedelta(days=k)
        wd = d.weekday()
        if wd < 5:
            weekdays += 1
        else:
            weekends.add((d - dt.timedelta(days=wd - 5)).toordinal())  # keyed by that weekend's Saturday
    return max(1, weekdays + len(weekends))


class _Line:
    __slots__ = ("line_id", "line_no", "asset_id", "class_id", "day_rate", "waiver", "on_rent",
                 "call_off", "ret", "swap_date", "damaged", "replaced_line", "wo")

    def __init__(self, line_id, line_no, asset_id, class_id, day_rate, waiver, on_rent, call_off, ret):
        self.line_id, self.line_no, self.asset_id, self.class_id = line_id, line_no, asset_id, class_id
        self.day_rate, self.waiver = day_rate, waiver
        self.on_rent, self.call_off, self.ret = on_rent, call_off, ret
        self.swap_date = None  # set when this unit was swapped out
        self.damaged = False
        self.replaced_line = None
        self.wo = None  # (wo_type, days) the unit goes into the shop for after its return


class _Contract:
    __slots__ = ("contract_id", "account", "customer", "branch_id", "opened", "expected_return",
                 "cancelled_on", "lines", "po", "job_site", "rep", "currency", "delivery")


class Simulation:
    def __init__(self, seed: int, scale: float, sink: TableSink) -> None:
        if scale <= 0:
            raise ValueError("scale must be positive")
        self.rng = random.Random(seed)
        self.scale = scale
        self.sink = sink
        self.branches = {b[0]: b for b in profile.branches()}
        self.region_country = {r[0]: r[2] for r in profile.REGIONS}
        self.classes = {c[0]: c for c in profile.EQUIPMENT_CLASSES}
        self._ids = {}
        self._front = set()  # received transfers, rented out first

    def _next(self, name: str) -> int:
        self._ids[name] = self._ids.get(name, 0) + 1
        return self._ids[name]

    # ---- helpers -------------------------------------------------------------------------------

    def _poisson(self, lam: float) -> int:
        if lam <= 0:
            return 0
        if lam > 40:
            return max(0, round(self.rng.gauss(lam, math.sqrt(lam))))
        limit, k, p = math.exp(-lam), 0, 1.0
        while True:
            p *= self.rng.random()
            if p <= limit:
                return k
            k += 1

    def _date_between(self, a: dt.date, b: dt.date) -> dt.date:
        return a + dt.timedelta(days=self.rng.randint(0, (b - a).days))

    def _ts(self, d: dt.date, h0: int, h1: int) -> dt.datetime:
        return dt.datetime(d.year, d.month, d.day, self.rng.randint(h0, h1), self.rng.randint(0, 59))

    # ---- reference and master data -------------------------------------------------------------

    def run(self) -> None:
        s = self.sink
        s.add_all("region", profile.REGIONS)
        s.add_all("branch", self.branches.values())
        s.add_all("fiscal_calendar", profile.fiscal_calendar())
        s.add_all("equipment_class", [(c[0], c[1], c[2], float(c[3])) for c in profile.EQUIPMENT_CLASSES])
        self._rate_cards()
        self._sales_reps()
        self._customers()
        self._assets()
        self._simulate()
        self._finish_assets()

    def _rate_cards(self) -> None:
        self.rates = {}  # (class_id, currency, year) -> day rate
        for cid, _, _, _, base, _ in profile.EQUIPMENT_CLASSES:
            for cur in ("USD", "CAD"):
                rate = base * (profile.CAD_RATE_MARKUP if cur == "CAD" else 1.0)
                for year in (2024, 2025, 2026):
                    if year > 2024:
                        rate *= 1 + self.rng.uniform(0.025, 0.055)
                    day = round(rate)
                    self.rates[(cid, cur, year)] = day
                    self.sink.add("rate_card", (
                        self._next("rate_card"), cid, cur, float(day), float(round(day * 3.2)),
                        float(round(day * 8.5)), dt.date(year, 1, 1),
                        None if year == 2026 else dt.date(year, 12, 31)))

    _FIRST = ["Avery", "Blake", "Casey", "Dana", "Elliot", "Frankie", "Gale", "Harper", "Jordan", "Kendall",
              "Logan", "Morgan", "Noel", "Parker", "Quinn", "Reese", "Sawyer", "Taylor", "Val", "Wren"]
    _LAST = ["Abernathy", "Bergstrom", "Castellano", "Dubois", "Eklund", "Fairbanks", "Gunderson", "Halvorsen",
             "Iverson", "Jaramillo", "Kowalczyk", "Lindqvist", "Marchetti", "Nakamura", "Okafor", "Petrakis",
             "Quist", "Rasmussen", "Sorensen", "Thibodeaux", "Ulrich", "Vasquez", "Whitcomb", "Yellowhorse"]

    def _person(self) -> str:
        return f"{self.rng.choice(self._FIRST)} {self.rng.choice(self._LAST)}"

    def _sales_reps(self) -> None:
        self.reps_by_branch = {}
        for bid in self.branches:
            ids = []
            for _ in range(3 if bid != TRAINING_BRANCH else 1):
                rid = self._next("sales_rep")
                hire = self._date_between(dt.date(2012, 1, 1), dt.date(2023, 6, 30))
                term = self._date_between(dt.date(2024, 3, 1), dt.date(2026, 10, 31)) \
                    if self.rng.random() < 0.12 else None
                self.sink.add("sales_rep", (rid, self._person(), bid, hire, term))
                ids.append(rid)
            self.reps_by_branch[bid] = ids

    _CO_WORDS = ["Prairie", "Ironwood", "Bluestem", "Red River", "Summit", "Cottonwood", "Granite", "Keystone",
                 "Northstar", "Badger", "Cypress", "Timberline", "Arrowhead", "Big Sky", "Lakeshore", "Mesa",
                 "Riverbend", "Sandhill", "Thunder Basin", "Willow Creek", "Copperline", "Flint Hills"]
    _CO_TRADES = {"CON": ["Excavating", "Construction", "Builders", "Paving", "Concrete", "Roofing",
                          "Earthworks", "Mechanical", "Electric", "Framing"],
                  "IND": ["Refining", "Grain", "Packaging", "Steel", "Plastics", "Chemical", "Power",
                          "Pipeline", "Mills", "Logistics"]}
    _GOV = ["City of {c}", "County of {c} Public Works", "{s} Department of Transportation District {n}",
            "{c} Unified School District {n}", "{c} Water Utility", "{c} Parks and Recreation"]

    def _customer_name(self, seg: str, branch) -> str:
        r = self.rng
        if seg == "HOM":
            return self._person()
        if seg == "GOV":
            return r.choice(self._GOV).format(c=branch[3], s=branch[4], n=r.randint(2, 19))
        suffix = r.choice(["LLC", "Inc.", "Ltd.", "Co.", "Group", "& Sons", "Partners"])
        return f"{r.choice(self._CO_WORDS)} {r.choice(self._CO_TRADES[seg])} {suffix}"

    def _customers(self) -> None:
        r = self.rng
        n = max(200, round(16000 * self.scale))
        regular = [b for b in self.branches.values() if b[0] != TRAINING_BRANCH]
        self.cust_local = {b[0]: [] for b in regular}
        self.cust_country = {"US": [], "CA": []}
        self.internal_by_region = {}
        self.zz_only_by_region = {}
        account_seq = [100000]
        parents_by_country = {"US": [], "CA": []}

        def acct_no(prefix: str) -> str:
            account_seq[0] += r.randint(1, 37)
            return f"{prefix}{account_seq[0]}"

        def make(seg, name, home, created, *, prefix=None, n_children=0, deleted=False, parent_of=None):
            cid = self._next("customer")
            country = home[5]
            rep = None if seg in ("HOM", "INT") or r.random() < 0.1 else r.choice(self.reps_by_branch[home[0]])
            self.sink.add("customer", (cid, name, seg, home[0], rep, created, "Y" if deleted else "N"))
            prefix = prefix or home[4]
            limit = None if seg == "HOM" else float(r.choice([5000, 10000, 25000, 50000, 100000, 250000]))
            parent_id = self._next("account")
            parent_no = acct_no(prefix)
            self.sink.add("customer_account", (parent_id, parent_no, cid, parent_of, name, home[6], limit,
                                               created, "Y" if deleted else "N"))
            billable = [parent_id]
            for k in range(n_children):
                aid = self._next("account")
                site = f"{name} - {r.choice(['Job', 'Site', 'Project', 'Plant'])} {r.randint(100, 999)}"
                self.sink.add("customer_account", (aid, f"{parent_no}-{k + 1:02d}", cid, parent_id, site,
                                                   home[6], limit, created + dt.timedelta(days=r.randint(0, 400)),
                                                   "N"))
                billable.append(aid)
            return {"id": cid, "name": name, "seg": seg, "home": home[0], "country": country, "rep": rep, "created": created,
                    "accounts": billable, "parent_account": parent_id,
                    "discount": 1.0 if seg == "HOM" else (0.5 if seg == "INT" else r.uniform(0.8, 1.0))}

        segments = ["CON", "IND", "GOV", "HOM"]
        seg_weights = [0.42, 0.18, 0.10, 0.30]
        activity = {"CON": 1.6, "IND": 1.3, "GOV": 1.1, "HOM": 0.35, "INT": 1.0}
        for _ in range(n):
            seg = r.choices(segments, seg_weights)[0]
            home = r.choice(regular)
            created = (self._date_between(dt.date(2009, 1, 1), dt.date(2023, 12, 31)) if r.random() < 0.85
                       else self._date_between(START, dt.date(2026, 9, 30)))
            children = 0 if seg == "HOM" else r.choices([0, 1, 2, 3], [0.45, 0.3, 0.15, 0.1])[0]
            parent_of = None
            if seg in ("CON", "IND") and parents_by_country[home[5]] and r.random() < 0.08:
                parent_of = r.choice(parents_by_country[home[5]])  # a subsidiary of another customer
            c = make(seg, self._customer_name(seg, home), home, created, n_children=children, parent_of=parent_of)
            c["weight"] = activity[seg] * r.uniform(0.3, 1.7)
            if seg in ("CON", "IND") and parent_of is None:
                parents_by_country[home[5]].append(c["parent_account"])
            self.cust_local[home[0]].append(c)
            self.cust_country[home[5]].append(c)
            if r.random() < 0.012:  # a soft-deleted duplicate of this customer, never used
                make(seg, c["name"], home, created, deleted=True)

        # Internal customers (R4): the service department in each region, segment INT. Most of their
        # accounts are ZZ, but one region's has an ordinary account number. Two more internal
        # customers carry a normal segment and only the ZZ account prefix gives them away.
        for region_id, region_name, _ in profile.REGIONS:
            home = next(b for b in regular if b[2] == region_id)
            prefix = home[4] if region_id == 4 else STATE_PREFIX_INTERNAL
            c = make("INT", f"Tallgrass Service Dept - {region_name}", home, dt.date(2015, 1, 1),
                     prefix=prefix, n_children=2)
            self.internal_by_region[region_id] = [c]
        for region_id, seg, name in [(1, "IND", "Bluestem Fleet Services"), (3, "CON", "Gulf Yard Support Co.")]:
            home = next(b for b in regular if b[2] == region_id)
            c = make(seg, name, home, dt.date(2018, 4, 1), prefix=STATE_PREFIX_INTERNAL, n_children=1)
            c["discount"] = 0.5
            self.zz_only_by_region[region_id] = [c]

        def cum(cs):
            return list(accumulate(c["weight"] for c in cs))

        self.cum_local = {b: cum(cs) for b, cs in self.cust_local.items()}
        self.cum_country = {k: cum(cs) for k, cs in self.cust_country.items()}

    def _pick_customer(self, branch, day: dt.date):
        r = self.rng
        region = branch[2]
        u = r.random()
        if u < 0.075:
            return self.internal_by_region[region][0]
        if u < 0.105 and region in self.zz_only_by_region:
            return self.zz_only_by_region[region][0]
        for _ in range(4):
            bid = branch[0]
            if bid != TRAINING_BRANCH and self.cust_local[bid] and r.random() < 0.85:
                cs, cw = self.cust_local[bid], self.cum_local[bid]
            else:
                cs, cw = self.cust_country[branch[5]], self.cum_country[branch[5]]
            c = cs[bisect_right(cw, r.random() * cw[-1])]
            if c["created"] <= day:
                return c
        return self.internal_by_region[region][0]

    # ---- fleet ---------------------------------------------------------------------------------

    def _assets(self) -> None:
        r = self.rng
        per_branch = max(4, round(FULL_SCALE_ASSETS_PER_BRANCH * self.scale))
        class_ids = [c[0] for c in profile.EQUIPMENT_CLASSES]
        weights = [c[5] for c in profile.EQUIPMENT_CLASSES]
        self.asset = {}  # asset_id -> [class_id, branch_id, acquired, disposed, oec, serial]
        self.pool = {b: {} for b in self.branches}  # branch -> class -> [asset_id] free now
        self.arrivals = {}  # date -> [asset_id]
        self.disposals = {}  # date -> [asset_id]
        for bid in self.branches:
            for _ in range(per_branch):
                aid = self._next("asset")
                cid = r.choices(class_ids, weights)[0]
                if r.random() < 0.78:
                    acquired = self._date_between(dt.date(2015, 1, 1), dt.date(2023, 12, 31))
                else:
                    acquired = self._date_between(START, dt.date(2026, 9, 30))
                disposed = None
                if acquired.year < 2019 and r.random() < 0.35:
                    disposed = self._date_between(START, dt.date(2026, 11, 30))
                years_old = 2026 - acquired.year
                oec = round(self.classes[cid][3] * (0.975 ** years_old) * r.uniform(0.9, 1.02), 2)
                serial = f"{self.classes[cid][2][:2].upper()}{r.randint(1000000, 9999999)}"
                self.asset[aid] = [cid, bid, acquired, disposed, oec, serial]
                if acquired < START:
                    self.pool[bid].setdefault(cid, []).append(aid)
                else:
                    self.arrivals.setdefault(acquired, []).append(aid)
                if disposed:
                    self.disposals.setdefault(disposed, []).append(aid)
        self.n_assets_at = {b: sum(len(v) for v in self.pool[b].values()) for b in self.branches}
        # A few soft-deleted duplicate asset records (about 1 in 150, at least 3), never rented.
        self.deleted_assets = []
        ids = list(self.asset)
        for aid in ids[:: len(ids) // max(3, len(ids) // 150)]:
            cid, bid, acquired, _, oec, serial = self.asset[aid]
            self.deleted_assets.append((self._next("asset"), serial, cid, bid, acquired, None, oec, "Y"))

    def _finish_assets(self) -> None:
        for aid in self.retiring:
            self.asset[aid][3] = None  # still out at the end of history, so not sold yet
        for aid, (cid, bid, acquired, disposed, oec, serial) in self.asset.items():
            self.sink.add("asset", (aid, serial, cid, bid, acquired, disposed, oec, "N"))
        self.sink.add_all("asset", self.deleted_assets)

    # ---- the daily loop ------------------------------------------------------------------------

    _SEASON = [0.72, 0.76, 0.9, 1.04, 1.14, 1.2, 1.2, 1.18, 1.12, 1.04, 0.9, 0.78]
    _DOW = [1.35, 1.15, 1.1, 1.1, 1.05, 0.45, 0.05]

    def _simulate(self) -> None:
        r = self.rng
        self.busy = []  # heap of (free_date, seq, asset_id)
        self.free_at = {}  # asset_id -> date it is free again (lazy heap invalidation)
        self.retiring = set()
        self.finalize = []  # heap of (date, contract_id)
        self.contracts = {}
        self.swaps = []  # heap of (date, seq, contract_id, line_id)
        self._seq = 0
        mean_occupancy = 13.0
        mean_lines = 1.42
        day = START
        while day <= END:
            self._release(day)
            for aid in self.arrivals.get(day, ()):
                cid, bid = self.asset[aid][0], self.asset[aid][1]
                self.pool[bid].setdefault(cid, []).append(aid)
                self.n_assets_at[bid] += 1
            for aid in self.disposals.get(day, ()):
                self._dispose(aid, day)
            for bid in self.branches:
                self._idle_moves(bid, day)
            while self.swaps and self.swaps[0][0] <= day:
                _, _, cid, lid = heapq.heappop(self.swaps)
                self._swap(cid, lid, day)
            growth = 1 + 0.06 * (day - START).days / 365
            for bid, b in self.branches.items():
                lam = (self.n_assets_at[bid] * TARGET_UTILIZATION / (mean_occupancy * mean_lines)
                       * self._SEASON[day.month - 1] * self._DOW[day.weekday()] * growth)
                for _ in range(self._poisson(lam)):
                    self._new_contract(b, day)
            while self.finalize and self.finalize[0][0] <= day:
                _, cid = heapq.heappop(self.finalize)
                self._emit_contract(self.contracts.pop(cid))
            day += DAY
        for cid in sorted(self.contracts):
            self._emit_contract(self.contracts[cid])
        self.contracts = {}

    def _occupy(self, aid: int, free_date: dt.date) -> None:
        self._seq += 1
        self.free_at[aid] = free_date
        heapq.heappush(self.busy, (free_date, self._seq, aid))

    def _release(self, day: dt.date) -> None:
        while self.busy and self.busy[0][0] <= day:
            free_date, _, aid = heapq.heappop(self.busy)
            if self.free_at.get(aid) != free_date:
                continue  # superseded by an earlier release (a swap)
            del self.free_at[aid]
            if aid in self.retiring:
                self.retiring.discard(aid)
                self.asset[aid][3] = day
                self.n_assets_at[self.asset[aid][1]] -= 1
                continue
            cid, bid = self.asset[aid][0], self.asset[aid][1]
            self.pool[bid].setdefault(cid, []).append(aid)

    def _dispose(self, aid: int, day: dt.date) -> None:
        cid, bid = self.asset[aid][0], self.asset[aid][1]
        free = self.pool[bid].get(cid, [])
        if aid in free:
            free.remove(aid)
            self.n_assets_at[bid] -= 1
        elif aid in self.free_at:
            self.retiring.add(aid)  # sold when it comes back
        else:
            self.asset[aid][3] = None  # it hasn't arrived; keep it

    def _idle(self, bid: int) -> list[int]:
        return [a for cid in sorted(self.pool[bid]) for a in self.pool[bid][cid]]

    def _take(self, aid: int) -> None:
        cid, bid = self.asset[aid][0], self.asset[aid][1]
        self.pool[bid][cid].remove(aid)

    def _idle_moves(self, bid: int, day: dt.date) -> None:
        r = self.rng
        n_idle = sum(len(v) for v in self.pool[bid].values())
        if not n_idle:
            return
        k_transfer = self._poisson(n_idle * 0.0016) if bid != TRAINING_BRANCH else 0
        k_pm = self._poisson(n_idle * 0.0015)
        if not (k_transfer or k_pm):
            return
        idle = self._idle(bid)
        r.shuffle(idle)
        for aid in idle[:k_transfer]:
            self._transfer(aid, bid, day)
        for aid in idle[k_transfer:k_transfer + k_pm]:
            self._take(aid)
            dur = r.randint(1, 2)
            self._work_order(aid, bid, "PM", day, dur)
            self._occupy(aid, day + dt.timedelta(days=dur + 1))

    def _transfer(self, aid: int, from_bid: int, day: dt.date) -> None:
        r = self.rng
        b = self.branches[from_bid]
        same_country = [x for x in self.branches.values() if x[5] == b[5] and x[0] not in (from_bid, TRAINING_BRANCH)]
        same_region = [x for x in same_country if x[2] == b[2]]
        to = r.choice(same_region if same_region and r.random() < 0.7 else same_country)
        self._take(aid)
        received = day + dt.timedelta(days=r.randint(1, 3))
        self.sink.add("asset_transfer", (self._next("transfer"), aid, from_bid, to[0], day,
                                         received if received <= END else None))
        self.asset[aid][1] = to[0]
        self.n_assets_at[from_bid] -= 1
        self.n_assets_at[to[0]] += 1
        # Received units go to the front of the receiving branch's pool, so they rent out soon.
        self._seq += 1
        self.free_at[aid] = received
        heapq.heappush(self.busy, (received, self._seq, aid))
        self._front.add(aid)

    def _work_order(self, aid, bid, wo_type, opened, dur) -> None:
        if opened > END:
            return
        closed = opened + dt.timedelta(days=dur)
        self.sink.add("service_work_order", (
            self._next("work_order"), aid, bid, wo_type, opened, closed if closed <= END else None,
            round(dur * self.rng.uniform(1.5, 6.0), 1)))

    def _pull(self, bid: int, cid: int) -> int | None:
        free = self.pool[bid].get(cid)
        if not free:
            return None
        for i, aid in enumerate(free):
            if aid in self._front:
                self._front.discard(aid)
                return free.pop(i)
        return free.pop(0)

    # ---- contracts -----------------------------------------------------------------------------

    _DURATIONS = [((1, 3), 0.30), ((4, 10), 0.35), ((11, 30), 0.27), ((31, 90), 0.08)]

    def _lateness(self, seg: str) -> int:
        r = self.rng
        if seg == "GOV":  # R10: late a lot, but mostly inside their 10-day grace
            return r.choices([r.randint(-3, -1), 0, r.randint(1, 2), r.randint(3, 9), r.randint(11, 25)],
                             [0.15, 0.25, 0.10, 0.35, 0.15])[0]
        return r.choices([r.randint(-3, -1), 0, 1, 2, r.randint(3, 10)], [0.25, 0.45, 0.10, 0.07, 0.13])[0]

    def _new_contract(self, branch, day: dt.date) -> None:
        r = self.rng
        bid = branch[0]
        stocked = [(cid, len(v)) for cid, v in sorted(self.pool[bid].items()) if v]
        if not stocked:
            return
        cust = self._pick_customer(branch, day)
        n_lines = r.choices([1, 2, 3, 4, 5, 6], [0.72, 0.18, 0.07, 0.015, 0.01, 0.005])[0]
        lo_hi = r.choices([d for d, _ in self._DURATIONS], [w for _, w in self._DURATIONS])[0]
        planned = r.randint(*lo_hi)
        lead = 0 if r.random() < 0.7 else r.randint(1, 5)
        on_rent = day + dt.timedelta(days=lead)
        expected = on_rent + dt.timedelta(days=planned)
        cancelled = r.random() < 0.06
        late = self._lateness(cust["seg"])
        weights = [self.classes[cid][5] * n for cid, n in stocked]
        year = min(max(on_rent.year, 2024), 2026)
        currency = branch[6]

        c = _Contract()
        c.contract_id = self._next("contract")
        c.customer, c.branch_id, c.opened, c.expected_return = cust, bid, day, expected
        c.account = r.choice(cust["accounts"][1:]) if len(cust["accounts"]) > 1 and r.random() < 0.75 \
            else cust["accounts"][0]
        c.currency = currency
        c.cancelled_on = day + dt.timedelta(days=r.randint(0, min(3, lead + 1))) if cancelled else None
        c.rep = cust["rep"]
        seg = cust["seg"]
        c.po = None if seg == "HOM" or (seg in ("CON", "IND") and r.random() < 0.4) else f"PO-{r.randint(10000, 999999)}"
        c.job_site = (f"{r.randint(100, 9999)} {r.choice(['County Rd', 'Industrial Pkwy', 'Main St', 'Hwy', 'Ave'])}"
                      f" {r.randint(1, 99)}") if seg in ("CON", "GOV") or r.random() < 0.3 else None
        c.delivery = (round(r.uniform(85, 360), 2), r.choice([1, 2])) if r.random() < (0.3 if seg == "HOM" else 0.62) else None
        waiver_p = {"CON": 0.6, "IND": 0.5, "GOV": 0.3, "HOM": 0.85, "INT": 0.0}[seg]
        c.lines = []
        for k in range(n_lines):
            cid = r.choices([s[0] for s in stocked], weights)[0]
            aid = self._pull(bid, cid)
            if aid is None:
                # None of that class free: the counter offers another class, or the customer walks.
                others = [c for c, v in sorted(self.pool[bid].items()) if v]
                if not others or r.random() < 0.3:
                    continue  # demand lost
                cid = r.choices(others, [self.classes[c][5] for c in others])[0]
                aid = self._pull(bid, cid)
            call_off = max(on_rent, expected + dt.timedelta(days=late + (r.randint(-2, 2) if r.random() < 0.2 else 0)))
            ret = call_off + dt.timedelta(days=r.choices([0, 1, 2, r.randint(3, 7)], [0.25, 0.4, 0.2, 0.15])[0])
            rate = round(self.rates[(cid, currency, year)] * cust["discount"], 2)
            ln = _Line(self._next("line"), len(c.lines) + 1, aid, cid, rate, r.random() < waiver_p,
                       on_rent, call_off, ret)
            c.lines.append(ln)
            if cancelled:
                self.pool[bid][cid].append(aid)  # reservation released
                continue
            if r.random() < 0.035:
                ln.damaged = True
                ln.wo = ("DAMAGE", r.randint(3, 20))
            elif r.random() < 0.10:
                ln.wo = ("REPAIR", r.randint(1, 8))
            self._occupy(aid, self._free_after(ln))
            if planned >= 6 and r.random() < 0.03:
                self._seq += 1
                swap_on = on_rent + dt.timedelta(days=r.randint(2, planned - 3))
                heapq.heappush(self.swaps, (swap_on, self._seq, c.contract_id, ln.line_id))
        if not c.lines:
            self._ids["contract"] -= 1
            return
        self.contracts[c.contract_id] = c
        done = c.cancelled_on or max(ln.ret for ln in c.lines)
        heapq.heappush(self.finalize, (done, c.contract_id))
        if r.random() < 0.012:
            self._deleted_duplicate(c)

    @staticmethod
    def _free_after(ln: _Line) -> dt.date:
        """Return day, one inspection day, then any shop time."""
        return ln.ret + dt.timedelta(days=2 + (ln.wo[1] if ln.wo else 0))

    def _swap(self, contract_id: int, line_id: int, day: dt.date) -> None:
        c = self.contracts.get(contract_id)
        if c is None or day > END:
            return
        old = next(ln for ln in c.lines if ln.line_id == line_id)
        if day >= old.call_off:
            return
        new_aid = self._pull(c.branch_id, old.class_id)
        if new_aid is None:
            return
        r = self.rng
        new = _Line(self._next("line"), len(c.lines) + 1, new_aid, old.class_id, old.day_rate, old.waiver,
                    day, old.call_off, old.ret)
        new.replaced_line = old.line_id
        old.swap_date = day
        old.ret = day + DAY * r.choice([0, 1])
        old.damaged, old.wo = False, None
        c.lines.append(new)
        self._occupy(old.asset_id, self._free_after(old))
        self._occupy(new_aid, self._free_after(new))

    def _deleted_duplicate(self, c: _Contract) -> None:
        """A keyed-twice contract that was soft-deleted, with its lines and sometimes an invoice."""
        r = self.rng
        dup_id = self._next("contract")
        self.sink.add("rental_contract", (
            dup_id, f"C{dup_id:08d}", c.account, c.branch_id, c.rep, c.opened, c.expected_return,
            "OPN", None, c.currency, c.po, c.job_site, "Y"))
        lines = []
        for ln in c.lines:
            lid = self._next("line")
            self.sink.add("contract_line", (lid, dup_id, ln.line_no, ln.asset_id, ln.class_id, ln.day_rate,
                                            ln.waiver, "Y"))
            lines.append((lid, ln))
        if r.random() < 0.5 and c.opened + DAY * 3 <= END:
            charges = [(lid, "RNT", float(billable_days(ln.on_rent, ln.call_off)), ln.day_rate) for lid, ln in lines]
            self._invoice(c, charges, c.opened + DAY * 3, None, deleted=True, contract_id=dup_id)

    # ---- writing a finished contract -----------------------------------------------------------

    def _status(self, c: _Contract) -> tuple[str, dt.date | None]:
        if c.cancelled_on:
            return "CNL", c.cancelled_on
        closed = max(ln.ret for ln in c.lines)
        if closed > END:
            return "OPN", None
        return "CMP", closed

    def _emit_contract(self, c: _Contract) -> None:
        r = self.rng
        s = self.sink
        status, closed = self._status(c)
        s.add("rental_contract", (c.contract_id, f"C{c.contract_id:08d}", c.account, c.branch_id, c.rep, c.opened,
                                  c.expected_return, status, closed, c.currency, c.po, c.job_site, "N"))
        for ln in c.lines:
            s.add("contract_line", (ln.line_id, c.contract_id, ln.line_no, ln.asset_id, ln.class_id, ln.day_rate,
                                    ln.waiver, "N"))
        if c.cancelled_on:
            # Some cancellations are charged a fee of one day's rent, billed as a miscellaneous charge. It came in
            # with R3's rework (#3) and stayed when R3 was dropped: it isn't rental revenue (M1), but its invoice
            # makes the contract an invoiced one for M4.
            if r.random() < CANCEL_FEE_RATE:
                fee = round(sum(ln.day_rate for ln in c.lines), 2)
                inv_date = c.cancelled_on + DAY * r.choice([0, 0, 1, 2])
                if inv_date <= END:
                    self._bill(c, [(None, CHARGE_CANCEL_FEE, 1.0, fee)], inv_date)
            return
        for ln in c.lines:
            self._events(ln)
            if ln.wo:
                self._work_order(ln.asset_id, c.branch_id, ln.wo[0], ln.ret + DAY, ln.wo[1])
        ends = [ln.swap_date or ln.call_off for ln in c.lines]
        if max(ends) > END:
            return  # still on rent at the end of history: not billed yet
        charges = []
        for ln in c.lines:
            end = ln.swap_date or ln.call_off
            days = billable_days(ln.on_rent, end)
            rent = round(days * ln.day_rate, 2)
            charges.append((ln.line_id, "RNT", float(days), ln.day_rate))
            if ln.waiver:
                charges.append((ln.line_id, "DW", 1.0, round(rent * WAIVER_RATE, 2)))
            if ln.class_id not in NO_FUEL_CLASSES and r.random() < 0.35:
                charges.append((ln.line_id, "FUEL", float(r.randint(5, 60)), FUEL_PRICE[c.currency]))
            charges.append((ln.line_id, "ENV", 1.0, round(rent * ENV_FEE_RATE, 2)))
        if c.delivery:
            charges.append((None, "DLV", float(c.delivery[1]), c.delivery[0]))
        inv_date = max(ends) + DAY * r.choice([0, 0, 1, 2])
        if inv_date > END:
            return
        self._bill(c, charges, inv_date)
        for ln in c.lines:
            if ln.damaged and ln.ret <= END:
                self._damage_claim(ln)

    def _events(self, ln: _Line) -> None:
        r = self.rng
        s = self.sink
        if ln.on_rent > END:
            return
        on_ts = self._ts(ln.on_rent, 7, 10)
        s.add("rental_event", (self._next("event"), ln.line_id, "ON_RENT", on_ts))
        if ln.swap_date:
            s.add("rental_event", (self._next("event"), ln.line_id, "SWAP", self._ts(ln.swap_date, 11, 13)))
            if ln.ret <= END:
                s.add("rental_event", (self._next("event"), ln.line_id, "RETURN",
                                       self._ts(ln.ret, 14 if ln.ret == ln.swap_date else 8, 16)))
            return
        # R2: some customers give notice, while the unit is out, of the day they expect to finish. It's logged
        # under its own code and doesn't stop billing; only the call-off does. A notice can precede a call-off
        # that falls after the end of history, so a line whose latest event isn't the on-rent can still be
        # accruing.
        span = (ln.call_off - ln.on_rent).days
        if r.random() < NOTICE_RATE and span >= 2:
            notice = ln.on_rent + dt.timedelta(days=r.randint(1, span - 1))
            if notice <= END:
                s.add("rental_event", (self._next("event"), ln.line_id, EVENT_NOTICE, self._ts(notice, 8, 17)))
        if ln.call_off > END:
            return
        call_ts = self._ts(ln.call_off, 11, 17)
        if call_ts <= on_ts:
            call_ts = on_ts + dt.timedelta(hours=2)
        s.add("rental_event", (self._next("event"), ln.line_id, EVENT_CALL_OFF, call_ts))
        ret_ts = self._ts(ln.ret, 18, 19) if ln.ret == ln.call_off else self._ts(ln.ret, 8, 16)
        # R2's second rework (#3): on most lines dispatch logs the pickup, under another opaque code, after the
        # call-off and before the return, so the event just before a return is the pickup, not the call-off. It
        # doesn't affect billing. Walk-in returns have none, and a unit called off near the end of history may
        # not be dispatched yet.
        if r.random() < PICKUP_RATE:
            same_day = ln.ret == ln.call_off or r.random() < 0.6
            pick_ts = (ret_ts - dt.timedelta(minutes=r.randint(20, 150)) if same_day
                       else self._ts(ln.ret - DAY, 7, 17))
            pick_ts = max(pick_ts, call_ts + dt.timedelta(minutes=10))
            if pick_ts >= ret_ts:
                pick_ts = call_ts + dt.timedelta(minutes=int((ret_ts - call_ts).total_seconds() // 120))
            if pick_ts.date() <= END:
                s.add("rental_event", (self._next("event"), ln.line_id, EVENT_PICKUP, pick_ts))
        if ln.ret <= END:
            s.add("rental_event", (self._next("event"), ln.line_id, "RETURN", ret_ts))

    def _invoice(self, c: _Contract, charges, inv_date, ref, doc_type=DOC_INVOICE, *, deleted=False,
                 contract_id=None) -> int:
        """Write one invoice document. `ref` is the invoice a rebill replaces, a supplementary invoice adds to or a
        credit note credits."""
        iid = self._next("invoice")
        lines = []
        total = 0.0
        for line_id, kind, qty, price in charges:
            amount = round(qty * price, 2)
            total += amount
            lines.append((self._next("invoice_line"), iid, line_id, kind, qty, price, amount))
        due = None if doc_type == DOC_CREDIT_NOTE else inv_date + dt.timedelta(days=30)
        self.sink.add("invoice", (iid, f"INV{iid:08d}", contract_id or c.contract_id, c.account, c.branch_id, inv_date,
                                  due, c.currency, round(total, 2), doc_type, ref, "Y" if deleted else "N"))
        self.sink.add_all("invoice_line", lines)
        return iid

    def _bill(self, c: _Contract, charges, inv_date: dt.date) -> None:
        """Invoice a contract; maybe rebill it (R8), credit a fee on the latest invoice and bill a late fuel charge
        on a supplementary invoice, then take payment on the latest invoice (and on the supplementary one)."""
        r = self.rng
        iid = self._invoice(c, charges, inv_date, None)
        latest_date = inv_date
        p_rebill = 0.05
        while r.random() < p_rebill:
            rebill_date = latest_date + dt.timedelta(days=r.randint(3, 40))
            if rebill_date > END:
                break
            charges = self._adjust(charges)
            iid = self._invoice(c, charges, rebill_date, iid, DOC_REBILL)
            latest_date = rebill_date
            p_rebill = 0.25  # a rebill is itself rebilled now and then
        total = round(sum(round(q * p, 2) for _, _, q, p in charges), 2)
        chain_date = latest_date
        # R8's rework (#3): a credit note fills in the same reference as a rebill but doesn't replace the invoice
        # it credits. It credits a fuel, environmental or damage-waiver charge in full, never rental revenue.
        if r.random() < CREDIT_NOTE_RATE:
            creditable = [ch for ch in charges if ch[1] in ("FUEL", "ENV", "DW")]
            credit_date = latest_date + dt.timedelta(days=r.randint(2, 30))
            if creditable and credit_date <= END:
                line_id, kind, qty, price = r.choice([ch for ch in creditable if ch[1] == "FUEL"] or creditable)
                self._invoice(c, [(line_id, kind, -qty, price)], credit_date, iid, DOC_CREDIT_NOTE)
                total = round(total - round(qty * price, 2), 2)
                latest_date = credit_date
        # R8's second rework (#3): a supplementary invoice, a late fuel charge, is positive like a rebill and refers to
        # the latest invoice like one, but adds to that invoice rather than replacing it. It has its own due date and
        # is paid on its own. It never carries rental revenue (RNT, DLV).
        fuelled = [] if c.cancelled_on else [ln for ln in c.lines if ln.class_id not in NO_FUEL_CLASSES]
        if fuelled and r.random() < SUPPLEMENT_RATE:
            sup_date = chain_date + dt.timedelta(days=r.randint(3, 25))
            if sup_date <= END:
                ln = r.choice(fuelled)
                gallons, price = float(r.randint(5, 40)), FUEL_PRICE[c.currency]
                sid = self._invoice(c, [(ln.line_id, "FUEL", gallons, price)], sup_date, iid, DOC_SUPPLEMENT)
                sup_paid = sup_date + dt.timedelta(days=r.randint(8, 60))
                if r.random() < 0.9 and sup_paid <= END:
                    self.sink.add("payment", (self._next("payment"), sid, c.account, sup_paid,
                                              round(gallons * price, 2), c.currency,
                                              "CARD" if c.customer["seg"] == "HOM" else "ACH"))
        method = "CARD" if c.customer["seg"] == "HOM" else r.choices(["ACH", "CHECK", "CARD"], [0.5, 0.35, 0.15])[0]
        u = r.random()
        if u < 0.06:
            return  # never paid
        paid_on = latest_date + dt.timedelta(days=r.randint(8, 75))
        if u < 0.11:  # paid in two parts
            first = round(total * r.uniform(0.3, 0.7), 2)
            if paid_on <= END:
                self.sink.add("payment", (self._next("payment"), iid, c.account, paid_on, first, c.currency, method))
            paid_on += dt.timedelta(days=r.randint(10, 60))
            if r.random() < 0.5 and paid_on <= END:
                self.sink.add("payment", (self._next("payment"), iid, c.account, paid_on, round(total - first, 2),
                                          c.currency, method))
            return
        if paid_on <= END:
            self.sink.add("payment", (self._next("payment"), iid, c.account, paid_on, total, c.currency, method))

    def _adjust(self, charges):
        """A rebill's corrected charges: a disputed day credited, or a fee or delivery removed."""
        r = self.rng
        charges = list(charges)
        rnt = [i for i, ch in enumerate(charges) if ch[1] == "RNT" and ch[2] > 1]
        fees = [i for i, ch in enumerate(charges) if ch[1] in ("FUEL", "DLV")]
        if rnt and (not fees or r.random() < 0.6):
            i = r.choice(rnt)
            line_id, kind, qty, price = charges[i]
            charges[i] = (line_id, kind, qty - 1, price)
        elif fees:
            charges.pop(r.choice(fees))
        else:
            i = r.randrange(len(charges))
            line_id, kind, qty, price = charges[i]
            charges[i] = (line_id, kind, qty, round(price * 0.9, 2))
        return charges

    _DAMAGE = ["Cracked boom cylinder", "Bent bucket teeth", "Torn seat and cracked display", "Hydraulic hose cut",
               "Damaged platform rail", "Flat tire and bent rim", "Engine run dry, seized", "Crushed light mast",
               "Broken track", "Shattered cab glass"]

    def _damage_claim(self, ln: _Line) -> None:
        r = self.rng
        claim_date = ln.ret + dt.timedelta(days=r.randint(1, 5))
        if claim_date > END:
            return
        replacement = self.classes[ln.class_id][3]
        # Spread so the 15% waiver cap (R9) often binds, and claims without the waiver can be large.
        assessed = round(replacement * r.choice([r.uniform(0.02, 0.15), r.uniform(0.15, 0.6)]), 2)
        status = "CLOSED" if claim_date + dt.timedelta(days=45) <= END else "OPEN"
        self.sink.add("damage_claim", (self._next("claim"), ln.line_id, ln.asset_id, claim_date, assessed, status,
                                       r.choice(self._DAMAGE)))


def simulate(seed: int, scale: float, sink: TableSink) -> None:
    Simulation(seed, scale, sink).run()
