# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""tallgrass-demand: simulated demand for the synthetic benchmark (issue #18).

  tallgrass-demand --generator-out DIR [--seed N] [--pairs N]

Personas (simulated analysts with goals) produce what a customer would export
from its warehouse and help desk:

  DIR/demand/query_log.jsonl   one record per logged query, in the import format
                               (sql, timestamp, user, nearby_text, source), for build-set
  DIR/demand/tickets.jsonl     tickets and chat threads to the data team that weren't
                               answered with SQL: policy questions pointed at a document,
                               declined requests, and requests sent back for clarification
                               (the format build-set --tickets reads, #10)
  DIR/demand/query_tickets.jsonl  threads answered with a query; each is the nearby_text of
                               that query's first run in the log
  DIR/demand/personas.json     the roster: each persona's share, goals, habits and users

The log holds human queries and machine traffic (ETL, dbt and dashboard service
roles, DDL and DML) for build-set's filter to drop, and reruns of the same
query. Persona shares are of distinct-user traffic: each persona gets its share
of the (user, query fingerprint) pairs, as in the Personas table of
docs/eval-design.md.

The only file read is DIR/manifest.json, for the seed. The persona generator
never sees hidden/, the catalog, the documents or the metrics YAML; what the
personas know is code in persona_queries.py. demand/ isn't uploaded by the
infra scripts (they upload only tables/ and documents/).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from dataclasses import dataclass
from pathlib import Path
from random import Random

from context_evals.synthetic import naming
from context_evals.synthetic.persona_queries import BRANCHES, REGIONS, Ctx, Template, by_persona

DEFAULT_PAIRS = 800  # human (user, query fingerprint) pairs
SOURCE = "tallgrass-query-history"
WINDOW = (dt.date(2025, 2, 10), dt.date(2026, 12, 31))  # when the logged queries ran; inside the history


@dataclass(frozen=True)
class Persona:
    key: str
    label: str
    share: float
    users: int
    goals: str
    habit: str  # how they ask the data team
    channel: str  # ticket or chat
    ask_rate: float  # share of their queries that start from a ticket or chat message


PERSONAS = [
    Persona("branch_manager", "Branch manager", 0.30, 20,
            "Run the yard: what's out on rent, what's overdue, what's waiting for pickup, what's in the shop.",
            "Short chat messages before the morning call; names their own branch.", "chat", 0.25),
    Persona("fleet_planner", "Fleet planner", 0.15, 8,
            "Put the fleet where demand is: utilization, transfers, idle units, fleet age.",
            "Tickets with a clear scope, often a fiscal year and a region.", "ticket", 0.35),
    Persona("finance_analyst", "Finance analyst", 0.15, 8,
            "Close the books and report: rental revenue, governed metrics, fiscal periods, scorecards.",
            "Tickets tied to the close calendar and the board deck; uses metric names.", "ticket", 0.45),
    Persona("sales_ops", "Sales ops", 0.15, 8,
            "Grow accounts: rep leaderboards, active customers, new and unassigned customers.",
            "Tickets before territory reviews and the sales kickoff.", "ticket", 0.35),
    Persona("credit_collections", "Credit and collections", 0.10, 6,
            "Collect what's owed: AR aging, payments, credit limits, damage recovery, and policy.",
            "Tickets, many about what policy allows rather than numbers.", "ticket", 0.30),
    Persona("regional_vp", "Regional VP", 0.10, 6,
            "Board-level view of their region: revenue against last year, utilization, rankings.",
            "Brief emails and chats, often vague about the measure or the period.", "chat", 0.50),
    Persona("new_hire", "New hire analyst", 0.05, 4,
            "Learn the business; sometimes asks for data the warehouse doesn't hold.",
            "Lots of chat questions to the data team.", "chat", 0.60),
]

_FIRST = ["Alex", "Bea", "Carlos", "Dana", "Eli", "Farah", "Gus", "Hana", "Ivan", "Jo", "Kai", "Lena", "Marco",
          "Nia", "Omar", "Priya", "Quinn", "Rosa", "Sam", "Tara", "Uma", "Vic", "Wes", "Xena", "Yusuf", "Zoe"]
_LAST = ["Abara", "Brandt", "Castillo", "Dubois", "Eriksen", "Fontaine", "Gallo", "Haddad", "Ishikawa", "Jensen",
         "Kowalski", "Lindqvist", "Moreau", "Novak", "Okafor", "Petrov", "Quintero", "Rasmussen", "Sato",
         "Tremblay", "Ueda", "Varga", "Whitfield", "Xu", "Yilmaz", "Zielinski", "Morgan", "Nakamura", "Olsen",
         "Pereira", "Reyes", "Schmidt", "Kaur", "Larsen", "Mendes", "Nguyen", "Ortiz", "Park", "Quigley"]

# Machine traffic: service roles that build-set's default patterns recognize.
ETL_USER = "svc-etl-nightly"
DBT_USER = "dbt-prod-runner"
DASHBOARD_USER = "fleet-dashboard-refresh"
AIRFLOW_USER = "airflow-ar-sync"


@dataclass
class Demand:
    records: list[dict]
    tickets: list[dict]
    roster: dict


# ---------------------------------------------------------------- roster


def _roster(rng: Random) -> dict:
    names: set[str] = set()
    people: dict[str, list[dict]] = {}
    managed = rng.sample([b[0] for b in BRANCHES], next(p.users for p in PERSONAS if p.key == "branch_manager"))
    for p in PERSONAS:
        users = []
        for i in range(p.users):
            while True:
                first, last = rng.choice(_FIRST), rng.choice(_LAST)
                user = f"{first[0]}{last}".lower()
                if user not in names:
                    break
            names.add(user)
            u = {"user": user, "name": f"{first} {last}"}
            if p.key == "branch_manager":
                u["branch_id"] = managed[i]
            if p.key == "regional_vp":
                u["region_id"] = sorted(REGIONS)[i % len(REGIONS)]
            users.append(u)
        people[p.key] = users
    return {
        "note": "Simulated analysts. Shares are of distinct-user traffic: (user, query fingerprint) pairs.",
        "personas": {p.key: {"label": p.label, "share": p.share, "goals": p.goals, "habit": p.habit,
                             "channel": p.channel, "users": people[p.key]} for p in PERSONAS},
        "service_roles": [ETL_USER, DBT_USER, DASHBOARD_USER, AIRFLOW_USER],
    }


# ---------------------------------------------------------------- human queries


def _ts(rng: Random, day: dt.date) -> str:
    t = dt.datetime.combine(day, dt.time(rng.randint(13, 23), rng.randint(0, 59), rng.randint(0, 59)))
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")  # 7am to 6pm in the Central time zone, in UTC


def _day(rng: Random, lo: dt.date, hi: dt.date) -> dt.date:
    return lo + dt.timedelta(days=rng.randint(0, (hi - lo).days))


def _reformat(sql: str, rng: Random) -> str:
    """The same query typed again: different whitespace or case, or a trailing comment."""
    k = rng.randint(0, 2)
    if k == 0:
        return re.sub(r"\s+", " ", sql).strip()
    if k == 1:
        return sql + "\n-- rerun"
    return re.sub(r"\b(SELECT|FROM|WHERE|GROUP BY|ORDER BY|JOIN)\b", lambda m: m.group(0).lower(), sql)


def _ctx(rng: Random, day: dt.date, user: dict) -> Ctx:
    return Ctx(rng, day, branch=user.get("branch_id"), region=user.get("region_id"))


TICKET_SOURCE = "tallgrass-help-desk"


class _Tickets:
    """Threads to the data team, in the format `build-set --tickets` reads (#10): `channel`, `request`, `reply`
    and `resolution` (answered, declined or clarification_requested), plus `id`, `timestamp`, `user` and
    `source`. Extra fields: `subject` (tickets only), `topic` (data or policy), `answered_with_sql` (the
    thread is the nearby text of a logged query), and `in_documents` / `document` (whether the thread is also
    one of the corpus's documents/tickets/ threads; persona threads never are, but the tag says so)."""

    def __init__(self) -> None:
        self.items: list[dict] = []

    def add(self, *, created: str, author: str, channel: str, subject: str, body: str, status: str,
            reply: str, topic: str, logged: bool) -> dict:
        t = {"id": f"DATA-{1001 + len(self.items)}", "channel": channel, "timestamp": created, "user": author,
             "source": TICKET_SOURCE, "subject": subject if channel == "ticket" else "", "request": body,
             "reply": reply, "resolution": status, "topic": topic, "answered_with_sql": logged,
             "in_documents": False, "document": None}
        self.items.append(t)
        return t


_ANSWERED = ["Here's the query and the numbers.", "Pulled from the warehouse; results attached.",
             "Done. Query and output are in the thread.", "Numbers attached; shout if they look off."]
_PREFACE = {"ticket": ["", "For the monthly close: ", "Quick one: ", "Needed for Thursday's review. "],
            "chat": ["", "hey, ", "morning! ", "quick q: "]}


def nearby_text(ticket: dict) -> str:
    """How a ticket or chat message appears next to the query that answered it."""
    if ticket["channel"] == "ticket":
        return f"{ticket['id']}: {ticket['subject']}\n{ticket['request']}"
    return f"#data-help {ticket['user']}: {ticket['request']}"


def _human(rng: Random, roster: dict, pairs: int, tickets: _Tickets) -> list[dict]:
    templates = by_persona()
    records: list[dict] = []
    for p in PERSONAS:
        users = roster["personas"][p.key]["users"]
        shapes: list[tuple[Template, dict]] = [(t, v) for t in templates[p.key] for v in t.variants()]
        order = list(range(len(shapes)))
        rng.shuffle(order)  # which shapes are popular differs by seed
        weight = {j: 1.0 / (rank + 1) ** 0.7 for rank, j in enumerate(order)}
        taken: dict[int, set[str]] = {j: set() for j in weight}
        quota = round(p.share * pairs)
        if quota > len(shapes) * len(users):
            raise ValueError(f"{p.key}: {quota} pairs asked for, only {len(shapes) * len(users)} possible")
        # Every shape is asked by someone (the long tail of one-off queries) when the quota allows; the
        # rest of the quota goes to popular shapes, which several people ask.
        first = order if quota >= len(shapes) else _weighted_sample(rng, order, weight, quota)
        for n in range(quota):
            if n < len(first):
                j = first[n]
            else:
                open_ = [k for k in sorted(weight) if len(taken[k]) < len(users)]
                j = rng.choices(open_, weights=[weight[k] for k in open_])[0]
            user = rng.choice([u for u in users if u["user"] not in taken[j]])
            taken[j].add(user["user"])
            t, v = shapes[j]
            records.extend(_runs(rng, p, t, v, user, tickets))
    return records


def _weighted_sample(rng: Random, items: list[int], weight: dict[int, float], k: int) -> list[int]:
    pool, out = list(items), []
    for _ in range(k):
        j = rng.choices(pool, weights=[weight[i] for i in pool])[0]
        pool.remove(j)
        out.append(j)
    return out


def _runs(rng: Random, p: Persona, t: Template, v: dict, user: dict, tickets: _Tickets) -> list[dict]:
    """One user's runs of one query shape: the first, then reruns (the same query, or new literals)."""
    day = _day(rng, WINDOW[0], WINDOW[1] - dt.timedelta(days=7))
    L = t.literals(_ctx(rng, day, user))
    sql = naming.physical_sql(t.sql(v, L))
    out = []
    note = ""
    if rng.random() < p.ask_rate:
        created = _ts(rng, day)
        body = rng.choice(_PREFACE[p.channel]) + rng.choice(t.asks(v, L))
        tk = tickets.add(created=created, author=user["user"], channel=p.channel, subject=t.subject,
                         body=body, status="answered", reply=rng.choice(_ANSWERED), topic="data", logged=True)
        note = nearby_text(tk)
    runs = 1 + min(5, int(rng.expovariate(1.0)))
    for k in range(runs):
        if k:
            day = min(WINDOW[1], day + dt.timedelta(days=rng.randint(1, 30)))
            r = rng.random()
            if r < 0.4:
                sql = naming.physical_sql(t.sql(v, t.literals(_ctx(rng, day, user))))
            elif r < 0.6:
                sql = _reformat(sql, rng)
        out.append({"sql": sql, "timestamp": _ts(rng, day), "user": user["user"],
                    "nearby_text": note if k == 0 else "", "source": SOURCE})
    # Analysts sometimes stash a result in a scratch table; build-set drops these as DDL.
    if rng.random() < 0.03:
        out.append({"sql": f"CREATE TEMP TABLE scratch_{user['user']} AS {sql}", "timestamp": _ts(rng, day),
                    "user": user["user"], "nearby_text": "", "source": SOURCE})
    return out


# ---------------------------------------------------------------- tickets with no query behind them

_DECLINED = {
    "branch_manager": [("Lost customer", "Can you tell me which competitor our lost customers went to?",
                        "We don't track where lost customers go; sales may have notes in the CRM.")],
    "fleet_planner": [("Unit locations", "Can I get live GPS locations for every unit out on rent?",
                       "Telematics isn't in the warehouse; the vendor portal has live locations.")],
    "finance_analyst": [("Budget versus actual", "Can you add budget numbers next to rental revenue in the "
                                                  "close deck?",
                         "Budgets live in the planning tool, not the warehouse, so we can't join them.")],
    "sales_ops": [("Quote pipeline", "What's the open quote pipeline by rep?",
                   "Quotes are in the CRM, which isn't loaded into the warehouse.")],
    "credit_collections": [("Credit scores", "Can you add each customer's bureau credit score to the AR report?",
                            "We don't receive bureau scores; credit pulls them case by case.")],
    "regional_vp": [("Market share", "What's our market share in each region?",
                     "We don't have market-size data, so share can't be computed from the warehouse.")],
    "new_hire": [("Engine hours", "Which units have the most engine hours?",
                  "Engine hours come from telematics, which isn't in the warehouse."),
                 ("Customer satisfaction", "What's our average customer satisfaction score by branch?",
                  "We don't run a satisfaction survey, so there's no score to report."),
                 ("Churn", "Which customers are going to stop renting from us next quarter?",
                  "That needs a forecasting model; the warehouse only has history."),
                 ("Competitor rates", "What are competitors charging for a 45 ft boom lift in Denver?",
                  "We don't hold competitor pricing.")],
}

_CLARIFY_REPLY = ("Which measure do you mean, and for which period? For example rental revenue, time "
                  "utilization or active customers, for a fiscal period or a fiscal year.")

_CLARIFY = {
    "branch_manager": ["How's my branch doing?", "Can you send me my numbers?"],
    "fleet_planner": ["Which units should we move?", "Is the fleet too big?"],
    "finance_analyst": ["Revenue for Q3?", "Can I get the usual close numbers?"],
    "sales_ops": ["How many customers do we have now versus before?", "Who are our best customers?"],
    "credit_collections": ["How bad is collections right now?"],
    "regional_vp": ["How is {region} doing?", "Are we on track this year?", "Send me the numbers for the board.",
                    "Is utilization good enough in {region}?", "How did we do last quarter?"],
    "new_hire": ["Can I get the numbers for the meeting?", "What were sales?"],
}

# Policy questions: answered by pointing at a document, not with a query. They feed #10's document questions.
_POLICY = [
    ("Damage on a waiver contract", "A customer who bought the damage waiver brought back a boom lift with a "
     "bent platform. How much of the repair can we bill them?", "credit policy", "damage liability"),
    ("Damage without a waiver", "No waiver on this contract and the excavator came back with a cracked bucket. "
     "What can we recover from the customer?", "credit policy", "damage liability"),
    ("Government overdue", "When should we start chasing a school district for an overdue unit?",
     "rental operations handbook", "overdue contracts"),
    ("Weekend billing", "A customer is disputing how many days we billed for a rental that ran over a weekend. "
     "How are weekend days billed?", "rental operations handbook", "billable days"),
    ("Billing end date", "Customer says they phoned on Tuesday to say they were done but we only collected the "
     "unit on Friday. Which day do we bill through?", "rental operations handbook", "end of billing"),
    ("Canadian revenue", "How do Canadian branches' numbers get into the USD revenue report?",
     "finance metric definitions", "currency"),
]


def _unlogged(rng: Random, roster: dict, tickets: _Tickets) -> None:
    for p in PERSONAS:
        for user in roster["personas"][p.key]["users"]:
            n_declined = {"new_hire": 2}.get(p.key, 1 if rng.random() < 0.3 else 0)
            n_clarify = {"regional_vp": 2, "new_hire": 1}.get(p.key, 1 if rng.random() < 0.2 else 0)
            n_policy = {"credit_collections": 2}.get(p.key, 1 if p.key == "branch_manager" and rng.random() < 0.2
                                                     else 0)
            for _ in range(n_declined):
                subject, body, reply = rng.choice(_DECLINED[p.key])
                tickets.add(created=_ts(rng, _day(rng, *WINDOW)), author=user["user"], channel=p.channel,
                            subject=subject, body=body, status="declined", reply=reply, topic="data", logged=False)
            for _ in range(n_clarify):
                region = REGIONS[user.get("region_id") or rng.choice(sorted(REGIONS))]
                body = rng.choice(_CLARIFY[p.key]).format(region=region)
                tickets.add(created=_ts(rng, _day(rng, *WINDOW)), author=user["user"], channel=p.channel,
                            subject="Numbers request", body=body, status="clarification_requested",
                            reply=_CLARIFY_REPLY, topic="data", logged=False)
            for _ in range(n_policy):
                subject, body, doc, section = rng.choice(_POLICY)
                tickets.add(created=_ts(rng, _day(rng, *WINDOW)), author=user["user"], channel="ticket",
                            subject=subject, body=body, status="answered",
                            reply=f"That's covered in the {doc}; see the section on {section}.", topic="policy",
                            logged=False)


# ---------------------------------------------------------------- machine traffic

_DASHBOARD_TILES = [
    "SELECT fiscal_year, fiscal_period, time_util FROM fleet_dash_util_vw ORDER BY 1, 2",
    "SELECT rgn_id, sum(rev_amt) AS rev FROM rev_by_rgn_mthly GROUP BY 1",
    "SELECT count(*) AS open_contracts FROM rental_contract WHERE status_cd = 'OPN'",
    "SELECT branch_id, sum(rental_revenue_usd) AS rev FROM fin_rntl_rev_dly WHERE invoice_date >= DATE '{d}' GROUP BY 1",
]
_ETL = [
    "DELETE FROM stg_load_audit WHERE load_dt < DATE '{d}'",
    "INSERT INTO stg_load_audit (tbl_nm, load_dt, row_cnt) VALUES ('{t}', DATE '{d}', {n})",
    "UPDATE stg_load_audit SET status_txt = 'DONE' WHERE load_dt = DATE '{d}'",
    "TRUNCATE TABLE stg_{t}",
    "CREATE TABLE IF NOT EXISTS stg_load_audit (tbl_nm VARCHAR, load_dt DATE, row_cnt BIGINT, status_txt VARCHAR)",
]
_DBT = [
    "CREATE OR REPLACE TABLE fin_rev_daily_tmp AS SELECT * FROM fin_rev_daily WHERE inv_dt >= DATE '{d}'",
    "DROP TABLE IF EXISTS fin_rev_daily_tmp",
]
_AIRFLOW = [
    "SELECT max(event_ts) AS high_water FROM rental_event",
    "SELECT count(*) AS n FROM payment WHERE payment_date = DATE '{d}'",
]


def _machine(rng: Random, n_target: int) -> list[dict]:
    out: list[dict] = []
    tables = sorted(naming.TABLES.values())
    day = WINDOW[0]
    days = (WINDOW[1] - WINDOW[0]).days + 1
    per_day = max(1, round(n_target / days))
    while day <= WINDOW[1] and len(out) < n_target:
        for _ in range(rng.randint(max(0, per_day - 1), per_day + 1)):
            user, pool = rng.choices([(ETL_USER, _ETL), (DBT_USER, _DBT), (DASHBOARD_USER, _DASHBOARD_TILES),
                                      (AIRFLOW_USER, _AIRFLOW)], weights=[4, 1, 4, 2])[0]
            text = rng.choice(pool).format(d=(day - dt.timedelta(days=rng.randint(0, 28))).isoformat(),
                                           t=rng.choice(tables), n=rng.randint(10, 50000))
            out.append({"sql": naming.physical_sql(text), "timestamp": _ts(rng, day), "user": user,
                        "nearby_text": "", "source": SOURCE})
        day += dt.timedelta(days=1)
    return out


# ---------------------------------------------------------------- entry points


def simulate_demand(seed: int, pairs: int = DEFAULT_PAIRS) -> Demand:
    """The query log, tickets and roster for a seed. Pure: reads nothing."""
    rng = Random(f"tallgrass-demand-{seed}")
    roster = _roster(rng)
    tickets = _Tickets()
    human = _human(rng, roster, pairs, tickets)
    machine = _machine(rng, len(human))
    _unlogged(rng, roster, tickets)
    records = sorted(human + machine, key=lambda r: (r["timestamp"], r["user"], r["sql"]))
    tickets.items.sort(key=lambda t: t["id"])
    return Demand(records, tickets.items, roster)


def write_demand(out_dir: str | Path, seed: int | None = None, pairs: int = DEFAULT_PAIRS) -> Demand:
    """Write demand/ into a generator output directory. Reads only its manifest.json (for the seed)."""
    out_dir = Path(out_dir)
    manifest = json.loads((out_dir / "manifest.json").read_text())
    demand = simulate_demand(manifest["seed"] if seed is None else seed, pairs)
    d = out_dir / "demand"
    d.mkdir(parents=True, exist_ok=True)
    _write_jsonl(d / "query_log.jsonl", demand.records)
    # build-set --tickets mines threads that weren't answered with SQL; the ones that were are already in the
    # log as nearby text, so they go in a file of their own rather than becoming a second question.
    _write_jsonl(d / "tickets.jsonl", [t for t in demand.tickets if not t["answered_with_sql"]])
    _write_jsonl(d / "query_tickets.jsonl", [t for t in demand.tickets if t["answered_with_sql"]])
    (d / "personas.json").write_text(json.dumps(demand.roster, indent=2, sort_keys=True) + "\n")
    return demand


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="tallgrass-demand", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--generator-out", type=Path, required=True, help="a tallgrass-generate output directory")
    p.add_argument("--seed", type=int, default=None, help="default: the generator's seed (manifest.json)")
    p.add_argument("--pairs", type=int, default=DEFAULT_PAIRS,
                   help="human (user, query fingerprint) pairs to generate")
    args = p.parse_args(argv)
    demand = write_demand(args.generator_out, args.seed, args.pairs)
    human = sum(1 for r in demand.records if r["user"] not in demand.roster["service_roles"])
    print(f"wrote {args.generator_out / 'demand'}: {len(demand.records):,} logged queries "
          f"({human:,} human, {len(demand.records) - human:,} service-role), {len(demand.tickets)} tickets")


if __name__ == "__main__":
    main()
