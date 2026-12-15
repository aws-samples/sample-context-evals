# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The pricing run (#27): measure what each AWS-using API costs per call, from the bill.

    pricing-run calls  --run-id ID --api API --n N [--not-before ISO-UTC]  -> results/pricing/<id>/calls.jsonl
    pricing-run derive --run-id ID                                         -> results/pricing/<id>/rates.json

`calls` makes N real calls of one API against the deployed synthetic benchmark, one at a time, and appends a
record per call. `derive` reads Cost Explorer for each UTC day that has calls and divides each billing operation's
usage that day by the calls of the one API billed under it. `run --aws-rates rates.json` then prices runs at
those rates (pricing.load_rates).

Why per UTC day: Cost Explorer gives AWS Context usage daily by OPERATION, and hourly granularity needs
infrastructure the benchmark doesn't have. So two APIs billed under the same operation can't share a day:
SearchAgentContext and TraverseAgentContext both bill as `SearchTraverse`. `calls` refuses to run an API on a UTC
day that already has calls, in any pricing run, of another API sharing one of its charges, or of the same API in
another pricing run (`derive` divides by one run's calls).

What each API is charged under (BILLING):

  SearchAgentContext             AWS Context SearchTraverse
  TraverseAgentContext           AWS Context SearchTraverse
  AgenticRetrieve                AWS Context AgenticRetrieval, and Bedrock knowledge-base retrieval: assumed,
                                 because it retrieves from the knowledge bases the Agent Context maps, which
                                 are the account's (if it doesn't, that part is $0)
  ExecuteSql                     AWS Context ExecuteSQL
  bedrock-agent-runtime:Retrieve Bedrock knowledge-base retrieval (arm D; arm F's RetrieveKnowledgeBase is the
                                 same call, so it gets the same rate)

"Bedrock knowledge-base retrieval" is the Amazon Bedrock or Amazon Bedrock Managed Knowledge Base usage whose
operation or usage type matches BEDROCK_KB_MATCH (retrieval, embedding or rerank usage). The first live derive
found a managed knowledge base bills under its own service, as USW2-Knowledge-Base:Consumption-based:Retrieval
per retrieval, with a separate Storage usage type the pattern leaves out. `derive --bedrock-match` overrides
the pattern, and rates.json records every unmatched usage row of both services. Model
inference from other work in the account (the eval's own agents, if they run on Bedrock) doesn't match.

AWS Context units are priced at the list price, pricing.AGENT_UNIT_USD, even on the free trial (Cost Explorer
then shows $0); Bedrock usage at its unblended cost. Measurement days must have no table reload, knowledge-base
sync or ingestion (`derive` warns on GraphCreation or GraphCuration usage) and no eval runs.

Every call is read-only: AgenticRetrieve runs with trace emission off, and nothing calls PutTrace,
StartEvaluation, change sets or curation proposals. The clients make one request per call (no SDK retries), so a
recorded call is one billed call.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from context_evals.agent_context import AGENTIC_API, RETRIEVE_KB_API, SEARCH_API, TRAVERSE_API
from context_evals.execute_sql import API as EXECUTE_SQL_API
from context_evals.kb import RETRIEVE_API
from context_evals.pricing import AGENT_UNIT_USD, MEASURED_SOURCE, estimated_apis

CALLS_FILE = "calls.jsonl"
NODES_FILE = "nodes.json"
RATES_FILE = "rates.json"
FORMAT = "context-evals.pricing-run/1"

AWS_CONTEXT = "AWS Context"  # Cost Explorer's SERVICE value
BEDROCK = "Amazon Bedrock"
# A managed knowledge base's retrieval and storage bill under their own service, not Amazon Bedrock (found in
# the first live derive, pr-2026-12: USW2-Knowledge-Base:Consumption-based:Retrieval, $0.001 per retrieval).
BEDROCK_SERVICES = [BEDROCK, "Amazon Bedrock Managed Knowledge Base"]
KB_RETRIEVAL = "knowledge-base retrieval"  # Bedrock usage rows matching BEDROCK_KB_MATCH, as one charge
BEDROCK_KB_MATCH = r"(?i)retriev|embed|rerank"  # not "knowledge": the KB's Storage usage type has it
INGESTION_OPERATIONS = ("GraphCreation", "GraphCuration")  # a day with these has background usage
STANDING_OPERATIONS = ("GraphStorage",)  # billed by time, every day; no API's charge

BILLING: dict[str, tuple[tuple[str, str], ...]] = {
    SEARCH_API: ((AWS_CONTEXT, "SearchTraverse"),),
    TRAVERSE_API: ((AWS_CONTEXT, "SearchTraverse"),),
    AGENTIC_API: ((AWS_CONTEXT, "AgenticRetrieval"), (BEDROCK, KB_RETRIEVAL)),
    EXECUTE_SQL_API: ((AWS_CONTEXT, "ExecuteSQL"),),
    RETRIEVE_API: ((BEDROCK, KB_RETRIEVAL),),
}
APIS = tuple(BILLING)
# Counted APIs that are the same billed call as a measured one, so they get its rate.
ALIASES = {RETRIEVE_KB_API: RETRIEVE_API}

PACE_S = 0.5  # pause between calls, to stay clear of throttling
MAX_CONSECUTIVE_ERRORS = 10  # a batch that keeps failing stops rather than spend its budget on errors
# Cost Explorer lags by up to about 24 hours. A day ended less than this long ago with no usage for an operation
# that had calls is pending, not free.
LAG_HOURS = 48
MIN_CALLS = 50  # below this, a few units of background usage move the per-call rate noticeably
CE_REQUEST_USD = 0.01

# ---------------------------------------------------------------- the fixed inputs

# Short searches, as an agent would type them, for SearchAgentContext and the knowledge-base Retrieve.
SEARCH_QUERIES = (
    "damage waiver liability cap",
    "rental revenue definition",
    "time utilization",
    "dollar utilization formula",
    "active customer",
    "internal customers excluded from revenue",
    "billable days weekend rule",
    "rebill supersedes original invoice",
    "credit note",
    "supplementary invoice late charge",
    "call-off notice",
    "pickup dispatch",
    "off rent date",
    "contract status codes",
    "cancelled contract",
    "branch 900",
    "plan rate currency conversion",
    "fiscal calendar periods",
    "equipment class categories",
    "original equipment cost",
    "asset transfer between branches",
    "service work order labor hours",
    "damage claim assessed amount",
    "rate card day week month rates",
    "customer segment codes",
    "parent account rollup",
    "sales rep assignment",
    "payment methods",
    "invoice due date terms",
    "soft-deleted rows",
    "environmental fee charge",
    "fuel charge",
    "delivery charge",
    "swap event replacement line",
    "expected return date",
    "region and country",
    "accounts receivable aging",
    "fleet on rent",
    "certified revenue table",
    "credit limit",
)

# Whole questions, as an analyst would ask them, for AgenticRetrieve.
QUESTIONS = (
    "What is the damage waiver liability cap?",
    "How is rental revenue defined, and what does it exclude?",
    "How is time utilization calculated?",
    "How is dollar utilization calculated?",
    "What counts as an active customer?",
    "Which customers count as internal, and how are they treated in revenue?",
    "How are weekend days billed on a rental?",
    "When a contract is rebilled, which invoice counts?",
    "How should credit notes be treated in revenue?",
    "What is a supplementary invoice and how does it relate to the original?",
    "When does a rental stop accruing charges after the customer calls it off?",
    "What is branch 900 and should it be included in branch metrics?",
    "Which exchange rate is used to report revenue in USD?",
    "What do the contract status codes mean?",
    "What are the rental event types and what does each mean?",
    "How do I tell whether a row has been soft-deleted?",
    "Which charge types make up an invoice line?",
    "How do parent accounts roll up across customers?",
    "What is original equipment cost used for?",
    "How are fiscal periods and quarters defined?",
    "What does a pickup dispatch event mean for the rental period?",
    "How are damage claims linked to contracts and assets?",
    "What is the difference between a customer and a customer account?",
    "How are asset transfers between branches recorded?",
    "Which table should I use for certified revenue figures?",
)

# Read-only queries on the benchmark's physical schema (synthetic/naming.py), from simple counts to joins, for
# ExecuteSql. Plain table names: ExecuteSqlEngine rewrites them to their Glue table ARNs.
SQL = (
    "SELECT count(*) AS n FROM brnch",
    "SELECT rgn_id, count(*) AS branches FROM brnch GROUP BY rgn_id ORDER BY rgn_id",
    "SELECT c_stat_cd, count(*) AS contracts FROM ord_hdr GROUP BY c_stat_cd ORDER BY c_stat_cd",
    "SELECT seg_cd, count(*) AS customers FROM cust_mstr GROUP BY seg_cd ORDER BY seg_cd",
    "SELECT evt_typ_cd, count(*) AS events FROM ord_evt GROUP BY evt_typ_cd ORDER BY evt_typ_cd",
    "SELECT doc_typ_cd, count(*) AS invoices, sum(inv_tot_amt) AS total FROM inv_hdr GROUP BY doc_typ_cd "
    "ORDER BY doc_typ_cd",
    "SELECT chrg_typ_cd, sum(amt) AS amount FROM inv_ln GROUP BY chrg_typ_cd ORDER BY chrg_typ_cd",
    "SELECT cat_cd, count(*) AS classes, avg(repl_cst) AS avg_replacement FROM eqp_cls GROUP BY cat_cd "
    "ORDER BY cat_cd",
    "SELECT b.brnch_nm, count(*) AS contracts FROM ord_hdr o JOIN brnch b ON b.brnch_id = o.brnch_id "
    "GROUP BY b.brnch_nm ORDER BY contracts DESC LIMIT 10",
    "SELECT c.cls_nm, count(*) AS assets, sum(a.oec_amt) AS oec FROM ast_mstr a JOIN eqp_cls c "
    "ON c.cls_id = a.cls_id GROUP BY c.cls_nm ORDER BY oec DESC LIMIT 10",
    "SELECT h.curr_cd, sum(l.amt) AS rental FROM inv_ln l JOIN inv_hdr h ON h.inv_id = l.inv_id "
    "WHERE l.chrg_typ_cd = 'RNT' GROUP BY h.curr_cd ORDER BY h.curr_cd",
    "SELECT pmt_mthd_cd, count(*) AS payments, sum(amt) AS paid FROM ar_pmt GROUP BY pmt_mthd_cd "
    "ORDER BY pmt_mthd_cd",
    "SELECT clm_stat_cd, count(*) AS claims, sum(assd_amt) AS assessed FROM dmg_clm GROUP BY clm_stat_cd "
    "ORDER BY clm_stat_cd",
    "SELECT wo_typ_cd, count(*) AS work_orders, avg(lbr_hrs) AS avg_hours FROM svc_wo GROUP BY wo_typ_cd "
    "ORDER BY wo_typ_cd",
    "SELECT fsc_yr, fsc_qtr, count(*) AS days FROM fsc_cal_dt GROUP BY fsc_yr, fsc_qtr ORDER BY fsc_yr, fsc_qtr",
    "SELECT r.rgn_nm, count(DISTINCT a.acct_id) AS accounts FROM cust_acct a JOIN cust_mstr c "
    "ON c.cust_id = a.cust_id JOIN brnch b ON b.brnch_id = c.home_brnch_id JOIN rgn r ON r.rgn_id = b.rgn_id "
    "GROUP BY r.rgn_nm ORDER BY r.rgn_nm",
    "SELECT s.rep_nm, count(*) AS contracts FROM ord_hdr o JOIN slsrep s ON s.slsrep_id = o.slsrep_id "
    "GROUP BY s.rep_nm ORDER BY contracts DESC LIMIT 10",
    "SELECT dw_ind, count(*) AS lines, avg(dy_rt) AS avg_day_rate FROM ord_ln GROUP BY dw_ind ORDER BY dw_ind",
    "SELECT from_brnch_id, to_brnch_id, count(*) AS transfers FROM ast_xfer GROUP BY from_brnch_id, to_brnch_id "
    "ORDER BY transfers DESC LIMIT 10",
    "SELECT cls_id, avg(dy_rt) AS day_rate, avg(wk_rt) AS week_rate, avg(mo_rt) AS month_rate FROM rt_crd "
    "GROUP BY cls_id ORDER BY cls_id LIMIT 20",
    "WITH lines AS (SELECT ord_id, count(*) AS n FROM ord_ln GROUP BY ord_id) "
    "SELECT n AS lines_per_contract, count(*) AS contracts FROM lines GROUP BY n ORDER BY n",
    "SELECT h.inv_no, h.inv_tot_amt, r.inv_no AS ref_inv_no FROM inv_hdr h JOIN inv_hdr r "
    "ON r.inv_id = h.ref_inv_id WHERE h.doc_typ_cd = '02' ORDER BY h.inv_no LIMIT 20",
    "SELECT count(*) AS late FROM inv_hdr h JOIN ar_pmt p ON p.inv_id = h.inv_id WHERE p.pmt_dt > h.due_dt",
    "SELECT o.ord_no, count(e.evt_id) AS events FROM ord_hdr o JOIN ord_ln l ON l.ord_id = o.ord_id "
    "JOIN ord_evt e ON e.ord_ln_id = l.ord_ln_id GROUP BY o.ord_no ORDER BY events DESC LIMIT 10",
    "SELECT b.st_prov_cd, sum(w.lbr_hrs) AS hours FROM svc_wo w JOIN brnch b ON b.brnch_id = w.brnch_id "
    "GROUP BY b.st_prov_cd ORDER BY hours DESC",
)


# ---------------------------------------------------------------- calls.jsonl

def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def utc_day(ts: dt.datetime) -> str:
    return ts.astimezone(dt.timezone.utc).date().isoformat()


def parse_utc(value: str) -> dt.datetime:
    """An ISO time; one without an offset is taken as UTC."""
    try:
        t = dt.datetime.fromisoformat(value)
    except ValueError as e:
        raise SystemExit(f"--not-before {value!r}: not an ISO time such as 2026-12-10T00:05:00Z") from e
    return t.replace(tzinfo=dt.timezone.utc) if t.tzinfo is None else t.astimezone(dt.timezone.utc)


def read_calls(path: Path) -> list[dict]:
    """A calls.jsonl's records. A torn last line (a crash mid-write) is skipped."""
    if not path.exists():
        return []
    out = []
    lines = path.read_text().splitlines()
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            if n == len(lines):
                continue
            raise SystemExit(f"{path}:{n} isn't a valid call record")
    return out


def shares_charge(a: str, b: str) -> bool:
    return bool(set(BILLING[a]) & set(BILLING[b]))


def conflicts(pricing_root: Path, run_id: str, api: str, day: str) -> list[str]:
    """Why `api` can't be called on `day` for pricing run `run_id`: calls that day, in any pricing run under
    `pricing_root`, of another API sharing one of its charges, or of the same API in another run."""
    found = set()
    for path in sorted(pricing_root.glob(f"*/{CALLS_FILE}")):
        other_run = path.parent.name
        for c in read_calls(path):
            if c.get("day") != day or c.get("api") not in BILLING:
                continue
            if c["api"] == api and other_run != run_id:
                found.add(f"{api} in pricing run {other_run}")
            elif c["api"] != api and shares_charge(api, c["api"]):
                shared = ", ".join(f"{s} {o}" for s, o in sorted(set(BILLING[api]) & set(BILLING[c["api"]])))
                found.add(f"{c['api']} in pricing run {other_run} (both billed as {shared})")
    return sorted(found)


def check_day(pricing_root: Path, run_id: str, api: str, day: str) -> None:
    found = conflicts(pricing_root, run_id, api, day)
    if found:
        raise SystemExit(f"refusing to call {api} on UTC day {day}: that day already has calls of "
                         f"{'; '.join(found)}. Billing can't separate them, since Cost Explorer's unit of "
                         f"isolation is the UTC day. Use another day (--not-before).")


_ACCOUNT = re.compile(r"\b\d{12}\b")


def _scrub(message: str) -> str:
    """An error message without account IDs (AccessDenied messages carry the caller's ARN)."""
    return _ACCOUNT.sub("<account>", message)[:500]


def _call_errors() -> tuple[type[BaseException], ...]:
    from botocore.exceptions import BotoCoreError, ClientError

    from context_evals.backends import SqlError
    from context_evals.llm import ToolError

    return (ClientError, BotoCoreError, SqlError, ToolError)


def run_calls(run_dir: Path, api: str, n: int, call: Callable[[int], Any], *, not_before: dt.datetime | None = None,
              pace_s: float = PACE_S, max_consecutive_errors: int = MAX_CONSECUTIVE_ERRORS,
              clock: Callable[[], dt.datetime] = _utcnow, sleep: Callable[[float], None] = time.sleep,
              on_result: Callable[[Any], None] | None = None) -> dict:
    """Make `n` calls of `api` with `call(i)`, one at a time, `pace_s` apart, and append one record per call to
    run_dir/calls.jsonl: {api, i, ts, day, ok, error, latency_ms}. Waits until `not_before` first. Before every
    call, the UTC day is checked against every pricing run beside run_dir (check_day), so a batch that runs past
    midnight into a day with conflicting calls stops there. `on_result` sees each successful call's result."""
    if api not in BILLING:
        raise SystemExit(f"--api {api}: not one of {', '.join(APIS)}")
    if n < 1:
        raise SystemExit("--n must be at least 1")
    run_dir.mkdir(parents=True, exist_ok=True)
    pricing_root, run_id = run_dir.parent, run_dir.name
    if not_before is not None and clock() < not_before:
        print(f"waiting until {not_before.isoformat()} to start {n} {api} calls", file=sys.stderr)
        while (left := (not_before - clock()).total_seconds()) > 0:
            sleep(min(left, 60.0))
    checked_day, ok, errors, consecutive = None, 0, 0, 0
    with (run_dir / CALLS_FILE).open("a") as f:
        for i in range(n):
            if i:
                sleep(pace_s)
            started = clock()
            day = utc_day(started)
            if day != checked_day:
                check_day(pricing_root, run_id, api, day)
                checked_day = day
            t0 = time.perf_counter()
            error = None
            try:
                result = call(i)
            except _call_errors() as e:
                error = _scrub(str(e))
            latency_ms = int((time.perf_counter() - t0) * 1000)
            rec = {"api": api, "i": i, "ts": started.isoformat(), "day": day, "ok": error is None,
                   "error": error, "latency_ms": latency_ms}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if error is None:
                ok, consecutive = ok + 1, 0
                if on_result is not None:
                    on_result(result)
            else:
                errors, consecutive = errors + 1, consecutive + 1
                print(f"{api} call {i}: {error}", file=sys.stderr)
                if consecutive >= max_consecutive_errors:
                    print(f"stopping: {consecutive} calls in a row failed", file=sys.stderr)
                    break
    return {"api": api, "calls": ok + errors, "ok": ok, "errors": errors, "file": run_dir / CALLS_FILE}


# ---------------------------------------------------------------- the calls themselves

def read_nodes(path: Path) -> list[str]:
    """Node IDs for TraverseAgentContext: a nodes.json written by a Search batch, a JSON list, or one per line."""
    if not path.exists():
        raise SystemExit(f"no node list at {path}: run the {SEARCH_API} batch on an earlier UTC day (it saves the "
                         f"node IDs it finds), or pass --nodes")
    text = path.read_text()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = [ln.strip() for ln in text.splitlines() if ln.strip()]
    nodes = data.get("node_ids", []) if isinstance(data, dict) else data
    nodes = [str(x) for x in nodes if x]
    if not nodes:
        raise SystemExit(f"{path} holds no node IDs")
    return nodes


class NodeCollector:
    """Keeps the node IDs Search results return, in first-seen order, for the Traverse batch on a later day."""

    def __init__(self, path: Path, day: str) -> None:
        self.path, self.day = path, day
        self.nodes: list[str] = read_nodes(path) if path.exists() else []

    def __call__(self, items: list[dict]) -> None:
        for it in items or []:
            node = it.get("nodeId")
            if node and node not in self.nodes:
                self.nodes.append(node)

    def save(self) -> None:
        if self.nodes:
            self.path.write_text(json.dumps({"searched_on": self.day, "node_ids": self.nodes}, indent=1) + "\n")


def make_call(api: str, sess, nodes: list[str] | None = None) -> Callable[[int], Any]:
    """`call(i)` for one API against the deployed benchmark: the i-th fixed input, cycled. The setup reads
    (DescribeStacks, ListAgentContexts, GetAgentContext, GetConnection, Glue GetTables) happen here, once."""
    from context_evals import aws
    from context_evals.agent_context import AgentContext, client_config

    if api == RETRIEVE_API:
        from context_evals.kb import BedrockKnowledgeBase

        kb = BedrockKnowledgeBase(sess.client("bedrock-agent-runtime", config=client_config()), None,
                                  aws.benchmark_outputs(sess)["knowledge_base_id"])
        return lambda i: kb.retrieve(SEARCH_QUERIES[i % len(SEARCH_QUERIES)])
    ctx = AgentContext(sess.client("context", config=client_config()), None, None, aws.agent_context_id(sess))
    ctx.context()  # refuses an Agent Context that isn't ACTIVE
    if api == SEARCH_API:
        return lambda i: ctx.search(SEARCH_QUERIES[i % len(SEARCH_QUERIES)])
    if api == TRAVERSE_API:
        if not nodes:
            raise SystemExit(f"{TRAVERSE_API} needs node IDs (from an earlier day's {SEARCH_API} batch or --nodes)")
        return lambda i: ctx.traverse(nodes[i % len(nodes)])
    if api == AGENTIC_API:
        return lambda i: ctx.agentic_retrieve(QUESTIONS[i % len(QUESTIONS)])
    if api == EXECUTE_SQL_API:
        from context_evals.execute_sql import ExecuteSqlEngine

        engine = ExecuteSqlEngine(ctx, sess.client("glue"), aws.benchmark_outputs(sess)["database"])
        engine.table_arns()  # Glue GetTables and the connection lookup, before the first timed call
        return lambda i: engine.execute(SQL[i % len(SQL)])
    raise SystemExit(f"--api {api}: not one of {', '.join(APIS)}")


# ---------------------------------------------------------------- derive

def _get_cost_and_usage(ce, counter: list[int], **kwargs) -> list[dict]:
    """Every day of one Cost Explorer query, following page tokens. Each request costs $0.01."""
    out, token = [], None
    while True:
        res = ce.get_cost_and_usage(**kwargs, **({"NextPageToken": token} if token else {}))
        counter[0] += 1
        out += res.get("ResultsByTime", [])
        token = res.get("NextPageToken")
        if not token:
            return out


def _metric(group: dict, name: str) -> float:
    return float(((group.get("Metrics") or {}).get(name) or {}).get("Amount") or 0.0)


def _rows(results: list[dict]) -> dict[str, list[dict]]:
    """Cost Explorer days as {day: [{keys..., units, usd}]}, for groups by two dimensions."""
    by_day: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        day = r["TimePeriod"]["Start"]
        for g in r.get("Groups", []):
            keys = g.get("Keys", [])
            by_day[day].append({"keys": keys, "units": _metric(g, "UsageQuantity"),
                                "usd": _metric(g, "UnblendedCost")})
    return by_day


def query_billing(ce, start: str, end: str) -> tuple[dict, dict, dict, int]:
    """Three read-only Cost Explorer queries over [start, end): AWS Context by operation and usage type, Bedrock
    by operation and usage type, and every service's cost (to show where usage landed if not in these).
    Returns ({day: [AWS Context rows]}, {day: [Bedrock rows]}, {day: {service: usd}}, requests made)."""
    counter = [0]
    period = {"Start": start, "End": end}
    usage_only = {"Dimensions": {"Key": "RECORD_TYPE", "Values": ["Usage"]}}
    by_op_type = [{"Type": "DIMENSION", "Key": "OPERATION"}, {"Type": "DIMENSION", "Key": "USAGE_TYPE"}]
    context = _rows(_get_cost_and_usage(
        ce, counter, TimePeriod=period, Granularity="DAILY", Metrics=["UsageQuantity", "UnblendedCost"],
        Filter={"Dimensions": {"Key": "SERVICE", "Values": [AWS_CONTEXT]}}, GroupBy=by_op_type))
    bedrock = _rows(_get_cost_and_usage(
        ce, counter, TimePeriod=period, Granularity="DAILY", Metrics=["UsageQuantity", "UnblendedCost"],
        Filter={"And": [{"Dimensions": {"Key": "SERVICE", "Values": BEDROCK_SERVICES}}, usage_only]}, GroupBy=by_op_type))
    services: dict[str, dict[str, float]] = defaultdict(dict)
    for r in _get_cost_and_usage(ce, counter, TimePeriod=period, Granularity="DAILY", Metrics=["UnblendedCost"],
                                 Filter=usage_only, GroupBy=[{"Type": "DIMENSION", "Key": "SERVICE"}]):
        for g in r.get("Groups", []):
            usd = _metric(g, "UnblendedCost")
            if usd:
                services[r["TimePeriod"]["Start"]][g["Keys"][0]] = round(usd, 6)
    return context, bedrock, services, counter[0]


def _next_day(day: str) -> str:
    return (dt.date.fromisoformat(day) + dt.timedelta(days=1)).isoformat()


def _hours_since_end(day: str, now: dt.datetime) -> float:
    end = dt.datetime.combine(dt.date.fromisoformat(_next_day(day)), dt.time(), dt.timezone.utc)
    return (now - end).total_seconds() / 3600


def derive(run_dir: Path, ce, *, bedrock_match: str = BEDROCK_KB_MATCH,
           clock: Callable[[], dt.datetime] = _utcnow) -> dict:
    """Per-call rates for the APIs in run_dir/calls.jsonl, from Cost Explorer, written to run_dir/rates.json.

    For each UTC day with calls, each charge (an AWS Context operation, or Bedrock knowledge-base retrieval) is
    claimed by the one API that day billed under it; its usage that day over that API's successful calls that day,
    summed across days, is the API's rate. AWS Context units are priced at the list price. An API whose charge
    has no usage yet on a recent day is left out (pending) and falls back to the estimate."""
    calls = read_calls(run_dir / CALLS_FILE)
    if not calls:
        raise SystemExit(f"no calls in {run_dir / CALLS_FILE}; run `pricing-run calls` first")
    matcher = re.compile(bedrock_match)
    now = clock()
    counts: dict[str, dict[str, dict[str, int]]] = defaultdict(lambda: defaultdict(lambda: {"calls": 0, "ok": 0}))
    for c in calls:
        if c.get("api") in BILLING:
            n = counts[c["day"]][c["api"]]
            n["calls"] += 1
            n["ok"] += bool(c.get("ok"))
    days = sorted(counts)
    context_rows, bedrock_rows, services, requests = query_billing(ce, days[0], _next_day(days[-1]))

    warnings: list[str] = []
    usage_types: set[str] = set()
    per_api: dict[str, dict] = {api: {"calls": 0, "ok_calls": 0, "errors": 0, "days": [], "agent_units": 0.0,
                                      "aws_context_billed_usd": 0.0, "bedrock_usd": 0.0, "pending": []}
                                for day in days for api in counts[day]}
    day_out: dict[str, dict] = {}
    for day in days:
        apis = counts[day]
        claimed: dict[tuple[str, str], list[str]] = defaultdict(list)
        for api in apis:
            for charge in BILLING[api]:
                claimed[charge].append(api)
        shared = {charge: who for charge, who in claimed.items() if len(who) > 1}
        unusable = {api for who in shared.values() for api in who}
        for (service, op), who in shared.items():
            warnings.append(f"{day}: {' and '.join(sorted(who))} were both called and share {service} {op}; "
                            f"billing can't split them, so that day is left out for them")

        context_ops: dict[str, dict] = defaultdict(lambda: {"units": 0.0, "billed_usd": 0.0, "usage_types": []})
        for row in context_rows.get(day, []):
            op, usage_type = (row["keys"] + ["", ""])[:2]
            usage_types.add(usage_type)
            o = context_ops[op]
            o["units"] += row["units"]
            o["billed_usd"] += row["usd"]
            o["usage_types"].append(usage_type)
        matched = {"usd": 0.0, "units_by_usage_type": {}}
        bedrock_other = []
        for row in bedrock_rows.get(day, []):
            op, usage_type = (row["keys"] + ["", ""])[:2]
            if matcher.search(op) or matcher.search(usage_type):
                matched["usd"] += row["usd"]
                matched["units_by_usage_type"][usage_type] = (matched["units_by_usage_type"].get(usage_type, 0.0)
                                                              + row["units"])
            else:
                bedrock_other.append({"operation": op, "usage_type": usage_type, "units": row["units"],
                                      "usd": row["usd"]})

        for op, o in context_ops.items():
            if op in INGESTION_OPERATIONS and o["units"] > 0:
                warnings.append(f"{day}: {o['units']:g} units of {op}: an ingestion or curation ran that day, so "
                                f"its background usage may be in that day's rates")
            elif op not in INGESTION_OPERATIONS + STANDING_OPERATIONS and o["units"] > 0 \
                    and (AWS_CONTEXT, op) not in claimed:
                warnings.append(f"{day}: {o['units']:g} units of {op}, but no API billed as {op} was called that "
                                f"day in this pricing run (other activity in the account?)")
        if matched["usd"] > 0 and (BEDROCK, KB_RETRIEVAL) not in claimed:
            warnings.append(f"{day}: ${matched['usd']:.4f} of Bedrock {KB_RETRIEVAL} usage, but no API billed for "
                            f"it was called that day in this pricing run")

        hours = _hours_since_end(day, now)
        if hours < 24:
            warnings.append(f"{day} ended {max(hours, 0):.0f} h ago (or hasn't ended); Cost Explorer lags by up to "
                            f"about 24 h, so derive again later")
        for api, n in sorted(apis.items()):
            a = per_api[api]
            if api in unusable:
                continue
            if n["ok"] == 0:
                warnings.append(f"{day}: every one of the {n['calls']} {api} calls failed; that day is left out")
                continue
            if n["ok"] < n["calls"]:
                warnings.append(f"{day}: {n['calls'] - n['ok']} of {n['calls']} {api} calls failed; the rate "
                                f"divides by the {n['ok']} that succeeded")
            primary = BILLING[api][0]
            billed = (context_ops[primary[1]]["units"] if primary[0] == AWS_CONTEXT else matched["usd"])
            if billed == 0:
                if hours < LAG_HOURS:
                    warnings.append(f"{day}: no billed {primary[0]} {primary[1]} usage yet for {n['ok']} {api} "
                                    f"calls; Cost Explorer may lag, so {api} is pending: derive again later")
                    a["pending"].append(day)
                    continue
                warnings.append(f"{day}: no billed {primary[0]} {primary[1]} usage for {n['ok']} {api} calls "
                                f"{hours:.0f} h after the day ended; counted as $0"
                                + (" (see services_by_day for where it was billed)" if primary[0] == BEDROCK else ""))
            a["calls"] += n["calls"]
            a["ok_calls"] += n["ok"]
            a["errors"] += n["calls"] - n["ok"]
            a["days"].append(day)
            for service, op in BILLING[api]:
                if service == AWS_CONTEXT:
                    a["agent_units"] += context_ops[op]["units"]
                    a["aws_context_billed_usd"] += context_ops[op]["billed_usd"]
                else:
                    a["bedrock_usd"] += matched["usd"]
        day_out[day] = {
            "calls": {api: dict(n) for api, n in sorted(apis.items())},
            "aws_context": {op: {"units": round(o["units"], 6), "billed_usd": round(o["billed_usd"], 6),
                                 "usage_types": sorted(set(o["usage_types"]))} for op, o in sorted(context_ops.items())},
            "bedrock_kb_retrieval": {"usd": round(matched["usd"], 6), "units_by_usage_type": matched["units_by_usage_type"]},
            "bedrock_other": bedrock_other,
            "services_usd": dict(sorted(services.get(day, {}).items())),
            "hours_since_day_ended": round(hours, 1),
        }

    usd_per_call, units_per_call, apis_out = {}, {}, {}
    for api, a in sorted(per_api.items()):
        if a["ok_calls"] == 0:
            if not a["pending"]:
                warnings.append(f"{api}: no usable day, so it isn't measured")
            apis_out[api] = {**a, "measured": False}
            continue
        if a["pending"]:
            warnings.append(f"{api}: measured on {', '.join(a['days'])} only; {', '.join(a['pending'])} pending")
        if a["ok_calls"] < MIN_CALLS:
            warnings.append(f"{api}: only {a['ok_calls']} successful calls; a few units of background usage would "
                            f"move its rate noticeably")
        units = a["agent_units"] / a["ok_calls"]
        usd = (a["agent_units"] * AGENT_UNIT_USD + a["bedrock_usd"]) / a["ok_calls"]
        units_per_call[api] = round(units, 6)
        usd_per_call[api] = round(usd, 8)
        apis_out[api] = {**{k: (round(v, 6) if isinstance(v, float) else v) for k, v in a.items()},
                         "billed_as": [f"{s} {o}" for s, o in BILLING[api]], "measured": True,
                         "units_per_call": round(units, 6), "usd_per_call": round(usd, 8)}
    aliases = {}
    for alias, api in ALIASES.items():
        if api in usd_per_call:
            usd_per_call[alias] = usd_per_call[api]
            aliases[alias] = api
    trial = any("trial" in u.lower() for u in usage_types)
    billed_context_usd = sum(a["aws_context_billed_usd"] for a in per_api.values())
    rates = {
        "source": MEASURED_SOURCE,
        "pricing_run": run_dir.name,
        "usd_per_call": dict(sorted(usd_per_call.items())),
        "format": FORMAT,
        "agent_unit_usd": AGENT_UNIT_USD,
        "units_per_call": dict(sorted(units_per_call.items())),
        "priced_at": "list price: AWS Context agent-units at agent_unit_usd, Bedrock usage at its unblended cost",
        "aliases": aliases,
        "not_measured": estimated_apis({"usd_per_call": usd_per_call}),
        "trial": trial,
        "aws_context_usage_types": sorted(usage_types),
        "aws_context_billed_usd": round(billed_context_usd, 6),
        "apis": apis_out,
        "days": day_out,
        "bedrock_kb_match": bedrock_match,
        "warnings": warnings,
        "cost_explorer": {"requests": requests, "usd": round(requests * CE_REQUEST_USD, 2),
                          "period": {"start": days[0], "end": _next_day(days[-1])}},
        "derived_at": now.isoformat(),
    }
    (run_dir / RATES_FILE).write_text(json.dumps(rates, indent=1) + "\n")
    return rates


def describe(rates: dict) -> str:
    lines = [f"pricing run {rates['pricing_run']}: {'free trial, ' if rates['trial'] else ''}priced at "
             f"${rates['agent_unit_usd']}/agent-unit"]
    for api, a in rates["apis"].items():
        if a.get("measured"):
            lines.append(f"  {api:<32} {a['units_per_call']:>9.4f} units/call  ${a['usd_per_call']:.6f}/call  "
                         f"({a['ok_calls']} calls on {', '.join(a['days'])})")
        else:
            lines.append(f"  {api:<32} not measured" + (f" (pending: {', '.join(a['pending'])})" if a["pending"]
                                                        else ""))
    for w in rates["warnings"]:
        lines.append(f"warning: {w}")
    ce = rates["cost_explorer"]
    lines.append(f"{ce['requests']} Cost Explorer requests (${ce['usd']:.2f})")
    return "\n".join(lines)


# ---------------------------------------------------------------- CLI

def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("pricing-run", help="measure AWS per-call rates from the bill (#27): make calls of one API "
                                           "per UTC day, then derive rates from Cost Explorer")
    steps = p.add_subparsers(dest="step", required=True)

    def common(s: argparse.ArgumentParser) -> None:
        s.add_argument("--run-id", required=True, help="results/pricing/<run-id>")
        s.add_argument("--results", type=Path, default=Path("results"), help="results root (git-ignored)")
        s.add_argument("--profile", help="AWS named profile (required; no default)")
        s.add_argument("--region", help="AWS Region of the deployed benchmark (required; no default)")

    c = steps.add_parser("calls", help="make N real calls of one API against the deployed benchmark")
    common(c)
    c.add_argument("--api", required=True, choices=list(APIS))
    c.add_argument("--n", required=True, type=int, help="calls to make")
    c.add_argument("--not-before", default=None, metavar="ISO-UTC",
                   help="wait until this time (UTC if no offset) before the first call, e.g. just after midnight UTC")
    c.add_argument("--pace", type=float, default=PACE_S, help="seconds between calls (default: %(default)s)")
    c.add_argument("--nodes", type=Path, default=None,
                   help=f"node IDs for {TRAVERSE_API} (default: the run's {NODES_FILE}, saved by its "
                        f"{SEARCH_API} batch)")
    d = steps.add_parser("derive", help="derive per-call rates from Cost Explorer (3 requests, $0.03)")
    common(d)
    d.add_argument("--bedrock-match", default=BEDROCK_KB_MATCH,
                   help="regex on Bedrock's operation or usage type that marks knowledge-base retrieval usage "
                        "(default: %(default)s)")


def main(args: argparse.Namespace) -> None:
    from context_evals import aws

    run_dir = args.results / "pricing" / args.run_id
    sess = aws.session(args.profile, args.region, needed_by="pricing-run")
    if args.step == "derive":
        rates = derive(run_dir, sess.client("ce", region_name="us-east-1"), bedrock_match=args.bedrock_match)
        print(describe(rates))
        print(f"wrote {run_dir / RATES_FILE}; price runs with `run --aws-rates {run_dir / RATES_FILE}`")
        return
    not_before = parse_utc(args.not_before) if args.not_before else None
    # Refuse a conflicting day before any setup call, then again before each call.
    check_day(run_dir.parent, run_dir.name, args.api, utc_day(max(not_before or _utcnow(), _utcnow())))
    nodes = read_nodes(args.nodes or run_dir / NODES_FILE) if args.api == TRAVERSE_API else None
    call = make_call(args.api, sess, nodes)
    collector = (NodeCollector(run_dir / NODES_FILE, utc_day(not_before or _utcnow()))
                 if args.api == SEARCH_API else None)
    try:
        done = run_calls(run_dir, args.api, args.n, call, not_before=not_before, pace_s=args.pace,
                         on_result=collector)
    finally:
        if collector is not None:
            run_dir.mkdir(parents=True, exist_ok=True)
            collector.save()
    print(f"{done['calls']} {args.api} calls ({done['errors']} failed) appended to {done['file']}"
          + (f"; {len(collector.nodes)} node IDs in {run_dir / NODES_FILE}" if collector else ""))
