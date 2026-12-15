# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Per-API prices for counted calls.

By default these are the prototype's estimates from the pricing page's worked
examples, and reports label them as estimates. A pricing run (#27,
pricing_run.py) measures per-call rates from the bill and writes them to
results/pricing/<id>/rates.json; `run --aws-rates <rates.json>` prices with
those, falling back to these estimates for any API the run didn't measure.
"""

from __future__ import annotations

import json
from pathlib import Path

AGENT_UNIT_USD = 0.04

RATES_SOURCE = "estimate: prototype-derived units per call (pricing page, Dec 2026); no pricing run yet"

USD_PER_CALL = {
    "SearchAgentContext": 0.1875 * AGENT_UNIT_USD,
    "TraverseAgentContext": 0.03 * AGENT_UNIT_USD,
    "AgenticRetrieve": 0.83 * AGENT_UNIT_USD,
    "ExecuteSql": 0.0,  # not published
    # Arm F's Bedrock Retrieve on a knowledge base the Agent Context maps (what AWS Context's MCP tool of this name
    # calls). Billed by Bedrock Knowledge Bases, not published per call here.
    "RetrieveKnowledgeBase": 0.0,
    # Arm D's direct Bedrock KB Retrieve on the same knowledge base AWS Context retrieves from: priced the same as
    # RetrieveKnowledgeBase until the pricing run, so arms D and F pay alike for the same retrieval.
    "bedrock-agent-runtime:Retrieve": 0.0,
    # Athena bills $5 per TB scanned with a 10 MB minimum per query. Per call this is the minimum; run records
    # carry the bytes each run scanned (sql_bytes_scanned) for a scan-based price.
    "athena": 5.0 * 10 / 1024**2,
    # Arm E's semantic-layer lookups read a local metrics YAML: no AWS call, so no AWS cost.
    "semantic-layer:ListMetrics": 0.0,
    "semantic-layer:GetMetric": 0.0,
    "glue:GetTables": 1e-6,
    "glue:GetTable": 1e-6,
    "duckdb": 0.0,  # local test engine
}


# APIs that make no AWS call, so there is nothing for a pricing run to measure.
LOCAL_APIS = frozenset({"duckdb", "semantic-layer:ListMetrics", "semantic-layer:GetMetric"})

MEASURED_SOURCE = "pricing-run"


def load_rates(path: Path) -> dict:
    """A pricing run's rates.json, checked to be the shape economics.aws_rates counts as measured:
    {"source": "pricing-run", "pricing_run": <id>, "usd_per_call": {api: usd}, ...}."""
    path = Path(path)
    try:
        rates = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise SystemExit(f"--aws-rates {path}: can't read it ({e})") from e
    if not isinstance(rates, dict) or rates.get("source") != MEASURED_SOURCE or not rates.get("pricing_run"):
        raise SystemExit(f"--aws-rates {path}: not a pricing run's rates (needs source {MEASURED_SOURCE!r} and a "
                         f"pricing_run id; write it with `pricing-run derive`)")
    usd = rates.get("usd_per_call")
    if not isinstance(usd, dict) or not usd:
        raise SystemExit(f"--aws-rates {path}: usd_per_call is empty; derive again once Cost Explorer has the usage")
    unknown = sorted(set(usd) - set(USD_PER_CALL))
    if unknown:
        raise SystemExit(f"--aws-rates {path}: rates for APIs the harness doesn't count: {', '.join(unknown)}")
    bad = sorted(api for api, v in usd.items() if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0)
    if bad:
        raise SystemExit(f"--aws-rates {path}: usd_per_call must be non-negative numbers ({', '.join(bad)})")
    return rates


def estimated_apis(rates: dict | None) -> list[str]:
    """The AWS-calling APIs priced at the estimates in USD_PER_CALL: every one without measured rates, else
    those the pricing run didn't measure."""
    measured = set((rates or {}).get("usd_per_call") or {})
    return sorted(set(USD_PER_CALL) - LOCAL_APIS - measured)


def usd_per_call(rates: dict | None = None) -> dict[str, float]:
    """Every API's price per call: the pricing run's where it measured one, else the estimate."""
    return {**USD_PER_CALL, **((rates or {}).get("usd_per_call") or {})}


def aws_cost(api_calls: dict[str, int], rates: dict | None = None) -> float:
    """Price counted calls at `rates` (a pricing run's rates.json, from load_rates) or, without them or for an
    API they don't cover, at the estimates. An API without any rate is an error, so no call is silently free."""
    unknown = set(api_calls or {}) - set(USD_PER_CALL)
    if unknown:
        raise KeyError(f"no price for APIs {sorted(unknown)}; add them to pricing.USD_PER_CALL")
    prices = usd_per_call(rates)
    return sum(prices[api] * n for api, n in (api_calls or {}).items())
