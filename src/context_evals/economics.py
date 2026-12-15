# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The economics behind `economics`: total cost of ownership per arm, break-even and a recommendation per
primary group (docs/eval-design.md section 5).

It reads three things and re-derives nothing from the runs:

- report.json (written by `report`): per (arm, model) and per primary group, accuracy, the confident-error rate
  and cost per question, plus the traffic shares and the AWS rates' source.
- The customer's worksheet (YAML, template in templates/economics_worksheet.yaml): low and high value_correct
  and cost_of_error per primary group, setup and upkeep costs per arm, amortization months, the hourly rate
  and the monthly question volume.
- The curation-hours log (CSV, template in templates/curation_hours.csv), the same template in the synthetic
  benchmark and in pilots. Synthetic hours are left out of customer-facing TCO.

The model, per arm and model, at monthly question volume Q:

    monthly_cost  = fixed_setup / amortization_months + monthly_upkeep + Q * cost_per_question
    monthly_value = Q * sum_g share[g] * (accuracy[g] * value_correct[g] - confident_error[g] * cost_of_error[g])

Partial answers, abstentions and run failures earn nothing and cost nothing beyond their run.
"""

from __future__ import annotations

import csv
import itertools
from collections import defaultdict
from importlib import resources
from pathlib import Path

import yaml

from context_evals.pricing import LOCAL_APIS

FORMAT = "context-evals.economics/1"

# Arm letters (docs/eval-design.md section 3) for the arms the harness has. Arms D to G get theirs from the
# worksheet (`arms.<name>.letter`) until they exist; a router is H.
KNOWN_LETTERS = {"floor": "A", "catalog": "B", "docs": "C", "kb": "D", "metrics": "E"}
CANDIDATES = ("F", "G")  # the AWS Context arms; H counts when it escalates to one of them
ALTERNATIVES = ("C", "D", "E")  # the cheaper alternatives the break-even compares them with
# Calls that are never priced at AWS rates (pricing.LOCAL_APIS): local DuckDB, and arm E's semantic-layer lookups
# (#16, $0 by agreement).

# Scenarios: every group's value_correct and cost_of_error at its low or high end, moved together.
SCENARIOS = {f"value_{v}/error_{e}": (v, e) for v in ("low", "high") for e in ("low", "high")}
CENTRAL = "central"  # each group's midpoints


class WorksheetError(ValueError):
    pass


# The setup item for the curator agent's cost (#28). Unlike synthetic curation hours it stays in customer-facing
# TCO: it's what running the same agent costs, not a person's time shortened by knowing the answer key.
CURATION_AGENT = "curation_agent"


# ---- inputs --------------------------------------------------------------------------------------------------

def load_worksheet(path: Path) -> dict:
    data = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(data, dict):
        raise WorksheetError(f"{path}: the worksheet must be a mapping")
    return data


HOURS_COLUMNS = ("date", "arm", "phase", "setting", "hours", "activity")


def load_hours(path: Path | None) -> list[dict]:
    if path is None:
        return []
    with Path(path).open(newline="") as f:
        return [row for row in csv.DictReader(f) if any((v or "").strip() for v in row.values())]


TEMPLATES = {"worksheet": "economics_worksheet.yaml", "hours": "curation_hours.csv"}


def write_templates(out: Path) -> dict[str, Path]:
    """Copy the worksheet and curation-hours templates into `out`; refuses to overwrite."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for kind, name in TEMPLATES.items():
        path = out / name
        if path.exists():
            raise FileExistsError(f"{path} exists; not overwriting it")
        path.write_text((resources.files("context_evals") / "templates" / name).read_text())
        paths[kind] = path
    return paths


def _usd(item, where: str) -> tuple[float, bool]:
    """A cost item: a number, or {usd: number, estimated: bool}. Returns (usd, estimated)."""
    if isinstance(item, dict):
        usd, est = item.get("usd"), bool(item.get("estimated"))
    else:
        usd, est = item, False
    if not isinstance(usd, (int, float)) or isinstance(usd, bool) or usd < 0:
        raise WorksheetError(f"{where}: expected a non-negative number of USD, got {usd!r}")
    return float(usd), est


def _number(value, where: str, *, positive: bool = False) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0 or (positive and value == 0):
        raise WorksheetError(f"{where}: expected a {'positive' if positive else 'non-negative'} number, "
                             f"got {value!r}")
    return float(value)


def _range(entry: dict, key: str, where: str) -> tuple[float, float]:
    r = (entry or {}).get(key) or {}
    lo, hi = _number(r.get("low"), f"{where}.{key}.low"), _number(r.get("high"), f"{where}.{key}.high")
    if lo > hi:
        raise WorksheetError(f"{where}.{key}: low ({lo}) is above high ({hi})")
    return lo, hi


def _hours(hours: list[dict], include_synthetic: bool) -> tuple[dict, dict, dict, int | None]:
    """Setup hours, upkeep hours and excluded synthetic hours per arm, and the months the upkeep entries span."""
    setup, upkeep, synthetic = defaultdict(float), defaultdict(float), defaultdict(float)
    months = set()
    for i, row in enumerate(hours, start=2):  # line 1 is the header
        where = f"curation hours, line {i}"
        phase, setting = (row.get("phase") or "").strip(), (row.get("setting") or "").strip()
        if phase not in ("setup", "upkeep"):
            raise WorksheetError(f"{where}: phase must be setup or upkeep, got {phase!r}")
        if setting not in ("pilot", "synthetic"):
            raise WorksheetError(f"{where}: setting must be pilot or synthetic, got {setting!r}")
        try:
            h = float(row.get("hours"))
        except (TypeError, ValueError):
            raise WorksheetError(f"{where}: hours must be a number, got {row.get('hours')!r}") from None
        arm = (row.get("arm") or "").strip()
        if not arm:
            raise WorksheetError(f"{where}: no arm")
        if setting == "synthetic" and not include_synthetic:
            synthetic[arm] += h
            continue
        if phase == "setup":
            setup[arm] += h
        else:
            upkeep[arm] += h
            date = (row.get("date") or "").strip()
            if len(date) < 7 or date[4] != "-":
                raise WorksheetError(f"{where}: upkeep entries need a date (YYYY-MM-DD), got {date!r}")
            months.add((int(date[:4]), int(date[5:7])))
    span = None
    if months:
        (y0, m0), (y1, m1) = min(months), max(months)
        span = (y1 - y0) * 12 + (m1 - m0) + 1
    return setup, upkeep, synthetic, span


# ---- the model -----------------------------------------------------------------------------------------------

def _reads_agent_context(arm: str, ws: dict) -> bool:
    from context_evals.curation_record import CONTEXT_ARMS

    return arm in CONTEXT_ARMS or letter(arm, ws) in CANDIDATES


def _fixed_costs(arm: str, ws: dict, setup_h: dict, upkeep_h: dict, upkeep_months: int | None,
                 curation: dict | None = None) -> dict:
    """An arm's own setup and upkeep: the worksheet's items plus its curation hours at the hourly rate, and for
    arms F and G the curator agent's cost (model plus AWS Context calls) from the curation record (#28)."""
    spec = (ws.get("arms") or {}).get(arm) or {}
    rate = _number(ws.get("hourly_rate_usd"), "hourly_rate_usd")
    setup_items, upkeep_items, estimated = {}, {}, []
    for name, item in (spec.get("fixed_setup_usd") or {}).items():
        setup_items[name], est = _usd(item, f"arms.{arm}.fixed_setup_usd.{name}")
        if est:
            estimated.append(f"setup cost {name!r} is an estimate")
    for name, item in (spec.get("monthly_upkeep_usd") or {}).items():
        upkeep_items[name], est = _usd(item, f"arms.{arm}.monthly_upkeep_usd.{name}")
        if est:
            estimated.append(f"upkeep cost {name!r} is an estimate")
    if setup_h.get(arm):
        setup_items["curation_hours"] = setup_h[arm] * rate
    if upkeep_h.get(arm):
        upkeep_items["curation_hours"] = upkeep_h[arm] / (upkeep_months or 1) * rate
    if curation and _reads_agent_context(arm, ws):
        setup_items[CURATION_AGENT] = curation["cost_usd"]
        if curation.get("aws_context_estimated"):
            estimated.append(f"setup cost {CURATION_AGENT!r} prices its AWS Context calls at estimated rates")
    return {"setup_items": setup_items, "upkeep_items": upkeep_items, "estimated": estimated,
            "entered": arm in (ws.get("arms") or {})}


def _arm_cost_parts(arm: str, ws: dict, hours_parts) -> dict:
    """An arm's fixed costs. A router pays for the setup and upkeep of both arms it calls."""
    if arm.startswith("H:"):
        cheap, expensive = arm[2:].split(">", 1)
        parts = [_fixed_costs(a, ws, *hours_parts) for a in (cheap, expensive)]
        return {"setup_items": {f"{a}.{k}": v for a, p in zip((cheap, expensive), parts)
                                for k, v in p["setup_items"].items()},
                "upkeep_items": {f"{a}.{k}": v for a, p in zip((cheap, expensive), parts)
                                 for k, v in p["upkeep_items"].items()},
                "estimated": [e for p in parts for e in p["estimated"]],
                "entered": all(p["entered"] for p in parts)}
    return _fixed_costs(arm, ws, *hours_parts)


def _group_values(ws: dict, groups: list[str]) -> dict[str, dict[str, tuple[float, float]]]:
    """{scenario: {group: (value_correct, cost_of_error)}} for the four corners and the central scenario."""
    entered = ws.get("groups") or {}
    missing = [g for g in groups if g not in entered]
    if missing:
        raise WorksheetError(f"the worksheet has no value_correct or cost_of_error for primary groups "
                             f"{', '.join(missing)}; add them under groups:")
    ranges = {g: (_range(entered[g], "value_correct", f"groups.{g}"), _range(entered[g], "cost_of_error",
                                                                              f"groups.{g}")) for g in groups}
    pick = {"low": lambda r: r[0], "high": lambda r: r[1], "mid": lambda r: (r[0] + r[1]) / 2}
    out = {name: {g: (pick[v](vc), pick[e](coe)) for g, (vc, coe) in ranges.items()}
           for name, (v, e) in SCENARIOS.items()}
    out[CENTRAL] = {g: (pick["mid"](vc), pick["mid"](coe)) for g, (vc, coe) in ranges.items()}
    return out


def _group_margin(g: dict, vc: float, coe: float) -> float:
    """What one question of a group earns, net of its run's cost."""
    return g["accuracy"] * vc - g["confident_error"] * coe - g["cost_per_question"]


def letter(arm: str, ws: dict) -> str | None:
    if arm.startswith("H:"):
        return "H"
    return ((ws.get("arms") or {}).get(arm) or {}).get("letter") or KNOWN_LETTERS.get(arm)


def _is_candidate(arm: str, ws: dict) -> bool:
    if arm.startswith("H:"):
        return letter(arm[2:].split(">", 1)[1], ws) in CANDIDATES
    return letter(arm, ws) in CANDIDATES


def _wins(d_margin: float, d_fixed: float) -> dict | None:
    """The monthly volumes Q >= 0 at which an arm beats another, given how much more it earns per question
    (d_margin) and how much more it costs a month before any question (d_fixed): d_margin * Q > d_fixed.
    None if at no volume."""
    if abs(d_margin) < 1e-12:
        return {"wins_from_q": 0, "wins_to_q": None} if d_fixed < 0 else None
    q = d_fixed / d_margin
    if d_margin > 0:
        return {"wins_from_q": max(0.0, q), "wins_to_q": None}
    return {"wins_from_q": 0, "wins_to_q": q} if d_fixed < 0 else None


def _intersect(intervals: list[dict | None]) -> dict | None:
    if any(i is None for i in intervals):
        return None
    lo = max(i["wins_from_q"] for i in intervals)
    tos = [i["wins_to_q"] for i in intervals if i["wins_to_q"] is not None]
    hi = min(tos) if tos else None
    return None if hi is not None and hi <= lo else {"wins_from_q": lo, "wins_to_q": hi}


def _break_even(arms: dict, ws: dict) -> dict:
    candidates = [a for a in arms if _is_candidate(a, ws)]
    alternatives = [a for a in arms if letter(a, ws) in ALTERNATIVES]
    margin = lambda a, s: arms[a]["per_question"]["margin_usd"][s]
    fixed = lambda a: arms[a]["tco"]["fixed_per_month_usd"]
    scenarios = [*SCENARIOS, CENTRAL]
    pairs = {x: {y: {s: _wins(margin(x, s) - margin(y, s), fixed(x) - fixed(y)) for s in scenarios}
                 for y in alternatives} for x in candidates}
    best = {x: {s: _intersect([pairs[x][y][s] for y in alternatives]) for s in scenarios}
            for x in candidates} if alternatives else {}
    band = {}
    for x, by_s in best.items():
        wins = {s: w for s, w in by_s.items() if s in SCENARIOS and w is not None}
        band[x] = {"wins_from_q": [min(w["wins_from_q"] for w in wins.values()),
                                   max(w["wins_from_q"] for w in wins.values())] if wins else None,
                   "wins_to_q": sorted(w["wins_to_q"] for w in wins.values() if w["wins_to_q"] is not None),
                   "never_wins_in": [s for s in SCENARIOS if by_s[s] is None]}
    return {"candidates": candidates, "alternatives": alternatives, "pairs": pairs,
            "vs_best_alternative": best, "band": band}


def _base_arms(arm: str) -> list[str]:
    return arm[2:].split(">", 1) if arm.startswith("H:") else [arm]


RECOMMENDATION_RULES = (
    "Plan: at the expected monthly volume, in each scenario, pick the set of arms and the arm for each primary "
    "group (or no agent, which earns and costs nothing) that maximize monthly net value: the sum over groups of "
    "volume * traffic share * the arm's margin per question in that group, minus the fixed monthly costs of "
    "every arm used, each counted once (a router uses both its arms).",
    "Firm: a group gets a firm recommendation when the plan picks the same arm for it in all four corner "
    "scenarios (every group's value_correct and cost_of_error at low or high). The margins are linear in "
    "both, so that arm then wins everywhere between the corners too.",
    "Otherwise the recommendation depends on the values: it lists the pick in each corner and names the central "
    "scenario's (every range at its midpoint).",
    "Ties go to the plan with the lower fixed costs, then fewer arms.",
    "Thin evidence: a group with fewer than 5 questions is flagged.",
    "One arm for everything: the best single arm (or no agent) for every group, for comparison with the plan.",
)


def _plans(arms: dict, groups: list[str], share: dict, q: float, base_fixed: dict, scenarios: list[str]) -> dict:
    names = list(arms)
    if len(names) > 14:
        raise WorksheetError(f"{len(names)} arms is too many to search every combination")
    out = {}
    for s in scenarios:
        margin = lambda a, g: q * share[g] * arms[a]["group_margin_usd"][g][s]
        best = None
        for r in range(len(names) + 1):
            for subset in itertools.combinations(names, r):
                bases = sorted({b for a in subset for b in arms[a]["base_arms"]})
                fixed = sum(base_fixed[b] for b in bases)
                assignment, total = {}, 0.0
                for g in groups:
                    pick, value = None, 0.0  # no agent
                    for a in subset:
                        if margin(a, g) > value + 1e-9:
                            pick, value = a, margin(a, g)
                    assignment[g], total = pick, total + value
                # A subset with an arm no group uses is never better than the subset without it.
                if any(a not in assignment.values() for a in subset):
                    continue
                key = (round(total - fixed, 9), -fixed, -len(subset))
                if best is None or key > best[0]:
                    best = (key, {"assignment": assignment, "arms": list(subset), "fixed_per_month_usd": fixed,
                                  "monthly_net_usd": total - fixed})
        out[s] = best[1]
    return out


def _single_arm(arms: dict, groups: list[str], share: dict, q: float, scenarios: list[str]) -> dict:
    out = {}
    for s in scenarios:
        best = {"arm": None, "monthly_net_usd": 0.0}
        for a, entry in arms.items():
            net = q * entry["per_question"]["margin_usd"][s] - entry["tco"]["fixed_per_month_usd"]
            if net > best["monthly_net_usd"] + 1e-9:
                best = {"arm": a, "monthly_net_usd": net}
        out[s] = best
    return out


def _name(arm: str | None, ws: dict) -> str:
    if arm is None:
        return "no agent"
    lt = letter(arm, ws)
    return f"{arm} (arm {lt})" if lt else arm


def _recommend(arms: dict, share: dict, q: float, base_fixed: dict, small: dict, ws: dict) -> dict:
    groups = sorted(share, key=lambda g: (-share[g], g))
    scenarios = [*SCENARIOS, CENTRAL]
    plans = _plans(arms, groups, share, q, base_fixed, scenarios)
    rec_groups = {}
    for g in groups:
        by = {s: plans[s]["assignment"][g] for s in scenarios}
        corners = {by[s] for s in SCENARIOS}
        robust = len(corners) == 1
        rec_groups[g] = {"choice": by[CENTRAL] if not robust else next(iter(corners)), "robust": robust,
                         "by_scenario": by, "share": share[g], "thin_evidence": g in small}
    statement = []
    firm = defaultdict(list)
    for g in groups:
        if rec_groups[g]["robust"]:
            firm[rec_groups[g]["choice"]].append(g)
    for arm, gs in sorted(firm.items(), key=lambda kv: -sum(share[g] for g in kv[1])):
        if arm is None:
            statement.append(f"Don't put an agent on {', '.join(gs)}: no arm earns more than it costs there.")
        else:
            statement.append(f"Use {_name(arm, ws)} for {', '.join(gs)}.")
    for g in groups:
        r = rec_groups[g]
        if not r["robust"]:
            picks = defaultdict(list)
            for s in SCENARIOS:
                picks[r["by_scenario"][s]].append(s)
            statement.append(f"For {g} it depends on the values: "
                             + "; ".join(f"{_name(a, ws)} at {', '.join(ss)}" for a, ss in picks.items())
                             + f". At the midpoints: {_name(r['choice'], ws)}.")
    thin = [g for g in groups if g in small]
    if thin:
        statement.append(f"Thin evidence (fewer than 5 questions): {', '.join(thin)}.")
    used = {a for p in plans.values() for a in p["arms"]}
    estimated = any(arms[a]["estimated"] for a in used)
    assumptions = [
        f"the expected volume of {q:g} questions a month, split across groups by traffic share",
        "a per-group plan assumes questions can be routed to an arm by primary group in production, which the "
        "eval did not test; one arm for everything needs no such routing",
        "partial answers, abstentions and run failures earn nothing and cost nothing beyond their run",
        "groups the eval set doesn't cover are assumed to follow the covered groups' mix",
        "accuracy and confident-error rates are the report's point estimates; their intervals (report.json) "
        "are not carried into the money, so a close call between arms may not survive the uncertainty",
    ]
    if estimated:
        assumptions.append("some numbers rest on estimates (AWS per-call rates or worksheet costs marked "
                           "estimated); see each arm's `estimated`")
    return {"volume": q, "rules": list(RECOMMENDATION_RULES), "plans": plans,
            "single_arm": _single_arm(arms, groups, share, q, scenarios), "groups": rec_groups,
            "statement": statement, "assumptions": assumptions, "estimated": estimated}


ESTIMATED_RATES ="AWS per-call rates are estimates (no pricing run)"


def aws_rates(source) -> dict:
    """Where the AWS per-call rates came from. The pricing run (#27) records its rates in run_config.json's
    `aws_rates` as {"source": "pricing-run", "pricing_run": <id>, "usd_per_call": {...}}, and report.json copies
    it. Rates are measured only when they name a pricing run; anything else, such as the string pricing.py
    writes today, is an estimate."""
    run = source.get("pricing_run") if isinstance(source, dict) else None
    return {"source": source.get("source") if isinstance(source, dict) else source,
            "measured": bool(run), "pricing_run": run or None}


def _uses_aws(cell: dict) -> bool:
    calls = (cell.get("cost") or {}).get("api_calls_per_run") or {}
    return any(n and api not in LOCAL_APIS for api, n in calls.items())


def analyze(report: dict, ws: dict, hours: list[dict], *, results: str = "main",
            include_synthetic_hours: bool = False, curation: dict | None = None) -> dict:
    """`curation` is a curation record (curation_record.load); without one, report.json's (from `report
    --curation`) is used. Its cost goes into arms F and G's setup."""
    curation = curation if curation is not None else report.get("curation")
    part = report.get(results)
    if not part:
        raise WorksheetError(f"report.json has no {results} results")
    share = (part.get("traffic") or {}).get("share")
    if not share:
        raise WorksheetError("report.json has no traffic shares (some questions carry no traffic_weight)")
    amort = _number(ws.get("amortization_months"), "amortization_months", positive=True)
    volume = ws.get("volume") or {}
    expected = _number(volume.get("expected"), "volume.expected")
    setup_h, upkeep_h, synthetic_h, span = _hours(hours, include_synthetic_hours)
    upkeep_months = ws.get("upkeep_months_logged") or span
    hours_parts = (setup_h, upkeep_h, upkeep_months, curation)
    values = _group_values(ws, sorted(share))
    rates = aws_rates(report.get("aws_rates"))

    models: dict[str, dict] = defaultdict(lambda: {"arms": {}})
    order = list(report.get("agent_models") or [])
    cells = sorted(part["cells"], key=lambda c: order.index(c["model"]) if c["model"] in order else len(order))
    for c in cells:
        arm, model = c["arm"], c["model"]
        costs = _arm_cost_parts(arm, ws, hours_parts)
        setup = sum(costs["setup_items"].values())
        upkeep = sum(costs["upkeep_items"].values())
        groups = c["groups"]
        lacking = [g for g in share if g not in groups]
        if lacking:
            raise WorksheetError(f"arm {arm} on model {model} has no results for primary groups "
                                 f"{', '.join(lacking)}, so its value can't be weighed by traffic")
        cpq = sum(share[g] * groups[g]["cost_per_question"] for g in share)
        fixed_month = setup / amort + upkeep
        margin = {s: sum(share[g] * _group_margin(groups[g], *vals[g]) for g in share) for s, vals in values.items()}
        estimated = ([ESTIMATED_RATES] if _uses_aws(c) and not rates["measured"] else []) + costs["estimated"]
        models[model]["arms"][arm] = {
            "letter": letter(arm, ws), "base_arms": _base_arms(arm), "estimated": estimated,
            "tco": {"fixed_setup_usd": setup, "fixed_setup_items": costs["setup_items"],
                    "amortization_months": amort, "fixed_setup_per_month_usd": setup / amort,
                    "monthly_upkeep_usd": upkeep, "monthly_upkeep_items": costs["upkeep_items"],
                    "fixed_per_month_usd": fixed_month, "cost_per_question_usd": cpq,
                    "monthly_cost_usd": fixed_month + expected * cpq},
            "per_question": {"value_usd": {s: m + cpq for s, m in margin.items()}, "margin_usd": margin},
            "group_margin_usd": {g: {s: _group_margin(groups[g], *vals[g]) for s, vals in values.items()}
                                 for g in share}}
    base_fixed = {}
    for m in models.values():
        for entry in m["arms"].values():
            for b in entry["base_arms"]:
                if b not in base_fixed:
                    p = _fixed_costs(b, ws, *hours_parts)
                    base_fixed[b] = sum(p["setup_items"].values()) / amort + sum(p["upkeep_items"].values())
    small = part.get("small_groups") or {}
    for m in models.values():
        m["break_even"] = _break_even(m["arms"], ws)
        compared = m["break_even"]["candidates"] + m["break_even"]["alternatives"]
        m["break_even"]["estimated"] = any(m["arms"][a]["estimated"] for a in compared)
        m["recommendation"] = _recommend(m["arms"], share, expected, base_fixed, small, ws)
    assumptions = []
    context_arms = sorted({b for m in models.values() for a, e in m["arms"].items()
                           for b in e["base_arms"] if _reads_agent_context(b, ws)})
    curation_agent = None
    if curation:
        curation_agent = {"usd": curation["cost_usd"], "model_usd": curation["model_cost_usd"],
                          "aws_context_usd": curation["aws_context_cost_usd"],
                          "aws_context_estimated": bool(curation.get("aws_context_estimated")),
                          "model": curation.get("model"), "arms": context_arms, "source": curation.get("dir")}
        if context_arms:
            assumptions.append(f"the curator agent's cost ({_cents(curation['cost_usd'])}: model and AWS Context "
                               f"calls) is in the setup of {', '.join(context_arms)} and stays in customer-facing "
                               f"TCO: unlike synthetic curation hours, it's what the same agent would cost, though "
                               f"a customer's scales with their documents and catalog")
    if include_synthetic_hours:
        assumptions.append("synthetic-benchmark curation hours are included, so this TCO is not customer-facing: "
                           "the curator generated the business, so its hours are too low")
    return {"format": FORMAT, "customer_facing": not include_synthetic_hours, "results": results,
            "aws_rates": rates,
            "volume": {"expected": expected, "min": _number(volume.get("min", 100), "volume.min", positive=True),
                       "max": _number(volume.get("max", 1e6), "volume.max", positive=True)},
            "scenarios": {**{s: {"value_correct": v, "cost_of_error": e} for s, (v, e) in SCENARIOS.items()},
                          CENTRAL: {"value_correct": "mid", "cost_of_error": "mid"}},
            "group_values": {s: {g: {"value_correct": vc, "cost_of_error": coe} for g, (vc, coe) in vals.items()}
                             for s, vals in values.items()},
            "estimated": any(a["estimated"] for m in models.values() for a in m["arms"].values()),
            "assumptions": assumptions,
            "curation_hours": {"setup": dict(setup_h), "upkeep": dict(upkeep_h), "upkeep_months": upkeep_months,
                               "synthetic_excluded": dict(synthetic_h)},
            "curation_agent": curation_agent, "context_arms": context_arms,
            "models": dict(models)}


# ---- output --------------------------------------------------------------------------------------------------

def _money(x: float) -> str:
    return f"-${-x:,.0f}" if x < 0 else f"${x:,.0f}"


def _cents(x: float) -> str:
    return f"${x:,.2f}"


def _curation_line(result: dict) -> str | None:
    """Where the curator agent's cost went, or that it's missing, when an AWS Context arm is in the run."""
    ca, arms = result.get("curation_agent"), result.get("context_arms") or []
    if not arms:
        return None
    if not ca:
        return ("Curation agent: not recorded (`report` without --curation), so arms F and G's setup leaves out "
                "what curating the Agent Context cost")
    return (f"Curation agent: {_cents(ca['usd'])} ({ca.get('model') or 'model'} {_cents(ca['model_usd'])} + AWS "
            f"Context {_cents(ca['aws_context_usd'])}{', estimated rates' if ca['aws_context_estimated'] else ''})"
            f" in the setup of {', '.join(arms)} as {CURATION_AGENT!r}; a real cost, so it stays in customer-facing "
            f"TCO")


def _volume(q: float) -> str:
    return f"{q:,.0f}" if q >= 10 else f"{q:,.1f}"


def _interval(w: dict | None) -> str:
    if w is None:
        return "never"
    lo, hi = w["wins_from_q"], w["wins_to_q"]
    if hi is None:
        return "always" if lo == 0 else f"above {_volume(lo)}"
    return f"below {_volume(hi)}" if lo == 0 else f"{_volume(lo)} to {_volume(hi)}"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    widths = [max(len(str(c)) for c in col) for col in zip(header, *rows)]
    fmt = lambda cells: "  ".join(str(c).ljust(w) if i == 0 else str(c).rjust(w)
                                  for i, (c, w) in enumerate(zip(cells, widths))).rstrip()
    return [fmt(header), *(fmt(r) for r in rows)]


def render(result: dict) -> str:
    """The economics as text. A '*' marks a number that rests on an estimate."""
    rates = result["aws_rates"]
    vol = result["volume"]
    scen = [*SCENARIOS, CENTRAL]
    lines = ["Economics: TCO, break-even and recommendation (docs/eval-design.md section 5)",
             f"Results: the {'held-out' if result['results'] == 'held_out' else 'main'} set. "
             f"Customer-facing: {'yes' if result['customer_facing'] else 'NO (synthetic curation hours included)'}.",
             "AWS per-call rates: " + (f"measured in pricing run {rates['pricing_run']}" if rates["measured"] else
                                       f"ESTIMATED ({rates['source']}); a pricing run replaces them"),
             "A '*' marks a number that rests on an estimate: estimated AWS rates, or a worksheet cost marked "
             "estimated.",
             "Scenarios: every primary group's value_correct and cost_of_error at the low or high end of its "
             "worksheet range, moved together; central is every midpoint.", ""]
    ch = result["curation_hours"]
    lines.append("Curation hours: setup " + (", ".join(f"{a} {h:g}h" for a, h in ch["setup"].items()) or "none")
                 + "; upkeep " + (", ".join(f"{a} {h:g}h" for a, h in ch["upkeep"].items()) or "none")
                 + (f" over {ch['upkeep_months']} months" if ch["upkeep_months"] else "")
                 + "; synthetic-benchmark hours "
                 + ("included" if not result["customer_facing"] else "left out: "
                    + (", ".join(f"{a} {h:g}h" for a, h in ch["synthetic_excluded"].items()) or "none")))
    if line := _curation_line(result):
        lines.append(line)
    for model, m in result["models"].items():
        arms = m["arms"]
        star = lambda a: "*" if arms[a]["estimated"] else ""
        lines += ["", f"=== Model {model} ===", "",
                  f"TCO per arm (USD a month at the expected {_volume(vol['expected'])} questions a month; setup "
                  f"amortized over {next(iter(arms.values()))['tco']['amortization_months']:g} months)"]
        rows = []
        for a, e in arms.items():
            t = e["tco"]
            rows.append([a + star(a), e["letter"] or "-", _money(t["fixed_setup_usd"]),
                         _money(t["fixed_setup_per_month_usd"]), _money(t["monthly_upkeep_usd"]),
                         f"${t['cost_per_question_usd']:.4f}", _money(t["monthly_cost_usd"]),
                         *(_money(vol["expected"] * e["per_question"]["margin_usd"][s] - t["fixed_per_month_usd"])
                           for s in scen)])
        lines += _table(["arm", "letter", "setup", "setup/mo", "upkeep/mo", "$/question", "cost/mo",
                         *(f"net/mo {s}" for s in scen)], rows)
        lines.append("net/mo: monthly value minus monthly cost in each scenario.")
        be = m["break_even"]
        lines += ["", "Break-even: the monthly volumes at which each AWS Context arm beats the best of the "
                      "cheaper arms (C, D, E)" + (" (estimated)" if be["estimated"] else "")]
        if not be["candidates"]:
            lines.append("No break-even: no AWS Context arm (F, G, or a router escalating to one) is in this run.")
        elif not be["alternatives"]:
            lines.append("No break-even: none of the cheaper arms (C, D, E) is in this run.")
        else:
            lines += _table(["arm", "vs", *scen],
                            [[x + star(x), "best of " + ", ".join(be["alternatives"]),
                              *(_interval(be["vs_best_alternative"][x][s]) for s in scen)] for x in be["candidates"]]
                            + [[x + star(x), y + star(y), *(_interval(be["pairs"][x][y][s]) for s in scen)]
                               for x in be["candidates"] for y in be["alternatives"]])
            for x, b in be["band"].items():
                if b["wins_from_q"]:
                    lo, hi = b["wins_from_q"]
                    text = (f"- {x}: breaks even at {_volume(lo)} questions a month" if lo == hi else
                            f"- {x}: breaks even between {_volume(lo)} and {_volume(hi)} questions a month across "
                            f"the corner scenarios")
                else:
                    text = f"- {x}: never beats the best cheaper arm in any corner scenario"
                if b["wins_from_q"] and b["never_wins_in"]:
                    text += f"; never in {', '.join(b['never_wins_in'])}"
                if b["wins_to_q"]:
                    text += f"; stops winning above {_volume(b['wins_to_q'][0])} in at least one"
                lines.append(text + ".")
        rec = m["recommendation"]
        lines += ["", f"Recommendation at {_volume(rec['volume'])} questions a month"
                  + (" (rests on estimates)" if rec["estimated"] else "")]
        lines += [f"- {s}" for s in rec["statement"]]
        c = rec["plans"][CENTRAL]
        s1 = rec["single_arm"][CENTRAL]
        lines.append(f"- At the midpoints the plan nets {_money(c['monthly_net_usd'])} a month; the best single arm "
                     f"for everything ({s1['arm'] or 'no agent'}) nets "
                     f"{_money(s1['monthly_net_usd'])}.")
        lines += _table(["group", "share", *scen],
                        [[g, f"{100 * r['share']:.1f}%", *(r["by_scenario"][s] or "no agent" for s in scen)]
                         for g, r in rec["groups"].items()])
        lines += ["Rules:", *(f"- {r}" for r in rec["rules"]), "Assumptions:",
                  *(f"- {a}" for a in [*rec["assumptions"], *result["assumptions"]])]
        estimated = [(a, e["estimated"]) for a, e in arms.items() if e["estimated"]]
        if estimated:
            lines.append("Estimated inputs:")
            lines += [f"- {a}: {'; '.join(why)}" for a, why in estimated]
    if result.get("chart"):
        lines += ["", f"Break-even chart: {result['chart']}"]
    return "\n".join(lines)


def run(run_dir: Path, worksheet: Path, hours: Path | None, *, results: str = "main",
        include_synthetic_hours: bool = False, curation: Path | None = None) -> str:
    """`economics`: read report.json in run_dir, write economics.json, economics.txt and break_even.png there.
    `curation` (a curation directory) replaces the curation record report.json carries from `report --curation`."""
    import json

    from context_evals import curation_record
    from context_evals.economics_chart import plot

    run_dir = Path(run_dir)
    path = run_dir / "report.json"
    if not path.exists():
        raise SystemExit(f"{path} not found; run `report` first")
    report = json.loads(path.read_text())
    ws = load_worksheet(worksheet)
    record = curation_record.load(curation, report.get("aws_rates")) if curation is not None else None
    try:
        result = analyze(report, ws, load_hours(hours), results=results,
                         include_synthetic_hours=include_synthetic_hours, curation=record)
    except WorksheetError as e:
        raise SystemExit(f"economics: {e}") from None
    chart = plot(result, ws, run_dir / "break_even.png")
    result["chart"] = str(chart) if chart else None
    text = render(result)
    (run_dir / "economics.json").write_text(json.dumps(result, indent=1) + "\n")
    (run_dir / "economics.txt").write_text(text + "\n")
    return text
