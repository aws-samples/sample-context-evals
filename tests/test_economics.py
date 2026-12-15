# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""`economics`: TCO per arm, the break-even model and the recommendation, from report.json and the customer's
worksheet and curation-hours log (docs/eval-design.md section 5)."""

import json
from pathlib import Path

import pytest

from context_evals import economics
from context_evals.cli import main


def group(acc, conf_err, cost):
    return {"questions": 10, "accuracy": acc, "confident_error": conf_err, "cost_per_question": cost}


def arm_cell(arm, groups, model="opus", api_calls=None):
    return {"arm": arm, "model": model, "groups": groups, "cost": {"api_calls_per_run": api_calls or {}}}


def report_data(cells, share, aws_rates="estimate: prototype", small_groups=None):
    return {"format": "context-evals.report/1", "aws_rates": aws_rates,
            "main": {"traffic": {"share": share}, "small_groups": small_groups or {}, "cells": cells},
            "held_out": None}


# The worked example. Two groups: lookup (75% of traffic) and metric (25%).
#   docs (arm C):    lookup acc 0.9, conf_err 0.1, $0.02;  metric acc 0.4, conf_err 0.5,  $0.02
#   context (arm F): lookup acc 0.9, conf_err 0.1, $0.05;  metric acc 0.9, conf_err 0.05, $0.07
SHARE = {"lookup": 0.75, "metric": 0.25}
DOCS = arm_cell("docs", {"lookup": group(0.9, 0.1, 0.02), "metric": group(0.4, 0.5, 0.02)})
CONTEXT = arm_cell("context", {"lookup": group(0.9, 0.1, 0.05), "metric": group(0.9, 0.05, 0.07)},
                   api_calls={"SearchAgentContext": 3.0, "duckdb": 1.0})


def worksheet(**over):
    w = {"hourly_rate_usd": 100, "amortization_months": 12,
         "volume": {"expected": 1000, "min": 1, "max": 100000},
         "groups": {"lookup": {"value_correct": {"low": 1, "high": 2}, "cost_of_error": {"low": 2, "high": 10}},
                    "metric": {"value_correct": {"low": 10, "high": 50},
                               "cost_of_error": {"low": 100, "high": 1000}}},
         "arms": {"context": {"letter": "F", "fixed_setup_usd": {"ingestion": 600},
                              "monthly_upkeep_usd": {"storage": 50}}}}
    w.update(over)
    return w


HOURS = [
    {"date": "2026-10-01", "arm": "context", "phase": "setup", "setting": "pilot", "hours": "24"},
    {"date": "2026-10-15", "arm": "context", "phase": "upkeep", "setting": "pilot", "hours": "5"},
    {"date": "2026-11-20", "arm": "context", "phase": "upkeep", "setting": "pilot", "hours": "3"},
    {"date": "2026-10-02", "arm": "context", "phase": "setup", "setting": "synthetic", "hours": "100"},
]


def analyze(cells=(DOCS, CONTEXT), ws=None, hours=HOURS, **kw):
    return economics.analyze(report_data(list(cells), SHARE), ws or worksheet(), hours, **kw)


def test_tco_adds_amortized_setup_upkeep_and_curation_hours_at_the_hourly_rate(tmp_path):
    tco = analyze()["models"]["opus"]["arms"]["context"]["tco"]
    # Setup: $600 ingestion + 24 pilot hours * $100 = $3000, over 12 months. The synthetic 100 hours don't count.
    assert tco["fixed_setup_usd"] == pytest.approx(3000)
    assert tco["fixed_setup_per_month_usd"] == pytest.approx(250)
    # Upkeep: $50 storage + (5 + 3 hours over 2 logged months) * $100.
    assert tco["monthly_upkeep_usd"] == pytest.approx(450)
    # Cost per question is traffic-weighted: 0.75 * $0.05 + 0.25 * $0.07.
    assert tco["cost_per_question_usd"] == pytest.approx(0.055)
    # At the expected 1000 questions a month: $250 + $450 + $55.
    assert tco["monthly_cost_usd"] == pytest.approx(755)


def test_synthetic_benchmark_hours_stay_out_of_customer_facing_tco_and_are_reported_apart():
    out = analyze()
    assert out["customer_facing"] is True
    assert out["curation_hours"]["synthetic_excluded"] == {"context": 100}
    assert out["curation_hours"]["setup"] == {"context": 24}


def test_value_per_question_weighs_each_group_by_traffic_and_prices_confident_errors():
    context = analyze()["models"]["opus"]["arms"]["context"]["per_question"]
    # value_low/error_low: lookup 0.9 * $1 - 0.1 * $2 = 0.7; metric 0.9 * $10 - 0.05 * $100 = 4.
    assert context["value_usd"]["value_low/error_low"] == pytest.approx(0.75 * 0.7 + 0.25 * 4)
    # The margin takes off the $0.055 cost per question.
    assert context["margin_usd"]["value_low/error_low"] == pytest.approx(1.525 - 0.055)
    # value_high/error_high: lookup 1.8 - 1.0 = 0.8; metric 45 - 50 = -5.
    assert context["value_usd"]["value_high/error_high"] == pytest.approx(0.75 * 0.8 - 0.25 * 5)


def test_break_even_volume_is_where_the_context_arm_overtakes_each_cheaper_arm_in_every_scenario():
    be = analyze()["models"]["opus"]["break_even"]
    assert (be["candidates"], be["alternatives"]) == (["context"], ["docs"])
    pair = be["pairs"]["context"]["docs"]
    # Context costs $700 a month more before any question. Its margin per question is higher by:
    #   value_low/error_low:   1.47 - (-10.995)    = 12.465
    #   value_low/error_high:  -10.38 - (-124.095) = 113.715
    #   value_high/error_high: -0.705 - (-119.42)  = 118.715
    assert pair["value_low/error_low"] == {"wins_from_q": pytest.approx(700 / 12.465), "wins_to_q": None}
    assert pair["value_low/error_high"]["wins_from_q"] == pytest.approx(700 / 113.715)
    assert pair["value_high/error_high"]["wins_from_q"] == pytest.approx(700 / 118.715)
    # With one cheaper arm, beating the best of them is beating that one.
    assert be["vs_best_alternative"]["context"] == pair
    # The band: the lowest and highest break-even volume over the scenarios.
    assert be["band"]["context"]["wins_from_q"] == [pytest.approx(700 / 118.715), pytest.approx(700 / 12.465)]
    assert be["band"]["context"]["never_wins_in"] == []


def test_an_arm_that_is_dearer_up_front_and_no_better_per_question_never_breaks_even():
    same = arm_cell("context", DOCS["groups"])
    be = analyze(cells=(DOCS, same))["models"]["opus"]["break_even"]
    assert set(be["pairs"]["context"]["docs"].values()) == {None}


def test_an_arm_that_is_cheaper_up_front_and_better_per_question_wins_at_any_volume():
    ws = worksheet(arms={"context": {"letter": "F"}, "docs": {"fixed_setup_usd": {"review": 1200}}})
    be = analyze(ws=ws, hours=[])["models"]["opus"]["break_even"]
    assert be["pairs"]["context"]["docs"]["value_low/error_low"] == {"wins_from_q": 0, "wins_to_q": None}


def test_a_router_pays_the_setup_and_upkeep_of_both_arms_and_counts_as_a_context_arm_when_it_escalates_to_one():
    ws = worksheet(arms={"context": {"letter": "F", "fixed_setup_usd": {"ingestion": 600}},
                         "docs": {"fixed_setup_usd": {"review": 1200}, "monthly_upkeep_usd": {"edits": 10}}})
    router = arm_cell("H:docs>context", DOCS["groups"])
    out = analyze(cells=(DOCS, CONTEXT, router), ws=ws, hours=[])["models"]["opus"]
    tco = out["arms"]["H:docs>context"]["tco"]
    assert tco["fixed_setup_usd"] == pytest.approx(1800)
    assert tco["monthly_upkeep_usd"] == pytest.approx(10)
    assert out["arms"]["H:docs>context"]["letter"] == "H"
    assert out["break_even"]["candidates"] == ["context", "H:docs>context"]


def test_arms_missing_from_the_run_are_simply_absent_and_with_no_cheaper_arm_there_is_no_break_even():
    floor = arm_cell("floor", DOCS["groups"])
    be = analyze(cells=(floor, CONTEXT))["models"]["opus"]["break_even"]
    assert (be["candidates"], be["alternatives"]) == (["context"], [])
    assert be["vs_best_alternative"] == {} and be["band"] == {}


def test_beating_the_cheaper_arms_means_beating_the_best_of_them_at_that_volume():
    # kb (arm D) costs $300 a month more than docs and earns $1 a question more in every scenario, so docs wins
    # below 300 questions a month and kb above. Context must beat whichever is ahead.
    kb_groups = {g: {**v, "cost_per_question": v["cost_per_question"] - 1 / 0.75 * (g == "lookup")}
                 for g, v in DOCS["groups"].items()}
    kb = arm_cell("kb", kb_groups)
    ws = worksheet()
    ws["arms"]["kb"] = {"letter": "D", "monthly_upkeep_usd": {"index": 300}}
    be = analyze(cells=(DOCS, kb, CONTEXT), ws=ws)["models"]["opus"]["break_even"]
    s = "value_low/error_low"
    vs_docs, vs_kb = be["pairs"]["context"]["docs"][s], be["pairs"]["context"]["kb"][s]
    assert vs_kb["wins_from_q"] == pytest.approx(400 / 11.465)  # $700 - $300, margin 12.465 - 1
    assert be["vs_best_alternative"]["context"][s]["wins_from_q"] == pytest.approx(
        max(vs_docs["wins_from_q"], vs_kb["wins_from_q"]))


def test_numbers_that_depend_on_estimated_aws_rates_say_so():
    out = analyze()
    assert out["aws_rates"] == {"source": "estimate: prototype", "measured": False, "pricing_run": None}
    arms = out["models"]["opus"]["arms"]
    assert arms["context"]["estimated"] == ["AWS per-call rates are estimates (no pricing run)"]
    assert arms["docs"]["estimated"] == []  # docs makes no AWS calls (duckdb is local)
    assert out["models"]["opus"]["break_even"]["estimated"] is True
    assert out["estimated"] is True


def test_rates_from_a_pricing_run_are_measured_and_name_the_run():
    rates = {"source": "pricing-run", "pricing_run": "pr-2027-01", "usd_per_call": {"SearchAgentContext": 0.01}}
    out = economics.analyze(report_data([DOCS, CONTEXT], SHARE, aws_rates=rates), worksheet(), HOURS)
    assert out["aws_rates"] == {"source": "pricing-run", "measured": True, "pricing_run": "pr-2027-01"}
    assert out["models"]["opus"]["arms"]["context"]["estimated"] == []
    assert out["estimated"] is False


def test_a_worksheet_cost_marked_estimated_marks_its_arm():
    ws = worksheet()
    ws["arms"]["docs"] = {"fixed_setup_usd": {"engineering": {"usd": 500, "estimated": True}}}
    docs = analyze(ws=ws)["models"]["opus"]["arms"]["docs"]
    assert docs["tco"]["fixed_setup_usd"] == pytest.approx(500)
    assert docs["estimated"] == ["setup cost 'engineering' is an estimate"]


def test_the_recommendation_picks_the_arms_and_group_assignment_that_earn_most_at_the_expected_volume():
    rec = analyze()["models"]["opus"]["recommendation"]
    assert rec["volume"] == 1000
    low = rec["plans"]["value_low/error_low"]
    # Per question, lookup: docs $0.68, context $0.65; metric: docs -$46.02, context $3.93. Docs for lookup and
    # context for metric: 750 * 0.68 + 250 * 3.93 - $700 context's fixed costs a month.
    assert low["assignment"] == {"lookup": "docs", "metric": "context"}
    assert low["monthly_net_usd"] == pytest.approx(792.5)
    # value_high/error_high: context loses $5.07 on every metric question (5% confident errors at $1000 cost
    # 50 against 0.9 * $50 = 45), so metric is better left to people, and context isn't worth its fixed costs.
    high = rec["plans"]["value_high/error_high"]
    assert high["assignment"] == {"lookup": "docs", "metric": None}
    assert high["monthly_net_usd"] == pytest.approx(750 * 0.78)
    metric = rec["groups"]["metric"]
    assert metric["robust"] is False
    assert metric["by_scenario"]["value_high/error_low"] == "context"


def test_a_group_whose_choice_is_the_same_across_the_ranges_gets_a_firm_recommendation():
    ws = worksheet(groups={"lookup": {"value_correct": {"low": 1, "high": 2}, "cost_of_error": {"low": 0, "high": 1}},
                           "metric": {"value_correct": {"low": 10, "high": 50},
                                      "cost_of_error": {"low": 10, "high": 100}}})
    rec = analyze(ws=ws)["models"]["opus"]["recommendation"]
    assert rec["groups"]["lookup"] == {**rec["groups"]["lookup"], "choice": "docs", "robust": True}
    assert rec["groups"]["metric"] == {**rec["groups"]["metric"], "choice": "context", "robust": True}
    # Arms in order of the traffic they serve.
    assert rec["statement"][:2] == ["Use docs (arm C) for lookup.", "Use context (arm F) for metric."]


def test_the_recommendation_flags_groups_with_too_few_questions_and_states_its_assumptions():
    data = report_data([DOCS, CONTEXT], SHARE, small_groups={"metric": 3})
    rec = economics.analyze(data, worksheet(), HOURS)["models"]["opus"]["recommendation"]
    assert rec["groups"]["metric"]["thin_evidence"] is True
    assert rec["groups"]["lookup"]["thin_evidence"] is False
    assert any("routed to an arm by primary group" in a for a in rec["assumptions"])
    assert rec["estimated"] is True  # context's AWS rates are estimates


def test_the_recommendation_compares_the_per_group_plan_with_one_arm_for_everything():
    rec = analyze()["models"]["opus"]["recommendation"]
    single = rec["single_arm"]["value_low/error_low"]
    # Context for every group: 750 * 0.65 + 250 * 3.93 - 700 = 770. Docs for every group loses money on metric.
    assert single == {"arm": "context", "monthly_net_usd": pytest.approx(770)}


def test_the_templates_cover_every_primary_group_and_the_hours_log_columns(tmp_path):
    from context_evals.grouping import GROUPS

    paths = economics.write_templates(tmp_path)
    ws = economics.load_worksheet(paths["worksheet"])
    assert set(ws["groups"]) == set(GROUPS)
    assert all(v["value_correct"] == {"low": None, "high": None} for v in ws["groups"].values())
    assert {"hourly_rate_usd", "amortization_months", "volume", "arms"} <= set(ws)
    header = paths["hours"].read_text().splitlines()[0].split(",")
    assert tuple(header) == economics.HOURS_COLUMNS
    assert economics.load_hours(paths["hours"]) == []


def test_an_unfilled_worksheet_is_refused_naming_what_to_fill_in(tmp_path):
    ws = economics.load_worksheet(economics.write_templates(tmp_path)["worksheet"])
    ws.update(hourly_rate_usd=100, amortization_months=12, volume={"expected": 1000, "min": 1, "max": 10})
    data = report_data([arm_cell("docs", {"single-table": group(0.9, 0.1, 0.02)})], {"single-table": 1.0})
    with pytest.raises(economics.WorksheetError, match=r"groups\.single-table\.value_correct\.low"):
        economics.analyze(data, ws, [])


def test_groups_in_the_report_that_the_worksheet_lacks_are_refused():
    ws = worksheet()
    del ws["groups"]["metric"]
    with pytest.raises(economics.WorksheetError, match="metric"):
        analyze(ws=ws)


def test_a_range_whose_low_is_above_its_high_is_refused():
    ws = worksheet()
    ws["groups"]["lookup"]["cost_of_error"] = {"low": 10, "high": 2}
    with pytest.raises(economics.WorksheetError, match="low"):
        analyze(ws=ws)


def test_an_arm_without_results_for_a_weighted_group_is_refused():
    partial = arm_cell("context", {"lookup": group(0.9, 0.1, 0.05)})
    with pytest.raises(economics.WorksheetError, match="context.*metric"):
        analyze(cells=(DOCS, partial))


def test_a_curation_hours_row_with_an_unknown_setting_is_refused():
    with pytest.raises(economics.WorksheetError, match="setting"):
        analyze(hours=[{"date": "2026-10-01", "arm": "context", "phase": "setup", "setting": "demo", "hours": "1"}])


ROOT = Path(__file__).resolve().parent.parent


def fixture_run(tmp_path, capsys, *report_args):
    import importlib.util

    spec = importlib.util.spec_from_file_location("make_report_fixture", ROOT / "fixtures" / "report" / "make_run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    set_dir, run_dir = module.make(tmp_path, 24, 0, context_arms=True)
    main(["report", "--set", str(set_dir), "--run", str(run_dir), "--resamples", "50", *report_args])
    capsys.readouterr()
    return run_dir


def economics_cli(run_dir, capsys, *extra):
    main(["economics", "--run", str(run_dir), "--worksheet", str(ROOT / "fixtures" / "economics" / "worksheet.yaml"),
          "--hours", str(ROOT / "fixtures" / "economics" / "curation_hours.csv"), *extra])
    return capsys.readouterr().out


def test_economics_writes_its_numbers_text_and_break_even_chart_next_to_the_report(tmp_path, capsys):
    run_dir = fixture_run(tmp_path, capsys, "--router", "docs", "context")
    out = economics_cli(run_dir, capsys)
    data = json.loads((run_dir / "economics.json").read_text())
    assert (run_dir / "economics.txt").read_text().strip() == out.strip()
    assert (run_dir / "break_even.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    be = data["models"]["opus"]["break_even"]
    assert be["candidates"] == ["context", "agentic", "H:docs>context"]
    assert be["alternatives"] == ["docs"]
    # The synthetic hour is out of the customer-facing TCO, and the text says the rates are estimates.
    assert data["customer_facing"] is True
    assert data["curation_hours"]["synthetic_excluded"] == {"context": 3}
    assert "estimated" in out.lower()
    for heading in ("TCO", "Break-even", "Recommendation", "Assumptions"):
        assert heading in out
    assert data["chart"] == str(run_dir / "break_even.png")


def test_economics_writes_the_templates(tmp_path, capsys):
    main(["economics", "--write-templates", str(tmp_path / "t")])
    assert (tmp_path / "t" / "economics_worksheet.yaml").exists()
    assert (tmp_path / "t" / "curation_hours.csv").exists()


def test_economics_without_context_arms_reports_no_break_even_and_still_recommends(tmp_path, capsys):
    import importlib.util

    spec = importlib.util.spec_from_file_location("make_report_fixture", ROOT / "fixtures" / "report" / "make_run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    set_dir, run_dir = module.make(tmp_path, 24, 0)
    main(["report", "--set", str(set_dir), "--run", str(run_dir), "--resamples", "50"])
    capsys.readouterr()
    out = economics_cli(run_dir, capsys)
    assert "no AWS Context arm" in out
    assert "Recommendation" in out


def test_including_synthetic_hours_marks_the_tco_as_not_customer_facing():
    out = analyze(include_synthetic_hours=True)
    assert out["customer_facing"] is False
    # Setup now holds the 100 synthetic hours too: $600 + 124 * $100.
    assert out["models"]["opus"]["arms"]["context"]["tco"]["fixed_setup_usd"] == pytest.approx(13000)
    assert any("not customer-facing" in a for a in out["assumptions"])


# ---- the curator agent's cost (#28)

CURATION = {"cost_usd": 2.25, "model_cost_usd": 1.5, "aws_context_cost_usd": 0.75, "aws_context_estimated": True,
            "model": "opus", "dir": "fixtures/curation/record"}


def test_the_curator_agents_cost_is_in_the_context_arms_setup_and_stays_customer_facing():
    agentic = arm_cell("agentic", CONTEXT["groups"])
    router = arm_cell("H:docs>context", DOCS["groups"])
    out = analyze(cells=(DOCS, CONTEXT, agentic, router), curation=CURATION)
    arms = out["models"]["opus"]["arms"]
    # Arm F: $600 ingestion + 24 pilot hours * $100 + $2.25 for the curator; the synthetic 100 hours stay out.
    assert arms["context"]["tco"]["fixed_setup_items"] == {"ingestion": 600, "curation_hours": 2400,
                                                           "curation_agent": 2.25}
    assert arms["agentic"]["tco"]["fixed_setup_items"] == {"curation_agent": 2.25}  # G reads the same context
    assert arms["H:docs>context"]["tco"]["fixed_setup_items"]["context.curation_agent"] == 2.25
    assert "curation_agent" not in arms["docs"]["tco"]["fixed_setup_items"]
    assert out["customer_facing"] is True
    assert out["curation_agent"]["arms"] == ["agentic", "context"]
    assert any("curator agent's cost ($2.25" in a and "customer-facing" in a for a in out["assumptions"])
    # Its AWS Context calls were priced at estimated rates, so the arms that pay for it are marked.
    assert any("curation_agent" in e for e in arms["agentic"]["estimated"])


def test_the_curation_record_comes_from_report_json_and_its_absence_is_said(tmp_path, capsys):
    run_dir = fixture_run(tmp_path, capsys)
    out = economics_cli(run_dir, capsys)
    assert "Curation agent: not recorded (`report` without --curation)" in out
    run_dir = fixture_run(tmp_path / "with", capsys, "--curation", str(ROOT / "fixtures" / "curation" / "record"))
    out = economics_cli(run_dir, capsys)
    data = json.loads((run_dir / "economics.json").read_text())
    assert data["curation_agent"]["usd"] == pytest.approx(1.812)
    assert data["models"]["opus"]["arms"]["context"]["tco"]["fixed_setup_items"]["curation_agent"] == \
        pytest.approx(1.812)
    assert ("Curation agent: $1.81 (opus $1.50 + AWS Context $0.31, estimated rates) in the setup of agentic, "
            "context as 'curation_agent'; a real cost, so it stays in customer-facing TCO") in out
    # --curation on economics reads a record directly, in place of report.json's.
    run_dir = fixture_run(tmp_path / "direct", capsys)
    economics_cli(run_dir, capsys, "--curation", str(ROOT / "fixtures" / "curation" / "record"))
    assert json.loads((run_dir / "economics.json").read_text())["curation_agent"]["usd"] == pytest.approx(1.812)
