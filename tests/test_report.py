# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""`report`: accuracy, cost per correct answer and the rate of each other outcome per arm and model, with
statistics, calibration and disclosures."""

import hashlib
import json

import pytest

from context_evals.cli import main


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def make_run(tmp_path, questions, cells, *, run_config=None, build_config=None, traffic_share=None):
    """Write an eval set and a graded run. `questions` are partial question records (id required); each cell
    is a dict with question_id, arm, model, trial, outcome and any run fields (cost, status, latency...)."""
    set_dir, run_dir = tmp_path / "set", tmp_path / "run"
    set_dir.mkdir()
    run_dir.mkdir()
    write_jsonl(set_dir / "questions.jsonl",
                [{"expected_behavior": "answer", "primary_group": None, "traffic_weight": 1.0,
                  "verification_status": "auto-checked", "writer_inputs": ["sql"], "held_out": False, **q}
                 for q in questions])
    if build_config is not None:
        (set_dir / "build_config.json").write_text(json.dumps(build_config))
    if traffic_share is not None:
        (set_dir / "traffic_share.json").write_text(json.dumps(traffic_share))
    (run_dir / "run_config.json").write_text(json.dumps(run_config or {"aws_rates": "estimate"}))
    runs, outcomes = [], []
    for c in cells:
        key = {k: c[k] for k in ("question_id", "arm", "model", "trial")}
        status = c.get("answer_status", {"correct": "answered", "partial": "answered",
                                         "confident_error": "answered", "wrong_abstention": "cannot_answer",
                                         "run_failure": None}[c["outcome"]])
        runs.append({**key, "answer_status": status, "model_cost_usd": c.get("cost", 0.01),
                     "aws_cost_usd": c.get("aws", 0.0), "latency_ms": c.get("latency_ms", 1000),
                     "turns": c.get("turns", 2), "input_tokens": 100, "output_tokens": 10,
                     "cache_read_tokens": 0, "cache_write_tokens": 0, "api_calls": c.get("api_calls", {})})
        outcomes.append({**key, "outcome": c["outcome"], **c.get("outcome_fields", {})})
    write_jsonl(run_dir / "runs.jsonl", runs)
    write_jsonl(run_dir / "outcomes.jsonl", outcomes)
    return set_dir, run_dir


def report(set_dir, run_dir, capsys, *extra):
    capsys.readouterr()
    main(["report", "--set", str(set_dir), "--run", str(run_dir), *extra])
    return capsys.readouterr().out


def table(out, title):
    """The rows of the table under the line starting with `title`, as dicts keyed by its header."""
    lines = out.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith(title))
    header = lines[start + 1].split()
    rows = []
    for line in lines[start + 2:]:
        if not line.strip():
            break
        rows.append(dict(zip(header, line.split())))
    return rows


def row(out, title, **match):
    return next(r for r in table(out, title) if all(r[k] == v for k, v in match.items()))


def test_run_failures_are_not_correct_and_not_confident_errors(tmp_path, capsys):
    # 5 runs: 2 correct, 1 confident error, 1 wrong abstention, 1 run failure.
    cases = [("correct", 0.01), ("correct", 0.01), ("confident_error", 0.01), ("wrong_abstention", 0.01),
             ("run_failure", 0.03)]
    set_dir, run_dir = make_run(tmp_path, [{"id": f"q{i}"} for i in range(5)],
                                [{"question_id": f"q{i}", "arm": "floor", "model": "opus", "trial": 1,
                                  "outcome": o, "cost": cost} for i, (o, cost) in enumerate(cases)])
    r = row(report(set_dir, run_dir, capsys), "Unweighted", arm="floor")
    assert (r["correct"], r["accuracy"]) == ("2", "40.0%")
    assert r["$/correct"] == "$0.0350"  # ($0.04 + $0.03) / 2 correct: failed runs' cost still counts
    assert (r["conf_err"], r["run_fail"]) == ("20.0%", "20.0%")


def test_partial_answers_are_not_correct_but_are_reported(tmp_path, capsys):
    cases = ["correct", "partial", "partial", "wrong_abstention"]
    set_dir, run_dir = make_run(tmp_path, [{"id": f"q{i}"} for i in range(4)],
                                [{"question_id": f"q{i}", "arm": "floor", "model": "opus", "trial": 1,
                                  "outcome": o} for i, o in enumerate(cases)])
    r = row(report(set_dir, run_dir, capsys), "Unweighted", arm="floor")
    assert (r["correct"], r["accuracy"], r["$/correct"]) == ("1", "25.0%", "$0.0400")
    assert (r["partial"], r["wrong_abst"], r["conf_err"]) == ("50.0%", "25.0%", "0.0%")


def test_a_question_with_five_trials_weighs_the_same_as_one_with_three(tmp_path, capsys):
    # qa split, so it got 5 trials: 1 correct (0.2), each $0.01. qb: 3 of 3 correct (1.0), each $0.03.
    cells = [{"question_id": "qa", "arm": "floor", "model": "opus", "trial": t,
              "outcome": "correct" if t == 1 else "confident_error", "cost": 0.01} for t in range(1, 6)]
    cells += [{"question_id": "qb", "arm": "floor", "model": "opus", "trial": t, "outcome": "correct",
               "cost": 0.03} for t in range(1, 4)]
    set_dir, run_dir = make_run(tmp_path, [{"id": "qa"}, {"id": "qb"}], cells,
                                run_config={"aws_rates": "estimate", "trials": 3, "split_trials": 5})
    r = row(report(set_dir, run_dir, capsys), "Unweighted", arm="floor")
    assert r["accuracy"] == "60.0%"  # (0.2 + 1.0) / 2, not 4 of 8 runs
    assert r["$/question"] == "$0.0200"  # ($0.01 + $0.03) / 2
    assert r["$/correct"] == "$0.0333"  # $0.02 / 0.6
    assert r["pass^3"] == "50.0%"  # qa: C(1,3)/C(5,3) = 0; qb: 1
    assert r["conf_err"] == "40.0%"  # (0.8 + 0) / 2
    assert (r["questions"], r["runs"]) == ("2", "8")


def two_group_set(tmp_path, join=0.8, lookup=0.2, **kw):
    # Group "join" holds 80% of the covered traffic and its one question is always wrong; "lookup" holds 20%
    # and its two questions are always right.
    questions = [{"id": "j1", "primary_group": "join", "traffic_weight": join},
                 {"id": "l1", "primary_group": "lookup", "traffic_weight": lookup},
                 {"id": "l2", "primary_group": "lookup", "traffic_weight": lookup}]
    cells = [{"question_id": q, "arm": "floor", "model": "opus", "trial": 1,
              "outcome": "confident_error" if q == "j1" else "correct"} for q in ("j1", "l1", "l2")]
    return make_run(tmp_path, questions, cells, **kw)


def test_weighted_and_unweighted_results_both_appear(tmp_path, capsys):
    out = report(*two_group_set(tmp_path), capsys)
    assert row(out, "Unweighted", arm="floor")["accuracy"] == "66.7%"  # 2 of 3 questions
    weighted = row(out, "Traffic-weighted", arm="floor")
    assert weighted["accuracy"] == "20.0%"  # 0.8 * 0 + 0.2 * 1
    assert weighted["conf_err"] == "80.0%"
    assert weighted["$/correct"] == "$0.0500"  # $0.01 a question / 0.2


def test_weighted_results_say_so_when_the_set_has_no_traffic_share(tmp_path, capsys):
    set_dir, run_dir = make_run(tmp_path, [{"id": "q1", "traffic_weight": None}],
                                [{"question_id": "q1", "arm": "floor", "model": "opus", "trial": 1,
                                  "outcome": "correct"}])
    out = report(set_dir, run_dir, capsys)
    assert "Traffic-weighted: not available" in out


def test_weighted_results_renormalize_over_the_groups_the_set_covers_and_say_what_is_missing(tmp_path, capsys):
    share = {"groups": [{"primary_group": "join", "share": 0.4}, {"primary_group": "lookup", "share": 0.1},
                        {"primary_group": "governed_metric", "share": 0.5}]}
    out = report(*two_group_set(tmp_path, join=0.4, lookup=0.1, traffic_share=share), capsys)
    assert row(out, "Traffic-weighted", arm="floor")["accuracy"] == "20.0%"  # 0.4/0.5 * 0 + 0.1/0.5 * 1
    assert "groups with no questions: governed_metric (50.0% of traffic)" in out


def test_confidence_intervals_resample_questions_within_primary_groups(tmp_path, capsys):
    # Every question in a group has the same result, so resampling within groups can't move either mean.
    out = report(*two_group_set(tmp_path), capsys)
    assert row(out, "Unweighted", arm="floor")["acc_ci95"] == "[66.7,66.7]"
    assert row(out, "Traffic-weighted", arm="floor")["acc_ci95"] == "[20.0,20.0]"


def test_small_primary_groups_are_flagged_because_their_intervals_are_too_narrow(tmp_path, capsys):
    out = report(*two_group_set(tmp_path), capsys)
    assert "fewer than 5 questions: join (1), lookup (2)" in out


def ten_questions(tmp_path):
    # 10 questions, 3 trials each: 6 always right, 4 right once (pass^3 0).
    cells = [{"question_id": f"q{i}", "arm": "floor", "model": "opus", "trial": t,
              "outcome": "correct" if i < 6 or t == 1 else "confident_error"}
             for i in range(10) for t in (1, 2, 3)]
    return make_run(tmp_path, [{"id": f"q{i}"} for i in range(10)], cells,
                    run_config={"aws_rates": "estimate", "trials": 3, "split_trials": 5})


def _ci(text):
    lo, hi = text.strip("[]").split(",")
    return float(lo), float(hi)


def test_confidence_intervals_are_seeded_and_bracket_the_estimate(tmp_path, capsys):
    set_dir, run_dir = ten_questions(tmp_path)
    out = report(set_dir, run_dir, capsys, "--seed", "3", "--resamples", "500")
    r = row(out, "Unweighted", arm="floor")
    assert r["accuracy"] == "73.3%"  # (6 + 4/3) / 10
    lo, hi = _ci(r["acc_ci95"])
    assert lo < 73.3 < hi and hi <= 100.0
    assert r["pass^3"] == "60.0%"
    lo, hi = _ci(r["pass^3_ci95"])
    assert lo < 60.0 < hi
    assert "500 resamples" in out and "seed 3" in out
    assert report(set_dir, run_dir, capsys, "--seed", "3", "--resamples", "500") == out


def three_arms(tmp_path):
    # 12 questions, 3 trials each. Both floor and docs get q0 and q1 right; docs gets q2..q10 right where
    # floor doesn't; floor gets q11 right where docs doesn't. kb's results are floor's.
    def correct(arm, i):
        if arm in ("floor", "kb"):
            return i < 2 or i == 11
        return i < 11

    cells = [{"question_id": f"q{i}", "arm": arm, "model": "opus", "trial": t,
              "outcome": "correct" if correct(arm, i) else "confident_error"}
             for arm in ("floor", "docs", "kb") for i in range(12) for t in (1, 2, 3)]
    config = {"aws_rates": "estimate", "trials": 3, "split_trials": 5,
              "arms": {"floor": {"knowledge_source": None}, "docs": {"knowledge_source": "docs"},
                       "kb": {"knowledge_source": "kb"}}}
    return make_run(tmp_path, [{"id": f"q{i}"} for i in range(12)], cells, run_config=config)


def test_paired_tests_compare_arms_on_the_same_questions_within_a_model(tmp_path, capsys):
    out = report(*three_arms(tmp_path), capsys)
    r = row(out, "Paired tests", arm="docs", vs="floor")
    assert r["model"] == "opus"
    assert r["Δacc"] == "+66.7pp"  # (9 - 1) / 12
    assert (r["better"], r["worse"], r["tied"]) == ("9", "1", "2")
    # Exact sign test: 2 * P(X <= 1 | n=10, p=1/2) = 22/1024.
    assert r["sign_p"] == "0.0215"
    # Holm over the model's 3 pairs (p = 0.0215, 0.0215, 1): 3 * 0.0215.
    assert r["holm_p"] == "0.0645"
    lo, hi = _ci(r["Δacc_ci95"])
    assert 0 < lo < 66.7 < hi
    tied = row(out, "Paired tests", arm="kb", vs="floor")
    assert (tied["Δacc"], tied["sign_p"], tied["Δacc_ci95"]) == ("+0.0pp", "1.0000", "[0.0,0.0]")


def router_run(tmp_path):
    # One trial each. q1: floor right. q2: floor declines (wrongly), ctx right. q3 is ambiguous: floor rightly
    # asks for clarification, ctx answers (a confident error). q4: floor's run fails, ctx right.
    questions = [{"id": "q1"}, {"id": "q2"}, {"id": "q3", "expected_behavior": "clarify"}, {"id": "q4"}]
    floor = {"q1": ("correct", "answered"), "q2": ("wrong_abstention", "cannot_answer"),
             "q3": ("correct", "needs_clarification"), "q4": ("run_failure", None)}
    ctx = {"q1": ("correct", "answered"), "q2": ("correct", "answered"), "q3": ("confident_error", "answered"),
           "q4": ("correct", "answered")}
    cells = []
    for arm, results, cost, latency in (("floor", floor, 0.01, 1000), ("ctx", ctx, 0.05, 4000)):
        for q, (o, status) in results.items():
            cells.append({"question_id": q, "arm": arm, "model": "haiku", "trial": 1, "outcome": o,
                          "answer_status": status, "cost": cost, "latency_ms": latency})
    return make_run(tmp_path, questions, cells)


def test_arm_h_escalates_to_the_expensive_arm_when_the_cheap_arm_abstains(tmp_path, capsys):
    out = report(*router_run(tmp_path), capsys, "--router", "floor", "ctx")
    h = row(out, "Unweighted", arm="H:floor>ctx")
    # q1 floor (right), q2 escalated (right), q3 escalated (ctx's confident error), q4 floor's run failure:
    # the design escalates only on needs_clarification or cannot_answer.
    assert h["accuracy"] == "50.0%"
    assert (h["conf_err"], h["run_fail"]) == ("25.0%", "25.0%")
    # An escalated question pays for both calls: ($0.01 + $0.06 + $0.06 + $0.01) / 4.
    assert h["$/question"] == "$0.0350"
    assert h["$/correct"] == "$0.0700"
    r = row(out, "Arm H", router="H:floor>ctx")
    assert (r["cheap"], r["expensive"], r["model"], r["escalated"]) == ("floor", "ctx", "haiku", "50.0%")
    # The router is paired with the arms it's built from.
    assert row(out, "Paired tests", arm="H:floor>ctx", vs="floor")["Δacc"] == "+0.0pp"


def test_arm_h_escalates_by_default_on_both_abstentions_and_says_so(tmp_path, capsys):
    out = report(*router_run(tmp_path), capsys, "--router", "floor", "ctx")
    assert row(out, "Arm H", router="H:floor>ctx")["escalate_on"] == "needs_clarification,cannot_answer"


def test_arm_h_can_escalate_only_when_the_cheap_arm_declines(tmp_path, capsys):
    out = report(*router_run(tmp_path), capsys, "--router", "floor", "ctx", "--router-escalate", "cannot_answer")
    h = row(out, "Unweighted", arm="H:floor>ctx")
    # q1 floor (right); q2 floor declines, escalated (ctx right); q3 floor's clarification is kept (right);
    # q4 floor's run failure is kept: it never escalates.
    assert h["accuracy"] == "75.0%"
    assert (h["conf_err"], h["run_fail"]) == ("0.0%", "25.0%")
    assert h["$/question"] == "$0.0225"  # ($0.01 + $0.06 + $0.01 + $0.01) / 4
    assert h["$/correct"] == "$0.0300"
    r = row(out, "Arm H", router="H:floor>ctx")
    assert (r["escalated"], r["escalate_on"]) == ("25.0%", "cannot_answer")


def test_arm_h_can_escalate_only_when_the_cheap_arm_asks_for_clarification(tmp_path, capsys):
    out = report(*router_run(tmp_path), capsys, "--router", "floor", "ctx",
                 "--router-escalate", "needs_clarification")
    h = row(out, "Unweighted", arm="H:floor>ctx")
    # q1 right; q2's decline is kept (wrong abstention); q3 escalated (ctx's confident error); q4 run failure.
    assert (h["accuracy"], h["wrong_abst"], h["conf_err"], h["run_fail"]) == ("25.0%", "25.0%", "25.0%", "25.0%")
    assert row(out, "Arm H", router="H:floor>ctx")["escalated"] == "25.0%"


def test_router_escalate_rejects_other_statuses(tmp_path, capsys):
    with pytest.raises(SystemExit):
        report(*router_run(tmp_path), capsys, "--router", "floor", "ctx", "--router-escalate", "answered")


def test_arm_h_is_not_simulated_without_a_router(tmp_path, capsys):
    out = report(*router_run(tmp_path), capsys)
    assert "Arm H (router): not simulated" in out


def test_arm_h_needs_both_arms_in_the_run(tmp_path, capsys):
    with pytest.raises(SystemExit, match="no runs of arm nope"):
        report(*router_run(tmp_path), capsys, "--router", "floor", "nope")


def test_accuracy_by_primary_group_has_intervals_and_traffic_share(tmp_path, capsys):
    out = report(*two_group_set(tmp_path), capsys)
    join = row(out, "Accuracy by primary group", group="join", arm="floor")
    assert (join["share"], join["questions"], join["accuracy"], join["acc_ci95"]) == ("80.0%", "1", "0.0%",
                                                                                    "[0.0,0.0]")
    lookup = row(out, "Accuracy by primary group", group="lookup", arm="floor")
    assert (lookup["share"], lookup["questions"], lookup["accuracy"]) == ("20.0%", "2", "100.0%")
    assert join["conf_err"] == "100.0%"


def test_calibration_shows_whether_the_agent_abstains_when_it_should(tmp_path, capsys):
    out = report(*router_run(tmp_path), capsys)
    floor = row(out, "Calibration", arm="floor")
    assert floor["right_when_answered"] == "100.0%"  # it answered only q1, rightly
    assert floor["abstained_when_should"] == "100.0%"  # q3 is ambiguous and it asked
    assert floor["abstained_when_answerable"] == "33.3%"  # declined q2 of q1, q2, q4
    assert floor["conf_err"] == "0.0%"
    ctx = row(out, "Calibration", arm="ctx")
    assert ctx["right_when_answered"] == "75.0%"
    assert ctx["abstained_when_should"] == "0.0%"
    assert ctx["abstained_when_answerable"] == "0.0%"
    assert ctx["conf_err"] == "25.0%"


def test_calibration_says_n_a_when_no_question_expects_an_abstention(tmp_path, capsys):
    out = report(*two_group_set(tmp_path), capsys)
    assert row(out, "Calibration", arm="floor")["abstained_when_should"] == "n/a"


def test_cost_and_latency_per_run_include_p50_and_p95(tmp_path, capsys):
    out = report(*router_run(tmp_path), capsys, "--router", "floor", "ctx")
    # The router waits for both calls on q2 and q3: 1000, 5000, 5000, 1000 ms.
    h = row(out, "Cost and latency", arm="H:floor>ctx")
    assert (h["p50_ms"], h["p95_ms"]) == ("1000", "5000")
    assert h["model_$"] == "$0.1400"  # total spent on the router's runs
    assert h["turns"] == "3.0"  # (2 + 4 + 4 + 2) / 4
    floor = row(out, "Cost and latency", arm="floor")
    assert (floor["p50_ms"], floor["p95_ms"], floor["in_tok"]) == ("1000", "1000", "100")


def test_latency_percentiles_weigh_each_question_once(tmp_path, capsys):
    # qa: 5 trials at 100 ms; qb: 1 trial at 9000 ms. Per question, half the weight is 9000 ms.
    cells = [{"question_id": "qa", "arm": "floor", "model": "opus", "trial": t, "outcome": "correct",
              "latency_ms": 100} for t in range(1, 6)]
    cells += [{"question_id": "qb", "arm": "floor", "model": "opus", "trial": 1, "outcome": "correct",
               "latency_ms": 9000}]
    out = report(*make_run(tmp_path, [{"id": "qa"}, {"id": "qb"}], cells), capsys)
    assert row(out, "Cost and latency", arm="floor")["p95_ms"] == "9000"


def test_aws_calls_are_shown_per_api(tmp_path, capsys):
    cells = [{"question_id": "q1", "arm": "ctx", "model": "opus", "trial": t, "outcome": "correct",
              "api_calls": {"SearchAgentContext": t, "duckdb": 1}} for t in (1, 2, 3)]
    out = report(*make_run(tmp_path, [{"id": "q1"}], cells), capsys)
    assert row(out, "Cost and latency", arm="ctx")["calls_per_run"] == "SearchAgentContext=2.0,duckdb=1.0"


JUDGE = "global.anthropic.claude-sonnet-5-5"


def judged_run(tmp_path, writer_model="sonnet", **kw):
    # Two text answers judged, one from the cache; one SQL answer not judged.
    judged = lambda cost, cached: {"method": "judge", "judge_model": JUDGE, "judge_cost_usd": cost,
                                   "judge_cached": cached}
    cells = [{"question_id": "t1", "arm": "floor", "model": "opus", "trial": 1, "outcome": "correct",
              "cost": 0.01, "outcome_fields": judged(0.002, False)},
             {"question_id": "t1", "arm": "floor", "model": "opus", "trial": 2, "outcome": "correct",
              "cost": 0.01, "outcome_fields": judged(0.0, True)},
             {"question_id": "s1", "arm": "floor", "model": "opus", "trial": 1, "outcome": "correct",
              "cost": 0.01, "outcome_fields": {"method": "result_set"}}]
    build = {"writer_model": writer_model, **kw.pop("build", {})}
    set_dir, run_dir = make_run(tmp_path, [{"id": "t1"}, {"id": "s1"}], cells, build_config=build, **kw)
    write_jsonl(set_dir / "build_log.jsonl", [{"id": "t1", "status": "included", "writer_cost_usd": 0.004},
                                              {"id": "s1", "status": "included", "writer_cost_usd": 0.006},
                                              {"id": "x", "status": "not_sampled"}])
    return set_dir, run_dir


def test_judge_cost_is_eval_overhead_and_not_charged_to_any_arm(tmp_path, capsys):
    out = report(*judged_run(tmp_path), capsys)
    assert row(out, "Unweighted", arm="floor")["$/correct"] == "$0.0100"  # agent cost only
    assert f"judge: 2 judgements (1 from the cache), $0.0020, judge model {JUDGE}" in out
    assert "question writer: 2 questions, $0.0100, writer model sonnet" in out


def disclosure(out, label):
    return next(l for l in out.splitlines() if l.startswith(f"- {label}:"))


def mixed_set(tmp_path, **kw):
    questions = [{"id": "q1", "verification_status": "owner-verified", "writer_inputs": ["sql"]},
                 {"id": "q2", "verification_status": "auto-checked", "writer_inputs": ["sql", "nearby_text"]},
                 {"id": "q3", "verification_status": "auto-checked", "writer_inputs": ["sql", "catalog"]}]
    cells = [{"question_id": q, "arm": "floor", "model": "opus", "trial": 1,
              "outcome": "correct" if q != "q3" else "confident_error"} for q in ("q1", "q2", "q3")]
    return make_run(tmp_path, questions, cells, **kw)


def test_the_verification_status_mix_is_disclosed_with_accuracy_by_status(tmp_path, capsys):
    out = report(*mixed_set(tmp_path), capsys)
    assert disclosure(out, "Verification status") == \
        "- Verification status: 2 auto-checked, 1 owner-verified (33.3% owner-verified)"
    assert row(out, "Accuracy by verification status", status="owner-verified")["accuracy"] == "100.0%"
    assert row(out, "Accuracy by verification status", status="auto-checked")["accuracy"] == "50.0%"


def test_question_writer_inputs_are_disclosed_with_accuracy_by_input(tmp_path, capsys):
    out = report(*mixed_set(tmp_path), capsys)
    line = disclosure(out, "Question-writer inputs")
    assert "sql 1, sql+catalog 1, sql+nearby_text 1" in line
    assert "catalog" in line and "arm B" in line  # ADR 0003: the catalog fallback biases toward arm B
    assert row(out, "Accuracy by question-writer input", inputs="sql+catalog")["accuracy"] == "0.0%"


def test_breakdowns_across_groups_resample_all_their_questions_together(tmp_path, capsys):
    # Each question is alone in its primary group. Resampling within groups would give a zero-width interval.
    questions = [{"id": f"q{i}", "primary_group": f"g{i}", "traffic_weight": 0.25} for i in range(4)]
    cells = [{"question_id": f"q{i}", "arm": "floor", "model": "opus", "trial": 1,
              "outcome": "correct" if i < 2 else "confident_error"} for i in range(4)]
    out = report(*make_run(tmp_path, questions, cells), capsys)
    lo, hi = _ci(row(out, "Accuracy by question-writer input", inputs="sql")["acc_ci95"])
    assert lo < 50.0 < hi


def test_a_judge_and_question_writer_from_one_model_family_are_disclosed(tmp_path, capsys):
    out = report(*judged_run(tmp_path), capsys)
    line = disclosure(out, "Judge and question writer")
    assert "share a model family (sonnet)" in line and JUDGE in line and "writer sonnet" in line


def test_a_judge_and_question_writer_from_different_families_are_disclosed(tmp_path, capsys):
    out = report(*judged_run(tmp_path, writer_model="haiku"), capsys)
    assert "different model families" in disclosure(out, "Judge and question writer")


def test_the_judge_disclosure_says_when_nothing_was_judged(tmp_path, capsys):
    out = report(*mixed_set(tmp_path), capsys)
    assert "no text answers were judged" in disclosure(out, "Judge and question writer")


def test_the_held_out_hash_is_disclosed_and_checked_when_recorded(tmp_path, capsys):
    held = [{"id": "h1", "expected_behavior": "answer", "primary_group": None, "traffic_weight": 1.0,
             "verification_status": "owner-verified", "writer_inputs": ["sql"]}]
    content = "".join(json.dumps(q) + "\n" for q in held)
    digest = hashlib.sha256(content.encode()).hexdigest()
    cells = [{"question_id": q, "arm": "floor", "model": "opus", "trial": 1, "outcome": o}
             for q, o in (("q1", "correct"), ("h1", "confident_error"))]
    set_dir, run_dir = make_run(tmp_path, [{"id": "q1"}], cells,
                                run_config={"aws_rates": "estimate", "final": True},
                                build_config={"writer_model": "sonnet",
                                              "held_out": {"file": "held_out.jsonl", "n": 1, "sha256": digest}})
    (set_dir / "held_out.jsonl").write_text(content)
    write_jsonl(set_dir / "held_out_runs.jsonl", [{"run": "results/earlier"}, {"run": str(run_dir)}])
    out = report(set_dir, run_dir, capsys)
    line = disclosure(out, "Held-out set")
    assert f"sha256 {digest}" in line and "matches held_out.jsonl" in line
    assert "1 questions" in line and "run before: yes (results/earlier)" in line
    # The held-out questions are reported apart from the main set.
    assert row(out, "Unweighted", arm="floor")["accuracy"] == "100.0%"
    assert row(out, "Held-out set results", arm="floor")["accuracy"] == "0.0%"


def test_a_held_out_set_that_changed_since_its_hash_was_recorded_is_flagged(tmp_path, capsys):
    set_dir, run_dir = make_run(tmp_path, [{"id": "q1"}], [{"question_id": "q1", "arm": "floor", "model": "opus",
                                                             "trial": 1, "outcome": "correct"}],
                                build_config={"held_out": {"n": 1, "sha256": "0" * 64}})
    (set_dir / "held_out.jsonl").write_text('{"id": "h9"}\n')
    assert "DOES NOT MATCH" in disclosure(report(set_dir, run_dir, capsys), "Held-out set")


def test_the_held_out_disclosure_says_not_recorded_when_there_is_no_hash(tmp_path, capsys):
    out = report(*mixed_set(tmp_path), capsys)
    assert "hash not recorded" in disclosure(out, "Held-out set")


def test_arm_c_truncation_is_disclosed_when_recorded(tmp_path, capsys):
    config = {"aws_rates": "estimate", "arms": {
        "floor": {"knowledge_source": None, "truncated": False},
        # The shape arms.Arm.config and knowledge.Documents.describe write (#14).
        "docs": {"knowledge_source": "documents", "truncated": True,
                 "source": {"truncated": True, "documents_used": 38, "documents_total": 40,
                            "omitted": ["wiki/old.md", "memo.md"], "tokens": 99000, "token_cap": 100000,
                            "token_estimate": "4 characters a token", "sha256": "ab" * 32}}}}
    out = report(*mixed_set(tmp_path, run_config=config), capsys)
    line = disclosure(out, "Arm C truncation")
    assert "docs: truncated" in line and "omitted wiki/old.md, memo.md" in line
    assert "38 of 40 documents" in line and "about 99000 tokens of a 100000-token cap" in line
    assert "documents sha256 abababababab" in line


def test_arm_c_truncation_says_not_truncated_or_not_recorded(tmp_path, capsys):
    config = {"aws_rates": "estimate", "arms": {"docs": {"knowledge_source": "docs", "truncated": False,
                                                         "source": {"omitted": []}}}}
    out = report(*mixed_set(tmp_path, run_config=config), capsys)
    assert "docs: not truncated" in disclosure(out, "Arm C truncation")
    (tmp_path / "other").mkdir()
    out = report(*mixed_set(tmp_path / "other"), capsys)
    assert "not recorded" in disclosure(out, "Arm C truncation")


def test_the_report_fixture_gets_every_section(tmp_path, capsys):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "fixtures" / "report" / "make_run.py"
    spec = importlib.util.spec_from_file_location("make_report_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    set_dir, run_dir = module.make(tmp_path, 24, 0)
    out = report(set_dir, run_dir, capsys, "--router", "floor", "docs", "--resamples", "200")
    for title in ("Unweighted", "Traffic-weighted", "Accuracy by primary group", "Calibration",
                  "Cost and latency", "Paired tests", "Arm H", "Accuracy by question-writer input",
                  "Accuracy by verification status"):
        assert table(out, title), title
    for label in ("Verification status", "Question-writer inputs", "Judge and question writer", "Held-out set",
                  "Arm C truncation", "Not measured"):
        assert disclosure(out, label)
    assert {r["arm"] for r in table(out, "Unweighted")} == {"floor", "catalog", "docs", "H:floor>docs"}


def test_the_value_the_eval_does_not_measure_is_disclosed(tmp_path, capsys):
    line = disclosure(report(*mixed_set(tmp_path), capsys), "Not measured")
    for item in ("permission-aware retrieval", "one governed definition shared", "curation from traces",
                 "lineage and provenance", "multi-turn"):
        assert item in line


def report_json(set_dir, run_dir, capsys, *extra):
    report(set_dir, run_dir, capsys, *extra)
    return json.loads((run_dir / "report.json").read_text())


def cell(data, arm, model="opus", part="main"):
    return next(c for c in data[part]["cells"] if (c["arm"], c["model"]) == (arm, model))


def test_report_json_holds_the_per_question_averaged_numbers_the_text_prints(tmp_path, capsys):
    # The same split case as above: qa 1 of 5 correct at $0.01 a run, qb 3 of 3 at $0.03.
    cells = [{"question_id": "qa", "arm": "floor", "model": "opus", "trial": t,
              "outcome": "correct" if t == 1 else "confident_error", "cost": 0.01} for t in range(1, 6)]
    cells += [{"question_id": "qb", "arm": "floor", "model": "opus", "trial": t, "outcome": "correct",
               "cost": 0.03} for t in range(1, 4)]
    set_dir, run_dir = make_run(tmp_path, [{"id": "qa"}, {"id": "qb"}], cells,
                                run_config={"aws_rates": "estimate", "trials": 3, "split_trials": 5})
    c = cell(report_json(set_dir, run_dir, capsys), "floor")
    u = c["unweighted"]
    assert (c["questions"], c["runs"], c["correct"]) == (2, 8, 4)
    assert u["accuracy"] == pytest.approx(0.6)
    assert u["cost_per_question"] == pytest.approx(0.02)
    assert u["cost_per_correct"] == pytest.approx(0.02 / 0.6)
    assert u["pass_k"] == pytest.approx(0.5)
    assert u["confident_error"] == pytest.approx(0.4)
    assert u["run_failure"] == 0
    lo, hi = u["accuracy_ci95"]
    assert lo <= 0.6 <= hi


def test_report_json_carries_traffic_shares_weighted_results_and_primary_groups(tmp_path, capsys):
    share = {"groups": [{"primary_group": "join", "share": 0.4}, {"primary_group": "lookup", "share": 0.1},
                        {"primary_group": "governed_metric", "share": 0.5}]}
    data = report_json(*two_group_set(tmp_path, join=0.4, lookup=0.1, traffic_share=share), capsys)
    traffic = data["main"]["traffic"]
    assert traffic["share"] == pytest.approx({"join": 0.8, "lookup": 0.2})
    assert traffic["coverage"]["covered"] == pytest.approx(0.5)
    assert traffic["coverage"]["groups_without_questions"] == pytest.approx({"governed_metric": 0.5})
    c = cell(data, "floor")
    assert c["traffic_weighted"]["accuracy"] == pytest.approx(0.2)
    assert c["traffic_weighted"]["confident_error"] == pytest.approx(0.8)
    assert c["groups"]["join"]["accuracy"] == 0 and c["groups"]["join"]["confident_error"] == 1
    assert c["groups"]["lookup"]["cost_per_question"] == pytest.approx(0.01)
    assert c["groups"]["lookup"]["cost_per_correct"] == pytest.approx(0.01)
    assert c["groups"]["join"]["cost_per_correct"] is None  # nothing correct
    assert data["aws_rates"] == "estimate"


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def test_report_json_matches_every_number_in_the_text_report(tmp_path, capsys):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "fixtures" / "report" / "make_run.py"
    spec = importlib.util.spec_from_file_location("make_report_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    set_dir, run_dir = module.make(tmp_path, 24, 0)
    out = report(set_dir, run_dir, capsys, "--router", "floor", "docs", "--resamples", "200")
    data = json.loads((run_dir / "report.json").read_text())
    assert {(c["arm"], c["model"]) for c in data["main"]["cells"]} == {
        (r["arm"], r["model"]) for r in table(out, "Unweighted")}
    for title, part in (("Unweighted", "unweighted"), ("Traffic-weighted", "traffic_weighted")):
        for r in table(out, title):
            c = cell(data, r["arm"], r["model"])
            s = c[part]
            assert r["accuracy"] == _pct(s["accuracy"])
            assert r["acc_ci95"] == "[{:.1f},{:.1f}]".format(*(100 * x for x in s["accuracy_ci95"]))
            assert r["$/correct"] == f"${s['cost_per_correct']:.4f}"
            assert r["conf_err"] == _pct(s["confident_error"])
    for r in table(out, "Accuracy by primary group"):
        g = cell(data, r["arm"], r["model"])["groups"][r["group"]]
        assert (r["accuracy"], r["conf_err"], r["$/question"]) == (
            _pct(g["accuracy"]), _pct(g["confident_error"]), f"${g['cost_per_question']:.4f}")
        assert r["share"] == _pct(data["main"]["traffic"]["share"][r["group"]])
    for r in table(out, "Cost and latency"):
        assert r["aws_$"] == f"${cell(data, r['arm'], r['model'])['cost']['aws_cost_total']:.4f}"
    assert data["router"]["routers"] == [{"arm": "H:floor>docs", "cheap": "floor", "expensive": "docs"}]


# ---- curation (#28)

from pathlib import Path as _Path  # noqa: E402

FIXTURES = _Path(__file__).resolve().parent.parent / "fixtures"
CURATION = FIXTURES / "curation" / "record"
HOURS = FIXTURES / "economics" / "curation_hours.csv"


def context_run(tmp_path, *, context_state=None):
    config = {"aws_rates": "estimate", "arms": {"floor": {"knowledge_source": None},
                                                 "context": {"knowledge_source": "agent_context",
                                                             "source": {"name": "test", "agent_context_id": "ac-test",
                                                                        "mappings_sha256": "f" * 64}}}}
    if context_state:
        config["context_state"] = context_state
    cells = [{"question_id": "q1", "arm": a, "model": "opus", "trial": 1, "outcome": "correct"}
             for a in ("floor", "context")]
    return make_run(tmp_path, [{"id": "q1"}], cells, run_config=config)


def test_the_report_discloses_an_agent_curation_its_cost_edits_and_review_hours(tmp_path, capsys):
    set_dir, run_dir = context_run(tmp_path, context_state={"state_sha256": "9" * 64})
    out = report(set_dir, run_dir, capsys, "--curation", str(CURATION), "--hours", str(HOURS))
    line = disclosure(out, "Curation")
    # 40 searches and 10 traversals at the estimated rates: $0.30 + $0.012 = 7.8 agent-units. The pending edit
    # that was later published counts once, as published; the staged first apply (step1/) counts too.
    assert line == ("- Curation: Agent Context curated by an agent (opus, 12 of 150 model turns, 19 tool calls, "
                    "$1.50 model + $0.31 AWS Context (7.8 estimated agent-units), 3 edits applied in 3 change "
                    "sets, from 2 documents); human review 19 h (pilot 16 h, synthetic 3 h); curated state "
                    "sha256 abcdef012345 (recorded 2026-12-01T13:00:00Z), NOT the state this run checked "
                    "(999999999999), so the record may describe a different curation")
    data = json.loads((run_dir / "report.json").read_text())["curation"]
    assert data["cost_usd"] == pytest.approx(1.812)
    assert (data["edits_applied"], data["change_sets"], data["not_published"]) == (3, 3, {})
    assert data["applied_files"] == ["applied.jsonl", "step1/applied.jsonl"]
    assert data["review"] == {"hours": 19.0, "by_setting": {"pilot": 16.0, "synthetic": 3.0}}


def test_the_curation_disclosure_checks_the_curated_state_against_the_runs(tmp_path, capsys):
    set_dir, run_dir = context_run(tmp_path, context_state={"state_sha256": "abcdef0123456789abcdef0123456789abcdef"
                                                                            "0123456789abcdef0123456789"})
    line = disclosure(report(set_dir, run_dir, capsys, "--curation", str(CURATION)), "Curation")
    assert line.endswith("the state this run checked") and "human review not logged (no --hours)" in line


def test_the_curation_disclosure_says_what_is_missing(tmp_path, capsys):
    set_dir, run_dir = context_run(tmp_path)
    out = report(set_dir, run_dir, capsys)
    assert disclosure(out, "Curation").startswith("- Curation: not recorded (report without --curation)")
    assert json.loads((run_dir / "report.json").read_text())["curation"] is None
    # A record without model turns (from before #28), a stop at the cap and an edit still pending review.
    record = tmp_path / "curation"
    record.mkdir()
    summary = json.loads((CURATION / "propose_summary.json").read_text())
    del summary["model_turns"]
    (record / "propose_summary.json").write_text(json.dumps({**summary, "stop": "max_turns", "num_turns": 221}))
    (record / "applied.jsonl").write_text((CURATION / "applied.jsonl").read_text().splitlines()[0] + "\n")
    hours = tmp_path / "hours.csv"
    hours.write_text("date,arm,phase,setting,hours,activity\n2026-12-01,docs,setup,pilot,2,x\n")
    line = disclosure(report(set_dir, run_dir, capsys, "--curation", str(record), "--hours", str(hours)), "Curation")
    assert "221 turns as the SDK counts them (prompt plus tool results)" in line
    assert "stopped at max_turns" in line
    assert "0 edits applied in 0 change sets (1 PENDING not published)" in line
    assert "human review not logged (no arm=context, phase=setup rows in the hours log)" in line
    assert "curated state" not in line


def test_no_curation_disclosure_without_arm_f_or_g(tmp_path, capsys):
    out = report(*mixed_set(tmp_path), capsys, "--curation", str(CURATION))
    assert "- Curation:" not in out


def test_a_curation_directory_without_a_propose_summary_is_refused(tmp_path, capsys):
    set_dir, run_dir = context_run(tmp_path)
    with pytest.raises(SystemExit, match="propose_summary.json"):
        report(set_dir, run_dir, capsys, "--curation", str(tmp_path))
