# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The result-set matcher against human grades (#33): `matcher-sample` draws a seeded sample, stratified by arm,
of the SQL answers the matcher graded confident_error; `matcher-import` takes a data owner's acceptable / not
acceptable grades back; `report` shows the matcher's false-negative rate with an interval."""

import csv
import datetime as dt
import json

import pytest

from context_evals import grading, matcher_validation as mv
from context_evals.cli import main
from context_evals.files import read_jsonl, write_jsonl

TODAY = dt.date(2026, 12, 8)
VERSION = grading.matcher_version()
GOLD = {"columns": ["region", "revenue"], "rows": [["north", 120.5], ["south", 80.25]]}
# Off by more than the rounding tolerance, so the matcher rejects it.
WRONG = {"columns": ["region", "revenue"], "rows": [["north", 120.0], ["south", 80.0]]}


def question(qid, **kw):
    return {"id": qid, "text": f"Revenue by region ({qid})?", "expected_behavior": "answer",
            "primary_group": "sales", "verification_status": "auto-checked",
            "gold": {"kind": "sql", "sql": "SELECT region, SUM(amount) FROM sales GROUP BY 1", "result": GOLD},
            **kw}


def outcome(qid, arm, outcome="confident_error", model="opus", trial=1, **kw):
    return {"question_id": qid, "arm": arm, "model": model, "trial": trial, "outcome": outcome,
            "reason": "result set differs from gold" if outcome == "confident_error" else "result set matches gold",
            "method": "result_set", "matcher_version": VERSION, **kw}


def make(tmp_path, outcomes, questions=None, held=(), final=False, results=None):
    """A set and a graded run. Each run's result is WRONG for a confident error and GOLD for a correct answer,
    unless `results` (keyed by question id) says otherwise; None there means no result set."""
    results = results or {}
    s = tmp_path / "set"
    s.mkdir()
    held_ids = {h["id"] for h in held}
    ids = sorted({o["question_id"] for o in outcomes} - held_ids)
    write_jsonl(s / "questions.jsonl", questions or [question(i) for i in ids])
    write_jsonl(s / "held_out.jsonl", [{**h, "held_out": True} for h in held])
    (s / "build_config.json").write_text(json.dumps({"writer_model": "sonnet"}))
    r = tmp_path / "run"
    r.mkdir()
    (r / "run_config.json").write_text(json.dumps({"aws_rates": "estimate", "trials": 1, "final": final}))
    runs = [{k: o[k] for k in ("question_id", "arm", "model", "trial")}
            | {"answer_status": "answered", "answer": f"answer to {o['question_id']} from {o['arm']}",
               "sql": f"SELECT region, revenue FROM t -- {o['arm']}",
               "result": results.get(o["question_id"], GOLD if o["outcome"] == "correct" else WRONG),
               "model_cost_usd": 0.01, "aws_cost_usd": 0.0, "latency_ms": 1000, "turns": 2, "input_tokens": 1,
               "output_tokens": 1, "cache_read_tokens": 0, "cache_write_tokens": 0, "api_calls": {}}
            for o in outcomes]
    write_jsonl(r / "runs.jsonl", runs)
    write_jsonl(r / "outcomes.jsonl", outcomes)
    return s, r


def population(per_arm):
    """One answer per question for each (arm, outcome, count)."""
    out, n = [], 0
    for arm, o, count in per_arm:
        for _ in range(count):
            out.append(outcome(f"q{n:03d}", arm, o))
            n += 1
    return out


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def graded_csv(r, grade):
    """The run's matcher-review CSV with `grade(row)` -> (human_grade, cause) filled in."""
    rows = read_csv(r / "matcher_review.csv")
    for row in rows:
        row["human_grade"], row["cause"] = grade(row)
        row["grader"] = "dana"
    path = r.parent / "graded.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=mv.COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return path


# --- grading records the matcher ---------------------------------------------------------------------------

def test_grading_records_the_matcher_version_on_result_set_outcomes(tmp_path):
    from test_grade import grade_one

    assert grade_one(tmp_path, "answered", GOLD, gold=GOLD, field="matcher_version") == VERSION
    assert len(VERSION) == 16


# --- the population and the sample ---------------------------------------------------------------------------

def test_only_rejected_sql_answers_with_a_result_set_are_sampled(tmp_path):
    outcomes = [outcome("e1", "A"), outcome("c1", "A", "correct"), outcome("n1", "A"),
                outcome("r1", "A"), outcome("t1", "A", method="judge"),
                {**outcome("a1", "A"), "method": "answer_status"}]
    qs = [question("e1"), question("c1"), question("n1"), question("r1", verification_status="owner-rejected"),
          {**question("t1"), "gold": {"kind": "text"}}, question("a1", expected_behavior="decline")]
    s, r = make(tmp_path, outcomes, questions=qs, results={"n1": None})
    sc = mv.scope(s, r)
    assert [o["question_id"] for o in sc["rejected"]] == ["e1"]
    assert [o["question_id"] for o in sc["sql"]] == ["e1", "c1", "n1"]
    assert mv.counts(sc["sql"], sc["rejected"]) == {"A": {"sql_answers": 3, "correct": 1, "rejected": 1}}


def test_the_sample_is_stratified_by_arm_with_equal_allocation():
    rejected = population([("A", "confident_error", 40), ("B", "confident_error", 3), ("C", "confident_error", 20)])
    d = mv.draw(rejected, size=21, seed=0)
    assert d["strata"] == {"A": {"population": 40, "sampled": 9}, "B": {"population": 3, "sampled": 3},
                           "C": {"population": 20, "sampled": 9}}
    got = {}
    for r in d["rows"]:
        got[r["arm"]] = got.get(r["arm"], 0) + 1
    assert got == {"A": 9, "B": 3, "C": 9}
    assert all(r["set"] == "main" for r in d["rows"])


def test_the_sample_is_seeded():
    rejected = population([("A", "confident_error", 40), ("B", "confident_error", 40)])
    keys = lambda seed: [r["key"] for r in mv.draw(rejected, size=10, seed=seed)["rows"]]
    assert keys(0) == keys(0)
    assert set(keys(0)) != set(keys(1))


def test_the_csv_shows_the_question_the_gold_and_the_agents_result(tmp_path):
    ties = {"limit": 1, "required": [], "tied": [["north", 120.5], ["south", 120.5]]}
    qs = [question("q000", gold={**question("q000")["gold"], "ties": ties}), question("q001")]
    s, r = make(tmp_path, population([("A", "confident_error", 1), ("B", "confident_error", 1)]), questions=qs)
    done = mv.sample(s, r)
    assert (done["rows"], done["rejected"], done["arms"], done["held_out"]) == (2, 2, 2, 0)
    rows = {x["question_id"]: x for x in read_csv(r / "matcher_review.csv")}
    assert list(rows["q000"]) == mv.COLUMNS
    row = rows["q001"]
    assert row["question"] == "Revenue by region (q001)?" and row["set"] == "main"
    assert row["gold_sql"].startswith("SELECT region, SUM(amount)")
    assert row["gold_result"] == "region | revenue\nnorth | 120.5\nsouth | 80.25"
    assert row["agent_result"] == "region | revenue\nnorth | 120.0\nsouth | 80.0"
    assert row["agent_sql"] == "SELECT region, revenue FROM t -- B"
    assert row["answer"] == "answer to q001 from B"
    assert all(row[c] == "" for c in mv.EDITABLE)
    assert rows["q000"]["gold_result"].endswith("(LIMIT 1: any 1 rows made of the 0 rows ahead of the tie plus "
                                                "rows from the 2 tied rows are correct)")
    smp = json.loads((r / "matcher_sample.json").read_text())
    assert (smp["matcher_version"], smp["decimals"], smp["final"]) == (VERSION, grading.DECIMALS, False)


def test_a_long_result_is_cut_in_the_csv():
    big = {"columns": ["n"], "rows": [[i] for i in range(mv.SHOWN_ROWS + 7)]}
    text = mv._table(big)
    assert len(text.splitlines()) == 1 + mv.SHOWN_ROWS + 1
    assert text.endswith(f"(7 more rows, {mv.SHOWN_ROWS + 7} in all)")


def test_a_run_with_nothing_rejected_is_refused(tmp_path):
    s, r = make(tmp_path, [outcome("q1", "A", "correct")])
    with pytest.raises(SystemExit, match="nothing to check"):
        mv.sample(s, r)


def test_a_run_graded_by_another_matcher_version_is_refused(tmp_path):
    s, r = make(tmp_path, [outcome("q1", "A", matcher_version="0123456789abcdef")])
    with pytest.raises(SystemExit, match="regrade the run"):
        mv.sample(s, r)


def test_a_rejection_the_current_matcher_would_accept_is_refused(tmp_path):
    # Graded before the matcher recorded its version, and its result matches gold now.
    o = outcome("q1", "A")
    del o["matcher_version"]
    s, r = make(tmp_path, [o], results={"q1": GOLD})
    with pytest.raises(SystemExit, match="now match gold"):
        mv.sample(s, r)


# --- the held-out set ----------------------------------------------------------------------------------------

def test_held_out_answers_are_sampled_only_from_a_final_run(tmp_path):
    outcomes = population([("A", "confident_error", 2)]) + [outcome("h1", "A")]
    s, r = make(tmp_path, outcomes, held=[question("h1")], final=True)
    with pytest.raises(SystemExit, match="final run.*--final"):
        mv.sample(s, r)
    done = mv.sample(s, r, final=True)
    assert (done["rows"], done["held_out"]) == (3, 1)
    rows = {x["question_id"]: x for x in read_csv(r / "matcher_review.csv")}
    assert rows["h1"]["set"] == "held_out" and rows["q000"]["set"] == "main"
    # Importing needs no flag: the sample records that the run was final.
    entry = mv.import_(s, r, graded_csv(r, lambda row: ("not_acceptable", "")), today=TODAY)
    assert entry["final"] is True and entry["sample"]["held_out"] == 1


def test_a_run_that_is_not_final_but_has_held_out_answers_is_refused(tmp_path):
    outcomes = population([("A", "confident_error", 2)]) + [outcome("h1", "A")]
    s, r = make(tmp_path, outcomes, held=[question("h1")])
    with pytest.raises(SystemExit, match="sampled only from a final run"):
        mv.sample(s, r, final=True)


def test_a_main_set_run_never_reads_the_held_out_set(tmp_path):
    s, r = make(tmp_path, population([("A", "confident_error", 2)]), held=[question("h1")])
    assert mv.sample(s, r)["held_out"] == 0


# --- import and the estimate ---------------------------------------------------------------------------------

def test_grades_import_and_the_false_negative_rate_is_recorded(tmp_path):
    # Arm A: 4 rejected, 6 correct. Arm B: 4 rejected, 2 correct. The owner accepts every rejection of A's.
    outcomes = population([("A", "confident_error", 4), ("A", "correct", 6),
                           ("B", "confident_error", 4), ("B", "correct", 2)])
    s, r = make(tmp_path, outcomes)
    mv.sample(s, r)
    path = graded_csv(r, lambda row: ("acceptable", "rounding") if row["arm"] == "A" else ("Not acceptable", ""))
    entry = mv.import_(s, r, path, today=TODAY)
    assert entry["imported"] == 8 and entry["graded"] == 8
    assert entry["acceptable"]["rate"] == pytest.approx(0.5)
    # FN = 0.5 x 8 = 4; TP = 8; FNR = 4 / 12. Understated: 4 of 16 SQL answers.
    assert entry["false_negative_rate"]["rate"] == pytest.approx(4 / 12)
    assert entry["accuracy_understated_by"]["rate"] == pytest.approx(4 / 16)
    a, b = entry["by_arm"]["A"], entry["by_arm"]["B"]
    assert (a["acceptable"]["rate"], a["false_negative_rate"]["rate"]) == (1.0, pytest.approx(0.4))
    assert (b["acceptable"]["rate"], b["false_negative_rate"]["rate"]) == (0.0, 0.0)
    assert entry["causes"] == {"rounding": 4}
    assert entry["counts"]["all"] == {"sql_answers": 16, "correct": 8, "rejected": 8}
    lo, hi = entry["acceptable"]["ci95"]
    assert lo <= 0.5 <= hi
    flo, fhi = entry["false_negative_rate"]["ci95"]
    assert flo == pytest.approx(lo * 8 / (lo * 8 + 8)) and fhi == pytest.approx(hi * 8 / (hi * 8 + 8))
    grades = read_jsonl(r / "matcher_grades.jsonl")
    assert {g["human_grade"] for g in grades} == {"acceptable", "not_acceptable"}
    assert grades[0]["grader"] == "dana" and grades[0]["graded_on"] == TODAY.isoformat()
    assert [(e["run"], e["matcher_version"]) for e in mv.ledger(s)] == [(str(r), VERSION)]


def test_the_estimate_weighs_each_arm_by_its_share_of_the_rejections():
    # 90 of A's answers rejected (the owner accepts both sampled), 10 of B's (accepts neither).
    rejected = population([("A", "confident_error", 90), ("B", "confident_error", 10)])
    d = mv.draw(rejected, size=4, seed=0)
    smp = {**d, "counts": {"A": {"sql_answers": 90, "correct": 0, "rejected": 90},
                           "B": {"sql_answers": 10, "correct": 0, "rejected": 10}}}
    grades = {r["key"]: {"key": r["key"], "human_grade": "acceptable" if r["arm"] == "A" else "not_acceptable"}
              for r in d["rows"]}
    e = mv.estimate(smp, grades)
    assert e["acceptable"]["rate"] == pytest.approx(0.9)  # not the sample's 0.5
    assert e["causes"] == {"not given": 2}


def test_the_interval_is_not_empty_when_no_rejection_is_acceptable():
    from context_evals import stats

    p = mv.proportion({"A": [0.0] * 30}, {"A": 1.0})
    assert p["rate"] == 0.0 and p["n_effective"] == pytest.approx(30)
    lo, hi = p["ci95"]
    assert lo == 0.0 and hi == pytest.approx(0.1135, abs=1e-4)  # the Wilson upper bound for 0 of 30
    assert stats.wilson(0.5, 100) == pytest.approx((0.4038, 0.5962), abs=1e-4)


def test_the_effective_size_shrinks_as_the_sample_departs_from_proportional():
    from context_evals import stats

    # Proportional: 10 of 100 from A and 10 of 100 from B.
    assert stats.effective_n({"A": [0.0] * 10, "B": [0.0] * 10}, {"A": 100, "B": 100}) == pytest.approx(20)
    # Equal allocation over unequal arms: 10 of 900 and 10 of 100. Units weigh 90 and 10.
    assert stats.effective_n({"A": [0.0] * 10, "B": [0.0] * 10}, {"A": 900, "B": 100}) == pytest.approx(
        (900 + 100) ** 2 / (10 * 90 ** 2 + 10 * 10 ** 2))


def test_importing_the_same_file_twice_changes_nothing_more(tmp_path):
    s, r = make(tmp_path, population([("A", "confident_error", 3), ("B", "confident_error", 3)]))
    mv.sample(s, r)
    path = graded_csv(r, lambda row: ("acceptable", "columns, ties"))
    mv.import_(s, r, path, today=TODAY)
    before = ((r / "matcher_grades.jsonl").read_text(), (s / "matcher_validations.json").read_text())
    mv.import_(s, r, path, today=TODAY)
    assert ((r / "matcher_grades.jsonl").read_text(), (s / "matcher_validations.json").read_text()) == before
    assert read_jsonl(r / "matcher_grades.jsonl")[0]["cause"] == ["columns", "ties"]


def test_grades_import_in_batches_and_the_csv_is_rewritten_with_them(tmp_path):
    s, r = make(tmp_path, population([("A", "confident_error", 4)]))
    mv.sample(s, r)
    first = read_csv(r / "matcher_review.csv")[0]["key"]
    path = graded_csv(r, lambda row: ("acceptable", "types") if row["key"] == first else ("", ""))
    assert mv.import_(s, r, path, today=TODAY)["graded"] == 1
    mv.sample(s, r)  # the same draw: the CSV now shows the grade
    again = {x["key"]: x for x in read_csv(r / "matcher_review.csv")}
    assert (again[first]["human_grade"], again[first]["cause"], again[first]["grader"]) == (
        "acceptable", "types", "dana")
    assert mv.import_(s, r, graded_csv(r, lambda row: ("not_acceptable", "")), today=TODAY)["graded"] == 4


@pytest.mark.parametrize("edit,problem", [
    (lambda row: row.update(human_grade="maybe"), "isn't one of acceptable, not_acceptable"),
    (lambda row: row.update(human_grade="acceptable", cause="vibes"), "'vibes' isn't one of"),
    (lambda row: row.update(human_grade="not_acceptable", cause="rounding"), "this one is not_acceptable"),
    (lambda row: row.update(cause="rounding"), "cause given without a human_grade"),
    (lambda row: row.update(key="nope|A|opus|1", human_grade="acceptable"), "not an answer in this run's matcher"),
])
def test_a_wrong_row_stops_the_whole_import(tmp_path, edit, problem):
    s, r = make(tmp_path, population([("A", "confident_error", 2)]))
    mv.sample(s, r)
    rows = read_csv(r / "matcher_review.csv")
    rows[1].update(human_grade="acceptable")
    edit(rows[0])
    path = tmp_path / "graded.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=mv.COLUMNS)
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(SystemExit, match=problem):
        mv.import_(s, r, path, today=TODAY)
    assert not (r / "matcher_grades.jsonl").exists() and not (s / "matcher_validations.json").exists()


def test_a_run_regraded_since_the_sample_must_be_drawn_again(tmp_path):
    s, r = make(tmp_path, population([("A", "confident_error", 3)]))
    mv.sample(s, r)
    path = graded_csv(r, lambda row: ("acceptable", ""))
    mv.import_(s, r, path, today=TODAY)
    outcomes = read_jsonl(r / "outcomes.jsonl")
    outcomes[0] = outcome(outcomes[0]["question_id"], "A", "correct")
    write_jsonl(r / "outcomes.jsonl", outcomes)
    with pytest.raises(SystemExit, match="regraded"):
        mv.import_(s, r, path, today=TODAY)
    with pytest.raises(SystemExit, match="--redraw"):
        mv.sample(s, r)
    mv.sample(s, r, redraw=True)
    assert not (r / "matcher_grades.jsonl").exists()
    assert len(mv.ledger(s)) == 1  # the old check stays on record


# --- report ----------------------------------------------------------------------------------------------------

def report(s, r, capsys):
    capsys.readouterr()
    main(["report", "--set", str(s), "--run", str(r), "--resamples", "200"])
    out = capsys.readouterr().out
    return out, json.loads((r / "report.json").read_text())["matcher_validation"]


def section(out):
    return out.split("Result-set matcher against human grades")[1].split("Eval overhead")[0]


def test_the_report_warns_when_the_matcher_was_never_checked(tmp_path, capsys):
    out, data = report(*make(tmp_path, population([("A", "confident_error", 2), ("A", "correct", 2)])), capsys)
    assert "- WARNING: the result-set matcher has never been checked against human grades" in section(out)
    assert data["validation"] is None and data["matcher_version"] == VERSION


def test_the_report_shows_the_false_negative_rate_and_its_interval_after_an_import(tmp_path, capsys):
    # Both arms answer the same 8 questions; A is rejected on 4, B on all 8.
    outcomes = ([outcome(f"q{i}", "A", "confident_error" if i < 4 else "correct") for i in range(8)]
                + [outcome(f"q{i}", "B") for i in range(8)])
    s, r = make(tmp_path, outcomes)
    mv.sample(s, r)
    mv.import_(s, r, graded_csv(r, lambda row: ("acceptable", "rounding") if row["arm"] == "A"
                                else ("not_acceptable", "")), today=TODAY)
    out, data = report(s, r, capsys)
    text = section(out)
    assert "WARNING" not in text
    assert data["matches_matcher"] is True and data["warnings"] == []
    v = data["validation"]
    row = next(line for line in text.splitlines() if line.startswith("all "))
    lo, hi = v["false_negative_rate"]["ci95"]
    assert row.split()[3:5] == [f"{100 * v['false_negative_rate']['rate']:.1f}%", f"[{100 * lo:.1f},{100 * hi:.1f}]"]
    assert any(line.startswith("A ") for line in text.splitlines())
    assert "Causes given for acceptable answers: rounding 4." in text


def test_the_report_warns_when_the_matcher_changed_since_the_last_check(tmp_path, capsys):
    s, r = make(tmp_path, population([("A", "confident_error", 2)]))
    mv.sample(s, r)
    mv.import_(s, r, graded_csv(r, lambda row: ("acceptable", "")), today=TODAY)
    ledger = json.loads((s / "matcher_validations.json").read_text())
    ledger["validations"][0]["matcher_version"] = "fedcba9876543210"
    (s / "matcher_validations.json").write_text(json.dumps(ledger))
    out, data = report(s, r, capsys)
    assert f"changed since it was last checked (version fedcba9876543210, now {VERSION})" in section(out)
    assert "last checked, with another matcher version" in section(out)
    assert data["matches_matcher"] is False


def test_the_report_says_when_no_sql_answer_was_matched(tmp_path, capsys):
    s, r = make(tmp_path, [outcome("t1", "A", "correct", method="judge")],
                questions=[{**question("t1"), "gold": {"kind": "text"}}])
    out, data = report(s, r, capsys)
    assert "no SQL answers were graded by result-set match in this run" in section(out)
    assert data["warnings"] == []


# --- CLI -------------------------------------------------------------------------------------------------------

def test_the_cli_samples_and_imports(tmp_path, capsys):
    s, r = make(tmp_path, population([("A", "confident_error", 5), ("B", "confident_error", 5), ("B", "correct", 5)]))
    main(["matcher-sample", "--set", str(s), "--run", str(r), "--size", "4", "--seed", "3"])
    assert "4 of the 10 SQL answers the result-set matcher rejected, drawn from 2 arms" in capsys.readouterr().out
    path = graded_csv(r, lambda row: ("not_acceptable", ""))
    main(["matcher-import", "--set", str(s), "--run", str(r), "--file", str(path), "--grader", "sam"])
    out = capsys.readouterr().out
    assert "imported 4 grades" in out and "matcher false-negative rate 0.0%" in out
    assert json.loads((r / "matcher_sample.json").read_text())["seed"] == 3
