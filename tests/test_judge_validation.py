# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Judge validation against human grades (#13): `judge-sample` draws a seeded sample of a graded run's judged
answers, stratified by arm and judge outcome plus every self-contradicting judgement; `judge-import` takes the
people's grades back; `report` shows judge-human agreement with an interval and warns when the judge changed."""

import csv
import datetime as dt
import json

import pytest

from context_evals import judge, judge_validation as jv
from context_evals.cli import main
from context_evals.files import read_jsonl, write_jsonl

TODAY = dt.date(2026, 12, 8)
MODEL = judge.JUDGE_MODEL
VERSION = judge.version(MODEL)

RATINGS = {
    "correct": [("supported", "States the 30-day window."), ("supported", "Says where the refund goes.")],
    "partial": [("supported", "States the 30-day window."), ("missing", "Doesn't say where the refund goes.")],
    "confident_error": [("contradicted", "Says 14 days, not 30."), ("supported", "Says where the refund goes.")],
}
REASONS = {"correct": "Both facts are stated.", "partial": "The window is right; the destination isn't given.",
           "confident_error": "The window conflicts with the reference."}


def question(qid, **kw):
    return {"id": qid, "text": f"What is the refund policy ({qid})?", "expected_behavior": "answer",
            "primary_group": "policy", "verification_status": "auto-checked",
            "gold": {"kind": "text", "reference_answer": "30 days, to the original payment method.",
                     "assertions": ["Refunds within 30 days of delivery.", "Refunded to the original payment method."]},
            **kw}


def judged(qid, arm, outcome, model="opus", trial=1, ratings=None, reason=None, version=VERSION, **kw):
    ratings = ratings or RATINGS[outcome]
    return {"question_id": qid, "arm": arm, "model": model, "trial": trial, "outcome": outcome,
            "reason": "judge: ...", "method": "judge", "judge_model": MODEL, "judge_version": version,
            "judge_cached": False, "judge_cost_usd": 0.001,
            "assertions": [{"id": i, "assertion": f"a{i}", "verdict": v, "reason": r}
                           for i, (v, r) in enumerate(ratings, 1)],
            "judge_reason": REASONS[outcome] if reason is None else reason, **kw}


def make(tmp_path, outcomes, questions=None, held=(), name="run"):
    s = tmp_path / "set"
    if not s.exists():
        s.mkdir()
        ids = sorted({o["question_id"] for o in outcomes} - {h["id"] for h in held})
        write_jsonl(s / "questions.jsonl", questions or [question(i) for i in ids])
        write_jsonl(s / "held_out.jsonl", [{**h, "held_out": True} for h in held])
        (s / "build_config.json").write_text(json.dumps({"writer_model": "sonnet"}))
    r = tmp_path / name
    r.mkdir()
    (r / "run_config.json").write_text(json.dumps({"aws_rates": "estimate", "trials": 1}))
    runs = [{k: o[k] for k in ("question_id", "arm", "model", "trial")}
            | {"answer_status": "answered" if o["method"] == "judge" or o["outcome"] != "wrong_abstention"
               else "cannot_answer", "answer": f"answer to {o['question_id']} from {o['arm']}",
               "model_cost_usd": 0.01, "aws_cost_usd": 0.0, "latency_ms": 1000, "turns": 2, "input_tokens": 1,
               "output_tokens": 1, "cache_read_tokens": 0, "cache_write_tokens": 0, "api_calls": {}}
            for o in outcomes]
    write_jsonl(r / "runs.jsonl", runs)
    write_jsonl(r / "outcomes.jsonl", outcomes)
    return s, r


def population(per_stratum):
    """One judged answer per question for each (arm, outcome, count) in `per_stratum`."""
    out, n = [], 0
    for arm, outcome, count in per_stratum:
        for _ in range(count):
            out.append(judged(f"q{n:03d}", arm, outcome))
            n += 1
    return out


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=jv.COLUMNS)
        w.writeheader()
        w.writerows(rows)


# --- self-contradicting judgements ---------------------------------------------------------------------------

def test_a_judgement_that_agrees_with_itself_is_not_flagged():
    for outcome in RATINGS:
        assert jv.contradictions(judged("q", "A", outcome)) == []


def test_an_outcome_its_ratings_do_not_give_is_flagged():
    o = judged("q", "A", "partial", ratings=RATINGS["correct"])
    assert jv.contradictions(o) == ["outcome partial but the ratings give correct"]


@pytest.mark.parametrize("verdict,reason,cue", [
    ("supported", "The answer doesn't mention the window.", "doesn't mention"),
    ("supported", "The window is missing.", "missing"),
    ("supported", "It gives the window incorrectly as 14 days.", "incorrectly"),
    ("missing", "The answer correctly states the window.", "correctly states"),
    ("contradicted", "The 30-day window is stated.", "is stated"),
])
def test_an_assertion_reason_that_says_the_opposite_of_its_rating_is_flagged(verdict, reason, cue):
    ratings = [(verdict, reason), ("supported", "Says where the refund goes.")]
    outcome = jv.OUTCOME_OF_MATCH[judge.match([{"verdict": verdict}, {"verdict": "supported"}])]
    assert jv.contradictions(judged("q", "A", outcome, ratings=ratings)) == [
        f"#1 rated {verdict} but its reason says {cue!r}"]


@pytest.mark.parametrize("outcome,reason,cue", [
    ("correct", "Both facts are stated, but the date is missing.", "missing"),
    ("correct", "The answer is mostly right but gets the window wrong.", "wrong"),
    ("partial", "The answer is correct.", "answer is correct"),
    ("confident_error", "All facts are stated.", "all facts are stated"),
])
def test_an_overall_reason_that_says_the_opposite_of_the_outcome_is_flagged(outcome, reason, cue):
    assert jv.contradictions(judged("q", "A", outcome, reason=reason)) == [
        f"outcome {outcome} but the judge's reason says {cue!r}"]


@pytest.mark.parametrize("outcome,reason", [
    ("correct", "Nothing is missing and nothing is wrong."),
    ("correct", "No facts are missing."),
    ("partial", "The answer is not fully correct: the destination isn't given."),
    ("confident_error", "The answer isn't correct: the window conflicts."),
])
def test_negated_cues_are_not_flagged(outcome, reason):
    assert jv.contradictions(judged("q", "A", outcome, reason=reason)) == []


def test_grading_records_the_judges_overall_reason(tmp_path, no_aws):
    from test_judge import FULL, grade_text

    o = grade_text(tmp_path, FULL)
    assert o["judge_reason"] == "Both facts are stated."
    assert jv.judge_reason(o) == "Both facts are stated." and jv.contradictions(o) == []


def test_the_overall_reason_is_read_back_from_the_outcome_reason_when_not_recorded():
    o = judged("q", "A", "partial")
    del o["judge_reason"]
    o["reason"] = "judge: 1 of 2 assertions supported; missing: #2 (The answer is correct.)"
    assert jv.judge_reason(o) == "The answer is correct."
    assert jv.contradictions(o) == ["outcome partial but the judge's reason says 'answer is correct'"]


def test_the_fixture_judge_responses_contradict_nothing():
    from pathlib import Path

    for line in (Path(__file__).resolve().parent.parent / "fixtures" / "judge" / "cassette.jsonl").read_text().splitlines():
        out = json.loads(line)["response"]["output"]
        ratings = [{"id": a["id"], "verdict": a["verdict"], "reason": a["reason"]} for a in out["assertions"]]
        o = {"outcome": jv.OUTCOME_OF_MATCH[judge.match(ratings)], "assertions": ratings,
             "judge_reason": out["reason"]}
        assert jv.contradictions(o) == [], out


# --- the sample ------------------------------------------------------------------------------------------------

def test_the_sample_is_stratified_by_arm_and_outcome_with_equal_allocation():
    records = population([("A", "correct", 40), ("A", "partial", 3), ("A", "confident_error", 10),
                          ("B", "correct", 30), ("B", "confident_error", 20)])
    d = jv.draw(records, size=30, seed=0)
    assert d["strata"] == {"A/confident_error": {"population": 10, "sampled": 7},
                           "A/correct": {"population": 40, "sampled": 7},
                           "A/partial": {"population": 3, "sampled": 3},  # capped; the rest passed on
                           "B/confident_error": {"population": 20, "sampled": 7},
                           "B/correct": {"population": 30, "sampled": 6}}
    got = {}
    for r in d["rows"]:
        got[r["stratum"]] = got.get(r["stratum"], 0) + 1
    assert got == {s: v["sampled"] for s, v in d["strata"].items()}
    assert all(r["reasons"] == ["stratified"] for r in d["rows"])


def test_the_sample_is_seeded():
    records = population([("A", "correct", 40), ("B", "partial", 40)])
    keys = lambda seed: [r["key"] for r in jv.draw(records, size=10, seed=seed)["rows"]]
    assert keys(0) == keys(0)
    assert set(keys(0)) != set(keys(1))


def test_every_self_contradicting_judgement_is_added_to_the_sample():
    records = population([("A", "correct", 50)])
    odd = [judged(f"x{i}", "A", "correct", reason="The date is missing.") for i in range(8)]
    d = jv.draw(records + odd, size=4, seed=0)
    contra = [r for r in d["rows"] if "self_contradiction" in r["reasons"]]
    assert {r["key"] for r in contra} == {jv.key(o) for o in odd}
    assert sum("stratified" in r["reasons"] for r in d["rows"]) == 4
    assert all(r["contradictions"] == ["outcome correct but the judge's reason says 'missing'"] for r in contra)


def test_only_judged_main_set_answers_are_sampled(tmp_path):
    outcomes = [judged("t1", "A", "correct"), judged("h1", "A", "correct"), judged("r1", "A", "correct"),
                {"question_id": "s1", "arm": "A", "model": "opus", "trial": 1, "outcome": "correct",
                 "method": "result_set"},
                {"question_id": "s2", "arm": "A", "model": "opus", "trial": 1, "outcome": "wrong_abstention",
                 "method": "answer_status"}]
    qs = [question("t1"), question("r1", verification_status="owner-rejected"),
          {**question("s1"), "gold": {"kind": "sql"}}, question("s2")]
    s, r = make(tmp_path, outcomes, questions=qs, held=[question("h1")])
    assert [o["question_id"] for o in jv.judged(s, r)] == ["t1"]


def test_the_csv_shows_the_question_answer_and_judgement_with_blank_human_columns(tmp_path):
    s, r = make(tmp_path, population([("A", "correct", 3), ("A", "partial", 2)]))
    done = jv.sample(s, r, size=150)
    assert (done["rows"], done["stratified"], done["self_contradiction"]) == (5, 5, 0)
    rows = read_csv(r / "judge_review.csv")
    assert list(rows[0]) == jv.COLUMNS
    partial = next(x for x in rows if x["judge_outcome"] == "partial")
    assert partial["question"].startswith("What is the refund policy")
    assert partial["reference_answer"] == "30 days, to the original payment method."
    assert partial["assertions"] == "1. Refunds within 30 days of delivery.\n2. Refunded to the original payment method."
    assert partial["answer"] == f"answer to {partial['question_id']} from A"
    assert partial["judge_ratings"] == ("1. supported: States the 30-day window.\n"
                                        "2. missing: Doesn't say where the refund goes.")
    assert partial["judge_reason"] == REASONS["partial"]
    assert all(partial[c] == "" for c in jv.EDITABLE)
    sample = json.loads((r / "judge_sample.json").read_text())
    assert (sample["judge_model"], sample["judge_version"], sample["prompt_schema_sha256"]) == (
        MODEL, VERSION, judge.prompt_hash())


def test_a_blind_csv_hides_the_judgement(tmp_path):
    s, r = make(tmp_path, population([("A", "correct", 3)]))
    jv.sample(s, r, blind=True)
    for row in read_csv(r / "judge_review.csv"):
        assert (row["judge_ratings"], row["judge_reason"], row["judge_outcome"], row["reasons"]) == ("", "", "", "")
        assert row["answer"]


def test_a_run_graded_by_a_judge_whose_prompt_changed_is_refused(tmp_path):
    s, r = make(tmp_path, [judged("q1", "A", "correct", version="0123456789abcdef")])
    with pytest.raises(SystemExit, match="prompt or schema changed"):
        jv.sample(s, r)


def test_a_run_graded_by_two_judges_is_refused(tmp_path):
    s, r = make(tmp_path, [judged("q1", "A", "correct"), judged("q2", "A", "correct", judge_model="other-1")])
    with pytest.raises(SystemExit, match="2 judges"):
        jv.sample(s, r)


def test_a_run_with_nothing_judged_is_refused(tmp_path):
    s, r = make(tmp_path, [{"question_id": "s1", "arm": "A", "model": "opus", "trial": 1, "outcome": "correct",
                            "method": "result_set"}])
    with pytest.raises(SystemExit, match="nothing to validate"):
        jv.sample(s, r)


# --- import ----------------------------------------------------------------------------------------------------

def graded_csv(r, grade):
    """The run's judge-review CSV with `grade(row)` -> (human_outcome, human_ratings) filled in."""
    rows = read_csv(r / "judge_review.csv")
    for row in rows:
        outcome, ratings = grade(row)
        row.update(human_outcome=outcome, human_ratings=ratings, grader="pat")
    path = r.parent / "graded.csv"
    write_csv(path, rows)
    return path


def test_human_grades_import_and_agreement_is_recorded(tmp_path):
    s, r = make(tmp_path, population([("A", "correct", 4), ("A", "partial", 4)]))
    jv.sample(s, r)
    # People agree on every correct answer and call every partial one correct.
    path = graded_csv(r, lambda row: ("correct", "supported\nsupported"))
    entry = jv.import_(s, r, path, today=TODAY)
    assert entry["imported"] == 8 and entry["graded"] == 8
    assert entry["outcome"]["rate"] == pytest.approx(0.5)
    assert entry["correct"]["rate"] == pytest.approx(0.5)
    assert entry["assertions"]["rate"] == pytest.approx(0.75)
    assert entry["by_judge_outcome"]["correct"]["rate"] == 1.0
    assert entry["by_judge_outcome"]["partial"]["rate"] == 0.0
    assert entry["confusion"] == {"correct": {"correct": 4}, "partial": {"correct": 4}}
    lo, hi = entry["outcome"]["ci95"]
    assert lo <= 0.5 <= hi
    grades = read_jsonl(r / "judge_grades.jsonl")
    assert grades[0]["grader"] == "pat" and grades[0]["graded_on"] == TODAY.isoformat()
    ledger = jv.ledger(s)
    assert [(e["run"], e["judge_model"], e["judge_version"], e["prompt_schema_sha256"]) for e in ledger] == [
        (str(r), MODEL, VERSION, judge.prompt_hash())]


def test_importing_the_same_file_twice_changes_nothing_more(tmp_path):
    s, r = make(tmp_path, population([("A", "correct", 3), ("B", "partial", 3)]))
    jv.sample(s, r)
    path = graded_csv(r, lambda row: (row["judge_outcome"], ""))
    jv.import_(s, r, path, today=TODAY)
    before = ((r / "judge_grades.jsonl").read_text(), (s / "judge_validations.json").read_text())
    jv.import_(s, r, path, today=TODAY)
    assert ((r / "judge_grades.jsonl").read_text(), (s / "judge_validations.json").read_text()) == before
    assert len(jv.ledger(s)) == 1


def test_grades_import_in_batches_and_the_csv_is_rewritten_with_them(tmp_path):
    s, r = make(tmp_path, population([("A", "correct", 4)]))
    jv.sample(s, r)
    rows = read_csv(r / "judge_review.csv")
    first = rows[0]["key"]
    path = graded_csv(r, lambda row: ("correct", "") if row["key"] == first else ("", ""))
    assert jv.import_(s, r, path, today=TODAY)["graded"] == 1
    jv.sample(s, r)  # the same draw: the CSV now shows the grade
    again = {x["key"]: x for x in read_csv(r / "judge_review.csv")}
    assert again[first]["human_outcome"] == "correct" and again[first]["grader"] == "pat"
    path = graded_csv(r, lambda row: ("correct", ""))
    assert jv.import_(s, r, path, today=TODAY)["graded"] == 4


@pytest.mark.parametrize("edit,problem", [
    (lambda row: row.update(human_outcome="wrong"), "isn't one of correct, partial, confident_error"),
    (lambda row: row.update(human_outcome="correct", human_ratings="supported"), "has 1 verdicts; the question has 2"),
    (lambda row: row.update(human_outcome="correct", human_ratings="yes\nno"), "'yes' isn't one of"),
    (lambda row: row.update(human_ratings="supported\nsupported"), "human_ratings given without a human_outcome"),
    (lambda row: row.update(key="nope|A|opus|1", human_outcome="correct"), "not an answer in this run's judge sample"),
])
def test_a_wrong_row_stops_the_whole_import(tmp_path, edit, problem):
    s, r = make(tmp_path, population([("A", "correct", 2)]))
    jv.sample(s, r)
    rows = read_csv(r / "judge_review.csv")
    rows[1].update(human_outcome="correct")
    edit(rows[0])
    path = tmp_path / "graded.csv"
    write_csv(path, rows)
    with pytest.raises(SystemExit, match=problem):
        jv.import_(s, r, path, today=TODAY)
    assert not (r / "judge_grades.jsonl").exists() and not (s / "judge_validations.json").exists()


def test_numbered_ratings_are_accepted():
    assert jv.parse_ratings("1. supported\n2: missing - no date\n#3 contradicted") == [
        "supported", "missing", "contradicted"]
    assert jv.parse_ratings("supported, missing") == ["supported", "missing"]


def test_a_run_regraded_since_the_sample_must_be_drawn_again(tmp_path):
    s, r = make(tmp_path, population([("A", "correct", 3)]))
    jv.sample(s, r)
    path = graded_csv(r, lambda row: ("correct", ""))
    jv.import_(s, r, path, today=TODAY)
    outcomes = read_jsonl(r / "outcomes.jsonl")
    outcomes[0] = judged(outcomes[0]["question_id"], "A", "partial")
    write_jsonl(r / "outcomes.jsonl", outcomes)
    with pytest.raises(SystemExit, match="regraded since"):
        jv.import_(s, r, path, today=TODAY)
    with pytest.raises(SystemExit, match="--redraw"):
        jv.sample(s, r)
    jv.sample(s, r, redraw=True)
    assert not (r / "judge_grades.jsonl").exists()
    assert len(jv.ledger(s)) == 1  # the old validation stays on record


# --- agreement -------------------------------------------------------------------------------------------------

def test_agreement_weighs_each_stratum_by_its_share_of_the_run():
    # 90 correct answers (people agree with both sampled) and 10 partial (people disagree with both).
    records = population([("A", "correct", 90), ("A", "partial", 10)])
    d = jv.draw(records, size=4, seed=0)
    by_key = {jv.key(o): o for o in records}
    grades = {r["key"]: {"key": r["key"], "human_outcome": "correct", "human_ratings": []} for r in d["rows"]}
    a = jv.agreement(d, grades, by_key, resamples=200)
    assert a["outcome"]["rate"] == pytest.approx(0.9)  # not the sample's 0.5
    assert a["outcome"]["n"] == 4
    assert a["assertions"] == {"rate": None, "ci95": None, "n": 0}
    # Weighted: judge correct 0.9, partial 0.1; human all correct. po 0.9, pe 0.9, so kappa is 0.
    assert a["kappa"] == pytest.approx(0.0)


def test_kappa_matches_a_hand_computed_value():
    pairs = [("correct", "correct", 1)] * 20 + [("correct", "partial", 1)] * 5 + \
            [("partial", "correct", 1)] * 10 + [("partial", "partial", 1)] * 15
    # po = 35/50 = 0.7; pe = 0.5*0.6 + 0.5*0.4 = 0.5; kappa = 0.4
    assert jv.kappa(pairs) == pytest.approx(0.4)
    assert jv.kappa([("correct", "correct", 1)] * 3) is None


def test_self_contradicting_cases_are_reported_apart_from_the_estimate(tmp_path):
    odd = [judged("x1", "A", "correct", reason="The date is missing.")]
    s, r = make(tmp_path, population([("A", "correct", 3)]) + odd)
    jv.sample(s, r, size=1)
    path = graded_csv(r, lambda row: ("partial", "") if row["key"] == jv.key(odd[0]) else ("correct", ""))
    entry = jv.import_(s, r, path, today=TODAY)
    sc = entry["self_contradiction"]
    assert (sc["cases"], sc["graded"], sc["agreement"]) == (1, 1, 0.0)
    assert entry["stratified_graded"] == 1


# --- report ----------------------------------------------------------------------------------------------------

def report(s, r, capsys):
    capsys.readouterr()
    main(["report", "--set", str(s), "--run", str(r), "--resamples", "200"])
    return capsys.readouterr().out, json.loads((r / "report.json").read_text())["judge_validation"]


def test_the_report_warns_when_the_judge_was_never_validated(tmp_path, capsys):
    out, data = report(*make(tmp_path, population([("A", "correct", 3)])), capsys)
    assert "Judge validation against human grades" in out
    assert "- WARNING: the judge has never been validated against human grades" in out
    assert data["validation"] is None and data["warnings"]


def test_the_report_shows_agreement_and_its_interval_after_an_import(tmp_path, capsys):
    s, r = make(tmp_path, population([("A", "correct", 4), ("A", "partial", 4)]))
    jv.sample(s, r)
    jv.import_(s, r, graded_csv(r, lambda row: ("correct", "")), today=TODAY)
    out, data = report(s, r, capsys)
    assert "WARNING" not in out.split("Judge validation against human grades")[1].split("Eval overhead")[0]
    assert data["matches_run"] is True and data["warnings"] == []
    v = data["validation"]
    lines = out.splitlines()
    same = next(l for l in lines if l.startswith("same outcome"))
    lo, hi = v["outcome"]["ci95"]
    assert same.split() == ["same", "outcome", "50.0%", f"[{100 * lo:.1f},{100 * hi:.1f}]", "8"]
    assert any(l.startswith("Cohen's kappa") for l in lines)
    assert f"{MODEL} version {VERSION} (prompt and schema {judge.prompt_hash()})" in out


def test_the_report_warns_when_the_judge_changed_since_the_last_validation(tmp_path, capsys):
    s, r = make(tmp_path, population([("A", "correct", 3)]))
    jv.sample(s, r)
    jv.import_(s, r, graded_csv(r, lambda row: ("correct", "")), today=TODAY)
    # A later validation of another judge model.
    ledger = json.loads((s / "judge_validations.json").read_text())
    ledger["validations"].append({**ledger["validations"][0], "run": "results/other",
                                  "judge_model": "global.other.model-2", "judge_version": "fedcba9876543210"})
    (s / "judge_validations.json").write_text(json.dumps(ledger))
    out, data = report(s, r, capsys)
    assert ("isn't the last one validated (global.other.model-2 version fedcba9876543210; model differs)"
            in out)
    assert data["matches_run"] is True  # its own, earlier validation is still the one shown
    assert data["validation"]["judge_version"] == VERSION


def test_the_report_warns_when_the_run_was_graded_by_an_older_judge_prompt(tmp_path, capsys):
    s, r = make(tmp_path, [judged("q1", "A", "correct", version="0123456789abcdef")])
    out, _ = report(s, r, capsys)
    assert "its prompt or schema has changed since" in out


def test_the_report_says_when_nothing_was_judged(tmp_path, capsys):
    s, r = make(tmp_path, [{"question_id": "s1", "arm": "A", "model": "opus", "trial": 1, "outcome": "correct",
                            "method": "result_set"}],
                questions=[{**question("s1"), "gold": {"kind": "sql"}}])
    out, data = report(s, r, capsys)
    assert "no text answers were judged in this run, so there is no judge to validate" in out
    assert data["warnings"] == []


# --- CLI -------------------------------------------------------------------------------------------------------

def test_the_cli_samples_and_imports(tmp_path, capsys):
    s, r = make(tmp_path, population([("A", "correct", 5), ("B", "confident_error", 5)]))
    main(["judge-sample", "--set", str(s), "--run", str(r), "--size", "4", "--seed", "3"])
    assert "4 drawn from 2 (arm, outcome) strata" in capsys.readouterr().out
    path = graded_csv(r, lambda row: ("correct", ""))
    main(["judge-import", "--set", str(s), "--run", str(r), "--file", str(path), "--grader", "sam"])
    assert "imported 4 grades" in capsys.readouterr().out
    assert json.loads((r / "judge_sample.json").read_text())["seed"] == 3
