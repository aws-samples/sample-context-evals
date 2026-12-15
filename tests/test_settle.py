# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Settling the gold review with no person (#28, Q171): rows the three reviewers couldn't settle become `contested`
with their candidate golds; samples keep their automated decisions; the English check drops or keeps paraphrases
and leak flags; and `report` leaves contested questions out of every headline number and scores them as a
sensitivity range.

Seams under test: `settle.settle` on test_tiebreak's passes (scripted LLMs, no model call), `report._sensitivity`
on hand-made records, `report` end to end on the fixture, and the CLI.
"""

from __future__ import annotations

import csv
import json

import pytest

from context_evals import held_out, oracle_review as orc, review, settle as st, tiebreak as tb
from context_evals.cli import main
from context_evals.files import read_jsonl, write_jsonl

from conftest import FIXTURE
from test_oracle_review import TODAY, by_id, rows_of, setup  # noqa: F401 (fixture)
from test_second_opinion import ALL_ORDERS, edited
from test_tiebreak import passes, third_script, tie


def english(out, rows):
    path = out / st.ENGLISH_FILE
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "check", "question", "source_question", "leak_check", "decision",
                                          "notes"])
        w.writeheader()
        w.writerows({"question": "", "source_question": "", "leak_check": "", "notes": "", **r} for r in rows)
    return path


def queue_more(out, extra: dict[str, str]):
    """Add rows to the person's queue, as the second opinion would have for a requeued paraphrase or a leak."""
    rows = list(rows_of(out / orc.HUMAN_FILE).values())
    have = {r["id"] for r in rows}
    current = by_id(out)
    for i, why in extra.items():
        if i in have:
            next(r for r in rows if r["id"] == i)["human_reasons"] += f"; {why}"
        else:
            rows.append({**review._row(current[i], [], "variant" if current[i].get("variant_of") else "main"),
                         "human_reasons": why})
    with (out / orc.HUMAN_FILE).open() as f:
        header = next(csv.reader(f))
    orc._write_csv(out / orc.HUMAN_FILE, header, rows)


def three_passes(out, key, backends, **over):
    """The oracle, the second opinion and a tie-break that leaves E (held out) unresolved: the oracle was unsure,
    the second reviewer verified the gold as built, and the tie-breaker edited it with low confidence."""
    ids = passes(out, key, backends)
    tie(out, key, backends, third_script(ids, **{ids["E"]: edited(ALL_ORDERS, confidence="low"), **over}))
    review.import_(out, out / tb.FILE, backends.sql, today=TODAY, by="tiebreak")
    return ids


def test_unresolved_rows_become_contested_with_their_candidate_golds(setup):
    out, _, backends, key = setup
    ids = three_passes(out, key, backends)
    human = rows_of(out / orc.HUMAN_FILE)
    assert "unsure" in human[ids["E"]]["human_reasons"]
    s = st.settle(out, backends.sql, today=TODAY)

    q = by_id(out)[ids["E"]]
    assert q["verification_status"] == "contested" and q["held_out"]
    cands = q["owner_review"]["candidates"]
    # The second reviewer verified the gold as built; the tie-breaker proposed every order; the oracle, unsure
    # with no proposal, offers none.
    assert [c["reviewers"] for c in cands] == [["second reviewer"], ["tie-breaker"]]
    assert cands[0]["current"] and not cands[1]["current"]
    assert cands[1]["sql"] == ALL_ORDERS and cands[1]["gold"]["result"]["rows"] == [[6]]
    assert q["owner_review"]["no_candidate"] == [{"reviewer": "oracle", "why": "the oracle's verdict is unsure"}]
    assert s["contested"]["questions"] == [ids["E"]] and s["contested"]["held_out"] == 1
    assert s["contested"]["by_primary_group"] == {str(q["primary_group"]): 1}
    # The held-out file changed, and its hash with it.
    build = json.loads((out / "build_config.json").read_text())
    assert build["held_out"]["sha256"] == held_out.sha256_of(out / "held_out.jsonl")
    assert build["owner_review"]["settle"]["decision"] == "Q171"
    # Its variants follow it.
    for v in read_jsonl(out / "variants.jsonl"):
        if v["variant_of"] == ids["E"]:
            assert v["verification_status"] == "contested"
    # Rerunning settles the same way.
    again = st.settle(out, backends.sql, today=TODAY)
    assert again["contested"] == s["contested"] and again["by_fate"] == s["by_fate"]


def test_samples_keep_their_automated_decisions_and_nobody_checked_them(setup):
    out, _, backends, key = setup
    ids = passes(out, key, backends)
    tie(out, key, backends, third_script(ids), sample=3)  # every settled row is sampled: B, C and F
    review.import_(out, out / tb.FILE, backends.sql, today=TODAY, by="tiebreak")
    human = rows_of(out / orc.HUMAN_FILE)
    reasons = {i: r["human_reasons"] for i, r in human.items()}
    agreed = [i for i, w in reasons.items() if "agreed_sample" in w]
    sampled = [i for i, w in reasons.items() if "tiebreak_sample" in w]
    spot = [i for i, w in reasons.items() if "verified_sample" in w]
    assert agreed and sorted(sampled) == sorted(ids[k] for k in ("B", "C", "F")) and spot
    s = st.settle(out, backends.sql, today=TODAY)
    qs = by_id(out)
    assert {qs[i]["verification_status"] for i in agreed} == {"oracle-agreed"}
    assert {qs[i]["verification_status"] for i in sampled} == {"oracle-tiebreak"}
    assert {qs[i]["verification_status"] for i in spot} == {"oracle-verified"}
    assert s["samples_checked_by_a_person"] == 0 and s["person_reviewed_queue"] is False
    assert sorted(s["samples"]["tiebreak"]) == sorted(sampled)
    # A sampled tie-break on the second reviewer's gold takes that gold, frozen again (B's gold as built).
    first_human = rows_of(out / "owner_review_human_oracle.csv")
    b = ids["B"]
    assert s["samples"]["tiebreak_on_second_gold"] == [b]
    assert qs[b]["gold"]["sql"] == first_human[b]["original_gold_sql"]
    assert qs[b]["owner_review"]["overrode_oracle"] is True and qs[b]["owner_review"]["tiebreak"]["outcome"] == "second"
    assert "no person checked it" in qs[b]["owner_review"]["notes"]


def test_a_row_with_no_gold_as_built_keeps_the_oracles_decision(setup):
    from test_second_opinion import first_pass, go, second_script

    out, _, backends, key = setup
    ids = first_pass(out, key, backends)
    (out / orc.HUMAN_FILE).unlink()  # no original_gold_sql anywhere: A, A2, B and C have no gold as built
    go(out, key, backends, second_script(ids))
    tie(out, key, backends, third_script(ids))
    assert "no_as_built" in rows_of(out / orc.HUMAN_FILE)[ids["A"]]["human_reasons"]
    s = st.settle(out, backends.sql, today=TODAY)
    q = by_id(out)[ids["A"]]
    assert q["verification_status"] == "oracle-verified" and q["owner_review"]["settled"] == "oracle-only"
    assert s["fate"][ids["A"]].startswith("oracle-verified (oracle-only")


def _english_setup(out, key, backends):
    """The fixture's two variants (a paraphrase and a typo of D; the check reads the queue's reason, not the
    variant's kind) and two main questions outside the reviewed rows."""
    ids = three_passes(out, key, backends)
    vs = {v["variant_kind"]: v for v in read_jsonl(out / "variants.jsonl") if not v.get("dropped")}
    main_ids = [q["id"] for q in read_jsonl(out / "questions.jsonl") if q["id"] not in ids.values()]
    return ids, vs["paraphrase"]["id"], vs["typo"]["id"], main_ids


def test_the_english_check_keeps_or_drops_paraphrases_and_clears_leaks(setup):
    out, _, backends, key = setup
    ids, para, typo, (fine, unset, *_) = _english_setup(out, key, backends)
    queue_more(out, {para: "paraphrase_gold_changed", typo: "paraphrase_gold_changed", fine: "leak_check",
                     unset: "leak_check"})
    with pytest.raises(SystemExit, match="--english"):
        st.settle(out, backends.sql, today=TODAY)
    path = english(out, [{"id": para, "check": "paraphrase", "decision": "same"},
                         {"id": typo, "check": "paraphrase", "decision": "different"},
                         {"id": fine, "check": "leak", "decision": "ok"}])  # `unset` is missing: blank
    bad = english(out.parent, [{"id": para, "check": "paraphrase", "decision": "leaks"}])
    with pytest.raises(SystemExit, match="isn't one of same, different"):
        st.settle(out, backends.sql, english=bad, today=TODAY)
    s = st.settle(out, backends.sql, english=path, today=TODAY)
    qs = by_id(out)
    assert qs[para]["verification_status"] == "paraphrase-verified"
    assert qs[para]["owner_review"]["english_check"]["decision"] == "same"
    assert "something different" in qs[typo]["dropped"]
    assert "conservative" in qs[unset]["dropped"] and not held_out.active(qs[unset])
    assert held_out.active(qs[fine]) and not qs[fine].get("dropped")
    assert s["english_check"]["blank_dropped"] == [unset] and s["english_check"]["leaks_cleared"] == [fine]
    build = json.loads((out / "build_config.json").read_text())
    assert fine in build["owner_review"]["leak_check"]["cleared"]
    run = {q["id"] for q in held_out.run_questions(out)}  # dropped questions don't run
    assert typo not in run and unset not in run and fine in run and para in run


def test_a_leak_drops_the_question_and_its_variants_and_a_blank_paraphrase_is_dropped(setup):
    out, _, backends, key = setup
    ids, para, typo, _ = _english_setup(out, key, backends)
    source = ids["D"]
    assert by_id(out)[para]["variant_of"] == source
    queue_more(out, {source: "leak_check", para: "paraphrase_gold_changed"})
    path = english(out, [{"id": source, "check": "leak", "decision": "leaks"},
                         {"id": para, "check": "paraphrase", "decision": ""}])
    s = st.settle(out, backends.sql, english=path, today=TODAY)
    qs = by_id(out)
    assert "a person said it leaks" in qs[source]["dropped"]
    assert "conservative" in qs[para]["dropped"] and "was dropped" in qs[typo]["dropped"]
    assert s["english_check"]["blank_dropped"] == [para]
    assert source not in {q["id"] for q in held_out.run_questions(out)}


def test_a_tiebreak_import_no_longer_records_the_oracles_edit_as_the_gold_as_built(setup):
    out, _, backends, key = setup
    ids = passes(out, key, backends)  # the oracle's import's as_built record is stripped, as on the live set
    tie(out, key, backends, third_script(ids))
    review.import_(out, out / tb.FILE, backends.sql, today=TODAY, by="tiebreak")
    assert "as_built" not in by_id(out)[ids["B"]]["owner_review"]
    # One recorded by the earlier import is removed by the settle step.
    qs = read_jsonl(out / "questions.jsonl")
    for q in qs:
        if q["id"] == ids["C"]:  # C keeps the oracle's edit
            q["owner_review"]["as_built"] = {"gold": q["gold"], "expected_behavior": q["expected_behavior"],
                                             "primary_group": q["primary_group"]}
    write_jsonl(out / "questions.jsonl", qs)
    st.settle(out, backends.sql, today=TODAY)
    rec = by_id(out)[ids["C"]]["owner_review"]
    assert "as_built" not in rec and "Q171" in rec["as_built_removed"]


# --- the report ----------------------------------------------------------------------------------------------

def _gold(rows):
    return {"kind": "sql", "sql": "x", "result": {"columns": ["n"], "rows": rows}}


def _records():
    """Headline: floor gets q1 right, catalog q1 and q2. Contested c1: right for floor under the current gold
    ([[1]]), for catalog under the other candidate ([[2]])."""
    questions = {f"q{i}": {"id": f"q{i}", "primary_group": "single-table", "expected_behavior": "answer",
                           "gold": _gold([[i]])} for i in (1, 2, 3)}
    questions["c1"] = {"id": "c1", "primary_group": "join", "expected_behavior": "answer", "gold": _gold([[1]]),
                       "verification_status": "contested",
                       "owner_review": {"candidates": [
                           {"reviewers": ["oracle"], "expected_behavior": "answer", "gold": _gold([[1]]),
                            "current": True},
                           {"reviewers": ["second reviewer", "tie-breaker"], "expected_behavior": "answer",
                            "gold": _gold([[2]]), "current": False}]}}
    right = {"floor": {"q1"}, "catalog": {"q1", "q2"}}
    recs = []
    for arm in ("floor", "catalog"):
        for i in ("q1", "q2", "q3"):
            recs.append({"question_id": i, "arm": arm, "model": "opus", "trial": 0, "cost_usd": 0.01,
                         "answer_status": "answered",
                         "outcome": "correct" if i in right[arm] else "confident_error"})
    contested = [{"question_id": "c1", "arm": "floor", "model": "opus", "trial": 0, "cost_usd": 0.01,
                  "answer_status": "answered", "result": {"columns": ["n"], "rows": [[1]]}, "outcome": "correct"},
                 {"question_id": "c1", "arm": "catalog", "model": "opus", "trial": 0, "cost_usd": 0.01,
                  "answer_status": "answered", "result": {"columns": ["n"], "rows": [[2]]},
                  "outcome": "confident_error"}]
    return questions, recs, contested


def test_contested_questions_are_scored_against_each_candidate_as_a_range():
    from context_evals.report import _cells, _sensitivity

    questions, recs, contested = _records()
    lines, data = _sensitivity(_cells(recs, questions), contested, questions, ["floor", "catalog"], "Sensitivity")
    cells = {c["arm"]: c for c in data["cells"]}
    assert cells["floor"]["accuracy_range"] == [0.25, 0.5] and cells["catalog"]["accuracy_range"] == [0.5, 0.75]
    assert cells["floor"]["headline_accuracy"] == pytest.approx(1 / 3)
    assert cells["floor"]["cost_per_correct_range"] == [pytest.approx(0.02), pytest.approx(0.04)]
    # The same candidate for both arms: catalog - floor is 0 (current gold) to +0.5 (the other), so the headline
    # lead of +33pp can vanish.
    pair = data["pairs"][0]
    assert (pair["arm"], pair["vs"]) == ("catalog", "floor")
    assert pair["delta_range"] == [0.0, 0.5] and pair["holds"] is False and pair["vs_floor"]
    assert data["ranking_holds"]["opus"] == {"ranking": ["catalog", "floor"], "holds": False,
                                             "can_flip": ["catalog vs floor"]}
    assert data["by_primary_group"]["join"] == {"contested": 1, "headline": 0}
    text = "\n".join(lines)
    assert "can change (catalog vs floor can flip)" in text and "catalog can change sides against floor" in text
    assert "25.0% to 50.0%" in text
    # When both arms answer the contested question the same way, the ranking holds whichever gold is right.
    contested[1] = {**contested[1], "result": {"columns": ["n"], "rows": [[1]]}, "outcome": "correct"}
    _, data = _sensitivity(_cells(recs, questions), contested, questions, ["floor", "catalog"], "Sensitivity")
    assert data["ranking_holds"]["opus"]["holds"] and data["pairs"][0]["delta_range"] == [0.25, 0.25]


def test_a_text_candidate_no_judge_saw_bounds_an_answer_and_an_abstention_candidate_grades_by_status():
    from context_evals.report import _run_bounds

    q = {"id": "c"}
    answered = {"answer_status": "answered", "outcome": "confident_error", "result": None}
    text = {"expected_behavior": "answer", "gold": {"kind": "text", "reference_answer": "a", "assertions": ["b"]}}
    assert _run_bounds(text, q, answered) == (0.0, 1.0)
    assert _run_bounds(text, q, {**answered, "answer_status": "cannot_answer"}) == (0.0, 0.0)
    decline = {"expected_behavior": "decline", "gold": None}
    assert _run_bounds(decline, q, {"answer_status": "cannot_answer", "outcome": "x"}) == (1.0, 1.0)
    assert _run_bounds(decline, q, answered) == (0.0, 0.0)
    assert _run_bounds({**text, "current": True}, q, {**answered, "outcome": "correct"}) == (1.0, 1.0)


def test_the_report_leaves_contested_questions_out_of_the_headline(tmp_path, monkeypatch, no_aws, fixture_backends,
                                                                    capsys):
    monkeypatch.chdir(tmp_path)
    eval_set = tmp_path / "evalset"
    main(["build-set", "--log", str(FIXTURE / "query_log.jsonl"), "--out", str(eval_set), *fixture_backends])
    main(["run", "--set", str(eval_set), "--run-id", "r", "--models", "opus", "--trials", "1", "--split-trials", "1",
          *fixture_backends])
    run_dir = tmp_path / "results" / "r"
    main(["grade", "--set", str(eval_set), "--run", str(run_dir), *fixture_backends])
    qs = read_jsonl(eval_set / "questions.jsonl")
    top = next(q for q in qs if q["text"].startswith("Which customer"))  # graded confident_error
    # Contest it: its own gold, and one the floor arm's answer matches.
    answer = next(r for r in read_jsonl(run_dir / "runs.jsonl") if r["question_id"] == top["id"])["result"]
    other = {"kind": "sql", "sql": "SELECT 1", "result": answer}
    for q in qs:
        if q["id"] == top["id"]:
            q["verification_status"] = "contested"
            q["owner_review"] = {"candidates": [
                {"reviewers": ["oracle"], "expected_behavior": "answer", "gold": q["gold"], "current": True},
                {"reviewers": ["tie-breaker"], "expected_behavior": "answer", "gold": other, "current": False}]}
    write_jsonl(eval_set / "questions.jsonl", qs)
    capsys.readouterr()
    main(["report", "--set", str(eval_set), "--run", str(run_dir), *fixture_backends])
    out = capsys.readouterr().out
    data = json.loads((run_dir / "report.json").read_text())
    cell = data["main"]["cells"][0]
    assert cell["questions"] == 2 and cell["unweighted"]["accuracy"] == 1.0  # 2 of 2 without the contested one
    assert data["sensitivity"]["excluded_contested"] == [top["id"]]
    sens = data["sensitivity"]["main"]["cells"][0]
    assert sens["accuracy_range"] == [pytest.approx(2 / 3), 1.0]
    assert "Sensitivity to contested gold: 1 contested questions" in out
    assert "- Contested gold: 1 questions" in out


def test_the_cli_and_the_documented_terms(setup, capsys):
    out, _, backends, key = setup
    three_passes(out, key, backends)
    main(["review-settle", "--set", str(out), "--sql", f"duckdb:{FIXTURE / 'seed.sql'}"])
    printed = capsys.readouterr().out
    assert "with no person (Q171)" in printed and "1 contested questions" in printed
    assert (out / st.SUMMARY_FILE).exists()
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    glossary = (root / "GLOSSARY.md").read_text()
    assert "`contested`" in glossary and "Sensitivity range" in glossary and "paraphrase-verified" in glossary
    assert "Q171" in (root / "AGENTS.md").read_text()


def test_a_paraphrase_requeued_after_the_queue_was_written_still_gets_its_english_check(setup):
    """Found live: the tie-break import requeued a paraphrase (paraphrase_gold_changed) after the person's queue
    was written, so it wasn't in the queue and settle left it needs-owner-review."""
    out, _, backends, key = setup
    ids, para, _, _ = _english_setup(out, key, backends)
    vs = read_jsonl(out / "variants.jsonl")
    for v in vs:
        if v["id"] == para:
            v.pop("status", None)
            v["verification_status"] = "needs-owner-review"
            v["owner_review"] = {"queued": True, "reasons": ["paraphrase_gold_changed"]}
    write_jsonl(out / "variants.jsonl", vs)
    assert para not in rows_of(out / orc.HUMAN_FILE)
    with pytest.raises(SystemExit, match="--english"):
        st.settle(out, backends.sql, today=TODAY)
    s = st.settle(out, backends.sql, english=english(out, [{"id": para, "check": "paraphrase", "decision": "same"}]),
                  today=TODAY)
    assert by_id(out)[para]["verification_status"] == "paraphrase-verified"
    assert f"{para}:paraphrase" in s["english_check"]["decisions"]
