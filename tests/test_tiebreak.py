# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The tie-break (#28, Q170): after the second opinion, a third blind reviewer looks at the rows the oracle and the
second reviewer left to the person because they disagreed or one was unsure or low confidence. Code settles a row
when the tie-breaker agrees, with high confidence, with the oracle (its gold stands) or with the second reviewer
(its gold is frozen again on import, overriding the oracle's); the rest stay with the person.

Seams under test: `tiebreak.review_set` with scripted LLMs (no model call), `review.import_(by="tiebreak")`, the
report's disclosure and the CLI. The set and the first two passes are test_second_opinion's.
"""

from __future__ import annotations

import json

import pytest

from context_evals import oracle_review as orc, review, second_opinion as so, tiebreak as tb
from context_evals.cli import main
from context_evals.files import read_jsonl
from context_evals.llm import AgentResult

from conftest import FIXTURE
from test_oracle_review import NEW_GOLD, TODAY, ScriptLLM, by_id, rows_of, setup  # noqa: F401 (fixture)
from test_second_opinion import (ALL_ORDERS, ORACLE_GROUP, SAME_AS_NEW, SENTINEL, Second, edited, first_pass, go,
                                 group_pass, grouped, verified)

OPUS = "claude-opus-5-5"
SENTINEL2 = "SENTINEL-SECOND-REVIEWER-REASON-9031"


class Third(ScriptLLM):
    def __init__(self, *a, models=(OPUS,), **kw):
        super().__init__(*a, **kw)
        self.models = list(models)

    def run_agent(self, request, tools):
        r = super().run_agent(request, tools)
        return AgentResult(**{**r.__dict__, "models_observed": self.models})


def second_script(ids):
    """test_second_opinion's second reviewer, its reasons and rules marked so a leak to the tie-breaker shows."""
    def mark(step):
        return {"output": {**step["output"], "reason": SENTINEL2, "rules": ["R98"]}}

    return Second({ids["A"]: mark(edited(SAME_AS_NEW)), ids["A2"]: mark(edited("SELECT COUNT(*) AS n FROM orders "
                                                                                "WHERE status = 'cancelled'")),
                   ids["B"]: mark(verified()), ids["C"]: mark(edited(ALL_ORDERS)), ids["D"]: mark(verified()),
                   ids["E"]: mark(verified()), ids["F"]: mark(verified("low"))}, cost=0.03)


def third_script(ids, **over):
    """B: verified, siding with the second reviewer (which verified the gold as built) over the oracle's edit.
    C: the oracle's result, so the oracle's gold stands. E: low confidence, so the person decides. F: verified
    with high confidence, with the oracle (both earlier reviewers verified it with low confidence)."""
    return Third({ids["B"]: verified(), ids["C"]: edited(SAME_AS_NEW, "same count"), ids["E"]: verified("low"),
                  ids["F"]: verified(), **over}, cost=0.05)


def passes(out, key, backends, **kw):
    ids = first_pass(out, key, backends, **kw)
    go(out, key, backends, second_script(ids))
    return ids


def tie(out, key, backends, llm, **kw):
    return tb.review_set(out, key, backends.sql, llm, today=TODAY, **{"sample": 0, **kw})


def test_the_tiebreak_is_blind_to_both_reviewers_and_settles_by_rule(setup):
    out, _, backends, key = setup
    ids = passes(out, key, backends)
    second_queue = rows_of(out / orc.HUMAN_FILE)
    first_human = rows_of(out / so.FIRST_HUMAN_FILE)
    llm = third_script(ids)
    s = tie(out, key, backends, llm)

    # Exactly the rows sent to the person for a disagreement, low confidence or unsure: B, C, E, F.
    asked = {r.question.split("\n", 1)[0].removeprefix("Question id: ").split(" ")[0] for r, _ in llm.requests}
    assert asked == {ids[k] for k in ("B", "C", "E", "F")}
    assert all(names == list(orc.TOOLS) for _, names in llm.requests)
    assert {r.system_prompt for r, _ in llm.requests} == {orc.system_prompt(key.knowledge_map, key.physical_names)}
    assert {r.model for r, _ in llm.requests} == {OPUS} and {r.arm for r, _ in llm.requests} == {tb.ARM}
    # Blind to both: no reason, rule or edited gold of either earlier reviewer; the gold as built.
    for request, _ in llm.requests:
        for leak in (SENTINEL, SENTINEL2, "R99", "R98", NEW_GOLD, ALL_ORDERS):
            assert leak not in request.question and leak not in request.system_prompt
    for k in ("B", "C"):
        request = next(r for r, _ in llm.requests if r.question.startswith(f"Question id: {ids[k]} "))
        assert first_human[ids[k]]["original_gold_sql"] in request.question
    # The same prompt the second reviewer saw (line-sorted: DuckDB may re-freeze an unordered GROUP BY in any order).
    lines = lambda text: tuple(sorted(text.splitlines()))
    assert {lines(r.question) for r, _ in llm.requests} <= {
        lines(r.question) for r, _ in _second_requests(out, key, backends, ids)}

    rows = rows_of(out / tb.FILE)
    assert {k: rows[ids[k]]["tiebreak_outcome"] for k in ("B", "C", "E", "F")} == {
        "B": "second", "C": "oracle", "E": "none", "F": "oracle"}
    assert rows[ids["B"]]["agrees_with_second"].startswith("yes") and rows[ids["B"]]["agrees_with_oracle"].startswith("no")
    assert rows[ids["E"]]["tiebreak_reason"] == "low confidence"
    # B settles on the second reviewer's gold: the gold as built, which the import freezes again.
    assert rows[ids["B"]]["gold_sql"] == first_human[ids["B"]]["original_gold_sql"]
    assert rows[ids["C"]]["gold_sql"] == NEW_GOLD
    settled = {ids[k] for k in ("B", "C", "F")}
    assert {i for i, r in rows.items() if r["settled"] == "oracle-tiebreak"} == settled
    assert all(rows[i]["decision"] == "verified" for i in settled) and rows[ids["E"]]["decision"] == ""
    assert s["settled"] == 3 and s["settled_by_outcome"] == {"oracle": 2, "second": 1}
    assert s["model_id"] == OPUS and s["models_observed"] == [OPUS] and not s["model_mismatch"]
    assert s["cost_usd"] == pytest.approx(0.20) and s["same_model_as"] == ["oracle"]
    assert len(read_jsonl(out / tb.LOG_FILE)) == 4

    # The person's queue: the second opinion's, less the settled rows, with the tie-breaker's columns.
    human = rows_of(out / orc.HUMAN_FILE)
    assert set(human) == set(second_queue) - settled
    assert human[ids["E"]]["third_verdict"] == "verified" and human[ids["E"]]["tiebreak_outcome"] == "none"
    assert human[ids["E"]]["second_verdict"] == "verified"  # the second opinion's columns stay
    assert (out / tb.SECOND_HUMAN_FILE).exists()
    assert set(rows_of(out / tb.SECOND_HUMAN_FILE)) == set(second_queue)

    # Importing: oracle-tiebreak; B takes the second reviewer's gold and records the override.
    with pytest.raises(SystemExit, match="--by tiebreak"):
        review.import_(out, out / tb.FILE, backends.sql, today=TODAY, by="agreed")
    done = review.import_(out, out / tb.FILE, backends.sql, today=TODAY, by="tiebreak")
    assert done["verified"] == sorted(settled) and done["edited"] == {ids["B"]: ["gold"]}
    qs = by_id(out)
    assert {qs[i]["verification_status"] for i in settled} == {"oracle-tiebreak"}
    assert qs[ids["B"]]["gold"]["sql"] == first_human[ids["B"]]["original_gold_sql"]
    assert qs[ids["B"]]["owner_review"]["overrode_oracle"] is True
    assert qs[ids["C"]]["owner_review"]["overrode_oracle"] is False and qs[ids["C"]]["gold"]["sql"] == NEW_GOLD
    t = qs[ids["B"]]["owner_review"]["tiebreak"]
    assert (t["outcome"], t["model"], t["confidence"]) == ("second", OPUS, "high")
    assert qs[ids["B"]]["owner_review"]["second_opinion"]["verdict"] == "verified"
    assert qs[ids["B"]]["owner_review"]["oracle"]["verdict"] == "edited"
    assert qs[ids["E"]]["verification_status"] != "oracle-tiebreak"
    # Neither earlier reviewer's file undoes it.
    again = review.import_(out, out / orc.FILE, backends.sql, today=TODAY, by="oracle")
    assert sorted(again["skipped_tiebreak"]) == sorted(settled)
    assert by_id(out)[ids["B"]]["gold"]["sql"] == first_human[ids["B"]]["original_gold_sql"]

    from context_evals.report import _oracle_line, _oracle_review, _verification

    o = _oracle_review(out)
    assert o["tiebreak"] >= 3 and o["tiebreak_models"] == [OPUS] and o["tiebreak_second"] >= 1
    assert f"{o['tiebreak']} settled by a third, blind tie-breaker ({OPUS}, $0.20 tie-break model cost" in \
        _oracle_line(o)
    assert "oracle-tiebreak" in _verification(list(by_id(out).values()))


def _second_requests(out, key, backends, ids):
    """The second reviewer's requests, replayed on a copy of the inputs (it writes nothing the tie-break reads)."""
    import shutil
    import tempfile
    from pathlib import Path

    copy = Path(tempfile.mkdtemp()) / "set"
    shutil.copytree(out, copy)
    shutil.copyfile(copy / tb.SECOND_HUMAN_FILE, copy / orc.HUMAN_FILE)
    llm = second_script(ids)
    go(copy, key, backends, llm, redo=True)
    return llm.requests


def test_a_seeded_sample_of_settled_rows_stays_with_the_person(setup):
    out, _, backends, key = setup
    ids = passes(out, key, backends)
    s = tie(out, key, backends, third_script(ids), sample=1)
    assert len(s["sampled"]) == 1 and s["settled"] == 2
    picked = s["sampled"][0]
    rows, human = rows_of(out / tb.FILE), rows_of(out / orc.HUMAN_FILE)
    assert rows[picked]["decision"] == "" and rows[picked]["settled"] == ""
    assert "tiebreak_sample" in human[picked]["human_reasons"]
    if picked == ids["B"]:  # unsettled, so the person's row shows the oracle's gold, as before
        assert rows[picked]["gold_sql"] == NEW_GOLD
    tie(out, key, backends, third_script(ids), sample=1, redo=True)
    assert tie(out, key, backends, third_script(ids), sample=1)["sampled"] == [picked]  # seeded


def test_rows_out_of_scope_and_a_persons_decision_are_left_alone(setup):
    out, _, backends, key = setup
    ids = passes(out, key, backends)
    queue = rows_of(out / orc.HUMAN_FILE)
    # E also went for a leak check: out of scope. F a person has decided since.
    rows = list(queue.values())
    for r in rows:
        if r["id"] == ids["E"]:
            r["human_reasons"] += "; leak_check"
    orc._write_csv(out / orc.HUMAN_FILE, so.HUMAN_COLUMNS, rows)
    qs = read_jsonl(out / "questions.jsonl")
    for q in qs:
        if q["id"] == ids["F"]:
            q["owner_review"] = {**q["owner_review"], "by": "owner", "decision": "verified"}
    from context_evals.files import write_jsonl

    write_jsonl(out / "questions.jsonl", qs)
    llm = third_script(ids)
    s = tie(out, key, backends, llm)
    asked = {r.question.split("\n", 1)[0].removeprefix("Question id: ").split(" ")[0] for r, _ in llm.requests}
    assert asked == {ids["B"], ids["C"]} and s["skipped_owner_decided"] == [ids["F"]]
    assert ids["F"] not in rows_of(out / orc.HUMAN_FILE) and ids["E"] in rows_of(out / orc.HUMAN_FILE)
    assert tb.in_scope(["reviewers_disagree"]) and tb.in_scope(["low_confidence", "verified_sample"])
    assert not tb.in_scope(["agreed_sample"]) and not tb.in_scope(["unsure", "no_as_built"])
    assert not tb.in_scope(["reviewers_disagree", "paraphrase_gold_changed"])


def test_low_confidence_or_agreeing_with_nobody_stays_with_the_person():
    assert tb.settle("high", True, True) == "oracle"  # with both: the oracle's gold already stands
    assert tb.settle("high", False, True) == "second"
    assert tb.settle("high", False, False) == "none"
    assert tb.settle("low", True, False) == "none" and tb.settle("", True, True) == "none"


def test_a_proposal_reads_back_into_its_columns():
    text = "primary_group: join\ngold_sql: SELECT a\nFROM t\nWHERE x = 'y: z'\nreference_answer: "
    assert tb.proposal_edits(text) == {"primary_group": "join", "gold_sql": "SELECT a\nFROM t\nWHERE x = 'y: z'",
                                       "reference_answer": ""}
    assert tb.proposal_edits("") == {}


def test_a_lost_group_stays_hidden_and_the_second_reviewers_group_can_win(setup):
    out, _, backends, key = setup
    ids = group_pass(out, key, backends)
    go(out, key, backends, Second({ids["G"]: grouped(ORACLE_GROUP), ids["G2"]: grouped("join"),
                                   ids["H"]: grouped("join", "edited", SAME_AS_NEW)}, cost=0.03))
    llm = Third({ids["G2"]: grouped("join")})  # sides with the second reviewer's group
    s = tie(out, key, backends, llm)
    assert len(llm.requests) == 1
    request = llm.requests[0][0]
    assert orc.GROUP_HIDDEN in request.question and "primary_group" in request.output_schema["required"]
    assert ORACLE_GROUP not in request.question and "Primary group: join" not in request.question
    rows = rows_of(out / tb.FILE)
    assert rows[ids["G2"]]["tiebreak_outcome"] == "second" and rows[ids["G2"]]["primary_group"] == "join"
    assert s["settled_by_outcome"] == {"oracle": 0, "second": 1}
    done = review.import_(out, out / tb.FILE, backends.sql, today=TODAY, by="tiebreak")
    assert done["edited"] == {ids["G2"]: ["primary_group"]}
    q = by_id(out)[ids["G2"]]
    assert q["primary_group"] == "join" and q["owner_review"]["overrode_oracle"] is True
    # Once imported, it isn't reviewed again, even with --redo: its gold is now the second reviewer's.
    again = Third({ids["G2"]: grouped(ORACLE_GROUP)})
    s = tie(out, key, backends, again, redo=True)
    assert not again.requests and s["kept_imported"] == [ids["G2"]] and s["settled_by_outcome"]["second"] == 1
    assert rows_of(out / tb.FILE)[ids["G2"]]["settled"] == "oracle-tiebreak"
    assert ids["G2"] not in rows_of(out / orc.HUMAN_FILE)
    assert not review.import_(out, out / tb.FILE, backends.sql, today=TODAY, by="tiebreak")["edited"]


def test_the_budget_stops_and_a_rerun_resumes_with_the_second_reviewers_gold(setup):
    out, _, backends, key = setup
    ids = passes(out, key, backends)
    first = third_script(ids)
    first.cost = 0.4
    s = tie(out, key, backends, first, budget_usd=0.5)
    assert len(first.requests) == 2 and s["not_reviewed"] == 2 and "budget" in s["stopped"]
    second = third_script(ids)
    s = tie(out, key, backends, second, budget_usd=100.0)
    assert len(second.requests) == 2 and s["kept_from_earlier"] == 2 and s["reviewed"] == 4
    rows = rows_of(out / tb.FILE)
    assert rows[ids["B"]]["tiebreak_outcome"] == "second" and rows[ids["B"]]["gold_sql"] != NEW_GOLD
    assert len(read_jsonl(out / tb.LOG_FILE)) == 4


def test_the_model_is_pinned_and_a_mismatch_warns(setup, capsys):
    out, _, backends, key = setup
    ids = passes(out, key, backends)
    capsys.readouterr()
    llm = third_script(ids)
    llm.models = ["claude-haiku-5-5", OPUS]  # the runtime's background model beside the pinned one: no warning
    tie(out, key, backends, llm)
    assert "pinned to" not in capsys.readouterr().err
    llm = third_script(ids)
    llm.models = ["claude-opus-4-8"]
    s = tie(out, key, backends, llm, model="sonnet", redo=True)
    assert {r.model for r, _ in llm.requests} == {"claude-sonnet-5-5"} and s["model_mismatch"] == ["claude-opus-4-8"]
    with pytest.raises(SystemExit, match="aliases"):
        tie(out, key, backends, third_script(ids), model="best")


def test_it_needs_the_second_opinion_first(setup):
    out, _, backends, key = setup
    first_pass(out, key, backends)
    with pytest.raises(SystemExit, match="second-opinion"):
        tie(out, key, backends, Third())


def test_the_cli_dry_run_and_a_replayed_tiebreak(setup, tmp_path, capsys):
    out, _, backends, key = setup
    ids = passes(out, key, backends, strip_as_built=False)  # a recorded gold as built replays exactly
    gen, sqlarg = key.root, f"duckdb:{FIXTURE / 'seed.sql'}"
    main(["oracle-review", "--tiebreak", "--set", str(out), "--generator-out", str(gen), "--sql", sqlarg,
          "--dry-run"])
    assert "4 rows for a tie-break" in capsys.readouterr().out
    assert not (out / tb.FILE).exists()
    recorder = third_script(ids)
    tie(out, key, backends, recorder)
    cassette = tmp_path / "third.jsonl"
    script = {ids["B"]: verified()["output"], ids["C"]: edited(SAME_AS_NEW)["output"]}
    cassette.write_text("".join(json.dumps({
        "request": {"kind": "agent", "model": OPUS, "arm": tb.ARM, "question": r.question},
        "response": {"output": script.get(r.question.split("\n", 1)[0].split(" ")[2],
                                          {"verdict": "verified", "confidence": "low", "reason": "ok", "rules": []}),
                     "cost_usd": 0.05, "models_observed": [OPUS]}}) + "\n" for r, _ in recorder.requests))
    main(["oracle-review", "--tiebreak", "--set", str(out), "--generator-out", str(gen), "--sql", sqlarg,
          "--llm", f"replay:{cassette}", "--redo", "--tiebreak-sample", "0"])
    printed = capsys.readouterr().out
    assert "tie-break on 4 of 4 rows" in printed and "2 settled oracle-tiebreak" in printed
    assert "--by tiebreak" in printed
    summary = json.loads((out / tb.SUMMARY_FILE).read_text())
    assert summary["calls_by_model_observed"] == {OPUS: 4} and summary["settled_by_outcome"] == {"oracle": 1,
                                                                                                 "second": 1}
    main(["review-import", "--set", str(out), "--file", str(out / tb.FILE), "--by", "tiebreak", "--sql", sqlarg])
    assert "decided by tiebreak" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="separate steps"):
        main(["oracle-review", "--tiebreak", "--second-opinion", "--set", str(out), "--generator-out", str(gen),
              "--sql", sqlarg])


def test_the_status_is_documented():
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    assert "oracle-tiebreak" in (root / "GLOSSARY.md").read_text()
    assert "oracle-tiebreak" in (root / "src" / "context_evals" / "runner.py").read_text()
