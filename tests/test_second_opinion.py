# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The second opinion (#28, Q163): after the oracle's review is imported, an independent reviewer, blind to the
oracle's verdict and shown the gold as built, reviews the rows the oracle edited, was unsure about or rated low
confidence; code decides agreement; agreed rows are settled `oracle-agreed` and the person's queue shrinks.

Seams under test: `second_opinion.review_set` with scripted LLMs (no model call), `review.import_(by="agreed")`,
`second_opinion.agreement`, the report's disclosure and the CLI. The set is test_oracle_review's.
"""

from __future__ import annotations

import csv
import json

import pytest

from context_evals import oracle_review as orc, review, second_opinion as so
from context_evals.cli import main
from context_evals.files import read_jsonl, write_jsonl
from context_evals.llm import AgentResult

from conftest import FIXTURE
from test_oracle_review import NEW_GOLD, TODAY, ScriptLLM, by_id, rows_of, setup  # noqa: F401 (fixture)

SONNET = "global.anthropic.claude-sonnet-5-5"
SENTINEL = "SENTINEL-FIRST-ORACLE-REASON-4417"
SAME_AS_NEW = "SELECT COUNT(*) AS pending_orders FROM orders WHERE status = 'pending'"  # NEW_GOLD's result
CANCELLED = "SELECT COUNT(*) AS n FROM orders WHERE status = 'cancelled'"
ALL_ORDERS = "SELECT COUNT(*) AS n FROM orders"


class Second(ScriptLLM):
    """ScriptLLM that also reports the model that answered, as the Agent SDK does."""

    def __init__(self, *a, models=(SONNET,), **kw):
        super().__init__(*a, **kw)
        self.models = list(models)

    def run_agent(self, request, tools):
        r = super().run_agent(request, tools)
        return AgentResult(**{**r.__dict__, "models_observed": self.models})


def edited(sql, reason=SENTINEL, confidence="high"):
    return {"output": {"verdict": "edited", "confidence": confidence, "reason": reason, "rules": ["R99"],
                       "gold_sql": sql}}


def verified(confidence="high"):
    return {"output": {"verdict": "verified", "confidence": confidence, "reason": SENTINEL, "rules": []}}


def sql_ids(out):
    rows = rows_of(out / review.FILE)
    main_ = [i for i, r in rows.items() if r["set"] == "main" and r["gold_sql"]]
    held = [i for i, r in rows.items() if r["set"] == "held_out" and r["gold_sql"]]
    return main_, held


def first_pass(out, key, backends, *, strip_as_built=True):
    """The oracle's review and its import. With strip_as_built, the import's as_built record is removed, as on a
    set imported before Q163 (the live tallgrass-v1), so the gold as built comes from original_gold_sql."""
    m, h = sql_ids(out)
    ids = {"A": m[0], "A2": m[1], "B": m[2], "C": m[3], "D": m[4], "E": h[0], "F": m[5]}
    first = ScriptLLM({
        ids["A"]: edited(NEW_GOLD), ids["A2"]: edited(CANCELLED), ids["B"]: edited(NEW_GOLD),
        ids["C"]: edited(NEW_GOLD), ids["D"]: verified("low"), ids["F"]: verified("low"),
        ids["E"]: {"output": {"verdict": "unsure", "confidence": "low", "reason": SENTINEL, "rules": []}}})
    orc.review_set(out, key, backends.sql, first, model="opus", today=TODAY)
    review.import_(out, out / orc.FILE, backends.sql, today=TODAY, by="oracle")
    if strip_as_built:
        qs = read_jsonl(out / "questions.jsonl")
        for q in qs:
            (q.get("owner_review") or {}).pop("as_built", None)
        write_jsonl(out / "questions.jsonl", qs)
    return ids


def second_script(ids):
    return Second({ids["A"]: edited(SAME_AS_NEW, "same count"), ids["A2"]: edited(CANCELLED, "cancelled only"),
                   ids["B"]: verified(), ids["C"]: edited(ALL_ORDERS, "every order"), ids["D"]: verified(),
                   ids["E"]: verified(), ids["F"]: verified("low")}, cost=0.03)


def go(out, key, backends, llm, **kw):
    return so.review_set(out, key, backends.sql, llm, today=TODAY, **{"agreed_sample": 1, "spot_check": 2, **kw})


def test_the_second_opinion_is_blind_compares_in_code_and_trims_the_persons_queue(setup):
    out, _, backends, key = setup
    ids = first_pass(out, key, backends)
    first_human = rows_of(out / orc.HUMAN_FILE)
    llm = second_script(ids)
    s = go(out, key, backends, llm)

    # It reviewed exactly the edited, unsure and low-confidence rows, with the oracle's tools and system prompt.
    asked = {r.question.split("\n", 1)[0].removeprefix("Question id: ").split(" ")[0] for r, _ in llm.requests}
    assert asked == set(ids.values())
    assert all(names == list(orc.TOOLS) for _, names in llm.requests)
    assert {r.system_prompt for r, _ in llm.requests} == {orc.system_prompt(key.knowledge_map, key.physical_names)}
    assert {r.model for r, _ in llm.requests} == {SONNET} and {r.arm for r, _ in llm.requests} == {so.ARM}
    # Blind: none of the oracle's reason, rules or edited gold reaches it; it sees the gold as built.
    for request, _ in llm.requests:
        assert SENTINEL not in request.question and "R99" not in request.question
        assert NEW_GOLD not in request.question and CANCELLED not in request.question
    for k in ("A", "B", "C"):
        request = next(r for r, _ in llm.requests if r.question.startswith(f"Question id: {ids[k]} "))
        assert first_human[ids[k]]["original_gold_sql"] in request.question

    rows = rows_of(out / so.FILE)
    assert set(rows) == set(ids.values())
    assert {k: rows[i]["agreement"] for k, i in ids.items()} == {
        "A": "agree", "A2": "agree", "B": "disagree", "C": "disagree", "D": "agree", "E": "disagree",
        "F": "agree"}
    assert rows[ids["A"]]["agreement_reason"] == "both edits give the same frozen result set"
    assert {rows[i]["as_built"] for k, i in ids.items() if k in ("A", "A2", "B", "C")} == {"original_gold_sql"}
    assert rows[ids["D"]]["as_built"] == rows[ids["F"]]["as_built"] == "unchanged"
    assert rows[ids["C"]]["second_gold_result"].splitlines() == ["n", "6"]
    assert rows[ids["A"]]["oracle_reason"] == SENTINEL and rows[ids["A"]]["first_model"] == "opus"

    # The person's queue: every disagreement, the second reviewer's low confidence, anything unsure, one agreed
    # sample, two spot checks. The oracle's low-confidence D, which the second reviewer verified with high
    # confidence, is settled like the agreed edits (Q164); F, verified with low confidence by both, isn't.
    human = rows_of(out / orc.HUMAN_FILE)
    reasons = {i: r["human_reasons"] for i, r in human.items()}
    for k in ("B", "C", "E"):
        assert "reviewers_disagree" in reasons[ids[k]]
    assert "low_confidence" in reasons[ids["F"]] and "unsure" in reasons[ids["E"]]
    agreed = {ids[k]: k for k in ("A", "A2", "D")}
    assert len(s["agreed_sampled"]) == 1 and set(s["agreed_sampled"]) <= set(agreed)
    sampled = s["agreed_sampled"][0]
    assert "agreed_sample" in reasons[sampled] and not set(agreed) - {sampled} & set(human)
    assert sum("verified_sample" in r for r in reasons.values()) == 2
    assert len(human) == 7  # of 11 rows (on a set this small the two spot checks outnumber the oracle's 10%)
    assert human[ids["C"]]["second_verdict"] == "edited" and human[ids["C"]]["oracle_verdict"] == "edited"
    assert human[ids["B"]]["original_gold_sql"] == first_human[ids["B"]]["original_gold_sql"]
    assert (out / so.FIRST_HUMAN_FILE).exists()  # the first oracle's queue is kept

    settled = set(agreed) - {sampled}
    assert all(rows[i]["settled"] == "oracle-agreed" and rows[i]["decision"] == "verified" for i in settled)
    assert all(r["decision"] == "" for i, r in rows.items() if i not in settled)
    assert s["settled_oracle_agreed"] == 2 and s["model_id"] == SONNET and s["models_observed"] == [SONNET]
    assert sum(s["settled_by_first_verdict"].values()) == 2
    assert s["calls_by_model_observed"] == {SONNET: 7} and not s["model_mismatch"]
    assert s["first_model"] == "opus" and s["first_model_id"] == "claude-opus-5-5"
    assert s["cost_usd"] == pytest.approx(0.21)
    assert s["agreement"]["by_first_verdict"]["edited/high"] == {"compared": 4, "agreed": 2, "rate": 0.5}
    assert s["agreement"]["by_first_verdict"]["verified/low"]["agreed"] == 2
    assert s["human_queue"]["rows"] == 7
    assert len(read_jsonl(out / so.LOG_FILE)) == 7
    # Seeded: the same seed draws the same samples.
    go(out, key, backends, second_script(ids), redo=True)
    assert set(rows_of(out / orc.HUMAN_FILE)) == set(human)

    # Importing: the settled row becomes oracle-agreed with both reviewers recorded; nothing else changes.
    with pytest.raises(SystemExit, match="--by agreed"):
        review.import_(out, out / so.FILE, backends.sql, today=TODAY)
    done = review.import_(out, out / so.FILE, backends.sql, today=TODAY, by="agreed")
    assert done["verified"] == sorted(settled) and not done["edited"]
    for i in settled:
        q = by_id(out)[i]
        assert q["verification_status"] == "oracle-agreed"
        assert q["owner_review"]["second_opinion"]["model"] == SONNET
        assert q["owner_review"]["second_opinion"]["first_model"] == "opus"
        assert q["owner_review"]["oracle"]["verdict"] == ("verified" if agreed[i] == "D" else "edited")
        assert q["owner_review"]["by"] == "agreed"
    assert by_id(out)[ids["B"]]["verification_status"] == "oracle-verified"
    # The oracle's file again doesn't undo the agreement.
    again = review.import_(out, out / orc.FILE, backends.sql, today=TODAY, by="oracle")
    assert sorted(again["skipped_agreed"]) == sorted(settled)
    assert {by_id(out)[i]["verification_status"] for i in settled} == {"oracle-agreed"}

    # The person's import: their answer wins, recorded against the oracle's.
    path = out / "human_done.csv"
    hrows = list(rows_of(out / orc.HUMAN_FILE).values())
    for r in hrows:
        r.update(decision="verified", reviewer="owner-1")
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=so.HUMAN_COLUMNS)
        w.writeheader()
        w.writerows(hrows)
    review.import_(out, path, backends.sql, today=TODAY)
    assert {by_id(out)[r["id"]]["verification_status"] for r in hrows} == {"owner-verified"}

    from context_evals.report import _oracle_line, _oracle_review, _verification

    o = _oracle_review(out)
    # The two settled questions, plus any typo variant of them, which inherits its source's status.
    typos = [v for v in read_jsonl(out / "variants.jsonl") if v["variant_of"] in settled
             and v["variant_kind"] == "typo" and not v.get("dropped")]
    assert o["agreed"] == 2 + len(typos) and o["second_models"] == [SONNET]
    assert (f"{o['agreed']} golds settled by agreement of two independent reviewers (opus = claude-opus-5-5, "
            + SONNET) in _oracle_line(o)
    assert "oracle-agreed" in _verification(list(by_id(out).values()))


def test_an_import_now_records_the_gold_as_built(setup):
    out, _, backends, key = setup
    ids = first_pass(out, key, backends, strip_as_built=False)
    q = by_id(out)[ids["A"]]
    assert q["gold"]["sql"] == NEW_GOLD and q["owner_review"]["as_built"]["gold"]["sql"] != NEW_GOLD
    go(out, key, backends, second_script(ids))
    rows = rows_of(out / so.FILE)
    assert rows[ids["A"]]["as_built"] == "recorded" and rows[ids["A"]]["agreement"] == "agree"
    assert rows[ids["A"]]["as_built_gold_sql"] == q["owner_review"]["as_built"]["gold"]["sql"]


def test_a_gold_as_built_that_cant_be_found_goes_to_the_person(setup):
    out, _, backends, key = setup
    ids = first_pass(out, key, backends)
    (out / orc.HUMAN_FILE).unlink()  # no original_gold_sql anywhere
    llm = second_script(ids)
    s = go(out, key, backends, llm)
    assert ids["A"] in s["no_as_built"] and "original_gold_sql" in s["no_as_built"][ids["A"]]
    assert ids["A"] not in {r.question.split("\n", 1)[0].split(" ")[2] for r, _ in llm.requests}
    assert "no_as_built" in rows_of(out / orc.HUMAN_FILE)[ids["A"]]["human_reasons"]
    assert rows_of(out / so.FILE)[ids["D"]]["agreement"] == "agree"  # an unchanged gold needs no record


def test_it_needs_the_oracles_import_and_the_budget_stops_and_resumes(setup):
    out, _, backends, key = setup
    m, h = sql_ids(out)
    orc.review_set(out, key, backends.sql, ScriptLLM({m[0]: edited(NEW_GOLD)}), today=TODAY)
    with pytest.raises(SystemExit, match="--by oracle first"):
        go(out, key, backends, Second())
    (out / orc.FILE).unlink()
    ids = first_pass(out, key, backends)
    first = Second(cost=0.4)
    s = go(out, key, backends, first, budget_usd=1.0)
    assert len(first.requests) == 3 and s["not_reviewed"] == 4 and "budget" in s["stopped"]
    assert sum("second_not_reviewed" in r["human_reasons"] for r in rows_of(out / orc.HUMAN_FILE).values()) == 4
    second = second_script(ids)
    s = go(out, key, backends, second, budget_usd=100.0)
    assert len(second.requests) == 4 and s["kept_from_earlier"] == 3 and s["reviewed"] == 7
    assert len(read_jsonl(out / so.LOG_FILE)) == 7


def test_agreement_is_computed_by_rule():
    sql = lambda rows, cols=("n",): {"kind": "sql", "sql": "x", "result": {"columns": list(cols), "rows": rows}}
    text = {"kind": "text", "reference_answer": "a", "assertions": ["b"]}
    q = {"expected_behavior": "answer", "primary_group": "join", "gold": sql([[1], [2]])}
    row = {"expected_behavior": "answer", "primary_group": "join"}
    assert so.agreement("verified", q, "verified", row, q["gold"])[0]
    assert so.agreement("edited", q, "edited", row, sql([[2], [1]], ("m",)))[0]  # row order, column names
    assert not so.agreement("edited", q, "edited", row, sql([[1]]))[0]
    assert not so.agreement("edited", q, "edited", {**row, "primary_group": "single-table"}, q["gold"])[0]
    assert not so.agreement("edited", q, "verified", row, q["gold"])[0]
    assert not so.agreement("rejected", q, "rejected", row, None)[0]
    assert not so.agreement("unsure", q, "unsure", row, None)[0]
    tq = {**q, "gold": text}
    assert so.agreement("verified", tq, "verified", row, text)[0]
    assert so.agreement("edited", tq, "edited", row, text) == (False, "a text gold agrees only when both verified it")
    neg = {**q, "expected_behavior": "decline"}
    assert not so.agreement("edited", neg, "edited", {**row, "expected_behavior": "decline"}, None)[0]


def test_the_cli_dry_run_and_a_replayed_second_opinion(setup, tmp_path, capsys):
    out, _, backends, key = setup
    # The recorded gold as built, so the prompts replay exactly: DuckDB returns an unordered GROUP BY in any
    # order, so a gold frozen again from original_gold_sql can print its rows in another order.
    ids = first_pass(out, key, backends, strip_as_built=False)
    gen, sqlarg = key.root, f"duckdb:{FIXTURE / 'seed.sql'}"
    main(["oracle-review", "--second-opinion", "--set", str(out), "--generator-out", str(gen), "--sql", sqlarg,
          "--dry-run"])
    printed = capsys.readouterr().out
    assert "7 rows for a second opinion" in printed and "recorded 4" in printed
    assert not (out / so.FILE).exists()
    # Record the prompts once, then replay them through the CLI as a live run would go.
    recorder = second_script(ids)
    go(out, key, backends, recorder)
    cassette = tmp_path / "second.jsonl"
    cassette.write_text("".join(json.dumps({
        "request": {"kind": "agent", "model": SONNET, "arm": so.ARM, "question": r.question},
        "response": {"output": {"verdict": "verified", "confidence": "high", "reason": "ok", "rules": []},
                     "cost_usd": 0.02, "models_observed": [SONNET]}}) + "\n" for r, _ in recorder.requests))
    main(["oracle-review", "--second-opinion", "--set", str(out), "--generator-out", str(gen), "--sql", sqlarg,
          "--llm", f"replay:{cassette}", "--redo"])
    printed = capsys.readouterr().out
    assert "second opinion on 7 of 7 rows" in printed and "--by agreed" in printed
    summary = json.loads((out / so.SUMMARY_FILE).read_text())
    assert summary["calls_by_model_observed"] == {SONNET: 7} and summary["cost_usd"] == pytest.approx(0.14)
    main(["review-import", "--set", str(out), "--file", str(out / so.FILE), "--by", "agreed", "--sql", sqlarg])
    assert "decided by agreed" in capsys.readouterr().out


def test_the_model_is_pinned_and_a_mismatch_warns(setup, capsys):
    out, _, backends, key = setup
    ids = first_pass(out, key, backends)
    assert json.loads((out / orc.SUMMARY_FILE).read_text())["model_id"] == "claude-opus-5-5"
    llm = second_script(ids)
    llm.models = ["claude-sonnet-4-5-20250929"]
    s = go(out, key, backends, llm, model="sonnet")
    assert {r.model for r, _ in llm.requests} == {"claude-sonnet-5-5"} and s["model_id"] == "claude-sonnet-5-5"
    assert s["model_mismatch"] == ["claude-sonnet-4-5-20250929"]
    assert "pinned to claude-sonnet-5-5" in capsys.readouterr().err
    go(out, key, backends, second_script(ids), model="opus", redo=True)
    assert "the oracle's model" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="aliases"):
        go(out, key, backends, second_script(ids), model="best")


# --- Q169: rows whose group as built is lost --------------------------------------------------------------------

ORACLE_GROUP = "sql-plus-documents"  # the oracle's group: appears nowhere in the fixture, so it can't leak unseen


def regrouped(group, sql=None, confidence="high"):
    out = {"verdict": "edited", "confidence": confidence, "reason": SENTINEL, "rules": [], "primary_group": group}
    return {"output": {**out, **({"gold_sql": sql} if sql else {})}}


def grouped(group, verdict="verified", sql=None, confidence="high"):
    out = {"verdict": verdict, "confidence": confidence, "reason": "chose a group", "rules": [],
           "primary_group": group}
    return {"output": {**out, **({"gold_sql": sql} if sql else {})}}


def group_pass(out, key, backends):
    """The oracle changes only the group of G and G2, the gold and group of H, and the expected behavior of X;
    its import's as_built record is then removed, as on the live set."""
    m, h = sql_ids(out)
    ids = {"G": m[0], "G2": m[1], "H": m[2], "X": m[3]}
    first = ScriptLLM({ids["G"]: regrouped(ORACLE_GROUP), ids["G2"]: regrouped(ORACLE_GROUP),
                       ids["H"]: regrouped("join", NEW_GOLD),
                       ids["X"]: {"output": {"verdict": "edited", "confidence": "high", "reason": SENTINEL,
                                             "rules": [], "expected_behavior": "clarify"}}})
    orc.review_set(out, key, backends.sql, first, model="opus", today=TODAY)
    review.import_(out, out / orc.FILE, backends.sql, today=TODAY, by="oracle")
    qs = read_jsonl(out / "questions.jsonl")
    for q in qs:
        (q.get("owner_review") or {}).pop("as_built", None)
    write_jsonl(out / "questions.jsonl", qs)
    return ids


def test_a_lost_group_is_hidden_and_the_second_reviewer_must_choose_one(setup, tmp_path, capsys):
    out, _, backends, key = setup
    ids = group_pass(out, key, backends)
    current = by_id(out)
    assert current[ids["G"]]["owner_review"]["changed"] == ["primary_group"]
    assert set(current[ids["H"]]["owner_review"]["changed"]) == {"gold", "primary_group"}
    gen, sqlarg = key.root, f"duckdb:{FIXTURE / 'seed.sql'}"
    main(["oracle-review", "--second-opinion", "--set", str(out), "--generator-out", str(gen), "--sql", sqlarg,
          "--dry-run"])
    printed = capsys.readouterr().out
    assert "group_hidden 3" in printed and "unknown 1" in printed

    llm = Second({ids["G"]: grouped(ORACLE_GROUP),               # agrees: gold as built, the oracle's group
                  ids["G2"]: grouped("join"),                    # the same gold, another group
                  ids["H"]: grouped("join", "edited", SAME_AS_NEW)}, cost=0.03)  # the same edit and group
    s = go(out, key, backends, llm)
    rows = rows_of(out / so.FILE)
    assert {k: rows[ids[k]]["as_built"] for k in ("G", "G2", "H")} == dict.fromkeys(("G", "G2", "H"), "group_hidden")
    assert rows[ids["X"]]["second_verdict"] == "no_as_built"  # its expected behavior changed
    assert {k: rows[ids[k]]["agreement"] for k in ("G", "G2", "H")} == {"G": "agree", "G2": "disagree",
                                                                       "H": "agree"}
    assert rows[ids["G"]]["second_verdict"] == "verified"  # naming a group while verifying the gold isn't an edit
    assert rows[ids["G2"]]["agreement_reason"].startswith("different primary_group")
    assert rows[ids["H"]]["second_verdict"] == "edited" and rows[ids["H"]]["second_primary_group"] == "join"
    assert s["group_hidden"] == {"rows": 3, "compared": 3, "agreed": 2} and s["as_built"]["group_hidden"] == 3

    # Blind to the group: no group line with a value, none of the oracle's groups, and the group is required.
    for request, _ in llm.requests:
        qid = request.question.split("\n", 1)[0].split(" ")[2]
        assert orc.GROUP_HIDDEN in request.question
        assert "Primary group: None" not in request.question and ORACLE_GROUP not in request.question
        assert "Primary group: join" not in request.question
        assert SENTINEL not in request.question and NEW_GOLD not in request.question
        assert "primary_group" in request.output_schema["required"], qid
    human = rows_of(out / orc.HUMAN_FILE)
    assert "reviewers_disagree" in human[ids["G2"]]["human_reasons"]
    assert human[ids["G2"]]["second_primary_group"] == "join" and human[ids["G2"]]["primary_group"] == ORACLE_GROUP
    assert "no_as_built" in human[ids["X"]]["human_reasons"]


def test_a_hidden_group_left_unnamed_is_unsure_and_goes_to_the_person(setup):
    out, _, backends, key = setup
    ids = group_pass(out, key, backends)
    llm = Second({ids["G"]: {"output": {"verdict": "verified", "confidence": "high", "reason": "ok", "rules": []}},
                  ids["G2"]: grouped("not-a-group")})
    go(out, key, backends, llm)
    rows = rows_of(out / so.FILE)
    for k in ("G", "G2"):
        assert rows[ids[k]]["second_verdict"] == "unsure" and rows[ids[k]]["agreement"] == "disagree"
        assert "no primary group chosen" in rows[ids[k]]["second_reason"]
    assert "unsure" in rows_of(out / orc.HUMAN_FILE)[ids["G"]]["human_reasons"]


def test_group_hidden_agreement_is_computed_by_rule():
    sql = lambda rows: {"kind": "sql", "sql": "x", "result": {"columns": ["n"], "rows": rows}}
    first = {"expected_behavior": "answer", "primary_group": "join", "gold": sql([[1]])}
    row = {"expected_behavior": "answer"}
    assert so.agreement_group_hidden(first, "verified", row, sql([[1]]), "join")[0]
    assert so.agreement_group_hidden(first, "edited", row, sql([[1]]), "join")[0]
    assert not so.agreement_group_hidden(first, "verified", row, sql([[1]]), "single-table")[0]
    assert not so.agreement_group_hidden(first, "verified", row, sql([[2]]), "join")[0]
    assert not so.agreement_group_hidden(first, "verified", {"expected_behavior": "clarify"}, sql([[1]]), "join")[0]
    assert not so.agreement_group_hidden(first, "rejected", row, None, "join")[0]
    assert not so.agreement_group_hidden(first, "unsure", row, None, "join")[0]


def test_the_status_vocabulary_is_documented():
    from pathlib import Path

    glossary = (Path(__file__).resolve().parent.parent / "GLOSSARY.md").read_text()
    assert "oracle-agreed" in glossary


def test_a_paraphrase_requeued_by_the_oracles_import_goes_to_the_person_not_a_missing_import(setup):
    """A paraphrase whose source's gold the oracle's import edited is back in the queue with no decision
    (`paraphrase_gold_changed`): the second opinion runs anyway and sends it to the person with its current row."""
    out, _, backends, key = setup
    ids = first_pass(out, key, backends)
    first = rows_of(out / orc.FILE)
    pick = next(i for i, r in first.items() if i not in ids.values() and r["decision"])
    for name in ("questions.jsonl", "held_out.jsonl", "variants.jsonl"):
        if not (out / name).exists():
            continue
        qs = read_jsonl(out / name)
        for q in qs:
            if q["id"] == pick:
                q.pop("status", None)
                q["owner_review"] = {"queued": True, "reasons": ["round_trip", so.REQUEUED]}
        write_jsonl(out / name, qs)
    llm = second_script(ids)
    go(out, key, backends, llm)
    asked = {r.question.split("\n", 1)[0].removeprefix("Question id: ").split(" ")[0] for r, _ in llm.requests}
    assert pick not in asked
    human = rows_of(out / orc.HUMAN_FILE)
    assert so.REQUEUED in human[pick]["human_reasons"] and human[pick]["oracle_decision"] == ""
