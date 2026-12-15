# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The oracle review (#28, Q157): on the synthetic benchmark an isolated oracle agent with the generator's answer
key reviews the owner-review queue, a person reviews a sample and everything it disputed, and both decisions
import through review-import, the person's winning.

Seams under test: `oracle_review.review_set` with a scripted LLM (no model call), `review.import_(by=...)`, the
report's disclosure and the CLI. The set is test_held_out's (placeholder tables, held-out questions and variants),
every question queued; the generator output holds the real knowledge map and physical names, and the fixture
documents and catalog.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from context_evals import oracle_review as orc, review
from context_evals.cli import main
from context_evals.files import read_jsonl, write_jsonl
from context_evals.llm import AgentResult, ToolError
from context_evals.synthetic import knowledge, naming

from conftest import FIXTURE, KNOWLEDGE
from test_held_out import build

TODAY = dt.date(2026, 12, 14)
NEW_GOLD = "SELECT COUNT(*) AS n FROM orders WHERE status = 'pending'"
SENTINEL = "SENTINEL-ARM-ANSWER-7731"


def generator_out(tmp_path: Path) -> Path:
    g = tmp_path / "gen"
    (g / "hidden").mkdir(parents=True)
    (g / "hidden" / "knowledge_map.json").write_text(json.dumps(knowledge.knowledge_map()))
    (g / "hidden" / "physical_names.json").write_text(json.dumps(naming.names()))
    shutil.copytree(KNOWLEDGE / "documents", g / "documents")
    shutil.copy(KNOWLEDGE / "catalog.json", g / "catalog.json")
    return g


class ScriptLLM:
    """Answers each row from a script keyed by question id: tool calls to make, then the output. Rows not in the
    script are verified with high confidence. Records every request and every tool result."""

    def __init__(self, script: dict | None = None, cost: float = 0.05, default: dict | None = None):
        self.script, self.cost = script or {}, cost
        self.default = default or {"verdict": "verified", "confidence": "high", "reason": "matches the rules",
                                   "rules": []}
        self.requests: list = []
        self.results: list = []

    def run_agent(self, request, tools):
        self.requests.append((request, [t.name for t in tools]))
        qid = request.question.split("\n", 1)[0].removeprefix("Question id: ").split(" ")[0]
        step = self.script.get(qid, {})
        by_name = {t.name: t for t in tools}
        for name, args in step.get("calls", []):
            try:
                self.results.append(json.dumps(by_name[name].handler(args), default=str))
            except ToolError as e:
                self.results.append(f"error: {e}")
        return AgentResult(output=step.get("output", self.default), cost_usd=self.cost, num_turns=3, model_turns=2)

    def complete(self, **kw):  # the oracle never makes a one-shot completion
        raise AssertionError("unexpected completion")


@pytest.fixture
def setup(tmp_path, no_aws):
    out, qs, backends = build(tmp_path, review_fraction=1.0)
    return out, qs, backends, orc.AnswerKey(generator_out(tmp_path))


def rows_of(path: Path) -> dict[str, dict]:
    with path.open(newline="") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def by_id(out: Path) -> dict[str, dict]:
    return {q["id"]: q for q in [*read_jsonl(out / "questions.jsonl"), *read_jsonl(out / "held_out.jsonl"),
                                 *read_jsonl(out / "variants.jsonl")]}


def go(out, key, backends, llm, **kw):
    return orc.review_set(out, key, backends.sql, llm, today=TODAY, **kw)


def queued_ids(out):
    return list(rows_of(out / review.FILE))


def sql_question(out, where="main"):
    """A queued SQL question that answers, from the main set or the held-out set."""
    rows = rows_of(out / review.FILE)
    return next(i for i, r in rows.items()
                if r["set"] == where and r["gold_sql"] and r["expected_behavior"] == "answer")


def test_the_oracle_writes_its_verdicts_log_summary_and_the_persons_queue(setup):
    out, qs, backends, key = setup
    # A question whose text states a rule's mechanics (R5's branch 900): the leak check queues it for the person.
    leaky = qs[-1]["id"]
    main_qs = read_jsonl(out / "questions.jsonl")
    for q in main_qs:
        if q["id"] == leaky:
            q["text"] = "How many orders are there, excluding branch 900?"
    write_jsonl(out / "questions.jsonl", main_qs)
    ids = queued_ids(out)
    edited, rejected = sql_question(out), sql_question(out, "held_out")
    low = next(i for i in ids if i not in (edited, rejected) and not i.endswith(("-typo", "-paraphrase")))
    llm = ScriptLLM({
        edited: {"calls": [("run_sql", {"sql": "SELECT status, COUNT(*) FROM orders GROUP BY 1"}),
                           ("check_gold_sql", {"sql": NEW_GOLD})],
                 "output": {"verdict": "edited", "confidence": "high", "reason": "R5: gold kept branch 900",
                            "rules": ["R5"], "gold_sql": NEW_GOLD}},
        rejected: {"output": {"verdict": "rejected", "confidence": "high", "reason": "incoherent", "rules": []}},
        low: {"output": {"verdict": "verified", "confidence": "low", "reason": "probably", "rules": ["M1"]}},
    })
    s = go(out, key, backends, llm)

    rows = rows_of(out / orc.FILE)
    assert set(rows) == set(queued_ids(out)) and leaky in rows  # every queued row, the leaky one now included
    assert rows[edited]["oracle_verdict"] == "edited", rows[edited]["oracle_reason"]
    assert rows[edited]["decision"] == "verified"
    assert rows[edited]["gold_sql"] == NEW_GOLD and rows[edited]["oracle_gold_result"].splitlines() == ["n", "1"]
    assert rows[edited]["oracle_rules"] == "R5" and rows[edited]["reviewer"] == "oracle (opus)"
    assert rows[rejected]["decision"] == "rejected" and rows[rejected]["oracle_verdict"] == "rejected"
    assert rows[low]["oracle_confidence"] == "low" and rows[low]["decision"] == "verified"
    assert s["by_verdict"] == {"edited": 1, "rejected": 1, "verified": len(rows) - 2}
    assert s["cost_usd"] == pytest.approx(0.05 * len(rows)) and s["model"] == "opus"
    assert s["isolation"]["setting_sources"] == [] and s["isolation"]["tools"] == list(orc.TOOLS)
    assert s["leak_check"]["flagged"] == [leaky]
    log = read_jsonl(out / orc.LOG_FILE)
    assert len(log) == len(rows) and {"run_sql", "check_gold_sql"} <= {
        c["tool"] for r in log if r["id"] == edited for c in r["tool_calls"]}

    human = rows_of(out / orc.HUMAN_FILE)
    verified = [i for i, r in rows.items() if r["oracle_verdict"] == "verified"]
    sampled = [i for i, r in human.items() if "sample" in r["human_reasons"]]
    assert len(sampled) == -(-len(verified) // 10)  # 10%, rounded up
    assert {edited, rejected, low, leaky} <= set(human)
    assert "disputed" in human[edited]["human_reasons"] and "low_confidence" in human[low]["human_reasons"]
    assert "leak_check" in human[leaky]["human_reasons"] and "R5" in human[leaky]["leak_check"]
    assert human[edited]["decision"] == "" and human[edited]["oracle_decision"] == "verified"
    assert human[edited]["gold_sql"] == NEW_GOLD and human[edited]["original_gold_sql"] != NEW_GOLD
    assert set(human) <= set(rows) and len(human) < len(rows)
    # Seeded: the same seed draws the same sample.
    again = [i for why, r in orc.human_queue(list(rows.values()), {}, fraction=0.1, seed=0) if "sample" in why
             for i in [r["id"]]]
    assert again == sampled


def test_the_oracles_and_then_the_persons_decisions_import_and_the_person_wins(setup):
    out, _, backends, key = setup
    edited, rejected = sql_question(out), sql_question(out, "held_out")
    sha_before = json.loads((out / "build_config.json").read_text())["held_out"]["sha256"]
    llm = ScriptLLM({
        edited: {"output": {"verdict": "edited", "confidence": "high", "reason": "fix", "rules": ["R8"],
                            "gold_sql": NEW_GOLD}},
        rejected: {"output": {"verdict": "rejected", "confidence": "high", "reason": "no", "rules": []}}})
    go(out, key, backends, llm)
    # The person's file can't go first: its decisions would read as owner decisions with no oracle to override.
    with pytest.raises(SystemExit, match="--by oracle first"):
        review.import_(out, out / orc.HUMAN_FILE, backends.sql, today=TODAY)

    summary = review.import_(out, out / orc.FILE, backends.sql, today=TODAY, by="oracle")
    qs = by_id(out)
    assert qs[edited]["verification_status"] == "oracle-verified"
    assert qs[edited]["gold"]["sql"] == NEW_GOLD and qs[edited]["gold"]["result"]["rows"] == [[1]]
    assert qs[edited]["owner_review"]["by"] == "oracle"
    assert qs[edited]["owner_review"]["oracle"]["rules"] == ["R8"]
    assert qs[rejected]["verification_status"] == "oracle-rejected"  # held out, so not run until a person decides
    config = json.loads((out / "build_config.json").read_text())
    assert config["held_out"]["sha256"] == hashlib.sha256((out / "held_out.jsonl").read_bytes()).hexdigest()
    assert config["held_out"]["sha256"] != sha_before
    assert summary["by"] == "oracle"
    from context_evals import held_out

    assert rejected not in {q["id"] for q in held_out.run_questions(out, final=True)}

    # The person: overrides the oracle's rejection, confirms its edit, and decides a sampled row.
    human = list(rows_of(out / orc.HUMAN_FILE).values())
    for r in human:
        if r["id"] == rejected:
            r.update(decision="verified", reviewer="owner-1")
        elif r["id"] == edited:
            r.update(decision="verified", reviewer="owner-1")
    path = out / "human_done.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=orc.HUMAN_COLUMNS)
        w.writeheader()
        w.writerows(human)
    review.import_(out, path, backends.sql, today=TODAY)
    qs = by_id(out)
    assert qs[rejected]["verification_status"] == "owner-verified"
    assert qs[rejected]["owner_review"]["overrode_oracle"] is True
    assert qs[edited]["verification_status"] == "owner-verified"
    assert qs[edited]["owner_review"]["overrode_oracle"] is False and qs[edited]["gold"]["sql"] == NEW_GOLD
    assert qs[edited]["owner_review"]["oracle"]["decision"] == "verified"  # the oracle's record is kept
    # Importing the oracle's file again doesn't undo the person.
    again = review.import_(out, out / orc.FILE, backends.sql, today=TODAY, by="oracle")
    assert {edited, rejected} <= set(again["skipped_owner_decided"])
    assert by_id(out)[rejected]["verification_status"] == "owner-verified"
    # And a new oracle pass leaves the person's questions alone.
    s = go(out, key, backends, ScriptLLM(), redo=True)
    assert {edited, rejected} <= set(s["skipped_owner_decided"]) and edited not in rows_of(out / orc.FILE)

    # The report's disclosure counts both.
    from context_evals.report import _oracle_line, _oracle_review

    o = _oracle_review(out)
    assert o["oracle"] >= 2 and o["person"] == 2 and o["overrides"] == 1
    line = _oracle_line(o)
    assert line.startswith("gold verified by an oracle agent with the generator's answer key (")
    assert "a person reviewed 2 (1 overrides)" in line and "Q157" in line


def test_the_oracle_never_sees_run_results_or_anything_outside_its_tools(setup, tmp_path):
    out, qs, backends, key = setup
    # Run results in every place they could be: a run directory, outcomes beside the set, the queue's run reasons
    # and a question's run flags.
    run = tmp_path / "results" / "run1"
    run.mkdir(parents=True)
    (run / "runs.jsonl").write_text(json.dumps({"answer": SENTINEL}) + "\n")
    (out / "outcomes.jsonl").write_text(json.dumps({"answer": SENTINEL}) + "\n")
    target = qs[0]["id"]
    config = json.loads((out / "build_config.json").read_text())
    config["owner_review_queue"] = review.merge(config["owner_review_queue"],
                                                [{"id": target, "reasons": [review.DISAGREEMENT]}])
    config["owner_review"]["disagreement_runs"] = [{"run": str(run), "queued": {target: {"wrong": [SENTINEL]}}}]
    (out / "build_config.json").write_text(json.dumps(config))
    main_qs = read_jsonl(out / "questions.jsonl")
    main_qs[0]["owner_review"]["flagged"] = [{"reason": "disagreement", "arms_wrong": [SENTINEL]}]
    write_jsonl(out / "questions.jsonl", main_qs)
    review.export(out)

    probes = [("read_document", {"path": "../../results/run1/runs.jsonl"}),
              ("read_document", {"path": str(run / "runs.jsonl")}),
              ("read_document", {"path": "../hidden/knowledge_map.json"}),
              ("read_generator_code", {"module": "../../../results/run1/runs.jsonl"}),
              ("read_generator_code", {"module": "simulate"}),
              ("search_generator_code", {"pattern": SENTINEL}),
              ("read_catalog", {"table": "../outcomes"}), ("read_catalog", {}), ("list_documents", {}),
              ("list_generator_code", {}),
              ("run_sql", {"sql": "DELETE FROM orders"}), ("run_sql", {"sql": "SELECT 1; SELECT 2"}),
              ("check_gold_sql", {"sql": "DROP TABLE orders"})]
    llm = ScriptLLM({target: {"calls": probes}})
    go(out, key, backends, llm)
    assert all(names == list(orc.TOOLS) for _, names in llm.requests)
    for request, _ in llm.requests:
        assert SENTINEL not in request.system_prompt and SENTINEL not in request.question
        assert "disagreement" not in request.question
    assert not any(SENTINEL in r for r in llm.results)
    errors = [r for r in llm.results if r.startswith("error:")]
    assert len(errors) == 8  # every path escape, unknown module or table and write was refused
    # It does get the answer key, and the row's own question and gold.
    request = next(r for r, _ in llm.requests if r.question.startswith(f"Question id: {target} "))
    assert '"R5"' in request.system_prompt and '"ord_hdr"' in request.system_prompt
    assert qs[0]["text"] in request.question and qs[0]["gold"]["sql"] in request.question
    # One system prompt for every row, so the prompt cache serves it.
    assert len({r.system_prompt for r, _ in llm.requests}) == 1


def test_a_proposal_that_would_not_import_is_unsure_and_goes_to_the_person(setup):
    out, _, backends, key = setup
    variant = next(v["id"] for v in read_jsonl(out / "variants.jsonl") if v["variant_kind"] == "paraphrase")
    config = json.loads((out / "build_config.json").read_text())
    config["owner_review_queue"] = review.merge(config["owner_review_queue"],
                                                [{"id": variant, "reasons": ["paraphrase_unchecked"]}])
    (out / "build_config.json").write_text(json.dumps(config))
    review.export(out)
    bad = sql_question(out)
    llm = ScriptLLM({
        bad: {"output": {"verdict": "edited", "confidence": "high", "reason": "x", "rules": [],
                         "gold_sql": "DELETE FROM orders"}},
        variant: {"output": {"verdict": "edited", "confidence": "high", "reason": "y", "rules": [],
                             "gold_sql": NEW_GOLD}},
    })
    go(out, key, backends, llm)
    rows = rows_of(out / orc.FILE)
    for i, why in ((bad, "wouldn't import"), (variant, "edit")):
        assert rows[i]["oracle_verdict"] == "unsure" and rows[i]["decision"] == ""
        assert why in rows[i]["oracle_reason"] and rows[i]["oracle_proposal"]
        assert rows[i]["gold_sql"] != rows[i]["oracle_proposal"].removeprefix("gold_sql: ")
    human = rows_of(out / orc.HUMAN_FILE)
    assert "unsure" in human[bad]["human_reasons"] and "unsure" in human[variant]["human_reasons"]
    # The oracle's file imports cleanly: undecided rows are left alone.
    review.import_(out, out / orc.FILE, backends.sql, today=TODAY, by="oracle")
    assert by_id(out)[bad]["verification_status"] != "oracle-verified"


def test_the_budget_stops_new_rows_and_a_rerun_resumes(setup):
    out, _, backends, key = setup
    n = len(queued_ids(out))
    first = ScriptLLM(cost=0.4)
    s = go(out, key, backends, first, budget_usd=1.0)
    assert len(first.requests) == 3 and s["not_reviewed"] == n - 3 and "budget" in s["stopped"]
    rows = rows_of(out / orc.FILE)
    assert sum(r["oracle_verdict"] == "not_reviewed" for r in rows.values()) == n - 3
    assert all("not_reviewed" in r["human_reasons"] for r in rows_of(out / orc.HUMAN_FILE).values()
               if rows[r["id"]]["oracle_verdict"] == "not_reviewed")
    second = ScriptLLM(cost=0.4)
    s = go(out, key, backends, second, budget_usd=100.0)
    assert len(second.requests) == n - 3 and s["kept_from_earlier"] == 3 and s["reviewed"] == n
    assert s["cost_usd"] == pytest.approx(0.4 * n)
    assert len(read_jsonl(out / orc.LOG_FILE)) == n


def test_an_oracle_verified_question_most_arms_miss_goes_to_a_person(setup):
    out, qs, backends, key = setup
    go(out, key, backends, ScriptLLM())
    review.import_(out, out / orc.FILE, backends.sql, today=TODAY, by="oracle")
    target = next(q for q in read_jsonl(out / "questions.jsonl") if q["verification_status"] == "oracle-verified")
    run = out.parent / "run"
    run.mkdir()
    (run / "outcomes.jsonl").write_text("".join(
        json.dumps({"question_id": target["id"], "arm": arm, "model": "opus", "outcome": "confident_error"}) + "\n"
        for arm in ("floor", "catalog")))
    done = review.queue_disagreements(out, run)
    assert target["id"] in done["queued"] and target["id"] not in done["flagged_verified"]


def test_the_cli_dry_run_review_and_import(setup, tmp_path, capsys):
    out, _, _, key = setup
    gen, sql = key.root, f"duckdb:{FIXTURE / 'seed.sql'}"
    main(["oracle-review", "--set", str(out), "--generator-out", str(gen), "--sql", sql, "--dry-run"])
    n = len(queued_ids(out))
    assert f"{n} rows to review" in capsys.readouterr().out
    assert not (out / orc.FILE).exists()
    # A recorded session per row (the replay LLM), so the command runs as it would live, with no model call.
    _, main_qs, held, vs = review._load(out)
    every = {q["id"]: q for q in [*main_qs, *held, *vs]}
    where = {**{q["id"]: "main" for q in main_qs}, **{q["id"]: "held_out" for q in held},
             **{v["id"]: "variant" for v in vs}}
    cassette = tmp_path / "oracle.jsonl"
    cassette.write_text("".join(json.dumps({
        "request": {"kind": "agent", "model": "opus", "arm": "oracle",
                    "question": orc.prompt(every[i], where[i], r["reasons"].split("; "), every)},
        "response": {"output": {"verdict": "verified", "confidence": "high", "reason": "ok", "rules": []},
                     "cost_usd": 0.01, "tool_calls": [{"tool": "run_sql", "input": {"sql": "SELECT 1 AS x"}}]}}) + "\n"
        for i, r in rows_of(out / review.FILE).items()))
    main(["oracle-review", "--set", str(out), "--generator-out", str(gen), "--sql", sql, "--llm",
          f"replay:{cassette}"])
    printed = capsys.readouterr().out
    assert f"{n} of {n} rows reviewed by the oracle (verified {n})" in printed and "--by oracle" in printed
    summary = json.loads((out / orc.SUMMARY_FILE).read_text())
    assert summary["sql"]["queries"] == n and summary["cost_usd"] == pytest.approx(0.01 * n)
    main(["review-import", "--set", str(out), "--file", str(out / orc.FILE), "--by", "oracle", "--sql", sql])
    assert "decided by oracle" in capsys.readouterr().out
    statuses = {q["verification_status"] for i, q in by_id(out).items() if i in every and i in queued_ids(out)
                and not q.get("dropped")}
    assert statuses <= {"oracle-verified"}


def test_the_status_vocabulary_is_documented():
    glossary = (Path(__file__).resolve().parent.parent / "GLOSSARY.md").read_text()
    assert "oracle-verified" in glossary and "oracle-rejected" in glossary
