# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Robustness variants (#24): paraphrase and typo copies of about 20% of the main set, linked to their source
and sharing its gold, run like any question and reported apart from the main numbers.

The cassettes here are hand-written."""

import json

import pytest

from context_evals import variants
from context_evals.backends import Backends, make_backends
from context_evals.builder import build_set
from context_evals.cli import main
from context_evals.files import read_jsonl
from context_evals.llm import ReplayLLM

from conftest import FIXTURE

ROUND_TRIP_MODEL = "global.anthropic.claude-opus-5-5"

# Ten logged queries on the placeholder tables, and the question written for each.
WRITTEN = {
    "SELECT status, COUNT(*) AS n FROM orders GROUP BY status": "How many orders are there in each status?",
    "SELECT COUNT(*) AS n FROM orders WHERE status = 'shipped'": "How many orders have shipped?",
    "SELECT SUM(total) AS revenue FROM orders WHERE status = 'shipped'": "What is the total value of shipped orders?",
    "SELECT region, COUNT(*) AS customers FROM customers GROUP BY region": "How many customers are in each region?",
    "SELECT MAX(total) AS biggest FROM orders": "What is the largest single order value?",
    "SELECT customer_id, SUM(total) AS spend FROM orders GROUP BY customer_id":
        "How much has each customer spent in total across all their orders?",
    "SELECT COUNT(*) AS n FROM orders WHERE total > 10": "How many orders are worth more than $10?",
    "SELECT AVG(total) AS avg_value FROM orders": "What is the average order value?",
    "SELECT COUNT(*) AS n FROM customers": "How many customers are there?",
    "SELECT MIN(total) AS smallest FROM orders": "What is the smallest order value?",
}
SQL_OF = {q: sql for sql, q in WRITTEN.items()}


def paraphrase(q):
    return f"Could you find out for me: {q[0].lower()}{q[1:]}"


class Spy:
    def __init__(self, inner):
        self.inner, self.calls = inner, []

    def complete(self, **kw):
        self.calls.append(kw)
        return self.inner.complete(**kw)

    def prompts(self, purpose):
        return [c["prompt"] for c in self.calls if c["purpose"] == purpose]


def setup(tmp_path, paraphrases=None, round_trips=None):
    """A query log of WRITTEN, and a cassette with each question, a paraphrase of each (`paraphrases`
    overrides, question -> paraphrase) and a round trip for every question and paraphrase (by default the
    source's SQL, so it passes; `round_trips` overrides, text -> SQL)."""
    paraphrases = {q: paraphrase(q) for q in SQL_OF} | (paraphrases or {})
    round_trips = {**SQL_OF, **{p: SQL_OF[q] for q, p in paraphrases.items()}, **(round_trips or {})}
    log = tmp_path / "log.jsonl"
    log.write_text("".join(json.dumps({"sql": sql, "timestamp": "2026-11-02T09:00:00Z", "user": "analyst-a",
                                       "source": "test"}) + "\n" for sql in WRITTEN))
    entries = [{"request": {"kind": "complete", "purpose": "write_question", "model": "sonnet", "subject": sql},
                "response": {"output": {"question": q}, "cost_usd": 0.001}} for sql, q in WRITTEN.items()]
    entries += [{"request": {"kind": "complete", "purpose": "paraphrase", "model": "sonnet", "subject": q},
                 "response": {"output": {"question": p}, "cost_usd": 0.002}} for q, p in paraphrases.items()]
    entries += [{"request": {"kind": "complete", "purpose": "round_trip", "model": ROUND_TRIP_MODEL, "subject": t},
                 "response": {"output": {"sql": sql}, "cost_usd": 0.004}} for t, sql in round_trips.items()]
    cassette = tmp_path / "cassette.jsonl"
    cassette.write_text("".join(json.dumps(e) + "\n" for e in entries))
    llm = Spy(ReplayLLM(cassette))
    return log, llm, Backends(sql=make_backends(f"duckdb:{FIXTURE / 'seed.sql'}", None).sql, llm=llm)


def build(tmp_path, name="set", **kw):
    log, llm, backends = setup(tmp_path, **{k: kw.pop(k) for k in ("paraphrases", "round_trips") if k in kw})
    out = tmp_path / name
    questions = build_set(log, out, backends, **{"variant_fraction": 0.2, **kw})
    return (questions, variants.read(out), read_jsonl(out / "build_log.jsonl"),
            json.loads((out / "build_config.json").read_text()), llm)


def test_about_a_fifth_of_the_main_set_gets_a_paraphrase_and_a_typo_variant(tmp_path, no_aws):
    questions, vs, _, config, _ = build(tmp_path)
    assert len(questions) == 10
    by_id = {q["id"]: q for q in questions}
    assert len({v["variant_of"] for v in vs}) == 2  # floor(0.2 x 10)
    assert sorted(v["variant_kind"] for v in vs) == ["paraphrase", "paraphrase", "typo", "typo"]
    for v in vs:
        src = by_id[v["variant_of"]]
        assert v["id"] == f"{src['id']}-{v['variant_kind']}"
        assert v["text"] != src["text"]
        # Shares its source's gold, expected behavior and primary group.
        assert (v["gold"], v["expected_behavior"], v["primary_group"]) == \
            (src["gold"], src["expected_behavior"], src["primary_group"])
    assert config["variants"]["sources"] == 2
    assert config["variants"]["written"] == {"paraphrase": 2, "typo": 2}
    assert config["variants"]["paraphrase_cost_usd"] == pytest.approx(0.004)
    # questions.jsonl stays the main set: no variant is in it.
    assert not any(variants.is_variant(q) for q in questions)


def test_variants_are_seeded_and_stable_on_rerun(tmp_path, no_aws):
    _, first, _, _, _ = build(tmp_path, "a")
    _, again, _, _, _ = build(tmp_path, "b")
    assert first == again
    picks = {s: {v["variant_of"] for v in build(tmp_path, f"seed{s}", seed=s)[1]} for s in range(6)}
    assert len({frozenset(p) for p in picks.values()}) > 1  # the seed picks the sources


def test_no_variants_unless_asked_and_the_file_is_always_written(tmp_path, no_aws):
    _, vs, _, config, llm = build(tmp_path, variant_fraction=0.0)
    assert vs == [] and (tmp_path / "set" / variants.FILE).exists()
    assert config["variants"]["sources"] == 0
    assert llm.prompts("paraphrase") == []


def test_the_paraphraser_sees_only_the_question(tmp_path, no_aws):
    _, vs, _, _, llm = build(tmp_path)
    [prompt, _] = llm.prompts("paraphrase")
    src = next(v for v in vs if v["variant_kind"] == "paraphrase")
    source_text = next(q for q, p in [(q, paraphrase(q)) for q in SQL_OF] if p == src["text"])
    assert source_text in prompt
    assert "SELECT" not in prompt and "orders GROUP" not in prompt


def test_a_paraphrase_gets_its_own_round_trip_and_a_typo_inherits_its_sources(tmp_path, no_aws):
    _, vs, _, _, _ = build(tmp_path)
    para = next(v for v in vs if v["variant_kind"] == "paraphrase")
    typo = next(v for v in vs if v["variant_kind"] == "typo")
    assert para["checks"]["round_trip"]["passed"] and "inherited_from" not in para["checks"]["round_trip"]
    assert para["verification_status"] == "auto-checked"
    assert typo["checks"]["round_trip"]["inherited_from"] == typo["variant_of"]
    for v in (para, typo):
        assert v["checks"]["gold_runs"]["inherited_from"] == v["variant_of"]
        assert "inherited_from" not in v["checks"]["question_text"]
        assert "inherited_from" not in v["checks"]["not_duplicate"]
        assert list(v["checks"])[:6] == ["gold_runs", "same_result_twice", "result_size", "question_text",
                                         "not_duplicate", "round_trip"]


def test_a_paraphrase_that_fails_the_round_trip_is_queued_for_owner_review(tmp_path, no_aws):
    wrong = {paraphrase(q): "SELECT 1 AS n" for q in SQL_OF}
    _, vs, _, config, _ = build(tmp_path, round_trips=wrong)
    para = [v for v in vs if v["variant_kind"] == "paraphrase"]
    assert all(v["verification_status"] == "needs-owner-review" for v in para)
    assert all(v["owner_review"] == {"queued": True, "reasons": ["paraphrase_round_trip"]} for v in para)
    queued = {e["id"]: e for e in config["owner_review_queue"]}
    assert all(queued[v["id"]]["variant_of"] == v["variant_of"] for v in para)
    # The typo variants keep their sources' status.
    assert all(v["verification_status"] == "auto-checked" for v in vs if v["variant_kind"] == "typo")


def test_a_paraphrase_naming_a_column_or_copying_its_source_is_excluded(tmp_path, no_aws):
    bad = {q: q for q in SQL_OF}  # a copy of the source
    bad["How many orders are there in each status?"] = "What is the order count per status by customer_id?"
    _, vs, log, config, _ = build(tmp_path, paraphrases=bad)
    assert [v["variant_kind"] for v in vs] == ["typo", "typo"]  # the sources keep their typo variants
    reasons = sorted(e["check"] for e in log if e["status"] == "variant_excluded")
    assert reasons in (["not_duplicate", "not_duplicate"], ["not_duplicate", "question_text"])
    assert sum(config["variants"]["excluded"].values()) == 2


def test_build_set_cli_makes_variants_by_default_and_takes_fraction_and_model(tmp_path, no_aws, monkeypatch):
    from context_evals import cli

    log, llm, backends = setup(tmp_path)
    monkeypatch.setattr(cli, "make_backends", lambda sql, llm_, **k: backends)
    cli.main(["build-set", "--log", str(log), "--perturbed", "0", "--held-out", "0", "--out", str(tmp_path / "default"), "--grouper", "none"])
    config = json.loads((tmp_path / "default" / "build_config.json").read_text())["variants"]
    assert (config["fraction"], config["sources"], config["paraphrase_model"]) == (0.2, 2, "claude-sonnet-5-5")
    cassette = tmp_path / "cassette.jsonl"
    cassette.write_text(cassette.read_text().replace('"paraphrase", "model": "sonnet"', '"paraphrase", "model": "haiku"'))
    backends.llm.inner = ReplayLLM(cassette)
    cli.main(["build-set", "--log", str(log), "--perturbed", "0", "--held-out", "0", "--out", str(tmp_path / "cli"), "--grouper", "none",
              "--variant-fraction", "0.3", "--paraphrase-model", "haiku"])
    config = json.loads((tmp_path / "cli" / "build_config.json").read_text())["variants"]
    assert (config["fraction"], config["sources"], config["paraphrase_model"]) == (0.3, 3, "claude-haiku-5-5")
    assert len(variants.read(tmp_path / "cli")) == 6
    # The paraphrase's round trip must be an independent reading, as for the writer's questions.
    from context_evals.checks import RoundTripConfigError
    with pytest.raises(RoundTripConfigError):
        cli.main(["build-set", "--log", str(log), "--perturbed", "0", "--held-out", "0", "--out", str(tmp_path / "opus"), "--paraphrase-model", "opus"])


def test_held_out_questions_never_get_variants_and_abstention_questions_get_only_a_typo():
    qs = [{"id": f"q{i}", "text": "x", "expected_behavior": "answer", "primary_group": "join"} for i in range(20)]
    qs += [{"id": f"h{i}", "text": "x", "expected_behavior": "answer", "primary_group": "join", "held_out": True}
           for i in range(20)]
    qs += [{"id": f"a{i}", "text": "x", "expected_behavior": "clarify", "primary_group": "ambiguous"}
           for i in range(20)]
    for seed in range(5):
        picked = variants.select(qs, 0.2, seed)
        assert len(picked) == 8  # 20% of the 40 eligible, split by group
        assert sum(q["id"].startswith("q") for q in picked) == 4
        assert sum(q["id"].startswith("a") for q in picked) == 4
        assert not any(q["id"].startswith("h") for q in picked)
    # Rewording an ambiguous question can remove its ambiguity; a typo keeps it.
    assert variants.kinds_for(qs[0]) == ("paraphrase", "typo")
    assert variants.kinds_for(qs[-1]) == ("typo",)


def test_selection_is_stratified_by_primary_group_and_ignores_set_order():
    qs = [{"id": f"j{i}", "text": "x", "expected_behavior": "answer", "primary_group": "join"} for i in range(30)]
    qs += [{"id": f"s{i}", "text": "x", "expected_behavior": "answer", "primary_group": "single-table"}
           for i in range(10)]
    picked = variants.select(qs, 0.2, 3)
    assert sum(q["primary_group"] == "join" for q in picked) == 6
    assert sum(q["primary_group"] == "single-table" for q in picked) == 2
    assert {q["id"] for q in variants.select(list(reversed(qs)), 0.2, 3)} == {q["id"] for q in picked}
    assert variants.select(qs[:4], 0.2, 3) == []  # rounded down: under 5 eligible questions get none


def test_typos_are_deterministic_and_leave_names_numbers_and_quotes_alone():
    text = "How many orders did Acme place for the 'north region' after 2026-11-02 with totals over 15 dollars?"
    out, edits = variants.typo(text, 0, "q-1")
    assert (out, edits) == variants.typo(text, 0, "q-1")
    assert out != text and 1 <= len(edits) <= 3
    for kept in ("Acme", "'north region'", "2026-11-02", " 15 ", "How "):
        assert kept in out
    assert all(e["word"] in {"many", "orders", "place", "after", "with", "totals", "over", "dollars"}
               for e in edits)
    assert all(e["typo"] != e["word"] and e["typo"][0] == e["word"][0] for e in edits)
    assert variants.typo("Is it OK?", 0, "q-1") == ("Is it OK?", [])


def agent(question, sql, cost=0.01):
    return {"request": {"kind": "agent", "model": "opus", "question": question},
            "response": {"output": {"answer_status": "answered", "answer": "", "sql": sql},
                         "usage": {}, "cost_usd": cost, "num_turns": 1, "duration_ms": 100}}


def test_variants_run_and_grade_like_any_question_and_report_apart(tmp_path, monkeypatch, no_aws, capsys):
    monkeypatch.chdir(tmp_path)
    questions, vs, _, _, _ = build(tmp_path)
    set_dir = tmp_path / "set"
    # The agent gets every main question right, the paraphrases right and the typo variants wrong.
    entries = [agent(q["text"], q["gold"]["sql"]) for q in questions]
    entries += [agent(v["text"], v["gold"]["sql"] if v["variant_kind"] == "paraphrase" else "SELECT 1 AS n", 0.5)
                for v in vs]
    cassette = tmp_path / "agents.jsonl"
    cassette.write_text("".join(json.dumps(e) + "\n" for e in entries))
    flags = ["--sql", f"duckdb:{FIXTURE / 'seed.sql'}", "--llm", f"replay:{cassette}"]
    main(["run", "--set", str(set_dir), "--run-id", "r", "--models", "opus", "--trials", "1", "--split-trials", "1",
          "--arms", "floor", *flags])
    run_dir = tmp_path / "results" / "r"
    runs = read_jsonl(run_dir / "runs.jsonl")
    assert {r["question_id"] for r in runs} == {q["id"] for q in questions + vs}
    main(["grade", "--set", str(set_dir), "--run", str(run_dir), *flags])
    outcomes = {o["question_id"]: o["outcome"] for o in read_jsonl(run_dir / "outcomes.jsonl")}
    assert all(outcomes[v["id"]] == ("correct" if v["variant_kind"] == "paraphrase" else "confident_error")
               for v in vs)

    capsys.readouterr()
    main(["report", "--set", str(set_dir), "--run", str(run_dir), *flags])
    out = capsys.readouterr().out
    # The main numbers are the main set's alone: 10 questions, all correct, $0.01 each (variants cost $0.50).
    summary = next(l for l in out.splitlines() if l.startswith("floor  opus"))
    assert summary.split()[2:6] == ["10", "10", "10", "100.0%"]
    assert "$0.0100" in summary
    lines = out.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("Robustness:"))
    section = "\n".join(lines[start:])
    rows = [l.split() for l in lines[start + 2:start + 4]]
    assert rows == [["floor", "opus", "paraphrase", "2", "100.0%", "100.0%", "+0.0pp", "[0.0,0.0]", "0", "0", "2"],
                    ["floor", "opus", "typo", "2", "100.0%", "0.0%", "-100.0pp", "[-100.0,-100.0]", "2", "0", "0"]]
    for v in vs:
        row = next(l.split() for l in lines[start:] if l.startswith(v["id"]))
        assert row[:3] == [v["id"], v["variant_kind"], v["variant_of"]]
        assert row[-1] == ("100→100" if v["variant_kind"] == "paraphrase" else "100→0")
    assert "2 of 10 eligible questions got variants" in section
    # report.json carries the same robustness numbers under their own key.
    robust = json.loads((run_dir / "report.json").read_text())["robustness"]
    assert [(p["kind"], p["pairs"], p["source_accuracy"], p["variant_accuracy"], p["delta_accuracy"],
             p["worse"], p["better"], p["tied"]) for p in robust["pairs"]] == \
        [("paraphrase", 2, 1.0, 1.0, 0.0, 0, 0, 2), ("typo", 2, 1.0, 0.0, -1.0, 2, 0, 0)]
    assert set(robust["variants"]) == {v["id"] for v in vs}
    assert all(robust["variants"][v["id"]]["cells"]["floor:opus"]["variant_accuracy"] ==
               (1.0 if v["variant_kind"] == "paraphrase" else 0.0) for v in vs)

    # Without the variants file the main tables are the same.
    (set_dir / variants.FILE).write_text("")
    keep = [json.loads(l) for l in (run_dir / "runs.jsonl").read_text().splitlines()]
    ids = {v["id"] for v in vs}
    for name in ("runs.jsonl", "outcomes.jsonl"):
        rows_ = [r for r in read_jsonl(run_dir / name) if r["question_id"] not in ids]
        (run_dir / name).write_text("".join(json.dumps(r) + "\n" for r in rows_))
    assert len(keep) == 14
    capsys.readouterr()
    main(["report", "--set", str(set_dir), "--run", str(run_dir), *flags])
    without = capsys.readouterr().out
    cut = lambda text: text.split("Robustness:")[0]
    assert cut(without) == cut(out)
    assert "no variants in this run" in without
