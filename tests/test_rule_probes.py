# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Rule probes (#3): can the floor arm guess each synthetic business rule?

Seams under test: `rule_probes.build_probes` on a generated benchmark (DuckDB),
and the `context-evals rule-probe` command run offline with a replay cassette
written here. Expected values come from the spec in docs/eval-design.md
("Rule probes"), not from the templates' SQL.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from context_evals.backends import DuckDbEngine
from context_evals.cli import main
from context_evals.files import read_jsonl, write_jsonl
from context_evals.querylog import statement_kind
from context_evals.synthetic import generate, leak_check
from context_evals.synthetic import rule_probes as rp

SEED = 7
SCALE = 0.01
RULES = ["R1", "R2"] + [f"R{i}" for i in range(4, 11)]  # R3 was dropped (#3)


@pytest.fixture(scope="session")
def out(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("tallgrass-probes")
    generate(d, seed=SEED, scale=SCALE)
    return d


@pytest.fixture(scope="session")
def engine(out) -> DuckDbEngine:
    return DuckDbEngine(out / "tallgrass.duckdb")


@pytest.fixture(scope="session")
def generator(out) -> tuple[dict, dict, dict]:
    return rp.read_generator_out(out)


@pytest.fixture(scope="session")
def probes(generator, engine) -> list[dict]:
    kmap, names, _ = generator
    return rp.build_probes(kmap, engine, names)


def _sql_flags(out: Path) -> list[str]:
    return ["--generator-out", str(out), "--sql", f"duckdb:{out / 'tallgrass.duckdb'}"]


def test_every_rule_in_the_knowledge_map_and_m3_gets_one_probe(probes, generator):
    kmap = generator[0]
    assert [p["rule"] for p in probes] == RULES + ["M3"]
    assert set(kmap["rules"]) == set(RULES)
    for p in probes:
        assert p["rule_probe"] is True and p["id"] == f"probe-{p['rule']}"
        assert p["text"] and p["expected_behavior"] == "answer"
        assert p["statement"] == (kmap["rules"].get(p["rule"]) or kmap["metrics"][p["rule"]])["statement"]


def test_a_rule_without_a_template_is_an_error(generator):
    kmap = generator[0]
    with pytest.raises(ValueError, match="R11"):
        rp.probe_ids({**kmap, "rules": {**kmap["rules"], "R11": {"statement": "new"}}})


def test_a_detectable_probe_has_a_gold_that_differs_from_every_naive_reading(probes, engine):
    from context_evals.grading import result_sets_match

    detectable = [p for p in probes if p["detectable"]]
    # At this scale a branch has about 4 units, so a probe may find no scope that separates the readings; most do.
    assert len(detectable) >= 9
    for p in detectable:
        assert p["reason"] is None and p["naive"]
        assert engine.execute(p["gold"]["sql"]).to_json() == p["gold"]["result"]
        assert any(v is not None for r in p["gold"]["result"]["rows"] for v in r)
        for name, n in p["naive"].items():
            assert not n["same_as_gold"], (p["id"], name)
            assert not result_sets_match(p["gold"], engine.execute(n["sql"]).to_json()), (p["id"], name)


def test_probes_are_deterministic(probes, generator, engine):
    kmap, names, _ = generator
    assert rp.build_probes(kmap, engine, names) == probes


def test_probe_sql_is_in_physical_names_and_athena_would_run_it(probes, generator):
    names = generator[1]
    clean_tables = set(names["tables"])
    for p in probes:
        for sql in [p["gold"]["sql"]] + [n["sql"] for n in p["naive"].values()]:
            assert statement_kind(sql, "athena") == "query", (p["id"], sql)
            words = set(sql.replace("(", " ").replace(")", " ").replace(",", " ").split())
            assert not words & clean_tables, (p["id"], words & clean_tables)


def test_no_probe_question_states_its_own_rule(probes, generator):
    kmap = generator[0]
    for p in probes:
        own = [f for f in leak_check.leaks(p["text"], kmap) if f["rule"] == p["rule"]]
        assert not own, (p["id"], own)


def test_r7_gold_uses_the_plan_rate_from_the_knowledge_map(probes, generator):
    r7 = next(p for p in probes if p["rule"] == "R7")
    rate = generator[0]["plan_rates_usd_per_cad"][str(rp.FY)]
    assert r7["literals"]["plan_rate"] == rate
    unconverted = r7["naive"]["unconverted"]["result"]["rows"][0][0]
    assert r7["gold"]["result"]["rows"][0][0] == pytest.approx(unconverted * rate)


def test_r2_naive_reading_that_billing_stops_at_the_event_before_the_return_counts_undispatched_units(probes):
    """R2's second rework (#3): the event just before a return is the pickup dispatch (CC3), not the call-off."""
    r2 = next(p for p in probes if p["rule"] == "R2")
    assert set(r2["naive"]) == {"until_returned", "until_any_later_event", "until_event_before_return"}
    assert "'CC3'" in r2["naive"]["until_event_before_return"]["sql"]
    assert "'CC3'" not in r2["gold"]["sql"]
    if r2["detectable"]:
        gold = r2["gold"]["result"]["rows"][0][0]
        # Every unit the gold counts, the naive reading counts too, plus those called off and not yet dispatched.
        assert r2["naive"]["until_event_before_return"]["result"]["rows"][0][0] > gold


def test_r8_naive_readings_drop_invoices_that_a_credit_note_or_a_supplementary_invoice_refers_to(probes):
    """R8's second rework (#3): reading any positive referencing document as a rebill drops live invoices."""
    r8 = next(p for p in probes if p["rule"] == "R8")
    assert r8["detectable"]
    assert set(r8["naive"]) == {"every_invoice", "any_reference_replaces", "positive_reference_replaces"}

    def value(result):
        return result["rows"][0][0]

    gold = value(r8["gold"]["result"])
    assert value(r8["naive"]["every_invoice"]["result"]) > gold  # replaced invoices counted too
    # A supplementary invoice is positive and carries no rental line, so taking it as a rebill only loses the
    # rental lines of the invoice it adds to.
    positive = value(r8["naive"]["positive_reference_replaces"]["result"])
    assert positive < gold
    assert value(r8["naive"]["any_reference_replaces"]["result"]) <= positive
    assert "inv_tot_amt > 0" in r8["naive"]["positive_reference_replaces"]["sql"]


def test_a_probe_whose_naive_reading_matches_gold_everywhere_is_flagged(generator, engine):
    kmap, names, _ = generator
    same = "SELECT count(*) AS n FROM region"
    t = rp.Template(rule="R1", tests="nothing", candidates=lambda km: [{"x": 1}, {"x": 2}],
                    question=lambda L: f"How many regions? ({L['x']})", gold=lambda L: same,
                    naive={"same": lambda L: same})
    p = rp.build_probe(t, kmap, engine, names)
    assert not p["detectable"] and p["candidates_tried"] == 2
    assert "naive reading (same) gives the gold answer" in p["reason"]


# ---------------------------------------------------------------- the command, offline

def _answer(sql: str) -> dict:
    return {"output": {"answer_status": "answered", "answer": "see SQL", "sql": sql},
            "tool_calls": [{"tool": "run_sql", "input": {"sql": sql}}],
            "usage": {"input_tokens": 1000, "output_tokens": 100}, "cost_usd": 0.01, "num_turns": 2}


def _cassette(path: Path, probes: list[dict], *, right: tuple[str, str, int] | None = None,
              failed: tuple[str, str] | None = None) -> None:
    """Every trial gives a probe's first naive reading, except `right` (probe, model, trial), which gives the gold,
    and `failed` (probe, model), whose every trial times out."""
    rows = []
    for p in probes:
        if not p["detectable"]:
            continue  # never run: a recording would make the test pass even if it were
        naive_sql = next(iter(p["naive"].values()))["sql"]
        for model in ("opus", "haiku"):
            key = {"kind": "agent", "model": model, "question": p["text"]}
            if failed == (p["id"], model):
                rows.append({"request": key, "response": {"output": None, "error": "timeout after 300.0s"}})
                continue
            rows.append({"request": key, "response": _answer(naive_sql)})
            if right and right[:2] == (p["id"], model):
                rows.append({"request": {**key, "trial": right[2]}, "response": _answer(p["gold"]["sql"])})
    write_jsonl(path, rows)


def test_rule_probe_runs_the_floor_arm_grades_each_trial_and_gives_verdicts(out, probes, tmp_path, no_aws,
                                                                            monkeypatch):
    monkeypatch.chdir(tmp_path)
    _cassette(tmp_path / "c.jsonl", probes, right=("probe-R1", "haiku", 2))
    main(["rule-probe", *_sql_flags(out), "--llm", f"replay:{tmp_path / 'c.jsonl'}", "--run-id", "p"])
    run = tmp_path / "results" / "p"
    detectable = [p for p in probes if p["detectable"]]
    trials = read_jsonl(run / rp.TRIALS_FILE)
    # Opus 5.5 and Haiku 5.5, 3 trials each, for every probe that can tell the rule from its naive reading.
    assert len(trials) == len(detectable) * 2 * 3
    assert {(t["model"], t["trial"]) for t in trials} == {(m, n) for m in ("opus", "haiku") for n in (1, 2, 3)}
    assert all(t["arm"] == "floor" and t["rule_probe"] for t in trials)
    right = [t for t in trials if t["right"]]
    assert [(t["probe_id"], t["model"], t["trial"], t["matched"]) for t in right] == [("probe-R1", "haiku", 2, "gold")]
    assert all(t["matched"].startswith("naive:") and t["outcome"] == "confident_error" for t in trials if not t["right"])

    summary = json.loads((run / rp.SUMMARY_FILE).read_text())
    verdicts = {p["rule"]: p["verdict"] for p in summary["probes"]}
    expected = {p["rule"]: ("rework" if p["rule"] == "R1" else "pass") if p["detectable"] else "undetectable"
                for p in probes}
    assert verdicts == expected
    r1 = next(p for p in summary["probes"] if p["rule"] == "R1")
    assert r1["models"]["haiku"]["right"] == 1 and r1["models"]["haiku"]["naive"] == 2
    assert summary["model_cost_usd"] == pytest.approx(0.01 * len(trials))
    # The probes and the run's settings are kept with the trials; the floor arm ran isolated.
    assert read_jsonl(run / rp.PROBES_FILE) == json.loads(json.dumps(probes))
    config = json.loads((run / rp.CONFIG_FILE).read_text())
    assert config["arm"] == "floor" and config["agent_models"] == ["opus", "haiku"] and config["trials"] == 3
    assert config["agent_model_ids"] == {"opus": "claude-opus-5-5", "haiku": "claude-haiku-5-5"}  # pinned (#28)
    assert {t["model_id"] for t in trials} == {"claude-opus-5-5", "claude-haiku-5-5"}
    assert config["isolation"]["setting_sources"] == [] and config["isolation"]["strict_mcp_config"] is True


def test_rule_probe_resumes_and_refuses_changed_settings(out, probes, tmp_path, no_aws, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    _cassette(tmp_path / "c.jsonl", probes)
    flags = ["rule-probe", *_sql_flags(out), "--llm", f"replay:{tmp_path / 'c.jsonl'}", "--run-id", "p"]
    main(flags)
    n = len(read_jsonl(tmp_path / "results" / "p" / rp.TRIALS_FILE))
    (tmp_path / "c.jsonl").write_text("")  # a resume must not ask the LLM again
    main(flags)
    assert len(read_jsonl(tmp_path / "results" / "p" / rp.TRIALS_FILE)) == n
    assert "trials already done" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="different probes or settings"):
        main(flags + ["--trials", "2"])
    # A probe run whose models resolved to other IDs is refused too (#28).
    config_path = tmp_path / "results" / "p" / rp.CONFIG_FILE
    config = json.loads(config_path.read_text())
    config_path.write_text(json.dumps({**config, "agent_model_ids": {**config["agent_model_ids"],
                                                                     "haiku": "claude-haiku-4-5"}}))
    with pytest.raises(SystemExit, match="haiku: claude-haiku-4-5 then, claude-haiku-5-5 now"):
        main(flags)


def test_a_probe_with_failed_trials_and_none_right_is_incomplete_until_retried(out, probes, tmp_path, no_aws,
                                                                               monkeypatch):
    monkeypatch.chdir(tmp_path)
    _cassette(tmp_path / "c.jsonl", probes, failed=("probe-R2", "opus"))
    flags = ["rule-probe", *_sql_flags(out), "--llm", f"replay:{tmp_path / 'c.jsonl'}", "--run-id", "p"]
    main(flags)
    summary = json.loads((tmp_path / "results" / "p" / rp.SUMMARY_FILE).read_text())
    r2 = next(p for p in summary["probes"] if p["rule"] == "R2")
    assert r2["verdict"] == "incomplete" and r2["models"]["opus"]["run_failure"] == 3
    _cassette(tmp_path / "c.jsonl", probes)
    main(flags + ["--retry-failures"])
    summary = json.loads((tmp_path / "results" / "p" / rp.SUMMARY_FILE).read_text())
    assert next(p for p in summary["probes"] if p["rule"] == "R2")["verdict"] == "pass"


def test_build_only_needs_no_llm_and_writes_the_probes(out, probes, tmp_path, no_aws, monkeypatch):
    monkeypatch.chdir(tmp_path)
    main(["rule-probe", *_sql_flags(out), "--build-only", "--run-id", "b"])
    assert read_jsonl(tmp_path / "results" / "b" / rp.PROBES_FILE) == json.loads(json.dumps(probes))
    assert not (tmp_path / "results" / "b" / rp.TRIALS_FILE).exists()
    with pytest.raises(SystemExit, match="needs --llm"):
        main(["rule-probe", *_sql_flags(out), "--run-id", "c"])


# ---------------------------------------------------------------- probes never become eval questions

def test_build_set_refuses_a_query_log_or_tickets_holding_rule_probes(probes, tmp_path, no_aws, fixture_backends):
    from conftest import FIXTURE

    write_jsonl(tmp_path / "probes.jsonl", probes)
    with pytest.raises(SystemExit, match="rule probes"):
        main(["build-set", "--log", str(tmp_path / "probes.jsonl"), "--out", str(tmp_path / "set"),
              *fixture_backends])
    with pytest.raises(SystemExit, match="rule probes"):
        main(["build-set", "--log", str(FIXTURE / "query_log.jsonl"), "--tickets", str(tmp_path / "probes.jsonl"),
              "--out", str(tmp_path / "set2"), *fixture_backends])


def test_run_and_grade_refuse_a_set_holding_rule_probes(probes, tmp_path, no_aws, fixture_backends):
    set_dir = tmp_path / "set"
    set_dir.mkdir()
    write_jsonl(set_dir / "questions.jsonl", probes)
    (tmp_path / "r" / "x").mkdir(parents=True)
    (tmp_path / "r" / "x" / "runs.jsonl").write_text("")
    for cmd in (["run", "--set", str(set_dir), "--results", str(tmp_path / "r")],
                ["grade", "--set", str(set_dir), "--run", str(tmp_path / "r" / "x")]):
        with pytest.raises(SystemExit, match="rule probes"):
            main([*cmd, *fixture_backends])


def test_neither_the_persona_generator_nor_the_eval_set_builder_imports_the_probes():
    import context_evals

    root = Path(context_evals.__file__).parent
    for rel in ("synthetic/personas.py", "synthetic/persona_queries.py", "builder.py", "writer.py", "tickets.py",
                "checks.py", "variants.py", "grouping.py", "held_out.py", "review.py"):
        tree = ast.parse((root / rel).read_text())
        names = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
        modules = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        assert "rule_probes" not in names and not any(m.endswith("rule_probes") for m in modules), rel
