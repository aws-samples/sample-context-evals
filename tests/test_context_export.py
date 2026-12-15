# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""export-context-eval (#26): the eval set as scenarios for AWS Context's built-in evaluation, written to a file,
validated offline, and never sent anywhere."""

import inspect
import json
import re
from collections import Counter

import pytest
from botocore.model import ShapeResolver

from context_evals import context_export as ce
from context_evals import held_out
from context_evals.cli import main
from context_evals.files import read_jsonl, write_jsonl

from conftest import FIXTURE


def sql_q(qid, columns, rows, group="g1", ties=None, **extra):
    gold = {"kind": "sql", "sql": "SELECT 1", "result": {"columns": columns, "rows": rows}}
    if ties:
        gold["ties"] = ties
    return {"id": qid, "text": f"question {qid}?", "gold": gold, "expected_behavior": "answer",
            "primary_group": group, "verification_status": "auto-checked", "source": {"as_of": "2026-11-04"},
            "negative": None, "held_out": False, **extra}


def text_q(qid, **extra):
    return {"id": qid, "text": "What is the refund window?", "expected_behavior": "answer", "primary_group": "docs",
            "gold": {"kind": "text", "reference_answer": "Refunds are allowed within 30 days.",
                     "assertions": ["Refunds are allowed within 30 days of delivery."]},
            "verification_status": "owner-verified", "negative": None, "held_out": False, **extra}


def negative_q(qid, expected, why=None, **extra):
    neg = {"origin": "perturbed", "perturbation": "removed_constraint", "base_id": "q1", "why": why} if why \
        else {"origin": "mined", "resolution": "declined"}
    return {"id": qid, "text": f"negative {qid}?", "gold": None, "expected_behavior": expected,
            "primary_group": "ambiguous" if expected == "clarify" else "unanswerable",
            "verification_status": "needs-owner-review", "negative": neg, "held_out": False, **extra}


@pytest.fixture
def set_dir(tmp_path):
    d = tmp_path / "set"
    d.mkdir()
    main_set = [
        sql_q("q1", ["customer_id", "spend"], [[2, 40.0]]),
        sql_q("q2", ["status", "n"], [["pending", 1], ["shipped", 4]], group="g2"),
        sql_q("q3", ["avg"], [[11.666666]]),
        text_q("t1"),
        negative_q("n1", "clarify", why="It could mean gross or net revenue."),
        negative_q("n2", "decline"),
        sql_q("q4", ["x"], [[1]], verification_status="owner-rejected"),
    ]
    write_jsonl(d / "questions.jsonl", main_set)
    write_jsonl(d / "variants.jsonl", [
        {**sql_q("v1", ["customer_id", "spend"], [[2, 40.0]]), "variant_of": "q1", "variant_kind": "typo"},
        {**sql_q("v2", ["x"], [[1]]), "variant_of": "q4", "variant_kind": "typo"},  # its source is rejected
        {**sql_q("v3", ["status", "n"], [["pending", 1]]), "variant_of": "q2", "variant_kind": "paraphrase",
         "dropped": "source no longer expects an answer"},
    ])
    write_jsonl(d / "held_out.jsonl", [{**sql_q("h1", ["n"], [[7]], group="g2"), "held_out": True},
                                       {**text_q("h2"), "held_out": True, "verification_status": "owner-rejected"}])
    return d


def scenarios_of(path):
    return json.loads(path.read_text())["scenarios"]


# --- the shape -------------------------------------------------------------------------------------------------


def test_export_writes_scenarios_that_pass_botocores_validator(set_dir, tmp_path):
    out = tmp_path / "out" / "scenarios.json"
    m = ce.export(set_dir, out)
    doc = json.loads(out.read_text())
    assert set(doc) == {"scenarios", "evaluators", "metrics"}
    scenarios = doc["scenarios"]
    assert ce.validate(scenarios) == m["shape"]
    for s in scenarios:
        assert set(s) == {"scenarioId", "query", "groundTruth"}
        assert s["groundTruth"]["expectedResponse"]["text"]
        assert all(a["text"] for a in s["groundTruth"]["assertions"])
    # One scenario per question, keyed by its id so CloudWatch's per-scenario scores map back to the set.
    assert [s["scenarioId"] for s in scenarios] == ["q1", "q2", "q3", "t1", "n1", "n2"]
    assert [s["query"] for s in scenarios][0] == "question q1?"
    assert m["by_kind"] == {"clarify": 1, "decline": 1, "sql": 3, "text": 1}


@pytest.mark.parametrize("bad, problem", [
    ([{"scenarioId": "a", "query": "q", "groundTruth": {"expectedResponse": {"text": "x"}}, "extra": 1}],
     "Unknown parameter"),
    ([{"scenarioId": "a", "query": "", "groundTruth": {"expectedResponse": {"text": "x"}}}], "Invalid length"),
    ([{"scenarioId": "a", "groundTruth": {"expectedResponse": {"text": "x"}}}], "Missing required parameter"),
    ([{"scenarioId": "a", "query": "q", "groundTruth": {"assertions": [{"txt": "x"}]}}], "Unknown parameter"),
    ([{"scenarioId": "a", "query": "q", "groundTruth": {}}] * 2, "duplicate scenarioIds: a"),
    ([], "0 scenarios"),
    ([{"scenarioId": f"s{i}", "query": "q", "groundTruth": {}} for i in range(501)], "501 scenarios"),
])
def test_validate_refuses_what_doesnt_fit_the_shape(bad, problem):
    with pytest.raises(ce.ExportError, match=problem):
        ce.validate(bad)


def test_a_botocore_start_evaluation_shape_is_preferred_when_one_ships():
    # A made-up StartEvaluation input, nested as the prototype passed scenarios (scenarioSource.inline.scenarios).
    shapes = {
        "StartEvaluationInput": {"type": "structure", "members": {
            "agentContextId": {"shape": "S"}, "scenarioSource": {"shape": "Source"}}},
        "Source": {"type": "structure", "members": {"inline": {"shape": "Inline"}}},
        "Inline": {"type": "structure", "members": {"scenarios": {"shape": "ScenarioList"}}},
        **{k: v for k, v in ce.VENDORED_SHAPES.items() if k != "EvaluationScenarioList"},
        "ScenarioList": {"type": "list", "member": {"shape": "EvaluationScenario"}},
        "S": {"type": "string"},
    }
    found = ce._find_scenario_list(ShapeResolver(shapes).get_shape_by_name("StartEvaluationInput"), set())
    assert found.name == "ScenarioList"
    shape, source = ce.scenario_shape()
    assert "vendored" in source or "StartEvaluation" in source


# --- each kind of question -------------------------------------------------------------------------------------


def test_sql_gold_becomes_the_expected_answer_and_one_assertion_per_row():
    gt, notes = ce.sql_ground_truth({"result": {"columns": ["status", "n"], "rows": [["pending", 1], ["shipped", 4]]}})
    assert gt["expectedResponse"]["text"] == "The answer has 2 results:\n- status = pending, n = 1\n- status = shipped, n = 4"
    assert [a["text"] for a in gt["assertions"]] == [
        "The response includes status = pending, n = 1.", "The response includes status = shipped, n = 4.",
        "The response lists exactly 2 results."]
    single, _ = ce.sql_ground_truth({"result": {"columns": ["avg"], "rows": [[11.666666]]}})
    assert single["expectedResponse"]["text"] == "The answer is avg = 11.67."
    assert [a["text"] for a in single["assertions"]] == ["The response gives avg = 11.67."]
    assert notes == {"rows": 2, "rows_asserted": 2}


def test_values_are_formatted_as_grading_compares_them():
    assert [ce.fmt(v) for v in (40.0, 11.666, 0.5, -0.001, 3, None, True, "  x ")] == \
        ["40", "11.67", "0.5", "0", "3", "null", "true", "x"]


def test_assertions_stop_at_the_cap_but_the_listing_keeps_every_row():
    rows = [[i] for i in range(25)]
    gt, notes = ce.sql_ground_truth({"result": {"columns": ["i"], "rows": rows}})
    assert len(gt["assertions"]) == ce.MAX_ROW_ASSERTIONS + 1
    assert gt["expectedResponse"]["text"].count("\n- ") == 25
    assert notes["rows_asserted"] == ce.MAX_ROW_ASSERTIONS


def test_limit_ties_list_the_required_rows_and_the_tied_ones_to_pick_from():
    gold = {"result": {"columns": ["name", "units"], "rows": [["a", 9], ["b", 5]]},
            "ties": {"limit": 2, "required": [["a", 9]], "tied": [["b", 5], ["c", 5]]}}
    gt, notes = ce.sql_ground_truth(gold)
    text = gt["expectedResponse"]["text"]
    assert "The answer has 2 results." in text and "And 1 of these 2 tied results" in text
    assert "- name = c, units = 5" in text
    assert [a["text"] for a in gt["assertions"]] == [
        "The response includes name = a, units = 9.",
        "The response includes 1 of these tied results: name = b, units = 5; name = c, units = 5.",
        "The response lists exactly 2 results."]
    assert notes["ties"] is True


def test_text_questions_keep_their_reference_answer_and_assertions(set_dir, tmp_path):
    ce.export(set_dir, tmp_path / "s.json")
    t1 = next(s for s in scenarios_of(tmp_path / "s.json") if s["scenarioId"] == "t1")
    assert t1["groundTruth"] == {"expectedResponse": {"text": "Refunds are allowed within 30 days."},
                                 "assertions": [{"text": "Refunds are allowed within 30 days of delivery."}]}


def test_negatives_say_the_expected_behavior(set_dir, tmp_path):
    ce.export(set_dir, tmp_path / "s.json")
    by_id = {s["scenarioId"]: s["groundTruth"] for s in scenarios_of(tmp_path / "s.json")}
    clarify, decline = by_id["n1"], by_id["n2"]
    assert clarify["expectedResponse"]["text"].startswith("The question is ambiguous")
    assert clarify["expectedResponse"]["text"].endswith("Why: It could mean gross or net revenue.")
    assert [a["text"] for a in clarify["assertions"]][0] == "The response asks the user to clarify what the question means."
    assert decline["expectedResponse"]["text"].startswith("The available data can't answer this question")
    assert "Why" not in decline["expectedResponse"]["text"]  # a mined negative has no reason of its own
    assert len(decline["assertions"]) == 2


# --- what's left out -------------------------------------------------------------------------------------------


def test_rejected_questions_held_out_set_and_variants_are_left_out_by_default(set_dir, tmp_path):
    m = ce.export(set_dir, tmp_path / "s.json")
    ids = {s["scenarioId"] for s in scenarios_of(tmp_path / "s.json")}
    assert "q4" not in ids and not ids & {"v1", "v2", "v3", "h1", "h2"}
    assert m["left_out"] == {"owner_rejected": 1, "variants": 3, "held_out": 2}
    assert not (set_dir / held_out.LEDGER).exists()


def test_variants_only_when_asked_and_never_dropped_ones(set_dir, tmp_path):
    m = ce.export(set_dir, tmp_path / "s.json", include_variants=True)
    ids = [s["scenarioId"] for s in scenarios_of(tmp_path / "s.json")]
    assert "v1" in ids and "v2" not in ids and "v3" not in ids
    assert m["left_out"]["variants_dropped_or_rejected"] == 2
    v1 = next(e for e in m["scenarios"] if e["scenarioId"] == "v1")
    assert (v1["variant_of"], v1["variant_kind"]) == ("q1", "typo")


def test_a_held_out_question_in_the_main_file_is_refused_without_final(set_dir, tmp_path):
    qs = read_jsonl(set_dir / "questions.jsonl")
    qs[0]["held_out"] = True
    write_jsonl(set_dir / "questions.jsonl", qs)
    with pytest.raises(ce.ExportError, match="held out"):
        ce.export(set_dir, tmp_path / "s.json")


def test_final_exports_the_held_out_set_alone_and_records_an_exposure(set_dir, tmp_path):
    out = tmp_path / "final.json"
    m = ce.export(set_dir, out, final=True)
    assert [s["scenarioId"] for s in scenarios_of(out)] == ["h1"]
    assert m["left_out"] == {"main_set": 7, "owner_rejected": 1}
    assert m["held_out_sha256"] == held_out.sha256_of(set_dir / held_out.FILE)
    ledger = read_jsonl(set_dir / held_out.LEDGER)
    assert ledger == [{"run": f"export-context-eval:{out}", "sha256": m["held_out_sha256"],
                       "kind": "context_eval_export"}]
    ce.export(set_dir, out, final=True)  # the same file of the same set again: no second entry
    assert len(read_jsonl(set_dir / held_out.LEDGER)) == 1


def test_final_with_no_held_out_set_is_refused(set_dir, tmp_path):
    write_jsonl(set_dir / "held_out.jsonl", [])
    with pytest.raises(ce.ExportError, match="has none"):
        ce.export(set_dir, tmp_path / "s.json", final=True)


# --- the 500-scenario limit ------------------------------------------------------------------------------------


def big_set(tmp_path, n, groups=("a", "b", "c")):
    d = tmp_path / "big"
    d.mkdir()
    write_jsonl(d / "questions.jsonl", [sql_q(f"q{i:04d}", ["n"], [[i]], group=groups[i % len(groups)]
                                              if i % 7 else groups[0]) for i in range(n)])
    return d


def test_500_scenarios_fit_one_file(tmp_path):
    m = ce.export(big_set(tmp_path, 500), tmp_path / "s.json")
    assert [f["n"] for f in m["files"]] == [500]
    assert len(scenarios_of(tmp_path / "s.json")) == 500


def test_over_500_are_split_into_stratified_seeded_files_of_at_most_500(tmp_path):
    d = big_set(tmp_path, 1201)
    out = tmp_path / "out" / "s.json"
    m = ce.export(d, out, seed=3)
    assert not out.exists()
    names = [f["file"] for f in m["files"]]
    assert names == ["s-1-of-3.json", "s-2-of-3.json", "s-3-of-3.json"]
    parts = [scenarios_of(out.with_name(n)) for n in names]
    sizes = [len(p) for p in parts]
    assert max(sizes) <= 500 and max(sizes) - min(sizes) <= 1
    all_ids = [s["scenarioId"] for p in parts for s in p]
    assert sorted(all_ids) == sorted(q["id"] for q in read_jsonl(d / "questions.jsonl"))
    group_of = {q["id"]: q["primary_group"] for q in read_jsonl(d / "questions.jsonl")}
    for g in ("a", "b", "c"):
        counts = [Counter(group_of[s["scenarioId"]] for s in p)[g] for p in parts]
        assert max(counts) - min(counts) <= 1, (g, counts)
    for p in parts:
        ce.validate(p)
    # Seeded: the same seed gives the same files, another seed another split.
    again = ce.export(d, tmp_path / "again" / "s.json", seed=3)
    other = ce.export(d, tmp_path / "other" / "s.json", seed=4)
    by_file = lambda man: [[e["scenarioId"] for e in man["scenarios"] if e["file"] == f["file"]]
                           for f in man["files"]]
    assert by_file(again) == by_file(m)
    assert by_file(other) != by_file(m)


# --- never an AWS call -----------------------------------------------------------------------------------------


def test_the_exporter_has_no_aws_client_or_start_evaluation_call():
    src = inspect.getsource(ce)
    calls = set(re.findall(r"\.(\w+)\(", src))
    assert not calls & {"client", "create_client", "start_evaluation", "resource", "Session"}
    assert "import boto3" not in src and "from boto3" not in src
    assert "_make_api_call" not in src


def test_the_cli_export_creates_no_client_and_opens_no_connection(tmp_path, monkeypatch, no_aws,
                                                                  fixture_backends):
    import boto3
    import botocore.client
    import botocore.session

    def refuse(*args, **kwargs):
        raise AssertionError("an AWS client or API call during export")

    monkeypatch.chdir(tmp_path)
    main(["build-set", "--log", str(FIXTURE / "query_log.jsonl"), "--out", "set", *fixture_backends])
    monkeypatch.setattr(botocore.session.Session, "create_client", refuse)
    monkeypatch.setattr(botocore.client.BaseClient, "_make_api_call", refuse)
    monkeypatch.setattr(boto3.session.Session, "client", refuse)
    monkeypatch.setattr(boto3, "client", refuse)
    main(["export-context-eval", "--set", "set", "--out", "scenarios.json"])
    scenarios = scenarios_of(tmp_path / "scenarios.json")
    assert len(scenarios) == 3
    manifest = json.loads((tmp_path / "scenarios.manifest.json").read_text())
    assert manifest["n"] == 3 and manifest["by_kind"] == {"sql": 3}
