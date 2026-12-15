# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""build-set's second question source and its negatives (#10): tickets and chat become text questions with
atomic assertions, or mined negatives; answerable SQL questions are perturbed into negatives. Every
perturbed question is queued for owner review.

Replays the placeholder cassette (the SQL questions) with fixtures/tickets/cassette.jsonl (the ticket writer
and the perturber), so nothing calls a model."""

import dataclasses
import json
import math

import pytest

from context_evals import judge, tickets
from context_evals.backends import make_backends
from context_evals.builder import build_set
from context_evals.cli import main
from context_evals.files import read_jsonl
from context_evals.grading import outcome
from context_evals.grouping import LlmGrouper
from context_evals.llm import ReplayLLM

from conftest import FIXTURE, KNOWLEDGE

TICKETS = FIXTURE.parent / "tickets"


class Spy:
    def __init__(self, inner):
        self.inner, self.calls = inner, []

    def complete(self, **kw):
        self.calls.append(kw)
        return self.inner.complete(**kw)

    def run_agent(self, *a, **kw):
        return self.inner.run_agent(*a, **kw)


def cassette(tmp_path):
    both = tmp_path / "cassette.jsonl"
    both.write_text((FIXTURE / "cassette.jsonl").read_text() + (TICKETS / "cassette.jsonl").read_text())
    return both


def build(tmp_path, perturbed=0, tickets_path=TICKETS / "tickets.jsonl", **knowledge):
    backends = make_backends(f"duckdb:{FIXTURE / 'seed.sql'}", None, **knowledge)
    spy = Spy(ReplayLLM(cassette(tmp_path)))
    backends = dataclasses.replace(backends, llm=spy)
    out = tmp_path / "set"
    qs = build_set(FIXTURE / "query_log.jsonl", out, backends, grouper=LlmGrouper(spy), tickets_path=tickets_path,
                   perturbed=perturbed)
    return ({q["id"]: q for q in qs}, read_jsonl(out / "build_log.jsonl"),
            json.loads((out / "build_config.json").read_text()), spy, out)


def by_ticket(questions):
    return {q["source"]["id"]: q for q in questions.values() if q["source"]["kind"] in ("ticket", "chat")}


def test_answered_tickets_and_chat_become_text_questions_with_atomic_assertions(tmp_path, no_aws):
    questions, _, config, _, _ = build(tmp_path)
    t = by_ticket(questions)
    refund, regions = t["TKT-101"], t["C-7"]
    assert refund["gold"] == {
        "kind": "text",
        "reference_answer": "Shipped orders can be refunded within 30 days of delivery, to the original payment method.",
        "assertions": ["A shipped order can be refunded within 30 days of delivery.",
                       "The refund goes to the original payment method."]}
    assert (refund["expected_behavior"], refund["negative"]) == ("answer", None)
    assert (refund["source"]["kind"], regions["source"]["kind"]) == ("ticket", "chat")
    assert refund["source"]["as_of"] == "2026-10-20" and refund["source"]["resolution"] == "answered"
    assert (refund["primary_group"], refund["secondary_tags"]) == ("documents", ["business-rule"])
    assert refund["writer_inputs"] == ["request", "reply"]
    assert set(refund["checks"]) == {"question_text", "assertions", "not_duplicate"}
    # The text-answer judge accepts the gold as it is.
    assert judge.text_gold(refund) is refund["gold"]
    # An LLM wrote the gold, so a data owner checks a seeded 10% sample of text questions (at least one).
    text = [q for q in t.values() if q["negative"] is None]
    queued = [q for q in text if q["owner_review"]["queued"]]
    assert len(queued) == math.ceil(0.1 * len(text))
    for q in text:
        expected = (({"queued": True, "reasons": ["text_gold"]}, "needs-owner-review") if q in queued
                    else ({"queued": False, "reasons": []}, "auto-checked"))
        assert (q["owner_review"], q["verification_status"]) == expected
    assert [e for e in config["owner_review_queue"] if e["reasons"] == ["text_gold"]] == \
        [{"id": q["id"], "reasons": ["text_gold"]} for q in queued]
    assert config["tickets"]["text_gold_sample"]["queued"] == sorted(q["id"] for q in queued)
    # Query-log users never reach the questions.
    assert "dana" not in json.dumps(refund)


def test_mined_negatives_are_tagged_mined_and_expect_what_the_data_team_did(tmp_path, no_aws):
    questions, _, config, spy, _ = build(tmp_path)
    t = by_ticket(questions)
    declined, unclear = t["TKT-102"], t["C-9"]
    assert declined["negative"] == {"origin": "mined", "resolution": "declined"}
    assert (declined["expected_behavior"], declined["primary_group"], declined["gold"]) == \
        ("decline", "unanswerable", None)
    assert declined["secondary_tags"] == ["single-table"]
    assert unclear["negative"] == {"origin": "mined", "resolution": "clarification_requested"}
    assert (unclear["expected_behavior"], unclear["primary_group"]) == ("clarify", "ambiguous")
    # The data team's own decision, so it isn't queued.
    assert declined["verification_status"] == "auto-checked"
    assert declined["owner_review"] == {"queued": False, "reasons": []}
    assert config["tickets"]["mined_negatives"] == 2 and config["tickets"]["text_questions"] == 2
    # The negative's writer never sees the reply, so the clarification can't resolve the ambiguity.
    prompts = {c["subject"]: c["prompt"] for c in spy.calls if c["purpose"] == "write_text_question"}
    assert "shipped orders only" not in prompts["chat:C-9"]
    assert "Which customer do you mean" not in prompts["chat:C-9"]
    assert "original payment method" in prompts["ticket:TKT-101"]
    # Graded on answer status alone.
    assert outcome(unclear, {"answer_status": "needs_clarification"})[0] == "correct"
    assert outcome(unclear, {"answer_status": "cannot_answer"})[0] == "wrong_abstention"
    assert outcome(declined, {"answer_status": "answered", "result": None})[0] == "confident_error"


def test_unusable_and_rejected_records_are_logged_and_only_usable_ones_count_as_demand(tmp_path, no_aws):
    questions, log, config, _, out = build(tmp_path)
    excluded = {e["ticket"]: e for e in log if e.get("ticket") and e["status"] == "excluded"}
    assert excluded["TKT-103"]["check"] == "usable"
    assert (excluded["TKT-104"]["check"], excluded["TKT-104"]["reason"]) == \
        ("question_text", "question names a table or column: customer_id")
    assert config["tickets"]["excluded"] == {"usable": 1, "question_text": 1}
    assert (config["tickets"]["read"], config["tickets"]["usable"]) == (6, 5)
    # 3 query-log users and the 5 usable records' askers; TKT-104 is demand even though its question was rejected.
    share = json.loads((out / "traffic_share.json").read_text())
    assert share["total_distinct_users"] == 8
    groups = {g["primary_group"]: g for g in share["groups"]}
    assert groups["documents"]["distinct_users"] == 2
    # Every question in a group carries that group's share.
    for q in questions.values():
        assert q["traffic_weight"] == groups[q["primary_group"]]["share"]


def test_perturbed_negatives_are_tagged_expect_an_abstention_and_are_all_queued_for_owner_review(tmp_path, no_aws):
    questions, log, config, _, _ = build(tmp_path, perturbed=6)
    perturbed = [q for q in questions.values() if q["source"]["kind"] == "perturbed"]
    sql = {q["id"]: q for q in questions.values() if q["source"]["kind"] == "query_history"}
    assert len(perturbed) == 4
    for q in perturbed:
        assert q["negative"]["origin"] == "perturbed"
        assert q["gold"] is None
        assert q["negative"]["base_id"] in sql
        assert q["owner_review"] == {"queued": True, "reasons": ["perturbed"]}
        assert q["verification_status"] == "needs-owner-review"
        assert {"id": q["id"], "reasons": ["perturbed"]} in config["owner_review_queue"]
        assert q["writer_inputs"] == ["question", "sql", "schema"]
        expected = {"removed_constraint": ("clarify", "ambiguous"), "missing_attribute": ("decline", "unanswerable")}
        assert (q["expected_behavior"], q["primary_group"]) == expected[q["negative"]["perturbation"]]
    region = next(q for q in perturbed if q["text"].endswith("in the region?"))
    assert region["negative"]["changed"] == "the north region"
    assert region["expected_behavior"] == "clarify"
    email = next(q for q in perturbed if "email" in q["text"])
    assert (email["expected_behavior"], email["negative"]["perturbation"]) == ("decline", "missing_attribute")
    # One base had no constraint to remove; one "missing" attribute was a real column.
    assert config["perturbation"]["excluded"] == {"perturbable": 1, "changed": 1}
    assert config["perturbation"]["shortfall"] == 2
    bad = next(e for e in log if e.get("check") == "changed")
    assert bad["reason"] == "the missing attribute is in the schema: customer_id"


def test_perturbations_split_evenly_and_use_distinct_bases_first(tmp_path, no_aws):
    questions, _, config, _, _ = build(tmp_path, perturbed=2, tickets_path=None)
    perturbed = [q for q in questions.values() if q["source"]["kind"] == "perturbed"]
    assert sorted(q["negative"]["perturbation"] for q in perturbed) == ["missing_attribute", "removed_constraint"]
    assert len({q["negative"]["base_id"] for q in perturbed}) == 2
    assert config["perturbation"]["by_perturbation"] == {"removed_constraint": {"wanted": 1, "made": 1},
                                                         "missing_attribute": {"wanted": 1, "made": 1}}
    assert config["tickets"] is None


def test_the_ticket_writer_never_sees_the_catalog_or_documents(tmp_path, no_aws):
    _, _, _, spy, _ = build(tmp_path, perturbed=2, catalog=KNOWLEDGE / "catalog.json",
                            documents=KNOWLEDGE / "documents")
    catalog = json.loads((KNOWLEDGE / "catalog.json").read_text())
    descriptions = [*catalog["glossary"].values(), *(t["description"] for t in catalog["tables"].values())]
    for c in spy.calls:
        if c["purpose"] in ("write_text_question", "perturb"):
            assert "<catalog>" not in c["prompt"]
            assert "Customers are assigned to one region when they sign up" not in c["prompt"]  # TKT-1.md
            for d in descriptions:
                assert d not in c["prompt"]


def test_build_set_cli_takes_tickets_and_perturbed(tmp_path, no_aws, capsys):
    out = tmp_path / "set"
    main(["build-set", "--log", str(FIXTURE / "query_log.jsonl"), "--tickets", str(TICKETS / "tickets.jsonl"),
          "--perturbed", "2", "--variant-fraction", "0", "--held-out", "0", "--out", str(out), "--sql", f"duckdb:{FIXTURE / 'seed.sql'}",
          "--llm", f"replay:{cassette(tmp_path)}"])
    qs = read_jsonl(out / "questions.jsonl")
    kinds = sorted(q["source"]["kind"] for q in qs)
    assert kinds == ["chat", "chat", "perturbed", "perturbed", "query_history", "query_history", "query_history",
                     "ticket", "ticket"]
    assert "wrote 9 questions" in capsys.readouterr().out


@pytest.mark.parametrize("record, why", [
    ({"channel": "ticket", "request": "q?"}, "missing 'resolution'"),
    ({"channel": "email", "request": "q?", "resolution": "declined"}, "channel 'email'"),
    ({"channel": "chat", "request": "q?", "resolution": "ignored"}, "resolution 'ignored'"),
    ({"channel": "chat", "request": "q?", "resolution": "answered"}, "needs the data team's 'reply'"),
    ({"channel": "chat", "resolution": "declined"}, "missing 'request'"),
])
def test_a_malformed_ticket_record_is_refused_with_its_line(tmp_path, record, why):
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps({"channel": "chat", "request": "ok?", "resolution": "declined"}) + "\n"
                    + json.dumps(record) + "\n")
    with pytest.raises(tickets.TicketFormatError, match=rf"line 2: .*{why}"):
        tickets.read(path)


def test_ticket_ids_must_be_unique_and_default_to_the_request_hash(tmp_path):
    path = tmp_path / "t.jsonl"
    rec = {"channel": "chat", "request": "ok?", "resolution": "declined"}
    path.write_text(json.dumps(rec) + "\n")
    assert len(tickets.read(path)[0].id) == 12
    path.write_text(json.dumps(rec) + "\n" + json.dumps(rec) + "\n")
    with pytest.raises(tickets.TicketFormatError, match="appears twice"):
        tickets.read(path)


@pytest.mark.parametrize("gold, why", [
    ({"reference_answer": "", "assertions": ["a"]}, "no reference answer"),
    ({"reference_answer": "r", "assertions": []}, "no assertions"),
    ({"reference_answer": "r", "assertions": ["a", ""]}, "an assertion is empty"),
    ({"reference_answer": "r", "assertions": ["A fact.", "a fact."]}, "an assertion is repeated"),
    ({"reference_answer": "r", "assertions": ["a", "b"]}, None),
])
def test_text_gold_needs_a_reference_answer_and_distinct_non_empty_assertions(gold, why):
    assert tickets.assertions_check(gold) == why
