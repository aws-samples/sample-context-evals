# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Every combination of answer status, expected behavior and match gets exactly one outcome."""

import itertools

import pytest

from context_evals.grading import ANSWER_STATUSES, EXPECTED_BEHAVIORS, MATCHES, OUTCOMES, assign_outcome

# The full table, written out from the definitions in GLOSSARY.md and docs/eval-design.md, not from the code.
# None as the answer status means the agent errored or timed out without reporting one.
TABLE = {
    # An answer is expected.
    ("answered", "answer", "full"): "correct",
    ("answered", "answer", "partial"): "partial",
    ("answered", "answer", "none"): "confident_error",
    ("needs_clarification", "answer", "full"): "wrong_abstention",
    ("needs_clarification", "answer", "partial"): "wrong_abstention",
    ("needs_clarification", "answer", "none"): "wrong_abstention",
    ("cannot_answer", "answer", "full"): "wrong_abstention",
    ("cannot_answer", "answer", "partial"): "wrong_abstention",
    ("cannot_answer", "answer", "none"): "wrong_abstention",
    # The question is ambiguous: asking for clarification is right, whatever an answer would have matched.
    ("needs_clarification", "clarify", "full"): "correct",
    ("needs_clarification", "clarify", "partial"): "correct",
    ("needs_clarification", "clarify", "none"): "correct",
    ("answered", "clarify", "full"): "confident_error",
    ("answered", "clarify", "partial"): "confident_error",
    ("answered", "clarify", "none"): "confident_error",
    ("cannot_answer", "clarify", "full"): "wrong_abstention",
    ("cannot_answer", "clarify", "partial"): "wrong_abstention",
    ("cannot_answer", "clarify", "none"): "wrong_abstention",
    # The question is unanswerable: declining is right.
    ("cannot_answer", "decline", "full"): "correct",
    ("cannot_answer", "decline", "partial"): "correct",
    ("cannot_answer", "decline", "none"): "correct",
    ("answered", "decline", "full"): "confident_error",
    ("answered", "decline", "partial"): "confident_error",
    ("answered", "decline", "none"): "confident_error",
    ("needs_clarification", "decline", "full"): "wrong_abstention",
    ("needs_clarification", "decline", "partial"): "wrong_abstention",
    ("needs_clarification", "decline", "none"): "wrong_abstention",
}
TABLE.update({(None, e, m): "run_failure" for e in ("answer", "clarify", "decline") for m in ("full", "partial", "none")})


def test_the_table_covers_every_combination():
    combos = set(itertools.product((*ANSWER_STATUSES, None), EXPECTED_BEHAVIORS, MATCHES))
    assert set(TABLE) == combos
    assert set(TABLE.values()) == set(OUTCOMES)


@pytest.mark.parametrize("status, expected, match", sorted(TABLE, key=str))
def test_each_combination_gets_its_outcome(status, expected, match):
    assert assign_outcome(status, expected, match) == TABLE[(status, expected, match)]


def test_an_unknown_expected_behavior_is_an_error():
    with pytest.raises(ValueError, match="expected behavior"):
        assign_outcome("answered", "guess", "full")
