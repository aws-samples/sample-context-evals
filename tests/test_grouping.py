# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The LLM grouper: one primary group per question (the hardest capability), in batched calls."""

import json

import pytest

from context_evals.grouping import GROUPS, Grouping, LlmGrouper
from context_evals.llm import ReplayLLM
from context_evals.querylog import Candidate


def candidate(sql, nearby=""):
    return Candidate(fingerprint=sql.lower(), sql=sql, nearby_text=nearby, source="test",
                     timestamp="2026-11-02T09:00:00Z", runs=1, distinct_users=1)


class Spy:
    """Passes completions to a replay cassette and keeps every request."""

    def __init__(self, inner):
        self.inner, self.calls = inner, []

    def complete(self, **kw):
        self.calls.append(kw)
        return self.inner.complete(**kw)


def cassette(tmp_path, batches):
    """One hand-written grouper response per batch: (candidates, capabilities per candidate)."""
    path = tmp_path / "cassette.jsonl"
    path.write_text("".join(json.dumps({
        "request": {"kind": "complete", "purpose": "group", "model": "sonnet",
                    "subject": "\n".join(c.fingerprint for c in cands)},
        "response": {"output": {"items": [{"id": i + 1, "capabilities": caps} for i, caps in enumerate(labels)]},
                     "cost_usd": 0.01},
    }) + "\n" for cands, labels in batches))
    return Spy(ReplayLLM(path))


def test_the_primary_group_is_the_hardest_capability_and_the_rest_are_secondary_tags(tmp_path):
    a = candidate("SELECT SUM(o.total) FROM orders o JOIN customers c ON o.customer_id = c.customer_id")
    b = candidate("SELECT COUNT(*) FROM orders")
    c = candidate("SELECT region FROM customers WHERE segment_cd NOT IN ('INT')")
    llm = cassette(tmp_path, [([a, b, c], [["join", "governed-metric"], ["single-table"],
                                          ["single-table", "business-rule", "join"]])])
    groups = LlmGrouper(llm)([a, b, c])
    assert groups[a.fingerprint] == Grouping("governed-metric", ("join",))
    assert groups[b.fingerprint] == Grouping("single-table", ())
    assert groups[c.fingerprint] == Grouping("business-rule", ("join", "single-table"))


# eval-design §2: unanswerable or ambiguous > SQL plus documents > documents > business rule > governed metric
# > join > single-table.
DESIGN_ORDER = ["unanswerable", "ambiguous", "sql-plus-documents", "documents", "business-rule",
                "governed-metric", "join", "single-table"]


@pytest.mark.parametrize("harder, easier", [(DESIGN_ORDER[i], DESIGN_ORDER[j])
                                            for i in range(len(DESIGN_ORDER)) for j in range(i + 1, len(DESIGN_ORDER))])
def test_precedence_follows_the_design_order(tmp_path, harder, easier):
    q = candidate("SELECT 1")
    llm = cassette(tmp_path, [([q], [[easier, harder]])])
    assert LlmGrouper(llm)([q])[q.fingerprint] == Grouping(harder, (easier,))
    assert set(GROUPS) == set(DESIGN_ORDER)


def test_candidates_are_grouped_many_per_call(tmp_path):
    cands = [candidate(f"SELECT {i} FROM orders") for i in range(5)]
    llm = cassette(tmp_path, [(cands[0:2], [["single-table"]] * 2), (cands[2:4], [["join"]] * 2),
                              (cands[4:], [["governed-metric"]])])
    grouper = LlmGrouper(llm, batch_size=2)
    groups = grouper(cands)
    assert [groups[c.fingerprint].primary for c in cands] == [
        "single-table", "single-table", "join", "join", "governed-metric"]
    assert len(llm.calls) == 3
    # Every candidate's SQL is in its batch's prompt.
    assert all(c.sql in llm.calls[i // 2]["prompt"] for i, c in enumerate(cands))
    assert grouper.config == {"kind": "llm", "model": "sonnet", "model_id": "claude-sonnet-5-5", "batch_size": 2}
    assert (grouper.stats["calls"], grouper.stats["cost_usd"]) == (3, pytest.approx(0.03))


def test_a_candidate_the_llm_leaves_out_or_gives_no_known_group_is_ungrouped(tmp_path):
    cands = [candidate(f"SELECT {i} FROM orders") for i in range(3)]
    path = tmp_path / "c.jsonl"
    path.write_text(json.dumps({
        "request": {"kind": "complete", "purpose": "group", "model": "sonnet",
                    "subject": "\n".join(c.fingerprint for c in cands)},
        "response": {"output": {"items": [{"id": 1, "capabilities": ["join"]}, {"id": 2, "capabilities": []},
                                          {"id": 9, "capabilities": ["join"]}]}},
    }) + "\n")
    grouper = LlmGrouper(ReplayLLM(path))
    groups = grouper(cands)
    assert [groups[c.fingerprint].primary for c in cands] == ["join", None, None]
    assert grouper.stats["ungrouped"] == 2


def test_the_grouper_sees_the_sql_and_nearby_text(tmp_path):
    q = candidate("SELECT SUM(total) FROM orders", nearby="Revenue tile on the regional dashboard")
    llm = cassette(tmp_path, [([q], [["governed-metric"]])])
    LlmGrouper(llm)([q])
    assert q.sql in llm.calls[0]["prompt"]
    assert q.nearby_text in llm.calls[0]["prompt"]
