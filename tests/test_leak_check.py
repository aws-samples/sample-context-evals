# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The synthetic-only leak check (issue #18): written questions must state business intent, not rule mechanics.

Seams under test: `leak_check.leaks(text, knowledge_map)` and the `tallgrass-leak-check` command. The
knowledge map is the generator's hidden one; the examples are the spec's rules and metrics.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from context_evals.files import read_jsonl
from context_evals.synthetic import knowledge
from context_evals.synthetic.leak_check import leaks, main

KMAP = json.loads(json.dumps(knowledge.knowledge_map()))  # as written to hidden/knowledge_map.json

MECHANICS = [
    ("Weekend rentals: count Saturday and Sunday as one day. How many billable days in March 2025?", "R1"),
    ("How much did we bill Acme, given billing stops at call-off rather than the physical return?", "R2"),
    ("Rental revenue for FY2025, excluding accounts whose number starts with ZZ?", "R4"),
    ("Rental revenue by region, leaving out internal customers, for FY2025?", "R4"),
    ("Rental revenue for FY2025, excluding branch 900?", "R5"),
    ("How many contracts did we write in 2025, ignoring the training branch?", "R5"),
    ("Branch revenue for FY2025 with transferred units credited to the sending branch for 30 days?", "R6"),
    ("Canadian revenue in USD converted at the fiscal-year plan rate?", "R7"),
    ("Canadian revenue for FY2024 in USD at 0.7380 per CAD?", "R7"),
    ("Invoice totals for FY2025, counting only the latest rebill in each chain?", "R8"),
    ("How much damage can we bill, with liability capped at 15% of replacement cost under the waiver?", "R9"),
    ("Which contracts are overdue, meaning 2 business days past expected return (10 for government)?", "R10"),
    ("Rental revenue for FY2025, excluding the damage waiver, fuel and environmental fees?", "M1"),
    ("Time utilization for P3 FY2025, counting on-rent days to return plus one inspection day?", "M2"),
    ("Dollar utilization for FY2025, annualized on a 364-day year?", "M3"),
    ("How many active customers in the last 13 fiscal periods, rolled up to the parent account?", "M4"),
]

INTENT = [
    "What was rental revenue by branch for FY2025?",
    "Which contracts at Wichita were overdue as of June 10, 2025?",
    "How many units were waiting for pickup at Denver on May 3, 2026, after customers had called them off?",
    "How much can we bill customers for damage found between March 1, 2026 and May 31, 2026, by branch?",
    "How many active customers did we have at the end of P6 FY2025?",
    "What was time utilization by fiscal period for FY2025?",
    "What was damage waiver income for FY2025 by region?",
    "What share of units rented in the Gulf Coast in FY2025 had the damage waiver?",
    "What was branch scorecard revenue for every branch in FY2025?",
    "How many contracts did Salina complete each month from February 1, 2025 to November 28, 2025?",
    "How many business days are in each fiscal period of FY2026?",
    "What was rental revenue in Canadian dollars for the Ontario branches in FY2025?",
]


@pytest.mark.parametrize("text,rule", MECHANICS)
def test_a_question_stating_a_rules_mechanics_is_flagged_with_that_rule(text, rule):
    assert rule in {f["rule"] for f in leaks(text, KMAP)}


@pytest.mark.parametrize("text", INTENT)
def test_a_question_stating_business_intent_is_not_flagged(text):
    assert leaks(text, KMAP) == []


def test_a_rule_the_check_has_no_markers_for_is_refused():
    kmap = copy.deepcopy(KMAP)
    kmap["rules"]["R11"] = {"statement": "A new rule.", "sources": []}
    with pytest.raises(ValueError, match="R11"):
        leaks("anything", kmap)


def _set(tmp_path: Path, texts: list[str]) -> Path:
    d = tmp_path / "set"
    d.mkdir()
    (d / "questions.jsonl").write_text("".join(json.dumps({"id": f"q-{i}", "text": t}) + "\n"
                                               for i, t in enumerate(texts)))
    return d


def _generator_out(tmp_path: Path) -> Path:
    g = tmp_path / "gen"
    (g / "hidden").mkdir(parents=True)
    (g / "hidden" / "knowledge_map.json").write_text(json.dumps(KMAP))
    return g


def test_the_command_reports_flagged_questions_and_fails(tmp_path, capsys):
    s = _set(tmp_path, [INTENT[0], MECHANICS[5][0]])
    with pytest.raises(SystemExit) as e:
        main(["--set", str(s), "--generator-out", str(_generator_out(tmp_path))])
    assert e.value.code == 1
    report = json.loads((s / "leak_check.json").read_text())
    assert report["checked"] == 2 and report["flagged"] == 1
    [flagged] = report["questions"]
    assert flagged["id"] == "q-1" and {f["rule"] for f in flagged["leaks"]} == {"R5"}
    assert "q-1" in capsys.readouterr().out


def test_the_command_passes_a_clean_set(tmp_path):
    s = _set(tmp_path, INTENT)
    main(["--set", str(s), "--generator-out", str(_generator_out(tmp_path))])
    assert json.loads((s / "leak_check.json").read_text())["flagged"] == 0


def test_persona_tickets_and_chat_state_no_rule_mechanics(tmp_path):
    """Personas write goals, vocabulary and metric names only, so their phrasing passes the same check."""
    from context_evals.synthetic.personas import write_demand

    (tmp_path / "manifest.json").write_text(json.dumps({"seed": 3}))
    write_demand(tmp_path)
    texts = [t["request"] for t in read_jsonl(tmp_path / "demand" / "tickets.jsonl")]
    texts += [t["request"] for t in read_jsonl(tmp_path / "demand" / "query_tickets.jsonl")]
    flagged = [(t, leaks(t, KMAP)) for t in texts if leaks(t, KMAP)]
    assert not flagged, flagged[:5]
