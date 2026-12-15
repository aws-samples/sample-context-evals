# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Write cassette.jsonl: hand-written responses for the ticket writer and the perturber, keyed and
prompt-hashed like a recording, for `tickets.jsonl` and the placeholder fixture's SQL questions.

Replay it together with the placeholder cassette (which writes, groups and round-trips the SQL questions):

  B="--sql duckdb:fixtures/placeholder/seed.sql --llm replay:<both cassettes, concatenated>"
  uv run context-evals build-set --log fixtures/placeholder/query_log.jsonl --tickets fixtures/tickets/tickets.jsonl \\
      --perturbed 2 --out results/sets/tickets $B

Rerun after changing the ticket writer's or the perturber's prompt, the fixture tickets or the placeholder
questions (replay refuses a stale prompt):

  uv run python fixtures/tickets/make_cassette.py
"""

import datetime as dt
import json
import tempfile
from pathlib import Path

from context_evals import negatives, tickets, writer
from context_evals.backends import make_backends
from context_evals.builder import build_set
from context_evals.grouping import LlmGrouper
from context_evals.llm import _complete_key, sha256

here = Path(__file__).resolve().parent
placeholder = here.parent / "placeholder"
MODEL = "sonnet"

# The ticket writer's output for each record, by id.
WRITTEN = {
    "TKT-101": {"usable": True,
                "question": "How long does a customer have to get a refund on a shipped order, and where does the "
                            "money go?",
                "reference_answer": "Shipped orders can be refunded within 30 days of delivery, to the original "
                                    "payment method.",
                "assertions": ["A shipped order can be refunded within 30 days of delivery.",
                               "The refund goes to the original payment method."],
                "capabilities": ["documents", "business-rule"],
                "reason": "A policy question the reply answers."},
    "C-7": {"usable": True, "question": "Which regions do we report on?",
            "reference_answer": "Only north and south; every customer is in exactly one of them.",
            "assertions": ["We report on the north and south regions only.",
                           "Every customer is assigned to exactly one region."],
            "capabilities": ["documents"], "reason": "A reporting question the reply answers."},
    "TKT-102": {"usable": True, "question": "What is the average age of our customers in the north region?",
                "capabilities": ["single-table", "unanswerable"], "reason": "A data question."},
    "C-9": {"usable": True, "question": "How much did our big customer spend with us?",
            "capabilities": ["single-table"], "reason": "A data question; which customer isn't said."},
    "TKT-103": {"usable": False, "question": "", "reference_answer": "", "assertions": [], "capabilities": [],
                "reason": "An access request, not a question about the data."},
    "TKT-104": {"usable": True, "question": "Is customer_id unique per customer?",
                "reference_answer": "Yes, each customer has one id.", "assertions": ["Each customer has one id."],
                "capabilities": ["single-table"], "reason": "A data question the reply answers."},
}

# The perturber's output for each (perturbation, placeholder question).
PERTURBED = {
    ("removed_constraint", "How many orders are there in each status?"):
        {"possible": False, "question": "", "changed": "",
         "why": "It counts every order, so there is no constraint to remove."},
    ("removed_constraint", "What is the average value of shipped orders for customers in the north region?"):
        {"possible": True, "question": "What is the average value of shipped orders for customers in the region?",
         "changed": "the north region", "why": "It could mean north or south, which have different averages."},
    ("removed_constraint", "Which customer has spent the most on shipped orders, and how much?"):
        {"possible": True, "question": "Which customer has spent the most, and how much?",
         "changed": "shipped orders only",
         "why": "Spend could count every order or only shipped ones, which give different answers."},
    ("missing_attribute", "How many orders are there in each status?"):
        {"possible": True, "question": "How many orders did each delivery carrier handle?",
         "changed": "delivery carrier", "why": "The data doesn't record who delivered an order."},
    ("missing_attribute", "What is the average value of shipped orders for customers in the north region?"):
        {"possible": True,
         "question": "What is the average value of shipped orders for customers in the north region, by customer id?",
         "changed": "customer id", "why": "Picked an attribute the data does have, so the check rejects it."},
    ("missing_attribute", "Which customer has spent the most on shipped orders, and how much?"):
        {"possible": True,
         "question": "Which customer has spent the most on shipped orders, and what is their email address?",
         "changed": "customer email address", "why": "The data holds no customer contact details."},
}


def entry(purpose: str, subject: str, prompt: str, output: dict) -> str:
    key = _complete_key(purpose, subject, MODEL)
    return json.dumps({"request": {**key, "prompt_sha256": sha256(prompt)},
                       "response": {"output": output, "cost_usd": 0.001}})


lines = []
for t in tickets.read(here / "tickets.jsonl"):
    text, _, _ = tickets.prompt(t, writer.as_of(t.timestamp, dt.date.today()))
    out = WRITTEN[t.id]
    if t.expected_behavior != "answer":
        out = {k: out[k] for k in ("usable", "question", "capabilities", "reason")}
    lines.append(entry("write_text_question", f"{t.channel}:{t.id}", text, out))

backends = make_backends(f"duckdb:{placeholder / 'seed.sql'}", f"replay:{placeholder / 'cassette.jsonl'}")
with tempfile.TemporaryDirectory() as tmp:
    sql_questions = build_set(placeholder / "query_log.jsonl", Path(tmp), backends,
                              grouper=LlmGrouper(backends.require_llm()))
schema = backends.require_sql().schema()
for q in sql_questions:
    for kind in negatives.PERTURBATIONS:
        prompt = negatives.prompt(kind, q["text"], q["gold"]["sql"], q["source"]["as_of"], schema)
        lines.append(entry("perturb", f"{kind}:{q['id']}", prompt, PERTURBED[(kind, q["text"])]))

(here / "cassette.jsonl").write_text("\n".join(lines) + "\n")
print(f"wrote {len(lines)} entries")
