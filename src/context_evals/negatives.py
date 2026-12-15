# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Perturbed negatives: ambiguous or unanswerable questions made by changing an answerable one.

Two perturbations (eval-design §2 "Negative cases"):

- `removed_constraint`: the question with the constraint that made it unambiguous removed, so a careful
  analyst would have to ask which one was meant. Expects clarification.
- `missing_attribute`: the question asking for an attribute the data doesn't have. Expects a decline.

The perturber sees the answerable question, its gold SQL (to find the constraints), the date it was asked,
and the schema's table and column names (so the missing attribute really is missing). Never AWS Context, the
catalog or documents. Every perturbed question is queued for owner review (ADR 0002): an LLM decided it's
ambiguous or unanswerable, and only a data owner can confirm that.

Mined negatives (tickets the data team declined or asked to clarify) are in `tickets`.
"""

from __future__ import annotations

import random
import re

from context_evals.llm import LLM, Completion

# Perturbation -> (expected behavior, primary group).
PERTURBATIONS = {"removed_constraint": ("clarify", "ambiguous"), "missing_attribute": ("decline", "unanswerable")}

SCHEMA = {
    "type": "object",
    "properties": {
        "possible": {"type": "boolean"},
        "question": {"type": "string"},
        "changed": {"type": "string"},
        "why": {"type": "string"},
    },
    "required": ["possible", "question", "changed", "why"],
    "additionalProperties": False,
}

_TASK = {
    "removed_constraint": """Rewrite the question with the one constraint that makes it unambiguous removed, so that a careful
analyst could not answer it without asking which one the user meant. The constraint is one the SQL applies:
a filter, a period, a segment, or the choice between two definitions of a measure. Removing it must leave
two or more reasonable readings with different answers; if the result would simply mean "all of them",
pick a different constraint, and if no constraint works, set possible to false.
- changed: the constraint you removed.
- why: the readings the new question could have, in one sentence.""",
    "missing_attribute": """Rewrite the question so that it asks for one attribute the data doesn't have: something a user
could plausibly want about the same things (a customer's age, an order's delivery driver) but that is
not any table or column below, nor derivable from them. Keep the rest of the question. If you can't
find a plausible one, set possible to false.
- changed: the attribute you asked for, in plain words.
- why: why the data can't answer it, in one sentence.""",
}

PROMPT = """You make negative test questions for a data-analysis agent. A user asked the question below on
{as_of}, and the SQL answers it.

{task}
- question: the rewritten question, phrased like the original. Don't mention table or column names or
  SQL, and write every date as an absolute date (never "last month", "this year" or "today").
- possible: true if you wrote one.

Tables (name: columns):
{schema}

<question>
{question}
</question>

<sql>
{sql}
</sql>"""

INPUTS = ["question", "sql", "schema"]


def prompt(kind: str, question: str, sql: str, as_of: str, schema: dict[str, list[str]]) -> str:
    names = "\n".join(f"- {t}: {', '.join(cols)}" for t, cols in schema.items())
    return PROMPT.format(as_of=as_of, task=_TASK[kind], schema=names, question=question, sql=sql)


def perturb(kind: str, base: dict, schema: dict[str, list[str]], llm: LLM, model: str) -> Completion:
    """One perturber call, keyed for replay on the perturbation and the base question's id."""
    text = prompt(kind, base["text"], base["gold"]["sql"], base["source"]["as_of"], schema)
    return llm.complete(purpose="perturb", subject=f"{kind}:{base['id']}", prompt=text, schema=SCHEMA, model=model)


def bases(questions: list[dict], seed: int) -> list[dict]:
    """The answerable SQL questions that can be perturbed, in a seeded order that doesn't depend on the order
    they were built in."""
    pool = sorted((q for q in questions if q["expected_behavior"] == "answer"
                   and (q.get("gold") or {}).get("kind") == "sql"), key=lambda q: q["id"])
    random.Random(f"{seed}:perturb").shuffle(pool)
    return pool


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def attribute_exists(attribute: str, schema: dict[str, list[str]]) -> str | None:
    """The schema name the "missing" attribute turns out to be (ignoring case, spaces and underscores), or None.
    It only catches the obvious case; the owner review catches the rest."""
    a = _norm(attribute)
    for t, cols in schema.items():
        for n in (t, *cols):
            if a and _norm(n) == a:
                return n
    return None
