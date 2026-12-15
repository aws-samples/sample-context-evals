# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The automatic checks on gold (eval-design §2 "Verification", ADR 0002).

Every SQL question passes these before it enters the eval set, cheapest first:

- `gold_runs`: the gold query runs (`gold.freeze`).
- `same_result_twice`: running it again gives the same result set.
- `result_size`: the result isn't empty (no rows, or only NULLs) or trivially large (more rows than
  `MAX_GOLD_ROWS`).
- `question_text`: the written question names no table or column and has no relative date (`writer.check`).
- `not_duplicate`: it isn't a duplicate of a question already in the set.
- `round_trip`: a separate LLM writes SQL from the question alone, and its result set matches gold.

A question that fails any check but the round trip is excluded and replaced from its group, and the build log
names the check. One that fails only the round trip stays in the set as needs-owner-review, queued for a data
owner: excluding it would drop the questions that hinge on business rules and governed definitions, which
the round trip can't know, and bias the set toward the floor arm (ADR 0002 addendum).
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass

from context_evals import querylog, writer
from context_evals.backends import SqlEngine, SqlError
from context_evals.grading import result_sets_match
from context_evals.judge import family
from context_evals.knowledge import FileCatalog
from context_evals.llm import LLM


CHECKS = ("gold_runs", "same_result_twice", "result_size", "question_text", "not_duplicate", "round_trip")


# The checks whose failure excludes a question. A round-trip failure keeps it, queued for owner review.
EXCLUDING = CHECKS[:-1]


def verification_status(results: dict[str, dict]) -> str | None:
    """The verification status from a question's check results: auto-checked only when every check ran and
    passed; needs-owner-review when only the round trip failed; otherwise None (not checked, which the
    builder never writes, since it excludes those questions)."""
    if not all(results.get(c, {}).get("passed") for c in EXCLUDING) or "round_trip" not in results:
        return None
    return "auto-checked" if results["round_trip"]["passed"] else "needs-owner-review"


# Gold over the agent SQL tool's row limit (arms.MAX_ROWS) is trivially large: an agent couldn't see it all.
MAX_GOLD_ROWS = 100


def result_size(gold: dict, max_rows: int = MAX_GOLD_ROWS) -> str | None:
    """Why the gold result is empty or trivially large, or None."""
    rows = gold["result"]["rows"]
    if not rows:
        return "gold result is empty"
    if all(v is None for r in rows for v in r):
        return "gold result is empty (only NULLs)"
    if len(rows) > max_rows:
        return f"gold result is trivially large: {len(rows)} rows, over the limit of {max_rows}"
    return None


# Word-set overlap (Jaccard) at or above which two questions with the same result count as duplicates.
DUPLICATE_SIMILARITY = 0.8


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def similarity(a: str, b: str) -> float:
    """Jaccard overlap of the two questions' word sets, case and punctuation ignored."""
    wa, wb = set(_words(a)), set(_words(b))
    return len(wa & wb) / len(wa | wb) if wa | wb else 1.0


def _same_result(a: dict, b: dict) -> bool:
    return result_sets_match(a, b["result"]) and result_sets_match(b, a["result"])


def duplicate_of(text: str, gold: dict, included: list[dict],
                 min_similarity: float = DUPLICATE_SIMILARITY) -> str | None:
    """The id of the question in `included` that this one duplicates, or None.

    A duplicate has the same words as a question already in the set (whatever its result: the set can't
    hold one question with two golds), or the same result set and at least `min_similarity` word overlap.
    The same result alone isn't enough, because small results (a single count) coincide by chance."""
    for q in included:
        if _words(text) == _words(q["text"]):
            return q["id"]
        if ((q.get("gold") or {}).get("kind") == "sql" and similarity(text, q["text"]) >= min_similarity
                and _same_result(gold, q["gold"])):
            return q["id"]
    return None


def text_duplicate_of(text: str, expected_behavior: str, included: list[dict],
                      min_similarity: float = DUPLICATE_SIMILARITY) -> str | None:
    """The id of the question in `included` that a question without SQL gold (a text question or a negative)
    duplicates, or None.

    The same words as any question is a duplicate, as for SQL. With no result set to compare, it's also a
    duplicate at `min_similarity` word overlap with a question that has the same expected behavior and no SQL
    gold. A perturbed question is meant to be close to its base question, but its expected behavior differs,
    so it isn't a duplicate of it."""
    for q in included:
        if _words(text) == _words(q["text"]):
            return q["id"]
        if (q["expected_behavior"] == expected_behavior and (q.get("gold") or {}).get("kind") != "sql"
                and similarity(text, q["text"]) >= min_similarity):
            return q["id"]
    return None


def queued_status(results: dict[str, dict], queued: bool) -> str | None:
    """The verification status of a question with no SQL gold, whose checks are `results`: None unless every
    check ran and passed, then needs-owner-review if it's queued for an owner, otherwise auto-checked."""
    if not results or not all(r.get("passed") for r in results.values()):
        return None
    return "needs-owner-review" if queued else "auto-checked"


# Pinned, so a rebuild uses the same model, and from another family than the writer's default (sonnet).
ROUND_TRIP_MODEL = "global.anthropic.claude-opus-5-5"


class RoundTripConfigError(ValueError):
    """The round-trip model is unpinned or from the question writer's model family."""


def check_round_trip_model(model: str, writer_model: str) -> None:
    """Refuse an unpinned round-trip model, or one from the writer's family: the round trip must be an
    independent reading of the question, not the writer reading its own work."""
    if not any(c.isdigit() for c in model):
        raise RoundTripConfigError(f"round-trip model {model!r} isn't pinned; name a version, e.g. "
                                   f"{ROUND_TRIP_MODEL!r}")
    if family(model) == family(writer_model):
        raise RoundTripConfigError(f"round-trip model {model!r} is the same model family as the question writer "
                                   f"({writer_model!r}); pass a --round-trip-model from another family")


ROUND_TRIP_SCHEMA = {
    "type": "object",
    "properties": {"sql": {"type": "string"}},
    "required": ["sql"],
    "additionalProperties": False,
}

ROUND_TRIP_PROMPT = """You are a data analyst. Today is {as_of}. Write the one SQL query whose result answers
the question below.

Tables (name: columns):
{schema}
{catalog}
SQL rules:
{dialect_notes}

Answer with the query only, in the sql field.

<question>
{question}
</question>"""


@dataclass
class RoundTripResult:
    passed: bool
    sql: str
    reason: str | None
    inputs: list[str]
    cost_usd: float


class RoundTrip:
    """An independent text-to-SQL pass: a separate LLM writes SQL from the question, and its result set
    must match gold (as graded, so LIMIT ties and row order are handled).

    It sees what an analyst given the question would: the question, the schema's table and column names, the
    date the user asked (the clock is pinned to it, as in gold), and, when the writer used the catalog, the
    whole catalog (not only the gold's tables, which would give them away). Never the gold SQL, the nearby
    text, or AWS Context. One call per question, so no question's wording informs another's SQL."""

    def __init__(self, llm: LLM, engine: SqlEngine, model: str = ROUND_TRIP_MODEL,
                 catalog: FileCatalog | None = None, dialect: str | None = None) -> None:
        self.llm, self.engine, self.model, self.catalog, self.dialect = llm, engine, model, catalog, dialect
        self._schema = "\n".join(f"- {t}: {', '.join(cols)}" for t, cols in engine.schema().items())
        self._catalog = writer.catalog_excerpt(catalog, catalog.tables) if catalog is not None else ""

    def __call__(self, question: str, gold: dict, when: dt.datetime, use_catalog: bool) -> RoundTripResult:
        inputs = ["question", "schema"]
        catalog = ""
        if use_catalog and self._catalog:
            inputs.append("catalog")
            catalog = f"\nThe data catalog's descriptions of the tables:\n<catalog>\n{self._catalog}</catalog>\n"
        prompt = ROUND_TRIP_PROMPT.format(as_of=when.date().isoformat(), schema=self._schema, catalog=catalog,
                                          dialect_notes=self.engine.dialect_notes, question=question)
        done = self.llm.complete(purpose="round_trip", subject=question, prompt=prompt, schema=ROUND_TRIP_SCHEMA,
                                 model=self.model)
        sql = (done.output.get("sql") or "").strip().rstrip(";").strip()

        def result(reason: str | None) -> RoundTripResult:
            return RoundTripResult(reason is None, sql, reason, inputs, done.cost_usd)

        if not sql:
            return result("round trip wrote no SQL")
        kind = querylog.statement_kind(sql, self.dialect)
        if kind != "query":  # never executed: LLM-written SQL runs only if it's a single read-only query
            return result(f"round trip's SQL isn't a single read-only query ({kind})")
        sql = writer.pin_clock(sql, when, self.dialect)
        try:
            got = self.engine.execute(sql)
        except SqlError as e:
            return result(f"round trip's SQL failed: {e}")
        if not result_sets_match(gold, got.to_json()):
            return result("round trip's result differs from gold")
        return result(None)


def same_result_twice(gold: dict, engine: SqlEngine) -> str | None:
    """Why the gold isn't repeatable, or None. Compared as graded (row order and LIMIT ties don't matter)."""
    try:
        again = engine.execute(gold["sql"])
    except SqlError as e:
        return f"gold SQL failed the second time it ran: {e}"
    if not result_sets_match(gold, again.to_json()):
        return "gold returned a different result the second time it ran"
    return None
