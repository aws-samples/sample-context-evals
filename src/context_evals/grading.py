# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The grader behind `grade`: result-set match for SQL questions, the LLM judge (`judge.py`) for text
questions, then one outcome per answer.

Result-set match tolerates:
- rounding: numbers are compared after rounding to 2 decimal places, and ints equal floats;
- column order and names: each gold column is matched to a distinct answer column with the same
  values; extra answer columns are allowed;
- row order, including the order of tied rows: rows are compared as a multiset;
- ties at a LIMIT boundary: when gold froze a tie-extended set, any LIMIT-sized answer made of
  every row ahead of the tie plus rows from the tie group is correct.

A run that returned no answer status (the agent errored or timed out) is a run failure.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from context_evals import judge
from context_evals.backends import Backends
from context_evals.files import read_jsonl, write_jsonl

DECIMALS = 2

OUTCOMES = ("correct", "partial", "confident_error", "wrong_abstention", "run_failure")
ANSWER_STATUSES = ("answered", "needs_clarification", "cannot_answer")
EXPECTED_BEHAVIORS = ("answer", "clarify", "decline")
MATCHES = ("full", "partial", "none")
# The answer status each expected behavior calls for.
WANTED_STATUS = {"answer": "answered", "clarify": "needs_clarification", "decline": "cannot_answer"}


def _norm(v: Any) -> Any:
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        r = round(float(v), DECIMALS)
        return 0.0 if r == 0 else r
    if isinstance(v, str):
        return v.strip()
    return json.dumps(v, sort_keys=True, default=str)


def result_sets_match(gold: dict, answer: dict | None) -> bool:
    """Match an answer's result set against a question's gold (its frozen result and any LIMIT ties)."""
    if answer is None:
        return False
    columns = gold["result"]["columns"]
    a_rows = [tuple(_norm(v) for v in r) for r in answer["rows"]]
    ties = gold.get("ties")
    if ties:
        required = Counter(tuple(_norm(v) for v in r) for r in ties["required"])
        tied = Counter(tuple(_norm(v) for v in r) for r in ties["tied"])
        n_rows, pool = ties["limit"], required + tied

        def accept(rows: Counter) -> bool:
            rest = rows - required
            return not (required - rows) and not (rest - tied)
    else:
        pool = Counter(tuple(_norm(v) for v in r) for r in gold["result"]["rows"])
        n_rows = sum(pool.values())

        def accept(rows: Counter) -> bool:
            return rows == pool

    n_gold, n_ans = len(columns), len(answer["columns"])
    if len(a_rows) != n_rows or n_ans < n_gold:
        return False
    if not a_rows:
        return True  # both empty, with enough columns
    # Prune column mappings: an answer column's values must fit within a gold column's values.
    g_cols = [Counter(r[j] for r in pool.elements()) for j in range(n_gold)]
    a_cols = [Counter(r[k] for r in a_rows) for k in range(n_ans)]
    candidates = [[k for k in range(n_ans) if not (a_cols[k] - g_cols[j])] for j in range(n_gold)]

    def search(j: int, used: list[int]) -> bool:
        if j == n_gold:
            return accept(Counter(tuple(r[k] for k in used) for r in a_rows))
        return any(search(j + 1, used + [k]) for k in candidates[j] if k not in used)

    return search(0, [])


def matcher_version() -> str:
    """The result-set matcher's version: a hash of its code and tolerances, recorded on each outcome it grades
    so a check of the matcher against human grades (#33) can tell when the matcher changed since."""
    import hashlib
    import inspect

    src = f"{DECIMALS}\n{inspect.getsource(_norm)}\n{inspect.getsource(result_sets_match)}"
    return hashlib.sha256(src.encode()).hexdigest()[:16]


def assign_outcome(answer_status: str | None, expected_behavior: str, match: str) -> str:
    """The one outcome for an answer, from its answer status, the question's expected behavior and how
    well the answer matched gold ("full", "partial" or "none"; ignored unless an answer was expected).

    - No answer status (the agent errored or timed out): run failure.
    - An abstention that matches the expected behavior is correct, and answering a question that
      expected an abstention is a confident error.
    - Abstaining the wrong way (declining an ambiguous question, or asking for clarification on an
      unanswerable one) is a wrong abstention, the same as abstaining when an answer was expected.
    """
    if expected_behavior not in EXPECTED_BEHAVIORS:
        raise ValueError(f"unknown expected behavior {expected_behavior!r}; expected one of {EXPECTED_BEHAVIORS}")
    if match not in MATCHES:
        raise ValueError(f"unknown match {match!r}; expected one of {MATCHES}")
    if answer_status not in ANSWER_STATUSES:
        return "run_failure"
    if answer_status == WANTED_STATUS[expected_behavior]:
        if expected_behavior != "answer":
            return "correct"
        return {"full": "correct", "partial": "partial", "none": "confident_error"}[match]
    return "confident_error" if answer_status == "answered" else "wrong_abstention"


def outcome(question: dict, run: dict) -> tuple[str, str]:
    """Return (outcome, reason) for one run of a SQL question. Result-set match is all or nothing, so it
    never gives "partial"; partial credit comes only from the text-answer judge (`text_outcome`)."""
    status = run.get("answer_status")
    expected = question.get("expected_behavior")
    if expected not in EXPECTED_BEHAVIORS:
        raise ValueError(f"question {question.get('id')} has no valid expected behavior: {expected!r}")
    match = "full" if expected == "answer" and result_sets_match(question["gold"], run.get("result")) else "none"
    o = assign_outcome(status, expected, match)
    wanted = WANTED_STATUS[expected]
    if o == "run_failure":
        reason = f"no answer status ({run.get('error') or 'no output'})"
    elif status != wanted:
        reason = f"agent reported {status}; expected {wanted}"
    elif expected != "answer":
        reason = f"agent reported {status} as expected"
    elif o == "correct":
        reason = "result set matches gold"
    else:
        reason = "result set differs from gold" if run.get("result") else \
            f"no result set ({run.get('error') or 'no SQL'})"
    return o, reason


def _is_text(question: dict) -> bool:
    # A question that expects an abstention is graded on answer status alone, so it needs no gold.
    return question.get("expected_behavior") == "answer" and (question.get("gold") or {}).get("kind") != "sql"


def text_outcome(question: dict, run: dict, backends: Backends, judge_model: str,
                 cache: judge.Cache) -> tuple[str, str, dict]:
    """Return (outcome, reason, judge fields) for one run of a text question. The judge decides the match
    from the atomic assertions; `assign_outcome` decides the outcome. Only an answered run is judged."""
    status = run.get("answer_status")
    if status != "answered":
        o, reason = outcome(question, run)
        return o, reason, {}
    j, cached = judge.cached_judge(question, run.get("answer") or "", backends.require_llm, judge_model, cache)
    fields = {"judge_model": judge_model, "judge_version": judge.version(judge_model), "judge_cached": cached,
              "judge_cost_usd": j["cost_usd"], "assertions": j["assertions"], "judge_reason": j.get("reason", "")}
    return assign_outcome(status, "answer", j["match"]), judge.describe(j), fields


def grade(set_dir: Path, run_dir: Path, backends: Backends, judge_model: str = judge.JUDGE_MODEL,
          judge_cache: Path | None = None, final: bool = False) -> list[dict]:
    """Grade every run in run_dir. `final` is needed for a final run, or any run of a held-out question (#11).
    Runs of questions a data owner has since rejected are left ungraded, and `report` leaves them out."""
    from context_evals import held_out, variants  # held_out -> variants -> checks -> grading

    config_path = run_dir / "run_config.json"
    if not final and config_path.exists() and json.loads(config_path.read_text()).get("final"):
        raise SystemExit(f"{run_dir} is a final run, which includes the held-out set; grade it with --final")
    runs = read_jsonl(run_dir / "runs.jsonl")
    if not final:
        held = held_out.held_out_ids(set_dir) & {r["question_id"] for r in runs}
        if held:
            raise SystemExit(f"{run_dir} has runs of {len(held)} held-out questions "
                             f"({', '.join(sorted(held)[:5])}); the held-out set is graded only with --final")
    # The main set, its robustness variants (#24), graded like any question, and with `final` the held-out set.
    questions = {q["id"]: q for q in held_out.run_questions(set_dir, final)}
    left_out = {r["question_id"] for r in runs} - set(questions)
    if left_out:
        known = ({q["id"] for q in read_jsonl(set_dir / "questions.jsonl")} | held_out.held_out_ids(set_dir)
                 | {v["id"] for v in variants.read(set_dir)})
        unknown = sorted(left_out - known)
        if unknown:
            raise SystemExit(f"{len(unknown)} questions in the run aren't in the eval set ({', '.join(unknown[:5])})")
        print(f"skipping the runs of {len(left_out)} questions a data owner rejected (or variants dropped with "
              "their source)", file=sys.stderr)
        runs = [r for r in runs if r["question_id"] in questions]
    # In a serial run's order, whatever order --concurrency wrote them in (Q173), so outcomes.jsonl, and the
    # seeded samples drawn from it, don't depend on which cell finished first.
    from context_evals.runner import in_run_order

    runs = in_run_order(runs, list(questions), json.loads(config_path.read_text()) if config_path.exists() else None)
    # Check the judge before grading anything, so a clash costs nothing.
    judged_models = {r["model"] for r in runs if _is_text(questions[r["question_id"]])}
    if judged_models:
        judge.check_models(judge_model, judged_models)
    cache = judge.Cache(judge_cache)
    matcher = matcher_version()
    graded = []
    for r in runs:
        q = questions[r["question_id"]]
        extra: dict = {}
        if _is_text(q):
            o, reason, extra = text_outcome(q, r, backends, judge_model, cache)
            method = "judge"
        else:
            o, reason = outcome(q, r)
            method = "result_set" if q["expected_behavior"] == "answer" else "answer_status"
            if method == "result_set":
                extra = {"matcher_version": matcher}
        graded.append({"question_id": r["question_id"], "arm": r["arm"], "model": r["model"], "trial": r["trial"],
                       "outcome": o, "reason": reason, "method": method, **extra})
    write_jsonl(run_dir / "outcomes.jsonl", graded)
    return graded
