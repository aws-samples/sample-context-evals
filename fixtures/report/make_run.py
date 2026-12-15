# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Write a made-up eval set and graded run for exercising `report`: several arms, two models, splits, text
questions graded by the judge, abstention questions and traffic shares. Deterministic for a seed. No data in
it is real; the outcome rates per arm are invented.

  uv run python fixtures/report/make_run.py results/report-fixture [--questions 24] [--seed 0]
  uv run context-evals report --set results/report-fixture/set --run results/report-fixture/run \\
      --router floor docs

With --context-arms it adds made-up arms F (context) and G (agentic) for trying `economics` with
fixtures/economics/:

  uv run python fixtures/report/make_run.py results/econ-fixture --context-arms
  uv run context-evals report --set results/econ-fixture/set --run results/econ-fixture/run \\
      --router docs context
  uv run context-evals economics --run results/econ-fixture/run \\
      --worksheet fixtures/economics/worksheet.yaml --hours fixtures/economics/curation_hours.csv
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

GROUPS = {"single_table": 0.50, "join": 0.25, "governed_metric": 0.15, "ambiguous": 0.05}
# Chance of a correct answer per (arm, group), invented to give the arms something to differ on.
P_CORRECT = {
    "floor": {"single_table": 0.85, "join": 0.6, "governed_metric": 0.2, "ambiguous": 0.3},
    "catalog": {"single_table": 0.85, "join": 0.7, "governed_metric": 0.35, "ambiguous": 0.35},
    "docs": {"single_table": 0.85, "join": 0.65, "governed_metric": 0.75, "ambiguous": 0.6},
}
COST = {"floor": 0.010, "catalog": 0.014, "docs": 0.022}
# With --context-arms: arms F and G, named as the economics fixture's worksheet names them, with AWS Context
# calls per run priced at pricing.py's estimates.
CONTEXT_ARMS = {
    "context": ({"single_table": 0.85, "join": 0.75, "governed_metric": 0.85, "ambiguous": 0.7}, 0.030,
                {"SearchAgentContext": (1, 4), "TraverseAgentContext": (0, 3), "ExecuteSql": (1, 3)}),
    "agentic": ({"single_table": 0.8, "join": 0.65, "governed_metric": 0.8, "ambiguous": 0.55}, 0.018,
                {"AgenticRetrieve": (1, 2), "ExecuteSql": (1, 2)}),
}
MODEL_FACTOR = {"opus": 1.0, "haiku": 0.2}
JUDGE_MODEL = "global.anthropic.claude-sonnet-5-5"


def jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def make(out: Path, n_questions: int = 24, seed: int = 0, context_arms: bool = False) -> tuple[Path, Path]:
    from context_evals.pricing import aws_cost

    p_correct, cost_of, calls_of = dict(P_CORRECT), dict(COST), {}
    if context_arms:
        for arm, (p, cost, calls) in CONTEXT_ARMS.items():
            p_correct[arm], cost_of[arm], calls_of[arm] = p, cost, calls
    rng = random.Random(seed)
    set_dir, run_dir = out / "set", out / "run"
    set_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    groups = list(GROUPS)
    questions = []
    for i in range(n_questions):
        g = groups[i % len(groups)]
        text = g != "ambiguous" and i % 5 == 1
        questions.append({
            "id": f"q-{i:03d}", "text": f"made-up question {i}", "gold": {"kind": "text" if text else "sql"},
            "expected_behavior": "clarify" if g == "ambiguous" else "answer", "primary_group": g,
            "writer_inputs": ["sql", "nearby_text"] if i % 3 == 0 else (["sql", "catalog"] if i % 7 == 2 else ["sql"]),
            "verification_status": "owner-verified" if i % 5 == 0 else "auto-checked",
            "traffic_weight": GROUPS[g], "held_out": False})
    jsonl(set_dir / "questions.jsonl", questions)
    (set_dir / "build_config.json").write_text(json.dumps({"writer_model": "sonnet"}, indent=1))
    (set_dir / "traffic_share.json").write_text(json.dumps({"groups": [
        {"primary_group": g, "share": s} for g, s in GROUPS.items()] + [
        {"primary_group": "documents", "share": 0.05}]}, indent=1))
    jsonl(set_dir / "build_log.jsonl", [{"id": q["id"], "status": "included", "writer_cost_usd": 0.003}
                                        for q in questions])

    runs, outcomes = [], []

    def cell(q: dict, arm: str, model: str, trial: int) -> bool:
        p = p_correct[arm][q["primary_group"]] * (1.0 if model == "opus" else 0.85)
        roll = rng.random()
        if roll < 0.02:
            status, outcome = None, "run_failure"
        elif roll < 0.02 + p:
            status = "needs_clarification" if q["expected_behavior"] == "clarify" else "answered"
            outcome = "correct"
        elif q["expected_behavior"] == "clarify":
            status, outcome = "answered", "confident_error"
        elif rng.random() < 0.3:
            status, outcome = rng.choice(["needs_clarification", "cannot_answer"]), "wrong_abstention"
        else:
            status = "answered"
            outcome = "partial" if q["gold"]["kind"] == "text" and rng.random() < 0.5 else "confident_error"
        cost = cost_of[arm] * MODEL_FACTOR[model] * rng.uniform(0.7, 1.3)
        key = {"question_id": q["id"], "arm": arm, "model": model, "trial": trial}
        if arm in calls_of:
            api_calls = {api: rng.randint(lo, hi) for api, (lo, hi) in calls_of[arm].items()}
        else:
            api_calls = {"duckdb": rng.randint(1, 4)}
        runs.append({**key, "answer_status": status, "model_cost_usd": round(cost, 6),
                     "aws_cost_usd": round(aws_cost(api_calls), 6), "api_calls": api_calls,
                     "input_tokens": rng.randint(2000, 9000), "output_tokens": rng.randint(100, 600),
                     "cache_read_tokens": rng.randint(0, 5000), "cache_write_tokens": 0,
                     "latency_ms": rng.randint(3000, 30000), "turns": rng.randint(2, 8)})
        o = {**key, "outcome": outcome, "method": "result_set"}
        if q["gold"]["kind"] == "text" and status == "answered":
            cached = rng.random() < 0.4
            o.update(method="judge", judge_model=JUDGE_MODEL, judge_cached=cached,
                     judge_cost_usd=0.0 if cached else 0.004)
        outcomes.append(o)
        return outcome == "correct"

    arms, models = list(p_correct), ["opus", "haiku"]
    for q in questions:
        for m in models:
            seen = {cell(q, a, m, t) for t in (1, 2, 3) for a in arms}
            if seen == {True, False}:
                for t in (4, 5):
                    for a in arms:
                        cell(q, a, m, t)
    jsonl(run_dir / "runs.jsonl", runs)
    jsonl(run_dir / "outcomes.jsonl", outcomes)
    arm_config = {"floor": {"knowledge_source": None, "truncated": False},
                  "catalog": {"knowledge_source": "data catalog", "truncated": False},
                  "docs": {"knowledge_source": "documents in the prompt", "truncated": False,
                           "source": {"omitted": [], "documents_used": 12, "documents_total": 12}}}
    arm_config.update({a: {"knowledge_source": "AWS Context", "truncated": False} for a in calls_of})
    (run_dir / "run_config.json").write_text(json.dumps({
        "eval_set": "fixture", "agent_models": models, "trials": 3, "split_trials": 5, "arms": arm_config,
        "shared": {"max_turns": 25, "timeout_s": 300.0}, "sql_engine": "duckdb",
        "aws_rates": "estimate (fixture)"}, indent=1))
    return set_dir, run_dir


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--questions", type=int, default=24)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--context-arms", action="store_true",
                   help="add made-up AWS Context arms (context, agentic) for trying `economics`")
    a = p.parse_args()
    print(make(a.out, a.questions, a.seed, a.context_arms))
