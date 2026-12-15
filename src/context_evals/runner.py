# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The agent runner behind `run`: one isolated agent per (question, arm, model, trial) cell."""

from __future__ import annotations

import dataclasses
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from context_evals import context_state as context_state_mod, held_out, models as models_mod, snapshots
from context_evals.agent_sdk import ISOLATION
from context_evals.arms import ARMS, SHARED, SPLIT_TRIALS, TRIALS, Arm, Usage
from context_evals.backends import Backends, SqlError
from context_evals.pricing import RATES_SOURCE, aws_cost, estimated_apis

# Settings of one invocation, not of the eval: a resume may change them (Q173). run_config.json records the
# latest; each record carries the concurrency its cell ran at.
INVOCATION_SETTINGS = ("concurrency",)
# A progress line (cells done, cost so far) goes to stderr every this many cells.
PROGRESS_EVERY = 25


def run_one(question: dict, arm: Arm, model: str, trial: int, backends: Backends,
            aws_rates: dict | None = None, model_id: str | None = None) -> dict:
    """One cell. `aws_rates` is a pricing run's rates (pricing.load_rates); without them calls are priced at the
    estimates. `model` is the model as requested, which keys the cell; the agent runs on `model_id`, its pinned
    ID (models.resolve when not given, #28). The record carries both and the models the SDK reports it used."""
    usage = Usage()
    model_id = model_id or models_mod.resolve(model)
    request = dataclasses.replace(arm.request(question["text"], backends, model_id), trial=trial)
    started = time.monotonic()
    result = backends.require_llm().run_agent(request, arm.tools(backends, usage))
    wall_ms = int((time.monotonic() - started) * 1000)

    out = result.output or {}
    status, sql = out.get("answer_status"), (out.get("sql") or "").strip().rstrip(";")
    rows, error, result_query_id = None, result.error, None
    if status == "answered" and sql:
        # The harness runs the agent's final query to get the result set graded. Not charged to the arm.
        try:
            rs = backends.require_sql().execute(sql)
            rows, result_query_id = rs.to_json(), rs.query_id
        except SqlError as e:
            error = error or f"final SQL failed: {str(e)[:500]}"
            result_query_id = e.query_id
    u = result.usage or {}
    api_calls = dict(usage.api_calls)
    unexpected = models_mod.warn_unexpected(f"{question['id']} {arm.name} {model} trial={trial}", model_id,
                                            result.models_observed)
    return {
        "question_id": question["id"],
        "arm": arm.name,
        "model": model,
        "model_id": model_id,  # the pinned ID the agent ran on (#28)
        # what the SDK reports the session used (model_usage keys); None from recordings made before #28
        "models_observed": result.models_observed,
        # per-model tokens, cost and share (the runtime's background small model shows here, not as a mismatch)
        "models_usage": result.models_usage,
        "model_mismatch": bool(unexpected),
        "trial": trial,
        "answer_status": status,
        "answer": out.get("answer", ""),
        "sql": sql,
        "result": rows,
        "tool_calls": result.tool_calls,
        "input_tokens": u.get("input_tokens", 0),
        "output_tokens": u.get("output_tokens", 0),
        "cache_read_tokens": u.get("cache_read_input_tokens", 0),
        "cache_write_tokens": u.get("cache_creation_input_tokens", 0),
        "model_cost_usd": result.cost_usd,
        "api_calls": api_calls,
        "aws_cost_usd": aws_cost(api_calls, aws_rates),
        "sql_errors": usage.sql_errors,
        "sql_query_ids": usage.sql_query_ids,  # the agent's queries (Athena IDs); empty for engines without IDs
        "sql_bytes_scanned": usage.sql_bytes_scanned,
        "result_query_id": result_query_id,  # the harness's rerun of the final SQL, not charged to the arm
        "latency_ms": result.duration_ms if result.duration_ms is not None else wall_ms,
        "turns": result.num_turns,  # the SDK's count: the prompt plus one per tool result
        "model_turns": result.model_turns,  # the unit max_turns caps (#28); None from older recordings
        "error": error,
    }


def run(set_dir: Path, out_dir: Path, backends: Backends, arms: list[str], models: list[str], *,
        trials: int = TRIALS, split_trials: int = SPLIT_TRIALS, judge_model: str | None = None,
        judge_cache: Path | None = None, retry_failures: bool = False, final: bool = False,
        aws_rates: dict | None = None, context_state: dict | None = None, concurrency: int = 1,
        budget_usd: float | None = None) -> list[dict]:
    """Run every (question, arm, model) cell for `trials` trials, then up to `split_trials` where the arms split.

    Resumable: cells already in out_dir/runs.jsonl are skipped, so rerunning an interrupted run neither redoes
    nor double-bills them. A record counts once its line is complete; a torn last line is cut off and rerun.
    A resume may add arms or models (each cell is independent), but every other setting must match.
    With `retry_failures`, records that are run failures (no answer status) are removed and their cells rerun.
    `judge_model` and `judge_cache` are passed to the grader that finds splits, for text questions.
    `final` adds the held-out set (#11); without it, `run` refuses any held-out question. A final run is
    recorded in the set's held_out_runs.jsonl, so the report can say whether the held-out set was run before.
    `aws_rates` is a pricing run's rates (#27, pricing.load_rates): calls are priced at them, falling back to the
    estimates for APIs they don't cover, and run_config.json records them as `aws_rates`. Without them,
    `aws_rates` is the estimates' label. A resume must use the same rates.
    `context_state` is the Agent Context's recorded curated state (#28, context_state.load): run_config.json
    records its state_sha256, so a resume needs the same one, and the live state is read at the start and end
    of each invocation. A change stops the run at the start and is a warning at the end; both are appended to
    the run's context_state_checks.jsonl. Without it, nothing is checked.
    `concurrency` cells run at once (Q173), each its own isolated agent on a worker thread; 1, the default, runs
    them one at a time on this thread, as before. Only this thread writes runs.jsonl, so lines never interleave.
    The records' order in the file may differ from a serial run's; `grade` and `report` sort them
    (`in_run_order`). It's an invocation setting, not an eval one, so a resume may change it. Latency rises with
    it (Athena queues queries), so latencies at different concurrencies aren't like for like; each record
    carries the `concurrency` it ran at.
    `budget_usd` is a hard stop on the model plus AWS cost recorded in the run (every record in runs.jsonl,
    earlier invocations' included): once it's reached no new cell starts, the cells in flight finish and are
    recorded, the end checks run, and the run exits non-zero. A resume with a higher budget continues.
    Returns every record in the run, old and new.
    """
    if concurrency < 1:
        raise SystemExit(f"--concurrency must be at least 1, not {concurrency}")
    if budget_usd is not None and budget_usd <= 0:
        raise SystemExit(f"--budget-usd must be positive, not {budget_usd:g}")
    # The main set, then its robustness variants (#24), which run like any question, then (final runs only)
    # the held-out set. Questions a data owner rejected aren't run.
    questions = held_out.run_questions(set_dir, final)
    if final:
        unverified = [q["id"] for q in questions if q.get("held_out")
                      and q.get("verification_status") not in ("owner-verified", "oracle-verified",
                                                               "oracle-agreed", "oracle-tiebreak",
                                                               held_out.CONTESTED)]
        if unverified:
            # oracle-verified, oracle-agreed and oracle-tiebreak count on the synthetic benchmark only, where the
            # generator is the data owner (Q157, Q163, Q170); a contested question's review is over too (Q171): the
            # report scores it as a sensitivity range.
            print(f"warning: {len(unverified)} held-out questions aren't owner-verified (or oracle-verified) yet "
                  f"({', '.join(unverified[:5])}); import the owner review first", file=sys.stderr)
    # Every model resolves to a pinned ID before anything runs (#28): an alias the CLI resolved per machine could
    # silently change the agent model between arms or resumes.
    model_ids = models_mod.resolve_all(models)
    out_dir.mkdir(parents=True, exist_ok=True)
    # The data snapshot (#22): each question's cells, in every arm, read the snapshot its gold was frozen at, when
    # the engine can pin it; otherwise every arm reads the current data and the drifted golds are flagged.
    pins = snapshots.Pins(backends.require_sql(), questions)
    if pins.warning():
        print(pins.warning(), file=sys.stderr)
    config = {
        "eval_set": str(set_dir),
        "final": final,
        # Each arm's knowledge source, as loaded, with arm C's truncation flag. Building it also checks every arm
        # has its knowledge source before any cell runs.
        "arms": {a: ARMS[a].config(backends) for a in arms},
        "agent_models": list(models),
        "agent_model_ids": model_ids,  # each requested model's pinned ID (#28)
        "trials": trials,
        "split_trials": split_trials,
        "shared": dataclasses.asdict(SHARED),
        "isolation": ISOLATION,
        "sql_engine": backends.require_sql().name,
        "snapshot": pins.describe(),
        "aws_rates": aws_rates if aws_rates is not None else RATES_SOURCE,
        # how many cells ran at once in the latest invocation (Q173); a resume may change it
        "concurrency": concurrency,
    }
    if context_state is not None:  # only when given, so a run without it records and compares nothing new
        config["context_state"] = context_state_mod.run_config(context_state)
    if aws_rates is not None and (fallback := estimated_apis(aws_rates)):
        print(f"AWS rates from pricing run {aws_rates['pricing_run']}; it didn't measure "
              f"{', '.join(fallback)}, so those are priced at the estimates", file=sys.stderr)
    # Engines with a target beyond their name (Athena's workgroup and database) record it, so a resume
    # against another database is refused like any other changed setting.
    if hasattr(backends.require_sql(), "describe"):
        config["sql_target"] = backends.require_sql().describe()
    config_path, runs_path = out_dir / "run_config.json", out_dir / "runs.jsonl"
    if config_path.exists():
        old = json.loads(config_path.read_text())
        if bool(old.get("final")) != final:
            raise SystemExit(f"{out_dir} {'is' if old.get('final') else 'is not'} a final run; resume it "
                             f"{'with' if old.get('final') else 'without'} --final, or use a new --run-id")
        # A run from before #11 has no "final"; it wasn't one.
        # A run from before #22 has no "snapshot"; it read the current data, so it resumes only unpinned.
        old_snapshot = old.get("snapshot", None if pins.pinned else config["snapshot"])
        config = _extend_config({**old, "final": final, "snapshot": old_snapshot}, json.loads(json.dumps(config)),
                                config_path)
    if context_state is not None:
        if backends.knowledge.context is None or not {"context", "agentic"} & set(config["arms"]):
            raise SystemExit("--context-state checks arms F and G's Agent Context: run arm context or agentic, "
                             "with --agent-context")
        context_state_mod.check_for_run(backends.knowledge.context, context_state, out_dir, "start")
    config_path.write_text(json.dumps(config, indent=1))
    if final:  # recorded before any cell runs: an interrupted final run has still seen the held-out set
        held_out.record_final_run(set_dir, out_dir)
    records = _completed_records(runs_path)
    if retry_failures:
        records = _drop_run_failures(runs_path, records)
    done = {cell_key(r) for r in records}
    if done:
        print(f"resuming {out_dir}: {len(done)} cells already done")
    check_gold(questions, pins, out_dir, "start")

    # The run's recorded cost so far, earlier invocations' included: what the progress lines and the budget read.
    spent = {"model": sum(r.get("model_cost_usd") or 0 for r in records),
             "aws": sum(r.get("aws_cost_usd") or 0 for r in records)}

    def over_budget() -> bool:
        return budget_usd is not None and spent["model"] + spent["aws"] >= budget_usd

    def run_cells(cells: list[tuple[int, dict, str, str]]) -> bool:
        """Run the cells not yet done, `concurrency` at a time. False if the budget stopped it before every cell
        had started."""
        todo = [c for c in cells if (c[1]["id"], c[3], c[2], c[0]) not in done]
        progress = {"finished": len(cells) - len(todo), "since": 0}

        def cell(c: tuple[int, dict, str, str]) -> dict:
            # Everything a cell uses is its own (its Usage, tools, request, agent, temp cwd and prompt file) or
            # read-only and shared: the engine, the knowledge sources and the LLM backend.
            trial, q, model, a = c
            return run_one(q, ARMS[a], model, trial, pins.backends(backends, q), aws_rates,
                           model_id=config["agent_model_ids"][model])

        def recorded(rec: dict, f) -> None:
            # Only ever called on this thread, the single writer. One write per record, flushed to disk, so a
            # crash can tear at most the last line, and a cell in flight when the process died is simply rerun.
            rec["concurrency"] = concurrency
            f.write(json.dumps(rec, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())
            records.append(rec)
            done.add(cell_key(rec))
            spent["model"] += rec.get("model_cost_usd") or 0
            spent["aws"] += rec.get("aws_cost_usd") or 0
            print(f"{rec['question_id']} {rec['arm']} {rec['model']} trial={rec['trial']} "
                  f"status={rec['answer_status']} ${rec['model_cost_usd']:.4f} calls={rec['api_calls']} "
                  f"err={rec['error']}")
            progress["finished"] += 1
            progress["since"] += 1
            if progress["since"] >= PROGRESS_EVERY or progress["finished"] == len(cells):
                progress["since"] = 0
                print(f"progress: {progress['finished']}/{len(cells)} cells, model ${spent['model']:.2f}, AWS "
                      f"${spent['aws']:.2f} so far", file=sys.stderr)

        with runs_path.open("a") as f:
            if concurrency == 1:
                for c in todo:
                    if over_budget():
                        return False
                    recorded(cell(c), f)
                return True
            return _run_pool(todo, cell, lambda rec: recorded(rec, f), over_budget, concurrency)

    # Trial-major order, so an interrupted run has covered every cell of the early trials first.
    finished = run_cells([(t, q, m, a) for t in range(1, trials + 1) for q in questions for m in models
                          for a in arms])
    if finished and split_trials > trials:
        if over_budget():  # finding the splits grades the run (judge calls), so that doesn't start either
            finished = False
        else:
            # Only now, with every cell of trials 1..`trials` recorded (the pool has drained), are splits found.
            split = split_questions(set_dir, out_dir, backends, trials, judge_model=judge_model,
                                    judge_cache=judge_cache, final=final)
            finished = run_cells([(t, q, m, a) for t in range(trials + 1, split_trials + 1) for q in questions
                                  for m in models if (q["id"], m) in split for a in arms])
    check_gold(questions, pins, out_dir, "end")
    if context_state is not None:
        context_state_mod.check_for_run(backends.knowledge.context, context_state, out_dir, "end")
    if not finished:
        raise SystemExit(f"budget stop: the run has recorded ${spent['model'] + spent['aws']:.2f} (model "
                         f"${spent['model']:.2f}, AWS ${spent['aws']:.2f}) in {runs_path}, reaching --budget-usd "
                         f"{budget_usd:g}. No new cells were started; the cells in flight were recorded. Resume "
                         f"with a higher --budget-usd to continue.")
    return records


def _run_pool(todo: list, cell, recorded, over_budget, concurrency: int) -> bool:
    """Run `cell(c)` for each c in `todo` on `concurrency` worker threads, and hand each record to `recorded` on
    this thread as it finishes. Threads, because each cell's agent runs its own event loop (`AgentSdkLLM.run_agent`
    calls asyncio.run, which a thread can do and a running loop can't) and the tools are blocking boto3 and DuckDB
    calls. Returns False if `over_budget()` stopped it.

    No new cell starts once `over_budget()`, once a cell raises (a harness error, not a run failure, which comes
    back as a record: it's re-raised after the cells in flight are recorded, as a serial run stops on it), or
    after Ctrl-C (re-raised the same way; a second Ctrl-C abandons the cells in flight, which a resume reruns)."""
    pool = ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="cell")
    pending: dict = {}
    queue = iter(todo)
    stop: str | None = None
    failure: Exception | None = None
    try:
        while True:
            while stop is None and len(pending) < concurrency:
                if over_budget():
                    stop = "budget"
                    break
                c = next(queue, None)
                if c is None:
                    break
                pending[pool.submit(cell, c)] = c
            if not pending:
                break
            try:
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            except KeyboardInterrupt:
                if stop == "interrupt":
                    raise
                stop = "interrupt"
                print(f"interrupted: waiting for the {len(pending)} cells in flight to finish and be recorded; "
                      "Ctrl-C again to abandon them (a resume reruns them)", file=sys.stderr)
                continue
            for fut in finished:
                trial, q, model, a = pending.pop(fut)
                try:
                    rec = fut.result()
                except Exception as e:
                    print(f"{q['id']} {a} {model} trial={trial} raised {type(e).__name__}: {str(e)[:300]}; no new "
                          "cells start", file=sys.stderr)
                    failure = failure or e
                    stop = stop or "error"
                    continue
                recorded(rec)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    if failure is not None:
        raise failure
    if stop == "interrupt":
        raise KeyboardInterrupt
    return stop != "budget"


def in_run_order(records: list[dict], question_ids: list[str], config: dict | None) -> list[dict]:
    """`records` in the order a serial run writes them: by trial, then question (in `question_ids`' order),
    model and arm (in the run config's order). runs.jsonl's own order depends on which cell finished first under
    --concurrency (Q173), and the bootstrap resamples questions in the order they're listed, so `grade` and
    `report` sort first and nothing downstream depends on the file's order."""
    config = config or {}
    rank = lambda names: {n: i for i, n in enumerate(names)}
    qs, ms, arms = rank(question_ids), rank(config.get("agent_models") or []), rank(config.get("arms") or {})
    return sorted(records, key=lambda r: (r["trial"], qs.get(r["question_id"], len(qs)), r["question_id"],
                                          ms.get(r["model"], len(ms)), r["model"], arms.get(r["arm"], len(arms)),
                                          r["arm"]))


def check_gold(questions: list[dict], pins: snapshots.Pins, out_dir: Path, phase: str) -> list[dict]:
    """Re-execute every SQL gold and append the comparison to the run's gold_drift.jsonl (#22), at the start and
    end of each invocation, so data that changed before or during the run is caught. The harness's queries,
    not charged to any arm. Under a pin, a gold that fails at the start stops the run before any cell: the
    snapshot can't be read (a table reloaded, or its snapshots expired), so every arm's queries would fail too."""
    checked = snapshots.check_gold(questions, pins, phase)
    snapshots.record(out_dir / snapshots.DRIFT_FILE, checked)
    bad = [c for c in checked if c["status"] != "same"]
    if bad:
        # Counts only: the ids could name held-out questions, as review-queue's output avoids.
        print(f"gold drift ({phase}): {len(bad)} of {len(checked)} SQL golds no longer match their frozen result; "
              f"see {out_dir / snapshots.DRIFT_FILE}", file=sys.stderr)
    failed = [c for c in checked if c["status"] == "failed" and c["pinned"]]
    if phase == "start" and failed:
        raise SystemExit(f"the pinned data snapshot can't be read: {len(failed)} gold queries failed "
                         f"({failed[0]['question_id']}: {failed[0]['reason']}). Was a table reloaded, or were its "
                         f"snapshots expired? Rebuild the set, or run on an engine without time travel.")
    return checked


def cell_key(record: dict) -> tuple[str, str, str, int]:
    return (record["question_id"], record["arm"], record["model"], record["trial"])


def _extend_config(old: dict, new: dict, path: Path) -> dict:
    """The config for a resumed run: the old one with any new arms and models added. Every other setting
    must match, because changing it would make old and new cells incomparable. That includes the knowledge
    source of an arm the run already has (its contents hash and arm C's documents). Keys an older config lacks
    aren't compared. A model the run already has must resolve to the same pinned ID (#28). Invocation settings
    (`concurrency`, Q173) aren't eval settings: they're not compared, and the new value replaces the old."""
    extendable = ("arms", "agent_models", "agent_model_ids", *INVOCATION_SETTINGS)
    fixed = {k: v for k, v in new.items() if k not in extendable}
    changed_arms = [a for a, cfg in new["arms"].items()
                    if a in old["arms"] and any(cfg.get(k) != v for k, v in old["arms"][a].items())]
    if changed_arms or {k: v for k, v in old.items() if k not in extendable} != fixed:
        raise SystemExit(f"{path.parent} was started with a different configuration ({path}); a resume may add "
                         f"arms or models but must keep every other setting. Use a new --run-id instead.")
    ids = resumed_model_ids(old, new.get("agent_model_ids") or models_mod.resolve_all(new["agent_models"]), path)
    return {**old, **{k: new[k] for k in INVOCATION_SETTINGS if k in new}, "arms": {**old["arms"], **new["arms"]},
            "agent_models": old["agent_models"] + [m for m in new["agent_models"] if m not in old["agent_models"]],
            "agent_model_ids": ids}


def resumed_model_ids(old: dict, new_ids: dict, path: Path) -> dict:
    """A resumed run's pinned model IDs (#28): the old ones plus the new models'. A model whose ID changed (the
    alias table changed, or a resume names another model under the same name) is refused, and so is a new name
    for a model the run already has, which would run its cells twice. A run from before #28 recorded no IDs; its
    models are taken to be what they resolve to now, with a warning, since what they ran on is unknown."""
    if "agent_model_ids" not in old:
        print(f"warning: {path} predates pinned model IDs (#28), so the models its cells ran on weren't "
              f"recorded; resuming with " + ", ".join(f"{m} = {models_mod.resolve(m)}" for m in old["agent_models"]),
              file=sys.stderr)
        old_ids = {m: models_mod.resolve(m) for m in old["agent_models"]}
    else:
        old_ids = old["agent_model_ids"]
    changed = [f"{m}: {old_ids[m]} then, {i} now" for m, i in new_ids.items() if m in old_ids and old_ids[m] != i]
    if changed:
        raise SystemExit(f"{path.parent} ran its models on other model IDs ({'; '.join(changed)}); a resume must "
                         f"run the same models. Use a new --run-id instead.")
    by_id = {i: m for m, i in old_ids.items()}
    renamed = [f"{m} is {by_id[i]} ({i})" for m, i in new_ids.items() if m not in old_ids and i in by_id]
    if renamed:
        raise SystemExit(f"{path.parent} already runs that model under another name ({'; '.join(renamed)}); "
                         f"pass the name the run uses")
    return {**old_ids, **{m: i for m, i in new_ids.items() if m not in old_ids}}


def _drop_run_failures(path: Path, records: list[dict]) -> list[dict]:
    """Remove run-failure records (no answer status) from runs.jsonl, so their cells run again. The file is
    rewritten to a temp file and renamed over the original, so a crash leaves either the old or the new file."""
    from context_evals.grading import ANSWER_STATUSES

    kept = [r for r in records if r.get("answer_status") in ANSWER_STATUSES]
    if len(kept) < len(records):
        tmp = path.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(json.dumps(r, default=str) + "\n" for r in kept))
        os.replace(tmp, path)
        print(f"retrying {len(records) - len(kept)} run failures")
    return kept


def _completed_records(path: Path) -> list[dict]:
    """The records already in runs.jsonl. Anything after the last newline is a record torn by a crash
    mid-write; it's cut from the file so its cell runs again. Any other unreadable line is an error."""
    if not path.exists():
        return []
    data = path.read_bytes()
    end = data.rfind(b"\n") + 1
    if end < len(data):
        print(f"{path}: dropping a torn last record ({len(data) - end} bytes)")
        with path.open("r+b") as f:
            f.truncate(end)
    records = []
    for n, line in enumerate(data[:end].splitlines(), 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise SystemExit(f"{path}:{n} isn't a valid run record ({e}); fix or remove it before resuming")
    return records


def split_questions(set_dir: Path, run_dir: Path, backends: Backends, trials: int, *,
                    judge_model: str | None = None, judge_cache: Path | None = None,
                    final: bool = False) -> set[tuple[str, str]]:
    """The (question, model) pairs where the arms split: among the graded outcomes of trials 1..`trials` of
    every arm on that model, at least one is correct and at least one isn't.

    Grading uses `grade`, the same grader as the `grade` command, so it writes outcomes.jsonl for the runs
    so far; `grade` must run again after the added trials (`report` refuses ungraded runs).
    """
    from context_evals.grading import grade
    from context_evals.judge import JUDGE_MODEL

    correct: dict[tuple[str, str], set[bool]] = defaultdict(set)
    for o in grade(set_dir, run_dir, backends, judge_model or JUDGE_MODEL, judge_cache, final=final):
        if o["trial"] <= trials:
            correct[(o["question_id"], o["model"])].add(o["outcome"] == "correct")
    return {k for k, seen in correct.items() if seen == {True, False}}
