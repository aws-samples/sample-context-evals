# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""`oracle-review --second-opinion` (#28, Q163): an independent second reviewer trims the person's queue.

After `oracle-review` and `review-import --by oracle`, a fresh isolated reviewer (the oracle's tools, isolation,
instructions and answer key; by default another model) reviews every row whose first verdict was `edited`,
`unsure` or low confidence. It never sees the first oracle's verdict, reason, rules or proposal: its prompt is
the row as the first prompt saw it, with the gold *as built*, before the oracle's edit (see `as_built`). Code,
not a model, compares the two verdicts (`agreement`):

- agree when both verified the gold as built;
- agree when both edited, to the same expected behavior and primary group, and both edited golds are SQL whose
  frozen results match (`grading.result_sets_match` both ways, each frozen at the question's snapshot and
  clock);
- a text gold agrees only when both verified it. Everything else is a disagreement.

A row whose import changed its primary group (alone, or with its SQL gold) has lost its group as built (Q169,
as-built source `group_hidden`). The second reviewer gets the gold as built and the expected behavior, with no
group: its prompt asks it to choose one and its output must name one. Such a row agrees when the second
reviewer's gold (the gold as built if it verified, else its edit) and the oracle's final gold freeze to the same
result set, both ways, with the same expected behavior, and the group it chose is the oracle's final group
(`agreement_group_hidden`). A row whose import changed its expected behavior, or a text gold, stays
`no_as_built`.

  context-evals oracle-review --second-opinion --set SET --generator-out OUT --sql ENGINE
                              [--model global.anthropic.claude-sonnet-5-5] [--budget-usd 15] [--seed 0]
                              [--agreed-sample 10] [--spot-check 10] [--profile P --region R]

Writes, in the set: `second_opinion.csv` (every reviewed row with both verdicts; importable with `review-import
--by agreed`), `second_opinion_log.jsonl`, `second_opinion_summary.json`, and rewrites `owner_review_human.csv`
(the first oracle's copy is kept once as `owner_review_human_oracle.csv`). The person's queue is every
disagreement; every row where the second reviewer had low confidence, or either was unsure (a row the oracle
rated low confidence is settled when the second reviewer agrees with high confidence, Q164); every leak-check flag; every
row the first oracle rejected or didn't review, or whose gold as built is unknown; a seeded `--agreed-sample`
of the rows the two agreed on; and a seeded `--spot-check` of the first oracle's high-confidence verifications.
Agreed rows not sampled are settled: their `decision` in second_opinion.csv is `verified`, which imports as
`oracle-agreed`. A rerun resumes, like `oracle-review`.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import os
import shutil
import sys
from pathlib import Path

from context_evals import held_out, judge, models, oracle_review as orc, review, sampling, variants
from context_evals.backends import SqlEngine
from context_evals.grading import result_sets_match
from context_evals.grouping import GROUPS
from context_evals.llm import LLM, AgentRequest

MODEL = judge.JUDGE_MODEL  # pinned Sonnet 5.5: another model than the oracle's Opus, so less of a shared blind spot
BUDGET_USD = 15.0
AGREED_SAMPLE = 10
SPOT_CHECK = 10
ARM = "oracle-second"  # keys recordings only

FILE = "second_opinion.csv"
LOG_FILE = "second_opinion_log.jsonl"
SUMMARY_FILE = "second_opinion_summary.json"
FIRST_HUMAN_FILE = "owner_review_human_oracle.csv"  # the first oracle's queue, kept before the rewrite

AGREE, DISAGREE = "agree", "disagree"
NO_AS_BUILT = "no_as_built"
REQUEUED = "paraphrase_gold_changed"
GROUP_HIDDEN = "group_hidden"  # Q169: the import changed the group (and maybe the SQL gold); the group as built is lost
# For a group_hidden row the reviewer must name a group.
GROUP_SCHEMA = {**orc.OUTPUT_SCHEMA, "required": [*orc.OUTPUT_SCHEMA["required"], "primary_group"]}
SECOND_FIELDS = ["second_verdict", "second_confidence", "second_reason", "second_rules", "second_proposal",
                 "second_gold_result", "second_primary_group", "second_cost_usd", "second_error", "second_model",
                 "second_models_observed", "first_model", "agreement", "agreement_reason", "as_built",
                 "as_built_gold_sql"]
CSV_COLUMNS = [*review.COLUMNS, *review.ORACLE_COLUMNS, *SECOND_FIELDS, review.SETTLED]
HUMAN_SECOND = ["second_verdict", "second_confidence", "second_reason", "second_rules", "second_proposal",
                "second_gold_result", "second_primary_group", "second_model", "agreement", "agreement_reason"]
HUMAN_COLUMNS = [*orc.HUMAN_COLUMNS, *HUMAN_SECOND]
assert set(review.SECOND_COLUMNS) <= set(CSV_COLUMNS)


def needs_second(r: dict) -> bool:
    """A first verdict the second reviewer looks at: edited, unsure or low confidence."""
    return r.get("oracle_verdict") in ("edited", "unsure") or r.get("oracle_confidence") == "low"


# --- the gold as built ------------------------------------------------------------------------------------------

def as_built_source(q: dict, by_id: dict[str, dict], first_human: dict[str, dict]) -> str:
    """Where the gold as built comes from: `recorded` (owner_review.as_built, written by imports since Q163),
    `unchanged` (no import changed it), `original_gold_sql` (only its SQL gold changed, and the first oracle's
    queue kept the SQL before), or why it's unknown. A variant shares its source's gold, so its source decides."""
    if variants.is_variant(q):
        src = by_id.get(q.get("variant_of") or "")
        return as_built_source(src, by_id, first_human) if src else "unchanged"
    rec = q.get("owner_review") or {}
    if rec.get("as_built"):
        return "recorded"
    changed = rec.get("changed") or []
    if not changed:
        return "unchanged"
    if set(changed) - {"gold", "primary_group"}:
        return f"unknown: the import changed {', '.join(changed)} and recorded no gold as built"
    if (q.get("gold") or {}).get("kind") != "sql" or q.get("expected_behavior") != "answer":
        return "unknown: an imported text gold, or no SQL gold, with no record of the gold as built"
    if "gold" in changed and not (first_human.get(q["id"]) or {}).get("original_gold_sql"):
        return f"unknown: no original_gold_sql for it in {FIRST_HUMAN_FILE}"
    # Q169: the group as built is lost, so the second reviewer isn't shown one and chooses its own.
    return GROUP_HIDDEN if "primary_group" in changed else "original_gold_sql"


def _refrozen(q: dict, first_human: dict, first_rows: dict, engine: SqlEngine) -> tuple[dict | None, str]:
    """(the original SQL gold frozen again as review-import froze it, at the question's snapshot and clock, or
    None, why not). It must give the result the first oracle's row recorded as the gold's (`gold_result`)."""
    gold, problems = orc.freeze_proposal(q, first_human[q["id"]]["original_gold_sql"], engine)
    recorded = (first_rows.get(q["id"]) or {}).get("gold_result", "")
    if problems:
        return None, "unknown: the original gold wouldn't freeze again: " + "; ".join(problems)
    if recorded and sorted(review._result_text(gold).splitlines()) != sorted(recorded.splitlines()):
        return None, "unknown: the original gold, frozen again, differs from the result the oracle saw"
    return gold, ""


def as_built(q: dict, by_id: dict[str, dict], first_human: dict[str, dict], first_rows: dict[str, dict],
             engine: SqlEngine, cache: dict) -> tuple[dict | None, str]:
    """(the question with its gold, expected behavior and group as built, how), or (None, why unknown). An
    original SQL gold is frozen again as review-import froze it (the question's snapshot and clock) and must give
    the result the first oracle's row recorded as the gold's (`gold_result`)."""
    if q["id"] in cache:
        return cache[q["id"]]
    how = as_built_source(q, by_id, first_human)
    out: tuple[dict | None, str]
    if variants.is_variant(q) and how != "unchanged":
        src, _ = as_built(by_id[q["variant_of"]], by_id, first_human, first_rows, engine, cache)
        out = (None, how) if src is None else (
            {**q, **{k: src.get(k) for k in ("gold", "expected_behavior", "primary_group")}}, how)
    elif how == "unchanged":
        out = (q, how)
    elif how == "recorded":
        out = ({**q, **q["owner_review"]["as_built"]}, how)
    elif how in ("original_gold_sql", GROUP_HIDDEN):
        gold, why = (q.get("gold"), "")
        if "gold" in (q.get("owner_review") or {}).get("changed", []):
            gold, why = _refrozen(q, first_human, first_rows, engine)
        # A hidden group is None: the prompt doesn't show it, and the reviewer names one.
        out = (None, why) if gold is None else (
            {**q, "gold": gold, **({"primary_group": None} if how == GROUP_HIDDEN else {})}, how)
    else:
        out = (None, how)
    cache[q["id"]] = out
    return out


# --- agreement ---------------------------------------------------------------------------------------------------

def agreement(first_verdict: str, first: dict, second_verdict: str, second_row: dict,
              second_gold: dict | None) -> tuple[bool, str]:
    """(agree, why), by the rule in the module docstring. `first` is the question as the oracle's import left
    it (its gold is the oracle's frozen edit); `second_row` and `second_gold` are the second reviewer's."""
    if first_verdict == second_verdict == "verified":
        return True, "both verified the gold as built"
    if not first_verdict == second_verdict == "edited":
        return False, f"first {first_verdict}, second {second_verdict}"
    for c in ("expected_behavior", "primary_group"):
        if (first.get(c) or "") != (second_row.get(c) or ""):
            return False, f"both edited, to different {c} ({first.get(c) or '-'} and {second_row.get(c) or '-'})"
    if first.get("expected_behavior") != "answer":
        return False, "both edited to an expected behavior with no result set to compare"
    g1, g2 = first.get("gold") or {}, second_gold or {}
    if g1.get("kind") != "sql" or g2.get("kind") != "sql":
        return False, "a text gold agrees only when both verified it"
    if result_sets_match(g1, g2["result"]) and result_sets_match(g2, g1["result"]):
        return True, "both edits give the same frozen result set"
    return False, "both edited, to golds with different result sets"


def agreement_group_hidden(first: dict, second_verdict: str, second_row: dict, second_gold: dict | None,
                           second_group: str) -> tuple[bool, str]:
    """(agree, why) for a row whose group as built is lost (Q169): the second reviewer, not shown a group, chose
    one. Agree when its gold (the gold as built if it verified, else its edit) and the oracle's final gold freeze
    to the same result set, both ways; its expected behavior is the oracle's; and its group is the oracle's."""
    if second_verdict not in ("verified", "edited"):
        return False, f"second {second_verdict}"
    if (first.get("expected_behavior") or "") != (second_row.get("expected_behavior") or ""):
        return False, (f"different expected_behavior ({first.get('expected_behavior') or '-'} and "
                       f"{second_row.get('expected_behavior') or '-'})")
    if second_group != (first.get("primary_group") or ""):
        return False, f"different primary_group ({first.get('primary_group') or '-'} and {second_group or '-'})"
    g1, g2 = first.get("gold") or {}, second_gold or {}
    if g1.get("kind") != "sql" or g2.get("kind") != "sql":
        return False, "no SQL gold to compare"
    if result_sets_match(g1, g2["result"]) and result_sets_match(g2, g1["result"]):
        return True, "the same frozen result set and the same group, chosen without seeing the oracle's"
    return False, "golds with different result sets"


# --- a blind review of the gold as built (the second opinion's, and the tie-breaker's, Q170) ---------------------

def blind_question(q: dict, by_id: dict[str, dict], first_human: dict[str, dict], first_rows: dict[str, dict],
                   engine: SqlEngine, cache: dict) -> tuple[dict | None, str, dict[str, dict]]:
    """(the question as built, how, the questions its prompt may show), or (None, why unknown, {}). A negative's
    prompt shows its base's gold, as built too, so an unknown base makes the negative unknown."""
    built, how = as_built(q, by_id, first_human, first_rows, engine, cache)
    base_id = (q.get("negative") or {}).get("base_id")
    if built is not None and base_id in by_id:
        base, base_how = as_built(by_id[base_id], by_id, first_human, first_rows, engine, cache)
        if base is None:
            return None, f"{base_how} (its base question {base_id})", {}
    if built is None:
        return None, how, {}
    seen = {**by_id, **({base_id: cache[base_id][0]} if base_id in cache and cache[base_id][0] else {})}
    return built, how, seen


def blind_request(built: dict, how: str, seen: dict[str, dict], where: str, reasons: list[str], *, model_id: str,
                  system: str, max_turns: int, timeout_s: float, arm: str) -> AgentRequest:
    """The request a blind reviewer gets: the oracle's system prompt and the row as the first prompt saw it, with
    the gold as built; for a group_hidden row, no group and a schema that requires one (Q169)."""
    hidden = how == GROUP_HIDDEN
    return AgentRequest(model=model_id, system_prompt=system,
                        question=orc.prompt(built, where, reasons, seen, hide_group=hidden),
                        max_turns=max_turns, timeout_s=timeout_s,
                        output_schema=GROUP_SCHEMA if hidden else orc.OUTPUT_SCHEMA, arm=arm)


def judge_blind(built: dict, how: str, output, error: str | None, reasons: list[str], where: str,
                engine: SqlEngine, *, model: str, today: dt.date, cost: float) -> tuple[dict, dict | None, str]:
    """(the reviewer's verdict row, the gold it leaves, the group it chose for a group_hidden row, else "")."""
    hidden = how == GROUP_HIDDEN
    group = ""
    judged = built
    if hidden:
        # The group it chose is its answer to "which group", not an edit: judge the gold with that group in
        # place, so verifying the gold while naming a group reads as verified.
        group = str((output if isinstance(output, dict) else {}).get("primary_group") or "")
        if group.strip() in GROUPS:
            group = group.strip()
            judged = {**built, "primary_group": group}
    row, gold = orc.judge_row(judged, review._row(judged, reasons, where), output, error, engine, model=model,
                              today=today, cost=cost)
    if hidden and group not in GROUPS:
        row = {**row, "oracle_verdict": "unsure", "oracle_confidence": "low",
               "oracle_reason": "; ".join(x for x in (row["oracle_reason"], "no primary group chosen") if x)}
        gold = None
    return row, gold, group


def agree_with(first_verdict: str, first: dict, how: str, verdict: str, row: dict, gold: dict | None,
               group: str) -> tuple[bool, str]:
    """A blind reviewer's verdict against an earlier reviewer's (`first`: the question with that reviewer's gold),
    by `agreement`, or `agreement_group_hidden` for a group_hidden row."""
    if how == GROUP_HIDDEN:
        if first_verdict not in ("verified", "edited"):
            return False, f"first {first_verdict}"
        return agreement_group_hidden(first, verdict, row, gold, group)
    return agreement(first_verdict, first, verdict, row, gold)


# --- the command -------------------------------------------------------------------------------------------------

def _first_human(set_dir: Path) -> dict[str, dict]:
    """The first oracle's owner_review_human.csv, kept once as FIRST_HUMAN_FILE before this rewrites it: its
    `original_gold_sql` is the SQL gold before the oracle's edit."""
    saved, current = set_dir / FIRST_HUMAN_FILE, set_dir / orc.HUMAN_FILE
    if not saved.exists() and current.exists():
        with current.open(newline="", encoding="utf-8-sig") as f:
            header = next(csv.reader(f), [])
        if "second_verdict" not in header:
            shutil.copyfile(current, saved)
    return {r["id"]: r for r in orc._read_csv(saved)} if saved.exists() else {}


def review_set(set_dir: Path, key: orc.AnswerKey, engine: SqlEngine, llm: LLM, *, model: str = MODEL,
               budget_usd: float = BUDGET_USD, seed: int = 0, agreed_sample: int = AGREED_SAMPLE,
               spot_check: int = SPOT_CHECK, max_turns: int = orc.MAX_TURNS, timeout_s: float = orc.TIMEOUT_S,
               redo: bool = False, today: dt.date | None = None, clock=None) -> dict:
    """The second opinion over the set's oracle review, then the files (module docstring). Returns the summary."""
    from context_evals.agent_sdk import ISOLATION
    from context_evals.curate import now, scrub
    from context_evals.synthetic.leak_check import leaks

    today = today or dt.date.today()
    if not (set_dir / orc.FILE).exists():
        raise SystemExit(f"{set_dir} has no {orc.FILE}; run oracle-review first")
    started_at = now(clock)
    first_summary = json.loads((set_dir / orc.SUMMARY_FILE).read_text()) if (set_dir / orc.SUMMARY_FILE).exists() \
        else {}
    first_model = str(first_summary.get("model") or "")
    model_id = orc.pin(model)  # an alias resolves through models.py's table, never the machine's environment
    first_id = str(first_summary.get("model_id") or "")
    if not first_id and first_model:
        try:
            first_id = models.resolve(first_model)
        except models.ModelError:
            first_id = ""
    if first_id and models.same_model(model_id, first_id):
        print(f"warning: the second reviewer uses the oracle's model ({model_id}), so a blind spot they share "
              "goes unseen", file=sys.stderr)
    build, main, held, vs = review._load(set_dir)
    by_id = {q["id"]: q for q in [*main, *held, *vs]}
    where = {**{q["id"]: "main" for q in main}, **{q["id"]: "held_out" for q in held},
             **{v["id"]: "variant" for v in vs}}
    first_rows = {r["id"]: r for r in orc._read_csv(set_dir / orc.FILE) if r["id"] in by_id}
    # A paraphrase whose source's gold the oracle's import edited goes back in the queue with no decision
    # (`paraphrase_gold_changed`): the oracle judged it against the old gold, so it goes to the person, with
    # its current row, and isn't a missing import.
    requeued = {i for i in first_rows if review._decided_by(by_id[i]) != review.OWNER
                and not (by_id[i].get("owner_review") or {}).get("oracle")
                and REQUEUED in ((by_id[i].get("owner_review") or {}).get("reasons") or [])}
    for i in requeued:
        first_rows[i] = {**first_rows[i], **review._row(by_id[i], by_id[i]["owner_review"]["reasons"], where[i])}
    missing = [i for i, r in first_rows.items() if r.get("decision") and review._decided_by(by_id[i]) != review.OWNER
               and not (by_id[i].get("owner_review") or {}).get("oracle") and i not in requeued]
    if missing:
        raise SystemExit(f"{len(missing)} of the oracle's decisions aren't imported ({', '.join(missing[:5])}): "
                         f"import {set_dir / orc.FILE} with review-import --by oracle first, so the second opinion "
                         "compares against the gold the oracle left")
    first_human = _first_human(set_dir)
    flagged = {q["id"]: found for q in [*main, *held, *vs] if held_out.active(q)
               and (found := leaks(q["text"], key.knowledge_map))}
    reasons_of = {r["id"]: [x for x in r["reasons"].split("; ") if x]
                  for r in orc._read_csv(set_dir / review.FILE)}
    done = {} if redo or not (set_dir / FILE).exists() else {
        r["id"]: r for r in orc._read_csv(set_dir / FILE) if r.get("second_verdict") in orc.VERDICTS}
    log_path = set_dir / LOG_FILE
    if redo and log_path.exists():
        log_path.unlink()
    counting = orc.CountingEngine(engine)
    system = orc.system_prompt(key.knowledge_map, key.physical_names)
    spent = sum(float(r.get("second_cost_usd") or 0) for r in done.values())
    cache: dict = {}
    skipped_owner: list[str] = []
    second: dict[str, dict] = {}  # id -> second-opinion CSV row
    calls = stopped = 0
    stop = None
    observed: dict[str, int] = {}
    mismatch: set[str] = set()
    usage_total: dict[str, dict] = {}

    for qid, r in first_rows.items():
        q = by_id[qid]
        if review._decided_by(q) == review.OWNER:
            skipped_owner.append(qid)  # a person already decided it; their answer stands
            continue
        if qid in requeued or not needs_second(r):
            continue
        reasons = reasons_of.get(qid) or [x for x in r["reasons"].split("; ") if x]
        out = {**review._row(q, reasons, where[qid]), "decision": "", "reviewer": "", "reviewed_on": "",
               "notes": "", **{c: r.get(c, "") for c in review.ORACLE_COLUMNS}, **{c: "" for c in SECOND_FIELDS},
               "first_model": first_model, review.SETTLED: ""}
        if qid in done:
            second[qid] = {**out, **{c: done[qid].get(c, "") for c in SECOND_FIELDS}}
            continue
        built, how, seen = blind_question(q, by_id, first_human, first_rows, counting, cache)
        if built is None:
            second[qid] = {**out, "as_built": how, "second_verdict": NO_AS_BUILT}
            continue
        out["as_built"] = how
        out["as_built_gold_sql"] = (built.get("gold") or {}).get("sql", "") if (built.get("gold") or {}).get(
            "kind") == "sql" else ""
        if spent >= budget_usd:
            stop = stop or f"budget: ${spent:.2f} of ${budget_usd:.2f} spent"
            stopped += 1
            second[qid] = {**out, "second_verdict": orc.NOT_REVIEWED, "second_reason": stop}
            continue
        tools = orc.RowTools(key, counting, built)
        request = blind_request(built, how, seen, where[qid], reasons, model_id=model_id, system=system,
                                max_turns=max_turns, timeout_s=timeout_s, arm=ARM)
        result = llm.run_agent(request, tools.specs())
        calls += 1
        spent += result.cost_usd or 0.0
        for m in result.models_observed or []:
            observed[m] = observed.get(m, 0) + 1
        models.add_usage(usage_total, result.models_usage)
        mismatch.update(models.warn_unexpected(f"the second opinion on {qid}", model_id, result.models_observed))
        row2, gold2, group2 = judge_blind(built, how, result.output, result.error, reasons, where[qid], counting,
                                          model=model, today=today, cost=result.cost_usd or 0.0)
        if how == GROUP_HIDDEN:  # Q169: no first verdict to match; its gold and group against the oracle's final
            agree, why = agreement_group_hidden(q, row2["oracle_verdict"], row2, gold2, group2)
        else:
            agree, why = agreement(r["oracle_verdict"], q, row2["oracle_verdict"], row2, gold2)
        second[qid] = {**out, "second_verdict": row2["oracle_verdict"],
                       "second_confidence": row2["oracle_confidence"], "second_reason": row2["oracle_reason"],
                       "second_rules": row2["oracle_rules"], "second_proposal": row2["oracle_proposal"],
                       "second_gold_result": row2["oracle_gold_result"], "second_primary_group": group2,
                       "second_cost_usd": f"{result.cost_usd or 0:.4f}",
                       "second_error": row2["oracle_error"], "second_model": model_id,
                       "second_models_observed": "; ".join(result.models_observed or []),
                       "agreement": AGREE if agree else DISAGREE, "agreement_reason": why}
        with log_path.open("a") as f:
            f.write(json.dumps(scrub({
                "id": qid, "at": now(clock), "model": model, "model_id": model_id, "models_observed": result.models_observed,
                "models_usage": result.models_usage,
                "as_built": how,
                "verdict": row2["oracle_verdict"], "confidence": row2["oracle_confidence"],
                "rules": row2["oracle_rules"], "reason": row2["oracle_reason"], "proposal": row2["oracle_proposal"],
                "first_verdict": r["oracle_verdict"], "first_confidence": r["oracle_confidence"],
                "agreement": second[qid]["agreement"], "agreement_reason": why, "error": result.error,
                "cost_usd": result.cost_usd, "usage": result.usage, "num_turns": result.num_turns,
                "model_turns": result.model_turns, "duration_ms": result.duration_ms, "tool_calls": tools.log}),
                default=str) + "\n")
        print(f"  {qid}: {row2['oracle_verdict']} ({row2['oracle_confidence'] or '-'}) vs the oracle's "
              f"{r['oracle_verdict']} ({r['oracle_confidence']}): {second[qid]['agreement']}; "
              f"${result.cost_usd or 0:.2f}, ${spent:.2f} so far", file=sys.stderr)

    # --- the person's queue ---
    why_of: dict[str, list[str]] = {}
    for qid, r in first_rows.items():
        if qid in skipped_owner:
            continue
        s = second.get(qid)
        why = []
        if s:
            if s["second_verdict"] == NO_AS_BUILT:
                why.append(NO_AS_BUILT)
            elif s["second_verdict"] == orc.NOT_REVIEWED:
                why.append("second_not_reviewed")
            elif s["agreement"] == DISAGREE:
                why.append("reviewers_disagree")
            if "unsure" in (r["oracle_verdict"], s["second_verdict"]):
                why.append("unsure")
            # Q164: the oracle's low confidence is settled when the second reviewer agrees with high confidence;
            # the second reviewer's own low confidence always goes to the person.
            if s["second_confidence"] == "low" or (r["oracle_confidence"] == "low" and s["agreement"] != AGREE):
                why.append("low_confidence")
        else:
            if r["oracle_verdict"] == "rejected":
                why.append("disputed")
            if r["oracle_verdict"] == orc.NOT_REVIEWED:
                why.append(orc.NOT_REVIEWED)
        if qid in requeued:
            why.append(REQUEUED)
        if qid in flagged:
            why.append(orc.LEAK)
        why_of[qid] = why
    agreed_pool = [r for i, r in first_rows.items() if i in second and second[i]["agreement"] == AGREE
                   and not why_of[i]]
    spot_pool = [r for i, r in first_rows.items() if i in why_of and i not in second and not why_of[i]
                 and r["oracle_verdict"] == "verified" and r["oracle_confidence"] == "high"]
    agreed_picked = {r["id"] for r in sampling.ranked(agreed_pool, seed, "second_opinion_agreed")[:agreed_sample]}
    spot_picked = {r["id"] for r in sampling.ranked(spot_pool, seed, "second_opinion_spot_check")[:spot_check]}
    for i in agreed_picked:
        why_of[i].append("agreed_sample")
    for i in spot_picked:
        why_of[i].append("verified_sample")
    settled = [r["id"] for r in agreed_pool if r["id"] not in agreed_picked]
    for i in settled:
        second[i] |= {"decision": "verified",
                      "reviewer": f"oracle ({first_id or first_model}) and second opinion ({model_id})",
                      "reviewed_on": today.isoformat(),
                      "notes": f"agreed: {second[i]['agreement_reason']}", review.SETTLED: review.ORACLE_AGREED}
    for i, s in second.items():
        if i not in settled:
            s[review.SETTLED] = ""

    orc._write_csv(set_dir / FILE, CSV_COLUMNS, [second[i] for i in first_rows if i in second])
    human = [(why_of[i], r) for i, r in first_rows.items() if why_of.get(i)]
    human_rows = []
    for why, r in human:
        s = second.get(r["id"], {})
        original = {"gold_sql": s.get("as_built_gold_sql") or (first_human.get(r["id"]) or {}).get(
            "original_gold_sql") or review._row(by_id[r["id"]], [], "")["gold_sql"]}
        human_rows.append({**orc._human_row(why, r, original, flagged), **{c: s.get(c, "") for c in HUMAN_SECOND}})
    orc._write_csv(set_dir / orc.HUMAN_FILE, HUMAN_COLUMNS, human_rows)

    # --- the summary ---
    rows = list(second.values())
    for r in rows:
        if r["second_verdict"] in orc.VERDICTS and r["id"] in done:
            seen = [x for x in r.get("second_models_observed", "").split("; ") if x]
            for m in seen:
                observed[m] = observed.get(m, 0) + 1
            mismatch.update(models.unexpected(model_id, seen))

    def count(values) -> dict:
        out: dict[str, int] = {}
        for v in values:
            out[v or "none"] = out.get(v or "none", 0) + 1
        return dict(sorted(out.items()))

    by_class: dict[str, dict] = {}
    for r in rows:
        if r["agreement"] in (AGREE, DISAGREE):
            c = by_class.setdefault(f"{r['oracle_verdict']}/{r['oracle_confidence']}", {"compared": 0, "agreed": 0})
            c["compared"] += 1
            c["agreed"] += r["agreement"] == AGREE
    for c in by_class.values():
        c["rate"] = round(c["agreed"] / c["compared"], 4)
    compared = sum(c["compared"] for c in by_class.values())
    by_reason = count(w for why, _ in human for w in why)
    summary = scrub({
        "reviewed_by": "second-opinion agent", "decision": "Q163", "model": model, "model_id": model_id,
        "models_observed": sorted(observed), "calls_by_model_observed": dict(sorted(observed.items())),
        "model_mismatch": sorted(mismatch), "models_usage": usage_total or None, "first_model": first_model, "first_model_id": first_id,
        "max_turns": max_turns, "timeout_s": timeout_s, "budget_usd": budget_usd,
        "bedrock": os.environ.get("CLAUDE_CODE_USE_BEDROCK") == "1",
        "isolation": {**ISOLATION, "tools": list(orc.TOOLS)}, "answer_key_sha256": key.sha256,
        "sql_engine": engine.name, "started_at": started_at, "finished_at": now(clock),
        "rows": len(rows), "reviewed": sum(r["second_verdict"] in orc.VERDICTS for r in rows),
        "calls_this_invocation": calls, "kept_from_earlier": len(done), "not_reviewed": stopped, "stopped": stop,
        "no_as_built": {r["id"]: r["as_built"] for r in rows if r["second_verdict"] == NO_AS_BUILT},
        "as_built": count(r["as_built"].split(":")[0] for r in rows),
        "skipped_owner_decided": skipped_owner,
        "by_first_verdict": count(f"{r['oracle_verdict']}/{r['oracle_confidence']}" for r in rows),
        "by_second_verdict": count(r["second_verdict"] for r in rows),
        "agreement": {"compared": compared, "agreed": sum(c["agreed"] for c in by_class.values()),
                      "rate": round(sum(c["agreed"] for c in by_class.values()) / compared, 4) if compared else None,
                      "by_first_verdict": dict(sorted(by_class.items()))},
        GROUP_HIDDEN: {"rows": sum(r["as_built"] == GROUP_HIDDEN for r in rows),
                       "compared": sum(r["as_built"] == GROUP_HIDDEN and r["agreement"] in (AGREE, DISAGREE)
                                       for r in rows),
                       "agreed": sum(r["as_built"] == GROUP_HIDDEN and r["agreement"] == AGREE for r in rows)},
        "settled_oracle_agreed": len(settled),
        "settled_by_first_verdict": count(f"{first_rows[i]['oracle_verdict']}/{first_rows[i]['oracle_confidence']}"
                                          for i in settled),
        "agreed_sampled": sorted(agreed_picked),
        "cost_usd": round(sum(float(r.get("second_cost_usd") or 0) for r in rows), 6),
        "sql": {"queries": counting.calls, "bytes_scanned": counting.bytes_scanned},
        "leak_check": {"flagged": sorted(flagged)},
        "human_queue": {"file": orc.HUMAN_FILE, "rows": len(human), "seed": seed, "agreed_sample": agreed_sample,
                        "spot_check": spot_check, "by_reason": by_reason,
                        "held_out": sum(by_id[r["id"]].get("held_out", False) for _, r in human),
                        "first_oracle_queue": FIRST_HUMAN_FILE},
        "files": {"verdicts": FILE, "log": LOG_FILE, "human": orc.HUMAN_FILE},
    })
    (set_dir / SUMMARY_FILE).write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def estimate(set_dir: Path) -> dict:
    """For a dry run, without a model or SQL call: the rows a second opinion reviews, by first verdict, and where
    each one's gold as built would come from."""
    _, main, held, vs = review._load(set_dir)
    by_id = {q["id"]: q for q in [*main, *held, *vs]}
    if not (set_dir / orc.FILE).exists():
        raise SystemExit(f"{set_dir} has no {orc.FILE}; run oracle-review first")
    rows = [r for r in orc._read_csv(set_dir / orc.FILE) if r["id"] in by_id and needs_second(r)
            and review._decided_by(by_id[r["id"]]) != review.OWNER]
    saved, current = set_dir / FIRST_HUMAN_FILE, set_dir / orc.HUMAN_FILE
    path = saved if saved.exists() else current
    first_human = {r["id"]: r for r in orc._read_csv(path)} if path.exists() else {}
    sources: dict[str, int] = {}
    for r in rows:
        s = as_built_source(by_id[r["id"]], by_id, first_human).split(":")[0]
        sources[s] = sources.get(s, 0) + 1
    classes: dict[str, int] = {}
    for r in rows:
        c = f"{r['oracle_verdict']}/{r['oracle_confidence']}"
        classes[c] = classes.get(c, 0) + 1
    return {"rows": len(rows), "by_first_verdict": dict(sorted(classes.items())), "as_built": sources}


def main(args) -> dict:
    from context_evals.backends import make_backends

    model = args.model or MODEL
    budget = BUDGET_USD if args.budget_usd is None else args.budget_usd
    if args.dry_run:
        e = estimate(args.set_dir)
        print(f"{e['rows']} rows for a second opinion ({', '.join(f'{k} {n}' for k, n in e['by_first_verdict'].items())}); "
              f"gold as built from: {', '.join(f'{k} {n}' for k, n in sorted(e['as_built'].items()))}")
        return e
    key = orc.AnswerKey(args.generator_out)
    orc.bedrock_env(args)
    backends = make_backends(args.sql, args.llm, profile=args.profile, region=args.region)
    s = review_set(args.set_dir, key, backends.require_sql(), backends.require_llm(), model=model,
                   budget_usd=budget, seed=args.seed, agreed_sample=args.agreed_sample, spot_check=args.spot_check,
                   max_turns=args.max_turns, redo=args.redo)
    a = s["agreement"]
    rate = f"{a['rate']:.0%}" if a["rate"] is not None else "n/a"
    stopped = f"; stopped: {s['stopped']}" if s["stopped"] else ""
    print(f"second opinion on {s['reviewed']} of {s['rows']} rows ({s['model_id']}; the SDK reports "
          f"{', '.join(s['models_observed']) or 'no model'}): {a['agreed']} of {a['compared']} agree ({rate}); "
          f"${s['cost_usd']:.2f} model cost{stopped}")
    print(f"{s['settled_oracle_agreed']} settled oracle-agreed in {args.set_dir / FILE}; the person's queue "
          f"({s['human_queue']['rows']} rows) rewritten in {args.set_dir / orc.HUMAN_FILE}")
    print(f"import: context-evals review-import --set {args.set_dir} --file {args.set_dir / FILE} --by agreed "
          f"--sql {args.sql} ...; then the person's file without --by")
    return s
