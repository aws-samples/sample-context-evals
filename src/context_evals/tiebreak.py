# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""`oracle-review --tiebreak` (#28, Q170): a third blind reviewer settles some of the rows the oracle and the
second reviewer left to the person.

After `oracle-review --second-opinion`, a fresh isolated reviewer (the same tools, isolation, instructions and
answer key; by default the pinned Opus) reviews every row the second opinion sent to the person because the two
disagreed, either had low confidence or was unsure, unless the row also went for `no_as_built`, `leak_check`,
`paraphrase_gold_changed` or `second_not_reviewed`, or a person has decided it. Like the second reviewer it sees
the question and its gold as built (a group_hidden row without its group, and it must name one), and never the
oracle's or the second reviewer's verdict, reason, rules or proposal. Code, not a model, then decides, by the
second opinion's agreement rules (`agreement`, or `agreement_group_hidden`):

- the tie-breaker has high confidence and agrees with the oracle: settled, and the oracle's final gold stands;
- it has high confidence and agrees with the second reviewer, not the oracle: settled on the second reviewer's
  gold, which review-import freezes again as any edit, recording `owner_review.overrode_oracle`. A variant row
  that would need its gold changed goes to the person instead (a variant shares its source's gold);
- anything else stays with the person.

  context-evals oracle-review --tiebreak --set SET --generator-out OUT --sql ENGINE
                              [--model opus] [--budget-usd 10] [--seed 0] [--tiebreak-sample 5]
                              [--profile P --region R]

Writes, in the set: `tiebreak.csv` (every reviewed row with all three verdicts; its settled rows import with
`review-import --by tiebreak` as `oracle-tiebreak`), `tiebreak_log.jsonl`, `tiebreak_summary.json`, and rewrites
`owner_review_human.csv`: the second opinion's queue (kept as `owner_review_human_second.csv`) without the settled
rows, except a seeded `--tiebreak-sample` of them, which the person still checks. A rerun resumes; a row already
imported `--by tiebreak` keeps its row and isn't reviewed again, even with `--redo`.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import os
import shutil
import sys
from pathlib import Path

from context_evals import gold as gold_mod, models, oracle_review as orc, review, sampling, second_opinion as so
from context_evals import variants
from context_evals.backends import SqlEngine
from context_evals.llm import LLM

MODEL = "opus"
BUDGET_USD = 10.0
SAMPLE = 5
ARM = "oracle-third"  # keys recordings only

FILE = "tiebreak.csv"
LOG_FILE = "tiebreak_log.jsonl"
SUMMARY_FILE = "tiebreak_summary.json"
SECOND_HUMAN_FILE = "owner_review_human_second.csv"  # the second opinion's queue, kept before the rewrite

# The second opinion's reasons that put a row in scope, and those that keep it out (Q170).
TIE_REASONS = ("reviewers_disagree", "low_confidence", "unsure")
OUT_OF_SCOPE = (so.NO_AS_BUILT, orc.LEAK, so.REQUEUED, "second_not_reviewed")
ORACLE, SECOND, NONE = "oracle", "second", "none"  # whose gold a settled row keeps
SAMPLED = "tiebreak_sample"

THIRD_FIELDS = ["third_verdict", "third_confidence", "third_reason", "third_rules", "third_proposal",
                "third_gold_result", "third_primary_group", "third_cost_usd", "third_error", "third_model",
                "third_models_observed", "agrees_with_oracle", "agrees_with_second", "tiebreak_outcome",
                "tiebreak_reason", "second_gold_sql"]
CSV_COLUMNS = [*review.COLUMNS, *review.ORACLE_COLUMNS, *so.SECOND_FIELDS, *THIRD_FIELDS, review.SETTLED]
HUMAN_THIRD = ["third_verdict", "third_confidence", "third_reason", "third_rules", "third_proposal",
               "third_gold_result", "third_primary_group", "third_model", "tiebreak_outcome", "tiebreak_reason"]
HUMAN_COLUMNS = [*so.HUMAN_COLUMNS, *HUMAN_THIRD]
assert set(review.TIEBREAK_COLUMNS) <= set(CSV_COLUMNS)


def in_scope(reasons: list[str]) -> bool:
    """A row the second opinion sent to the person to break a tie: two reviewers disagreed, or one had low
    confidence or was unsure, and nothing else needs the person regardless."""
    return bool(set(reasons) & set(TIE_REASONS)) and not set(reasons) & set(OUT_OF_SCOPE)


def proposal_edits(text: str) -> dict[str, str]:
    """A verdict row's `proposal` (orc.judge_row: one `column: value` per edited column, values may span lines)
    back into {column: value}."""
    out: dict[str, str] = {}
    col = None
    for line in (text or "").split("\n"):
        head, sep, rest = line.partition(": ")
        if not sep and line.endswith(":"):
            head, sep, rest = line[:-1], ":", ""
        if sep and head in orc.EDITS and head not in out:
            col, out[head] = head, rest
        elif col:
            out[col] += "\n" + line
    return out


def second_gold(built: dict, how: str, s: dict, engine: SqlEngine, prefix: str = "second",
                unsure: bool = False) -> tuple[dict | None, str]:
    """(the question with the second reviewer's gold, expected behavior and group, or None, why not). Verified:
    the gold as built (with the group it chose, for a group_hidden row). Edited: its proposal, frozen again as
    review-import would freeze it, which must give the result the second opinion recorded.

    `prefix` reads another reviewer's columns the same way (`third_*` for the tie-breaker, `oracle_*` for the
    oracle); with `unsure`, an unsure verdict's proposal counts as an edit (Q171's candidate golds)."""
    who = {"second": "the second reviewer", "third": "the tie-breaker", "oracle": "the oracle"}.get(prefix, prefix)
    verdict = s.get(f"{prefix}_verdict")
    if verdict == "unsure" and unsure and (s.get(f"{prefix}_proposal") or "").strip():
        verdict = "edited"
    if verdict not in ("verified", "edited"):
        return None, f"{who}'s verdict is {verdict or 'missing'}"
    base = ({**built, "primary_group": s.get(f"{prefix}_primary_group") or None} if how == so.GROUP_HIDDEN
            else built)
    if verdict == "verified":
        return base, ""
    current = {c: review._row(base, [], "")[c] for c in orc.EDITS}
    proposed = {**current, **proposal_edits(s.get(f"{prefix}_proposal", ""))}
    if proposed == current:
        return None, f"{who} edited, but its proposal can't be read back"
    new, problems, _ = review._new_gold(base, proposed, proposed["expected_behavior"], engine,
                                        gold_mod.DIALECTS.get(engine.name))
    if problems:
        return None, f"{who}'s gold wouldn't freeze again: " + "; ".join(problems)
    recorded = s.get(f"{prefix}_gold_result", "")
    if recorded and sorted(review._result_text(new).splitlines()) != sorted(recorded.splitlines()):
        return None, f"{who}'s gold, frozen again, differs from the result it recorded"
    return {**base, "gold": new, "expected_behavior": proposed["expected_behavior"],
            "primary_group": proposed["primary_group"] or None}, ""


def _editable(q: dict) -> dict[str, str]:
    row = review._row(q, [], "")
    return {c: row[c] for c in orc.EDITS}


def settle(confidence: str, with_oracle: bool, with_second: bool) -> str:
    """Whose gold a row keeps (Q170): the oracle's when a high-confidence tie-breaker agrees with it; the second
    reviewer's when it agrees with that one and not the oracle; else nobody's, and the person decides."""
    if confidence != "high":
        return NONE
    return ORACLE if with_oracle else SECOND if with_second else NONE


def _saved_queue(set_dir: Path) -> dict[str, dict]:
    """The second opinion's owner_review_human.csv, copied to SECOND_HUMAN_FILE whenever the current file is the
    second opinion's (a rerun of the second opinion replaces it), before this rewrites it."""
    saved, current = set_dir / SECOND_HUMAN_FILE, set_dir / orc.HUMAN_FILE
    if current.exists():
        with current.open(newline="", encoding="utf-8-sig") as f:
            header = next(csv.reader(f), [])
        if "second_verdict" in header and "third_verdict" not in header:
            shutil.copyfile(current, saved)
    if not saved.exists():
        raise SystemExit(f"{set_dir} has no second-opinion queue ({orc.HUMAN_FILE} from oracle-review "
                         f"--second-opinion, or {SECOND_HUMAN_FILE}); run the second opinion first")
    return {r["id"]: r for r in orc._read_csv(saved)}


def _rows_in_scope(set_dir: Path, by_id: dict[str, dict], queue: dict[str, dict]) -> tuple[list[str], list[str]]:
    """(ids in scope, in the second opinion's order, ids skipped because a person decided them)."""
    second_rows = {r["id"]: r for r in orc._read_csv(set_dir / so.FILE)} if (set_dir / so.FILE).exists() else {}
    ids, owner = [], []
    for qid, h in queue.items():
        if qid not in by_id or qid not in second_rows:
            continue
        if not in_scope([x for x in h.get("human_reasons", "").split("; ") if x]):
            continue
        if review._decided_by(by_id[qid]) == review.OWNER:
            owner.append(qid)
            continue
        ids.append(qid)
    return ids, owner


def review_set(set_dir: Path, key: orc.AnswerKey, engine: SqlEngine, llm: LLM, *, model: str = MODEL,
               budget_usd: float = BUDGET_USD, seed: int = 0, sample: int = SAMPLE,
               max_turns: int = orc.MAX_TURNS, timeout_s: float = orc.TIMEOUT_S, redo: bool = False,
               today: dt.date | None = None, clock=None) -> dict:
    """The tie-break over the set's second opinion, then the files (module docstring). Returns the summary."""
    from context_evals.agent_sdk import ISOLATION
    from context_evals.curate import now, scrub

    today = today or dt.date.today()
    for need in (orc.FILE, so.FILE):
        if not (set_dir / need).exists():
            raise SystemExit(f"{set_dir} has no {need}; run oracle-review and its --second-opinion first")
    started_at = now(clock)
    model_id = orc.pin(model)
    first_summary = json.loads((set_dir / orc.SUMMARY_FILE).read_text()) \
        if (set_dir / orc.SUMMARY_FILE).exists() else {}
    second_summary = json.loads((set_dir / so.SUMMARY_FILE).read_text()) \
        if (set_dir / so.SUMMARY_FILE).exists() else {}
    first_id = str(first_summary.get("model_id") or "")
    second_id = str(second_summary.get("model_id") or "")
    shares = [name for name, mid in (("oracle", first_id), ("second reviewer", second_id))
              if mid and models.same_model(model_id, mid)]
    if shares:
        print(f"note: the tie-breaker runs on the {' and the '.join(shares)}'s model ({model_id})", file=sys.stderr)
    _, main, held, vs = review._load(set_dir)
    by_id = {q["id"]: q for q in [*main, *held, *vs]}
    where = {**{q["id"]: "main" for q in main}, **{q["id"]: "held_out" for q in held},
             **{v["id"]: "variant" for v in vs}}
    queue = _saved_queue(set_dir)
    ids, skipped_owner = _rows_in_scope(set_dir, by_id, queue)
    second_rows = {r["id"]: r for r in orc._read_csv(set_dir / so.FILE)}
    first_rows = {r["id"]: r for r in orc._read_csv(set_dir / orc.FILE) if r["id"] in by_id}
    saved_first = set_dir / so.FIRST_HUMAN_FILE
    first_human = {r["id"]: r for r in orc._read_csv(saved_first)} if saved_first.exists() else {}
    reasons_of = {r["id"]: [x for x in r["reasons"].split("; ") if x]
                  for r in orc._read_csv(set_dir / review.FILE)}
    previous = {r["id"]: r for r in orc._read_csv(set_dir / FILE)} if (set_dir / FILE).exists() else {}
    # A row already imported --by tiebreak keeps its row, even with --redo: its gold may now be the second
    # reviewer's, so comparing again would compare against the wrong reviewer.
    imported = [i for i in ids if review._decided_by(by_id[i]) == review.TIEBREAK and i in previous]
    done = {} if redo else {i: r for i, r in previous.items() if r.get("third_verdict") in orc.VERDICTS}
    log_path = set_dir / LOG_FILE
    if redo and log_path.exists():
        log_path.unlink()
    counting = orc.CountingEngine(engine)
    system = orc.system_prompt(key.knowledge_map, key.physical_names)
    spent = sum(float(r.get("third_cost_usd") or 0) for i, r in done.items() if i in ids)
    cache: dict = {}
    third: dict[str, dict] = {}
    calls = stopped = 0
    stop = None
    observed: dict[str, int] = {}
    mismatch: set[str] = set()
    usage_total: dict[str, dict] = {}

    for qid in ids:
        q, s = by_id[qid], second_rows[qid]
        if qid in imported:
            third[qid] = {c: previous[qid].get(c, "") for c in CSV_COLUMNS}
            continue
        reasons = reasons_of.get(qid) or [x for x in s["reasons"].split("; ") if x]
        out = {**{c: s.get(c, "") for c in [*review.COLUMNS, *review.ORACLE_COLUMNS, *so.SECOND_FIELDS]},
               **review._row(q, reasons, where[qid]), "decision": "", "reviewer": "", "reviewed_on": "",
               "notes": "", **{c: "" for c in THIRD_FIELDS}, review.SETTLED: ""}
        built, how, seen = so.blind_question(q, by_id, first_human, first_rows, counting, cache)
        if qid in done:
            third[qid] = {**out, **{c: done[qid].get(c, "") for c in THIRD_FIELDS}}
            if third[qid]["tiebreak_outcome"] == SECOND:  # the second reviewer's gold again, for the import
                sq, why_not = second_gold(built, how, s, counting) if built is not None else (None, how)
                if sq is None:
                    third[qid] |= {"tiebreak_outcome": NONE, "tiebreak_reason": why_not}
                else:
                    third[qid] |= _editable(sq)
            continue
        if built is None:
            third[qid] = {**out, "third_verdict": so.NO_AS_BUILT, "tiebreak_outcome": NONE, "tiebreak_reason": how}
            continue
        if spent >= budget_usd:
            stop = stop or f"budget: ${spent:.2f} of ${budget_usd:.2f} spent"
            stopped += 1
            third[qid] = {**out, "third_verdict": orc.NOT_REVIEWED, "third_reason": stop, "tiebreak_outcome": NONE}
            continue
        tools = orc.RowTools(key, counting, built)
        request = so.blind_request(built, how, seen, where[qid], reasons, model_id=model_id, system=system,
                                   max_turns=max_turns, timeout_s=timeout_s, arm=ARM)
        result = llm.run_agent(request, tools.specs())
        calls += 1
        spent += result.cost_usd or 0.0
        for m in result.models_observed or []:
            observed[m] = observed.get(m, 0) + 1
        models.add_usage(usage_total, result.models_usage)
        mismatch.update(models.warn_unexpected(f"the tie-break on {qid}", model_id, result.models_observed))
        row3, gold3, group3 = so.judge_blind(built, how, result.output, result.error, reasons, where[qid], counting,
                                             model=model, today=today, cost=result.cost_usd or 0.0)
        verdict3 = row3["oracle_verdict"]
        with_oracle, why_oracle = so.agree_with(s.get("oracle_verdict", ""), q, how, verdict3, row3, gold3, group3)
        sq, why_not = second_gold(built, how, s, counting)
        with_second, why_second = (so.agree_with(s["second_verdict"], sq, how, verdict3, row3, gold3, group3)
                                   if sq is not None else (False, why_not))
        outcome = settle(row3["oracle_confidence"], with_oracle, with_second)
        why = {ORACLE: f"agrees with the oracle: {why_oracle}",
               SECOND: f"agrees with the second reviewer, not the oracle: {why_second}",
               NONE: (f"{row3['oracle_confidence'] or 'no'} confidence" if row3["oracle_confidence"] != "high"
                      else "agrees with neither")}[outcome]
        if outcome == SECOND and variants.is_variant(q) and _editable(sq) != _editable(q):
            outcome, why = NONE, ("agrees with the second reviewer, whose gold differs: a variant shares its "
                                  f"source's gold, so the person edits {q.get('variant_of')}")
        third[qid] = {**out, "third_verdict": verdict3, "third_confidence": row3["oracle_confidence"],
                      "third_reason": row3["oracle_reason"], "third_rules": row3["oracle_rules"],
                      "third_proposal": row3["oracle_proposal"], "third_gold_result": row3["oracle_gold_result"],
                      "third_primary_group": group3, "third_cost_usd": f"{result.cost_usd or 0:.4f}",
                      "third_error": row3["oracle_error"], "third_model": model_id,
                      "third_models_observed": "; ".join(result.models_observed or []),
                      "agrees_with_oracle": f"{'yes' if with_oracle else 'no'}: {why_oracle}",
                      "agrees_with_second": f"{'yes' if with_second else 'no'}: {why_second}",
                      "tiebreak_outcome": outcome, "tiebreak_reason": why,
                      "second_gold_sql": ((sq or {}).get("gold") or {}).get("sql", "") if outcome == SECOND else ""}
        if outcome == SECOND:
            third[qid] |= _editable(sq)  # the row review-import freezes again
        with log_path.open("a") as f:
            f.write(json.dumps(scrub({
                "id": qid, "at": now(clock), "model": model, "model_id": model_id,
                "models_observed": result.models_observed, "models_usage": result.models_usage, "as_built": how,
                "verdict": verdict3, "confidence": row3["oracle_confidence"], "rules": row3["oracle_rules"],
                "reason": row3["oracle_reason"], "proposal": row3["oracle_proposal"], "primary_group": group3,
                "oracle_verdict": s.get("oracle_verdict"), "second_verdict": s.get("second_verdict"),
                "agrees_with_oracle": with_oracle, "agrees_with_second": with_second, "outcome": outcome,
                "outcome_reason": why, "error": result.error, "cost_usd": result.cost_usd, "usage": result.usage,
                "num_turns": result.num_turns, "model_turns": result.model_turns,
                "duration_ms": result.duration_ms, "tool_calls": tools.log}), default=str) + "\n")
        print(f"  {qid}: {verdict3} ({row3['oracle_confidence'] or '-'}); oracle {s.get('oracle_verdict')}, second "
              f"{s.get('second_verdict')}: {outcome}; ${result.cost_usd or 0:.2f}, ${spent:.2f} so far",
              file=sys.stderr)

    # --- settle, keeping a seeded sample for the person ---
    pool = [r for r in third.values() if r["tiebreak_outcome"] in (ORACLE, SECOND) and r["id"] not in imported]
    picked = {r["id"] for r in sampling.ranked(pool, seed, "tiebreak_sample")[:sample]}
    settled = [r["id"] for r in pool if r["id"] not in picked]
    oracle_model = first_id or str(first_summary.get("model") or "")
    for i in settled:
        r = third[i]
        r |= {"decision": "verified",
              "reviewer": f"oracle ({oracle_model}), second opinion ({r.get('second_model') or second_id}) and "
                          f"tie-breaker ({model_id})",
              "reviewed_on": today.isoformat(), "notes": f"tie-break: {r['tiebreak_reason']}",
              review.SETTLED: review.ORACLE_TIEBREAK}
    for i, r in third.items():
        if i not in settled and i not in imported:
            r[review.SETTLED] = ""
            r["decision"] = ""
            if r["tiebreak_outcome"] == SECOND:  # not imported: the person sees the oracle's gold, as before
                r |= _editable(by_id[i])
    orc._write_csv(set_dir / FILE, CSV_COLUMNS, [third[i] for i in ids if i in third])

    # --- the person's queue: the second opinion's, less the settled rows ---
    human_rows = []
    for qid, h in queue.items():
        if qid in settled or qid not in by_id or review._decided_by(by_id[qid]) in (review.OWNER,
                                                                                     review.TIEBREAK):
            continue
        t = third.get(qid, {})
        why = [x for x in h.get("human_reasons", "").split("; ") if x]
        if qid in picked:
            why.append(SAMPLED)
        human_rows.append({**h, "human_reasons": "; ".join(why), **{c: t.get(c, "") for c in HUMAN_THIRD}})
    orc._write_csv(set_dir / orc.HUMAN_FILE, HUMAN_COLUMNS, human_rows)

    # --- the summary ---
    rows = list(third.values())
    for r in rows:
        if r["third_verdict"] in orc.VERDICTS and r["id"] in done:
            seen_models = [x for x in r.get("third_models_observed", "").split("; ") if x]
            for m in seen_models:
                observed[m] = observed.get(m, 0) + 1
            mismatch.update(models.unexpected(model_id, seen_models))

    def count(values) -> dict:
        out: dict[str, int] = {}
        for v in values:
            out[v or "none"] = out.get(v or "none", 0) + 1
        return dict(sorted(out.items()))

    by_reason = count(w for r in human_rows for w in r["human_reasons"].split("; ") if w)
    summary = scrub({
        "reviewed_by": "tie-break agent", "decision": "Q170", "model": model, "model_id": model_id,
        "models_observed": sorted(observed), "calls_by_model_observed": dict(sorted(observed.items())),
        "model_mismatch": sorted(mismatch), "models_usage": usage_total or None,
        "oracle_model_id": first_id, "second_model_id": second_id, "same_model_as": shares,
        "max_turns": max_turns, "timeout_s": timeout_s, "budget_usd": budget_usd,
        "bedrock": os.environ.get("CLAUDE_CODE_USE_BEDROCK") == "1",
        "isolation": {**ISOLATION, "tools": list(orc.TOOLS)}, "answer_key_sha256": key.sha256,
        "sql_engine": engine.name, "started_at": started_at, "finished_at": now(clock),
        "rows": len(rows), "reviewed": sum(r["third_verdict"] in orc.VERDICTS for r in rows),
        "calls_this_invocation": calls, "kept_from_earlier": sum(i in done for i in third),
        "kept_imported": imported, "not_reviewed": stopped,
        "stopped": stop, "no_as_built": {r["id"]: r["tiebreak_reason"] for r in rows
                                         if r["third_verdict"] == so.NO_AS_BUILT},
        "skipped_owner_decided": skipped_owner,
        "by_second_opinion_reason": count(w for i in ids for w in queue[i]["human_reasons"].split("; ")
                                          if w in TIE_REASONS),
        "by_third_verdict": count(f"{r['third_verdict']}/{r['third_confidence'] or '-'}" for r in rows),
        "by_outcome": count(r["tiebreak_outcome"] for r in rows),
        "settled": len(settled) + len(imported),
        "settled_by_outcome": {o: sum(third[i]["tiebreak_outcome"] == o for i in [*settled, *imported])
                               for o in (ORACLE, SECOND)},
        "sampled": sorted(picked),
        "cost_usd": round(sum(float(r.get("third_cost_usd") or 0) for r in rows), 6),
        "sql": {"queries": counting.calls, "bytes_scanned": counting.bytes_scanned},
        "human_queue": {"file": orc.HUMAN_FILE, "rows": len(human_rows), "seed": seed, "tiebreak_sample": sample,
                        "by_reason": by_reason, "held_out": sum(by_id[r["id"]].get("held_out", False)
                                                                for r in human_rows),
                        "second_opinion_queue": SECOND_HUMAN_FILE, "second_opinion_rows": len(queue)},
        "files": {"verdicts": FILE, "log": LOG_FILE, "human": orc.HUMAN_FILE},
    })
    (set_dir / SUMMARY_FILE).write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def estimate(set_dir: Path) -> dict:
    """For a dry run, without a model or SQL call: the rows a tie-break reviews, by the second opinion's reason."""
    _, main, held, vs = review._load(set_dir)
    by_id = {q["id"]: q for q in [*main, *held, *vs]}
    current, saved = set_dir / orc.HUMAN_FILE, set_dir / SECOND_HUMAN_FILE
    path = current
    if current.exists():
        with current.open(newline="", encoding="utf-8-sig") as f:
            if "third_verdict" in next(csv.reader(f), []):
                path = saved
    if not path.exists():
        raise SystemExit(f"{set_dir} has no second-opinion queue; run oracle-review --second-opinion first")
    queue = {r["id"]: r for r in orc._read_csv(path)}
    ids, owner = _rows_in_scope(set_dir, by_id, queue)
    reasons: dict[str, int] = {}
    for i in ids:
        for w in queue[i]["human_reasons"].split("; "):
            if w in TIE_REASONS:
                reasons[w] = reasons.get(w, 0) + 1
    return {"rows": len(ids), "by_reason": dict(sorted(reasons.items())), "skipped_owner_decided": len(owner)}


def main(args) -> dict:
    from context_evals.backends import make_backends

    model = args.model or MODEL
    budget = BUDGET_USD if args.budget_usd is None else args.budget_usd
    if args.dry_run:
        e = estimate(args.set_dir)
        print(f"{e['rows']} rows for a tie-break ({', '.join(f'{k} {n}' for k, n in e['by_reason'].items())})")
        return e
    key = orc.AnswerKey(args.generator_out)
    orc.bedrock_env(args)
    backends = make_backends(args.sql, args.llm, profile=args.profile, region=args.region)
    s = review_set(args.set_dir, key, backends.require_sql(), backends.require_llm(), model=model,
                   budget_usd=budget, seed=args.seed, sample=args.tiebreak_sample, max_turns=args.max_turns,
                   redo=args.redo)
    stopped = f"; stopped: {s['stopped']}" if s["stopped"] else ""
    by = s["settled_by_outcome"]
    print(f"tie-break on {s['reviewed']} of {s['rows']} rows ({s['model_id']}; the SDK reports "
          f"{', '.join(s['models_observed']) or 'no model'}): {s['settled']} settled oracle-tiebreak "
          f"({by[ORACLE]} on the oracle's gold, {by[SECOND]} on the second reviewer's); ${s['cost_usd']:.2f} model "
          f"cost{stopped}")
    print(f"verdicts in {args.set_dir / FILE}; the person's queue ({s['human_queue']['rows']} rows) rewritten in "
          f"{args.set_dir / orc.HUMAN_FILE}")
    print(f"import: context-evals review-import --set {args.set_dir} --file {args.set_dir / FILE} --by tiebreak "
          f"--sql {args.sql} ...; then the person's file without --by")
    return s
