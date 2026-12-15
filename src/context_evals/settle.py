# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""`review-settle` (#28, Q171): end the gold review of a synthetic set with no person.

On the synthetic benchmark nobody reviews the person's queue (`owner_review_human.csv`) that the oracle, the
second opinion and the tie-break leave. This settles every row of it in code:

- **Unresolved** (queued for `reviewers_disagree`, `low_confidence` or `unsure`, with no tie-break settlement and
  no person's decision): status `contested`. `owner_review.candidates` lists one candidate gold per distinct
  frozen result among the oracle's final gold and the second and third reviewers' golds, each with the reviewers
  behind it, its expected behavior, group, SQL and frozen result. A reviewer's gold is the gold as built when it
  verified, else its proposal (an unsure verdict's too), frozen again at the question's snapshot and clock and,
  where a result was recorded, checked against it. A rejection proposes no gold, and is listed as such. `clarify`,
  `decline` and text golds are candidates too. Variants follow their source. `grade` still grades them (against
  the oracle's final gold); `report` leaves them out of every headline number and scores them against each
  candidate in its sensitivity section.
- **No gold as built** (`no_as_built`) with an oracle decision: the oracle's decision stands (oracle-verified, or
  oracle-rejected), `settled: oracle-only`. So does an oracle rejection with no second opinion (`disputed`).
- **Samples** (`agreed_sample`, `verified_sample`, `tiebreak_sample`) keep their automated decision:
  oracle-agreed and oracle-tiebreak are imported now, through `review-import --by agreed` / `--by tiebreak`
  (files `settle_agreed_samples.csv`, `settle_tiebreak_samples.csv`), and oracle-verified stays. No person checked
  a sample; the summary says so.
- **The English check** (`english_check.csv`, filled by a person: `same`/`different` for a requeued paraphrase,
  `leaks`/`ok` for a leak-check flag): `different` drops the paraphrase; `same` verifies it as
  `paraphrase-verified` (a person checked the English; its gold is its source's); `leaks` drops the question and
  its variants; `ok` clears the flag, and the row's other reasons, if any, settle as above. A blank decision, or a
  row missing from the file, drops the question (conservative), and the summary lists it.

  context-evals review-settle --set SET --sql ENGINE [--english SET/english_check.csv]

Writes the set's question files and `settle_summary.json`, and records the step in build_config.json
`owner_review.settle`. Rerunning gives the same result.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import sys
from pathlib import Path

from context_evals import held_out, oracle_review as orc, review, second_opinion as so, tiebreak as tb, variants
from context_evals.backends import SqlEngine
from context_evals.files import write_jsonl
from context_evals.grading import result_sets_match

SUMMARY_FILE = "settle_summary.json"
ENGLISH_FILE = "english_check.csv"
AGREED_SAMPLES = "settle_agreed_samples.csv"
TIEBREAK_SAMPLES = "settle_tiebreak_samples.csv"
CONTESTED = held_out.CONTESTED
PARAPHRASE_VERIFIED = "paraphrase-verified"
TIE = ("reviewers_disagree", "low_confidence", "unsure")
SAMPLES = ("tiebreak_sample", "agreed_sample", "verified_sample")
ENGLISH = {"paraphrase": (so.REQUEUED, ("same", "different")), "leak": (orc.LEAK, ("leaks", "ok"))}


# --- candidate golds ---------------------------------------------------------------------------------------------

def _same(a: dict, b: dict) -> bool:
    """Two candidates give the same frozen result: the same expected behavior and, when an answer is expected, SQL
    golds whose results match both ways, or the same text gold."""
    if a["expected_behavior"] != b["expected_behavior"]:
        return False
    if a["expected_behavior"] != "answer":
        return True
    g1, g2 = a.get("gold") or {}, b.get("gold") or {}
    if g1.get("kind") != g2.get("kind"):
        return False
    if g1.get("kind") == "sql":
        return result_sets_match(g1, g2["result"]) and result_sets_match(g2, g1["result"])
    return (g1.get("reference_answer"), g1.get("assertions")) == (g2.get("reference_answer"), g2.get("assertions"))


def candidates(q: dict, golds: list[tuple[str, dict | None, str]]) -> tuple[list[dict], list[dict]]:
    """([candidate], [reviewer with no gold, and why]) from [(reviewer, question with its gold or None, why)]: one
    candidate per distinct frozen result, each listing the reviewers behind it, in reviewer order. `current` marks
    the candidate that is the question's own gold, which `grade` already graded against."""
    out: list[dict] = []
    none: list[dict] = []
    for who, g, why in golds:
        if g is None:
            none.append({"reviewer": who, "why": why})
            continue
        c = {"expected_behavior": g.get("expected_behavior"), "primary_group": g.get("primary_group"),
             "gold": g.get("gold") if g.get("expected_behavior") == "answer" else None}
        have = next((x for x in out if _same(x, c)), None)
        if have:
            have["reviewers"].append(who)
            if c["primary_group"] not in have["primary_groups"]:
                have["primary_groups"].append(c["primary_group"])
            continue
        out.append({"reviewers": [who], "expected_behavior": c["expected_behavior"],
                    "primary_groups": [c["primary_group"]], "gold": c["gold"],
                    "sql": (c["gold"] or {}).get("sql", "") if (c["gold"] or {}).get("kind") == "sql" else "",
                    "result_text": review._result_text(c["gold"])})
    mine = {"expected_behavior": q.get("expected_behavior"), "gold": q.get("gold")}
    for c in out:
        c["current"] = _same(c, mine)
    return out, none


# --- the English check -------------------------------------------------------------------------------------------

def read_english(path: Path | None) -> dict[tuple[str, str], dict]:
    """{(id, check): row} from the English-check CSV; `check` is `paraphrase` or `leak` (from its check column, or
    its decision's vocabulary). Refuses a decision outside the check's two words."""
    if path is None or not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    out, problems = {}, []
    for n, r in enumerate(rows, 2):
        decision = (r.get("decision") or "").strip().lower()
        text = (r.get("check") or "").lower()
        check = next((k for k in ENGLISH if k in text), None) or next(
            (k for k, (_, words) in ENGLISH.items() if decision in words), None)
        if check is None:
            problems.append(f"line {n} ({r.get('id')}): check {r.get('check')!r} is neither a paraphrase nor a leak")
            continue
        if decision and decision not in ENGLISH[check][1]:
            problems.append(f"line {n} ({r.get('id')}): decision {decision!r} isn't one of "
                            f"{', '.join(ENGLISH[check][1])} for a {check} check")
            continue
        out[((r.get("id") or "").strip(), check)] = {**r, "decision": decision}
    if problems:
        raise SystemExit(f"{path} not applied; fix these:\n- " + "\n- ".join(problems))
    return out


# --- the command -------------------------------------------------------------------------------------------------

def _human(set_dir: Path) -> dict[str, dict]:
    path = set_dir / orc.HUMAN_FILE
    if not path.exists():
        raise SystemExit(f"{set_dir} has no {orc.HUMAN_FILE}; run oracle-review (and its second opinion and "
                         "tie-break) first")
    return {r["id"]: r for r in orc._read_csv(path)}


def _csv(set_dir: Path, name: str) -> dict[str, dict]:
    path = set_dir / name
    return {r["id"]: r for r in orc._read_csv(path)} if path.exists() else {}


def _sample_import(set_dir: Path, name: str, columns: list[str], rows: list[dict], engine: SqlEngine, by: str,
                   today: dt.date) -> dict | None:
    if not rows:
        return None
    orc._write_csv(set_dir / name, columns, rows)
    return review.import_(set_dir, set_dir / name, engine, today=today, by=by)


def _add_requeued(vs: list[dict], reasons: dict[str, list[str]], needs_english: set[str]) -> None:
    """A paraphrase an import requeued (`paraphrase_gold_changed`) after the person's queue was written isn't in
    the queue, but still needs its English check; without this it would stay needs-owner-review (found live)."""
    for v in vs:
        rec = v.get("owner_review") or {}
        if (v["id"] not in reasons and not v.get("dropped") and rec.get("queued")
                and so.REQUEUED in (rec.get("reasons") or []) and review._decided_by(v) != review.OWNER):
            reasons[v["id"]] = [so.REQUEUED]
            needs_english.add(v["id"])


def settle(set_dir: Path, engine: SqlEngine, english: Path | None = None, today: dt.date | None = None) -> dict:
    """Settle every row of the person's queue (module docstring). Returns the summary, also in SUMMARY_FILE."""
    today = today or dt.date.today()
    human = _human(set_dir)
    reasons = {i: [x for x in r.get("human_reasons", "").split("; ") if x] for i, r in human.items()}
    english = english if english is not None else (set_dir / ENGLISH_FILE)
    checks = read_english(english)
    needs_english = {i for i, why in reasons.items() if so.REQUEUED in why or orc.LEAK in why}
    first_rows = _csv(set_dir, orc.FILE)
    second_rows = _csv(set_dir, so.FILE)
    third_rows = _csv(set_dir, tb.FILE)
    _, main, held, vs = review._load(set_dir)
    by_id = {q["id"]: q for q in [*main, *held, *vs]}
    _add_requeued(vs, reasons, needs_english)
    if needs_english and not english.exists():
        raise SystemExit(f"{len(needs_english)} rows need the English check ({', '.join(sorted(needs_english)[:5])}), "
                         f"and {english} doesn't exist; pass --english")
    fate: dict[str, str] = {}  # id -> what settled it

    # --- the samples first: they go through review-import, which rewrites the files ---
    agreed_rows, tie_rows, verified_sample = [], [], []
    second_gold_of: dict[str, dict] = {}
    built_cache: dict = {}
    first_human = _csv(set_dir, so.FIRST_HUMAN_FILE)
    counting = orc.CountingEngine(engine)

    def built_of(q: dict) -> tuple[dict | None, str]:
        b, how, _ = so.blind_question(q, by_id, first_human, first_rows, counting, built_cache)
        return b, how

    for i, why in reasons.items():
        q = by_id.get(i)
        if q is None or review._decided_by(q) == review.OWNER:
            continue
        if needs_english & {i}:
            continue  # the English check decides it first, below
        if "tiebreak_sample" in why and i in third_rows:
            t = third_rows[i]
            row = {**t, **review._row(q, [], ""), "decision": "verified", review.SETTLED: review.ORACLE_TIEBREAK,
                   "reviewer": f"oracle, second opinion ({t.get('second_model')}) and tie-breaker "
                               f"({t.get('third_model')})", "reviewed_on": today.isoformat(),
                   "notes": f"tie-break: {t.get('tiebreak_reason')} (sampled for a person; no person checked it, "
                            "Q171)"}
            if t.get("tiebreak_outcome") == tb.SECOND:
                b, how = built_of(q)
                sq, why_not = tb.second_gold(b, how, second_rows.get(i, {}), counting) if b else (None, how)
                if sq is None:
                    fate[i] = f"left: the second reviewer's gold can't be rebuilt ({why_not})"
                    continue
                row |= tb._editable(sq)
                second_gold_of[i] = sq
            tie_rows.append(row)
            fate[i] = f"{review.ORACLE_TIEBREAK} (tie-break sample, unchecked; on the {t.get('tiebreak_outcome')}'s gold)"
        elif "agreed_sample" in why and i in second_rows:
            s = second_rows[i]
            agreed_rows.append({**s, **review._row(q, [], ""), "decision": "verified",
                                review.SETTLED: review.ORACLE_AGREED,
                                "reviewer": f"oracle and second opinion ({s.get('second_model')})",
                                "reviewed_on": today.isoformat(),
                                "notes": f"agreed: {s.get('agreement_reason')} (sampled for a person; no person "
                                         "checked it, Q171)"})
            fate[i] = f"{review.ORACLE_AGREED} (agreed sample, unchecked)"
        elif "verified_sample" in why:
            verified_sample.append(i)
            fate[i] = f"{q.get('verification_status')} (verified sample, unchecked)"
    imports = {
        "agreed": _sample_import(set_dir, AGREED_SAMPLES, so.CSV_COLUMNS, agreed_rows, engine, review.AGREED, today),
        "tiebreak": _sample_import(set_dir, TIEBREAK_SAMPLES, tb.CSV_COLUMNS, tie_rows, engine, review.TIEBREAK,
                                   today)}

    # A sample settled on the second reviewer's gold requeued its paraphrases (paraphrase_gold_changed): nobody
    # checked them against the new gold, so they're dropped, as a blank English check would be.
    for i in ((imports["tiebreak"] or {}).get("requeued") or []):
        if i not in reasons:
            reasons[i] = [so.REQUEUED]
            needs_english.add(i)

    # --- then every other row, on the files the imports left ---
    build, main, held, vs = review._load(set_dir)
    by_id = {q["id"]: q for q in [*main, *held, *vs]}
    _add_requeued(vs, reasons, needs_english)
    built_cache.clear()
    updates: dict[str, dict] = {}  # id -> fields to set
    drops: dict[str, str] = {}  # id -> why dropped
    contested: dict[str, dict] = {}
    english_done: dict[str, dict] = {}
    cleared_leaks: list[str] = []

    for i, why in reasons.items():
        q = by_id.get(i)
        if q is None:
            continue
        if review._decided_by(q) == review.OWNER:
            fate[i] = "a person's decision"
            continue
        if i in fate:
            continue  # a sample, settled above
        why = list(why)
        if orc.LEAK in why:
            c = checks.get((i, "leak"), {})
            english_done[f"{i}:leak"] = {"decision": c.get("decision", ""), "notes": c.get("notes", "")}
            if c.get("decision") != "ok":
                drops[i] = ("leak check: the text states a rule's mechanics (a person said it leaks)"
                            if c.get("decision") == "leaks" else
                            "leak check: no decision in the English check, so dropped (conservative)")
                fate[i] = f"dropped ({drops[i]})"
                continue
            cleared_leaks.append(i)
            why = [w for w in why if w != orc.LEAK]
        if so.REQUEUED in why:
            c = checks.get((i, "paraphrase"), {})
            english_done[f"{i}:paraphrase"] = {"decision": c.get("decision", ""), "notes": c.get("notes", "")}
            if c.get("decision") != "same":
                drops[i] = ("paraphrase check: a person said it means something different from its source"
                            if c.get("decision") == "different" else
                            "paraphrase check: no decision in the English check, so dropped (conservative)")
                fate[i] = f"dropped ({drops[i]})"
                continue
            updates[i] = {"verification_status": PARAPHRASE_VERIFIED,
                          "english_check": {"check": "paraphrase", "decision": "same", "notes": c.get("notes", ""),
                                            "checked_on": today.isoformat()}}
            fate[i] = PARAPHRASE_VERIFIED
            continue
        oracle_decided = bool((q.get("owner_review") or {}).get("oracle", {}).get("decision"))
        if so.NO_AS_BUILT in why and oracle_decided:
            updates[i] = {"settled": "oracle-only"}
            fate[i] = f"{q.get('verification_status')} (oracle-only: no gold as built for a second opinion)"
            continue
        if q.get("verification_status") == review.ORACLE_TIEBREAK:
            fate[i] = review.ORACLE_TIEBREAK
            continue
        if set(why) & set(TIE):
            contested[i] = _contest(q, by_id, first_rows, second_rows.get(i, {}), third_rows.get(i, {}),
                                    first_human, counting, built_cache)
            fate[i] = CONTESTED
            continue
        if "disputed" in why and oracle_decided:
            updates[i] = {"settled": "oracle-only"}
            fate[i] = f"{q.get('verification_status')} (oracle-only: the oracle rejected it)"
            continue
        fate[i] = "left: " + "; ".join(why) if why else "kept (leak flag cleared)"

    # --- apply ---
    def apply(q: dict) -> dict:
        i = q["id"]
        src = q.get("variant_of")
        rec = dict(q.get("owner_review") or {})
        if _wrong_as_built(rec, first_rows.get(i)):
            # A --by tiebreak import before Q171 recorded the oracle's edit as the gold as built, on a set whose
            # oracle import predates Q163; the record is wrong, so it goes.
            rec.pop("as_built")
            rec["as_built_removed"] = "it was the oracle's edit, recorded by a later import (Q171)"
            q = {**q, "owner_review": rec}
        if i in drops or (variants.is_variant(q) and src in drops):
            why = drops.get(i) or f"its source {src} was dropped ({drops[src]})"
            rec["settled"] = "dropped"
            rec["settle_reason"] = why
            return {**q, "dropped": why, "owner_review": rec}
        c = contested.get(i) or (contested.get(src) if variants.is_variant(q) else None)
        if c is not None:
            rec |= {"settled": CONTESTED, "candidates": c["candidates"], "no_candidate": c["no_candidate"],
                    "settled_on": today.isoformat()}
            if i not in contested:
                rec["candidates_from"] = src  # a variant shares its source's gold
            return {**q, "verification_status": CONTESTED, "owner_review": rec}
        u = updates.get(i)
        if u:
            if "english_check" in u:
                rec["english_check"] = u["english_check"]
                rec["settled"] = PARAPHRASE_VERIFIED
                return {**q, "verification_status": u["verification_status"], "owner_review": rec}
            rec["settled"] = u["settled"]
            return {**q, "owner_review": rec}
        return q

    new_main = [apply(q) for q in main]
    new_held = [apply(q) for q in held]
    new_vs = [apply(v) for v in vs]
    write_jsonl(set_dir / "questions.jsonl", new_main)
    write_jsonl(set_dir / "variants.jsonl", new_vs)
    if held and new_held != held:
        if (set_dir / held_out.LEDGER).exists():
            print(f"warning: settling changes the held-out set, which has already had a final run "
                  f"({set_dir / held_out.LEDGER})", file=sys.stderr)
        build["held_out"] = {**(build.get("held_out") or {}), "n": len(new_held),
                             "sha256": held_out.write(set_dir, new_held)}
    if cleared_leaks:
        build["owner_review_queue"] = [
            {**e, "reasons": [r for r in e["reasons"] if r != orc.LEAK]} if e["id"] in cleared_leaks else e
            for e in build.get("owner_review_queue") or []]
        lc = (build.setdefault("owner_review", {}).get("leak_check") or {})
        lc["cleared"] = sorted(set(lc.get("cleared") or []) | set(cleared_leaks))
        build["owner_review"]["leak_check"] = lc

    # --- the summary ---
    everything = {q["id"]: q for q in [*new_main, *new_held, *new_vs]}

    def count(values) -> dict:
        out: dict[str, int] = {}
        for v in values:
            out[str(v)] = out.get(str(v), 0) + 1
        return dict(sorted(out.items()))

    contested_all = [q for q in everything.values() if q.get("verification_status") == CONTESTED]
    summary = {
        "decision": "Q171", "settled_on": today.isoformat(), "rows": len(human),
        "person_reviewed_queue": False,
        "samples_checked_by_a_person": 0,
        "note": "No person reviewed the queue. The agreed, verified and tie-break samples keep their automated "
                "decisions unchecked, so they don't estimate the automated reviewers' error rate.",
        "by_fate": count(f.split(" (")[0] for f in fate.values()),
        "fate": dict(sorted(fate.items())),
        "contested": {"questions": sorted(i for i in contested), "with_variants": len(contested_all),
                      "candidates": {i: len(c["candidates"]) for i, c in sorted(contested.items())},
                      "by_primary_group": count(everything[i].get("primary_group") for i in contested),
                      "held_out": sum(bool(everything[i].get("held_out")) for i in contested),
                      "single_candidate": sorted(i for i, c in contested.items() if len(c["candidates"]) == 1),
                      "no_candidate": sorted(i for i, c in contested.items() if not c["candidates"])},
        "samples": {"agreed": sorted(r["id"] for r in agreed_rows), "tiebreak": sorted(r["id"] for r in tie_rows),
                    "tiebreak_on_second_gold": sorted(second_gold_of), "verified": sorted(verified_sample),
                    "imports": {k: (v or {}).get("saved") for k, v in imports.items()}},
        "english_check": {"file": str(english), "decisions": dict(sorted(english_done.items())),
                          "dropped": {i: w for i, w in sorted(drops.items())},
                          "blank_dropped": sorted(i for i, w in drops.items() if "no decision" in w),
                          "leaks_cleared": sorted(cleared_leaks)},
        "statuses": count(q.get("verification_status") or "not recorded" for q in everything.values()
                          if held_out.active(q)),
        "sql": {"queries": counting.calls, "bytes_scanned": counting.bytes_scanned},
    }
    record = build.setdefault("owner_review", {})
    record["settle"] = {k: summary[k] for k in ("decision", "settled_on", "by_fate")} | {"file": SUMMARY_FILE}
    (set_dir / "build_config.json").write_text(json.dumps(build, indent=1))
    (set_dir / SUMMARY_FILE).write_text(json.dumps(summary, indent=1, default=str) + "\n")
    return summary


def _wrong_as_built(rec: dict, first: dict | None) -> bool:
    """Whether owner_review.as_built is the oracle's own edit rather than the gold as built (see apply)."""
    built = rec.get("as_built")
    if not built or not first or (rec.get("oracle") or {}).get("verdict") != "edited":
        return False
    gold = built.get("gold") or {}
    sql = gold.get("sql", "") if gold.get("kind") == "sql" else ""
    return (review._same_sql(sql, first.get("gold_sql", "")) if sql or first.get("gold_sql") else True) and \
        (built.get("expected_behavior") or "") == first.get("expected_behavior", "") and \
        (built.get("primary_group") or "") == first.get("primary_group", "")


def _contest(q: dict, by_id: dict, first_rows: dict, second: dict, third: dict, first_human: dict,
             engine: SqlEngine, cache: dict) -> dict:
    """The candidate golds of an unresolved row: the oracle's final gold, the second reviewer's and the third's."""
    first = first_rows.get(q["id"]) or {}
    built, how, _ = so.blind_question(q, by_id, first_human, first_rows, engine, cache) if first else \
        (None, "no oracle row", {})
    verdict = first.get("oracle_verdict", "")
    if verdict in ("verified", "edited"):
        oracle = (q, "")  # its import left the question with the oracle's final gold
    elif built is not None:
        oracle = tb.second_gold(built, "", first, engine, prefix="oracle", unsure=True)
    else:
        oracle = (None, f"the oracle's verdict is {verdict or 'missing'}")
    golds = [("oracle", *oracle)]
    for prefix, name, row in (("second", "second reviewer", second), ("third", "tie-breaker", third)):
        if not row or not row.get(f"{prefix}_verdict"):
            golds.append((name, None, "didn't review it"))
        elif built is None:
            golds.append((name, None, f"no gold as built ({how})"))
        else:
            golds.append((name, *tb.second_gold(built, how, row, engine, prefix=prefix, unsure=True)))
    found, none = candidates(q, golds)
    return {"candidates": found, "no_candidate": none}


def main(args) -> dict:
    from context_evals.backends import make_backends

    backends = make_backends(args.sql, None, profile=args.profile, region=args.region)
    s = settle(args.set_dir, backends.require_sql(), english=args.english)
    c = s["contested"]
    print(f"settled {s['rows']} rows of {args.set_dir / orc.HUMAN_FILE} with no person (Q171): "
          + ", ".join(f"{k} {n}" for k, n in s["by_fate"].items()))
    print(f"{len(c['questions'])} contested questions ({c['with_variants']} with their variants), by group: "
          + (", ".join(f"{g} {n}" for g, n in c["by_primary_group"].items()) or "none")
          + f"; {s['sql']['queries']} SQL queries to freeze candidate golds")
    print(f"summary in {args.set_dir / SUMMARY_FILE}; `report` leaves contested questions out of the headline "
          "and scores them as a sensitivity range")
    return s
