# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Owner review (ADR 0002, #11): the queue of questions a data owner checks, exported as a CSV they edit in a
spreadsheet and imported back into the eval set.

The queue (`build_config.json` `owner_review_queue`, one `{id, reasons}` per question, never twice) holds:

- `round_trip`: SQL questions whose round trip failed (#9);
- `text_gold`: a seeded 10% of text questions, whose gold an LLM wrote (#10);
- `perturbed`: every perturbed negative (#10);
- `paraphrase_round_trip` / `paraphrase_unchecked`: paraphrase variants nothing confirmed mean the same (#24);
- `sample`: a seeded 20% of each primary group of the main set, at least one per group (#11);
- `held_out`: the whole held-out set (#11);
- `paraphrase_gold_changed`: a paraphrase whose source's gold an owner edited, so its round trip no longer
  says anything (added on import);
- `disagreement`: a question most arms got wrong in a graded run (`review-queue --run R`, #30; see
  `queue_disagreements`);
- `drift`: a question whose gold returned a different result, or failed, when the run re-executed it
  (`<run>/gold_drift.jsonl`, #22), so an owner re-freezes it (`review-queue --run R` again);
- `matcher_gold`: a question one of whose answers a data owner graded `acceptable` with cause `gold` in the
  run's matcher check (`<run>/matcher_grades.jsonl`, #33, #34): the answer was right and the frozen gold is
  wrong, so an owner re-freezes it (`review-queue --run R` again; see `_matcher_gold`);
- `leak_check`: synthetic sets only, a question whose text states a rule's mechanics
  (`oracle-review` queues it, #28 Q157).

On the synthetic benchmark the oracle agent decides first (`oracle-review`, imported with `--by oracle`), and a
person's later decision replaces its own (see `import_`).

A question can have several reasons. Being queued for `sample` or `held_out` alone doesn't change a
question's verification status: it passed every automatic check, and the owner's spot check is what can
raise it to owner-verified.

The CSV has one row per queued question. The owner fills `decision` (`verified` or `rejected`), and may edit
`expected_behavior`, `primary_group` and the gold (`gold_sql`, or `reference_answer` and `assertions`, one per
line), plus `reviewer`, `reviewed_on` and `notes`. Every other column is there to read. Importing applies the
decided rows to questions.jsonl, held_out.jsonl and variants.jsonl; rows with no decision are left alone, so
an owner can import in batches, and importing the same file twice changes nothing more.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
import math
import sys
from pathlib import Path

from context_evals import checks, gold as gold_mod, held_out, querylog, sampling, snapshots, tickets, variants
from context_evals import writer
from context_evals.backends import SqlEngine, SqlError
from context_evals.files import read_jsonl, write_jsonl
from context_evals.grading import EXPECTED_BEHAVIORS
from context_evals.grouping import GROUPS

FILE = "owner_review.csv"
# Every imported CSV is copied here, numbered in import order, so a rebuilt set can take the same edits again
# (#31). build-set never writes into it.
SAVED = "owner_review_imports"
SAMPLE_FRACTION = 0.2
VERIFIED = "owner-verified"
DECISIONS = {"verified": VERIFIED, "rejected": held_out.REJECTED}
# Who decided (#28, Q157). On the synthetic benchmark an oracle agent with the generator's answer key reviews the
# queue first (`oracle-review`); its decisions get their own statuses, and a person's decision, imported after,
# replaces them. Customer sets have only owners.
OWNER, ORACLE = "owner", "oracle"
ORACLE_VERIFIED = "oracle-verified"
# Settled by two independent reviewers (#28, Q163): the oracle and a second, isolated reviewer that never saw the
# oracle's verdict agreed, by a rule computed in code, on the gold (`oracle-review --second-opinion`). Verified
# only: a rejection or any other disagreement goes to a person.
AGREED = "agreed"
ORACLE_AGREED = "oracle-agreed"
# Settled by a third, blind tie-breaker (#28, Q170): it agreed, with high confidence and by the same rules, with the
# oracle or with the second reviewer on a row the two left to the person (`oracle-review --tiebreak`).
TIEBREAK = "tiebreak"
ORACLE_TIEBREAK = "oracle-tiebreak"
STATUSES = {OWNER: DECISIONS, ORACLE: {"verified": ORACLE_VERIFIED, "rejected": held_out.ORACLE_REJECTED},
            AGREED: {"verified": ORACLE_AGREED}, TIEBREAK: {"verified": ORACLE_TIEBREAK}}
# Columns an oracle-review CSV adds; review-import --by oracle records them on the question.
ORACLE_COLUMNS = ("oracle_verdict", "oracle_confidence", "oracle_reason", "oracle_rules")
# Columns a second-opinion CSV adds; review-import --by agreed records them on the question. `settled` marks the
# file: only its rows with settled = oracle-agreed carry a decision.
SECOND_COLUMNS = ("second_verdict", "second_confidence", "second_reason", "second_rules", "second_model",
                  "first_model", "agreement", "agreement_reason")
SETTLED = "settled"
# Columns a tie-break CSV adds; review-import --by tiebreak records them. `tiebreak_outcome` marks the file: whose
# gold a settled row keeps, the oracle's or the second reviewer's.
TIEBREAK_COLUMNS = ("third_verdict", "third_confidence", "third_reason", "third_rules", "third_model",
                    "tiebreak_outcome", "tiebreak_reason", "agrees_with_oracle", "agrees_with_second")

# Read-only columns, then the ones the owner edits.
COLUMNS = ["id", "reasons", "set", "status", "question", "source", "variant_of", "negative", "secondary_tags",
           "gold_result", "round_trip_sql", "round_trip_reason",
           "expected_behavior", "primary_group", "gold_sql", "reference_answer", "assertions",
           "decision", "reviewer", "reviewed_on", "notes"]
EDITABLE = ("expected_behavior", "primary_group", "gold_sql", "reference_answer", "assertions",
            "decision", "reviewer", "reviewed_on", "notes")


def sample(questions: list[dict], seed: int = 0, fraction: float = SAMPLE_FRACTION) -> list[str]:
    """A seeded `fraction` of each primary group (rounded up, so every group gets at least one), the top of
    each group ranked by a hash of the seed and the id. Drawn from every question in the group, whatever else
    queues it, so the sample's error rate estimates the group's."""
    by_group: dict[str, list[dict]] = {}
    for q in questions:
        by_group.setdefault(str(q.get("primary_group")), []).append(q)
    chosen = {q["id"] for qs in by_group.values()
              for q in sampling.ranked(qs, seed, "owner_sample")[:math.ceil(fraction * len(qs) - 1e-9)]}
    return [q["id"] for q in questions if q["id"] in chosen]


def merge(queue: list[dict], entries: list[dict]) -> list[dict]:
    """The queue with `entries` added: a question already queued gains the new reasons, so none is queued
    twice. Order: first appearance."""
    out: dict[str, dict] = {}
    for e in [*queue, *entries]:
        have = out.setdefault(e["id"], {k: v for k, v in e.items() if k != "reasons"} | {"reasons": []})
        have["reasons"] += [r for r in e["reasons"] if r not in have["reasons"]]
    return list(out.values())


def mark_queued(questions: list[dict], queue: list[dict]) -> None:
    """Set each queued question's owner_review reasons from the queue (in place)."""
    reasons = {e["id"]: e["reasons"] for e in queue}
    for q in questions:
        if q["id"] in reasons:
            q["owner_review"] = {**(q.get("owner_review") or {}), "queued": True, "reasons": list(reasons[q["id"]])}


# --- export -------------------------------------------------------------------------------------------------

def _result_text(gold: dict | None) -> str:
    if not gold or gold.get("kind") != "sql":
        return ""
    res = gold["result"]
    lines = [" | ".join(res["columns"]), *(" | ".join("NULL" if v is None else str(v) for v in r)
                                          for r in res["rows"])]
    if gold.get("ties"):
        lines.append(tie_rule(gold["ties"]))
    return "\n".join(lines)


def tie_rule(ties: dict) -> str:
    """A gold's LIMIT tie rule (#9), in words."""
    return (f"(LIMIT {ties['limit']}: any {ties['limit']} rows made of the {len(ties['required'])} rows ahead of "
            f"the tie plus rows from the {len(ties['tied'])} tied rows are correct)")


def _negative_text(q: dict) -> str:
    neg = q.get("negative")
    if not neg:
        return ""
    if neg.get("origin") == "perturbed":
        return (f"perturbed ({neg.get('perturbation')}) from {neg.get('base_id')}; changed: {neg.get('changed')}; "
                f"why: {neg.get('why')}")
    return f"mined ({neg.get('resolution')})"


def _row(q: dict, reasons: list[str], where: str) -> dict:
    g = q.get("gold") or {}
    rt = (q.get("checks") or {}).get("round_trip") or {}
    review = q.get("owner_review") or {}
    decision = next((d for d, s in DECISIONS.items() if review.get("decision") == d), "")
    return {
        "id": q["id"], "reasons": "; ".join(reasons), "set": where, "status": q.get("verification_status") or "",
        "question": q["text"], "source": (q.get("source") or {}).get("kind", ""),
        "variant_of": q.get("variant_of") or "", "negative": _negative_text(q),
        "secondary_tags": ", ".join(q.get("secondary_tags") or []),
        "gold_result": _result_text(q.get("gold")),
        "round_trip_sql": "" if rt.get("inherited_from") else (rt.get("sql") or ""),
        "round_trip_reason": "" if rt.get("inherited_from") else (rt.get("reason") or ""),
        "expected_behavior": q.get("expected_behavior") or "", "primary_group": q.get("primary_group") or "",
        "gold_sql": g.get("sql", "") if g.get("kind") == "sql" else "",
        "reference_answer": g.get("reference_answer", "") if g.get("kind") == "text" else "",
        "assertions": "\n".join(g.get("assertions") or []) if g.get("kind") == "text" else "",
        "decision": decision, "reviewer": review.get("reviewer") or "", "reviewed_on": review.get("reviewed_on") or "",
        "notes": review.get("notes") or "",
    }


def _load(set_dir: Path) -> tuple[dict, list[dict], list[dict], list[dict]]:
    build = json.loads((set_dir / "build_config.json").read_text())
    main = read_jsonl(set_dir / "questions.jsonl")
    held = read_jsonl(held_out.path(set_dir)) if held_out.path(set_dir).exists() else []
    return build, main, held, variants.read(set_dir)


def export(set_dir: Path, out: Path | None = None) -> Path:
    """Write the owner-review CSV (default `<set>/owner_review.csv`), one row per queued question in queue
    order, showing any decision already imported."""
    build, main, held, vs = _load(set_dir)
    where = {**{q["id"]: ("main", q) for q in main}, **{q["id"]: ("held_out", q) for q in held},
             **{v["id"]: ("variant", v) for v in vs}}
    out = out or set_dir / FILE
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS)
    w.writeheader()
    for e in build.get("owner_review_queue") or []:
        if e["id"] in where and not where[e["id"]][1].get("dropped"):  # a dropped variant has nothing to review
            kind, q = where[e["id"]]
            w.writerow(_row(q, e["reasons"], kind))
    out.write_text(buf.getvalue())
    return out


# --- import -------------------------------------------------------------------------------------------------

def _cell(row: dict, col: str) -> str:
    return (row.get(col) or "").replace("\r\n", "\n").strip()


def _same_sql(a: str, b: str) -> bool:
    return " ".join(a.split()).rstrip(";") == " ".join(b.split()).rstrip(";")


def _new_gold(q: dict, row: dict, expected: str, engine: SqlEngine | None, dialect: str | None
              ) -> tuple[dict | None, list[str], dict]:
    """(gold, problems, check results to update) for a reviewed row. An edited SQL gold is pinned to the
    question's date and data snapshot, run and frozen again, and must pass the gold checks."""
    old = q.get("gold")
    if expected != "answer":
        return old, [], {}  # graded on answer status alone
    sql, ref = _cell(row, "gold_sql"), _cell(row, "reference_answer")
    assertions = [a.strip() for a in _cell(row, "assertions").split("\n") if a.strip()]
    if sql and (ref or assertions):
        return old, ["give either gold_sql or reference_answer and assertions, not both"], {}
    if sql:
        if old and old.get("kind") == "sql" and _same_sql(sql, old["sql"]):
            return old, [], {}
        if engine is None:
            return old, ["the SQL gold changed, so importing needs --sql to run and freeze it"], {}
        ref = q.get("snapshot")
        if ref:  # frozen at the question's data snapshot, like the rest of its set (#22)
            reason = snapshots.why_not(engine, ref)
            if reason:
                return old, [f"the question's gold is frozen at data snapshot {ref.get('id')}, which this engine "
                             f"can't read ({reason}); import with the --sql engine the set was built on"], {}
            engine = snapshots.PinnedEngine(engine, ref)
        kind = querylog.statement_kind(sql, dialect)
        if kind != "query":
            return old, [f"gold_sql isn't a single read-only query ({kind})"], {}
        pinned = writer.pin_clock(sql.rstrip().rstrip(";"), variants._when(q), dialect)
        try:
            new, _ = gold_mod.freeze(pinned, engine)
        except SqlError as e:
            return old, [f"gold_sql failed: {e}"], {}
        for check in (checks.same_result_twice(new, engine), checks.result_size(new)):
            if check:
                return old, [check], {}
        return new, [], {"gold_runs": {"passed": True}, "same_result_twice": {"passed": True},
                         "result_size": {"passed": True, "rows": len(new["result"]["rows"])}}
    if ref or assertions:
        new = {"kind": "text", "reference_answer": ref, "assertions": assertions}
        if old and old.get("kind") == "text" and (old["reference_answer"], old["assertions"]) == (ref, assertions):
            return old, [], {}
        bad = tickets.assertions_check(new)
        return (old, [bad], {}) if bad else (new, [], {"assertions": {"passed": True, "count": len(assertions)}})
    return old, ["an answer is expected, so it needs gold: gold_sql, or reference_answer and assertions"], {}


def import_(set_dir: Path, path: Path, engine: SqlEngine | None = None, reviewer: str | None = None,
            today: dt.date | None = None, by: str = "owner") -> dict:
    """Apply an edited owner-review CSV to the eval set; returns the summary also appended to build_config.json
    `owner_review.imports`. Every row is checked first, and nothing is written if any is wrong.

    A verified row sets `owner-verified` and applies the edits; a rejected row sets `owner-rejected`, which
    nothing runs. Variants follow their source: an edited gold, expected behavior or primary group is copied to
    them (and a paraphrase whose source's gold changed goes back in the queue); a source rejected, or no longer
    expecting an answer, drops its variants. A variant's own row takes a decision only.

    `by` is who decided: `owner` (a person; statuses owner-verified and owner-rejected) or `oracle` (the synthetic
    benchmark's oracle agent, #28 Q157; oracle-verified and oracle-rejected, with its verdict, confidence, reason
    and rules kept as `owner_review.oracle`). A person's decision wins: an oracle row for a question a person
    already decided is skipped, and a person's row replaces the oracle's decision, recording whether it overrode
    it (`owner_review.overrode_oracle`).

    `agreed` (#28, Q163) imports a second-opinion file (`oracle-review --second-opinion`): its decided rows are
    questions the oracle and an independent second reviewer agreed on, which get `oracle-agreed`, with the second
    reviewer's verdict kept as `owner_review.second_opinion` beside the oracle's. They change nothing else and
    need the oracle's decision imported first. A person's decision still wins, and an oracle re-import skips them.

    `tiebreak` (#28, Q170) imports a tie-break file (`oracle-review --tiebreak`): its decided rows get
    `oracle-tiebreak`, with the tie-breaker's verdict kept as `owner_review.tiebreak` and the second reviewer's as
    `owner_review.second_opinion`. A row whose outcome is `oracle` changes nothing; one whose outcome is `second`
    carries the second reviewer's gold, frozen again like any edit, and records `owner_review.overrode_oracle`.

    The first import that changes a question's gold, expected behavior or group records what it was as
    `owner_review.as_built`, so a later reviewer can be shown the gold as built (Q163)."""
    if by not in STATUSES:
        raise SystemExit(f"--by {by!r} isn't one of {', '.join(STATUSES)}")
    today = today or dt.date.today()
    build, main, held, vs = _load(set_dir)
    dialect = gold_mod.DIALECTS.get(engine.name) if engine is not None else None
    by_id = {q["id"]: q for q in [*main, *held, *vs]}
    queued = {e["id"] for e in build.get("owner_review_queue") or []}
    shares = {}
    share_file = set_dir / "traffic_share.json"
    if share_file.exists():
        shares = {str(s["primary_group"]): s["share"] for s in json.loads(share_file.read_text())["groups"]}
    with path.open(newline="", encoding="utf-8-sig") as f:  # a spreadsheet may add a byte-order mark
        reader = csv.DictReader(f)
        missing = [c for c in ("id", *EDITABLE) if c not in (reader.fieldnames or [])]
        if missing:
            raise SystemExit(f"{path} isn't an owner-review file: missing columns {', '.join(missing)}")
        rows = list(reader)
        oracle_file = "oracle_verdict" in (reader.fieldnames or [])
        tiebreak_file = SETTLED in (reader.fieldnames or []) and "tiebreak_outcome" in (reader.fieldnames or [])
        second_file = SETTLED in (reader.fieldnames or []) and not tiebreak_file
    if by == TIEBREAK and not tiebreak_file:
        raise SystemExit(f"{path} isn't a tie-break file (no {SETTLED} and tiebreak_outcome columns); --by "
                         f"{TIEBREAK} imports tiebreak.csv")
    if tiebreak_file and by != TIEBREAK and any(_cell(r, "decision") for r in rows):
        raise SystemExit(f"{path} is a tie-break file: import it with --by {TIEBREAK}")
    if by == AGREED and not second_file:
        raise SystemExit(f"{path} isn't a second-opinion file (no {SETTLED} column); --by {AGREED} imports "
                         "second_opinion.csv")
    if second_file and by != AGREED and any(_cell(r, "decision") for r in rows):
        raise SystemExit(f"{path} is a second-opinion file: import it with --by {AGREED}")
    if oracle_file and by == OWNER and not any((q.get("owner_review") or {}).get("oracle")
                                               for q in [*main, *held, *vs]):
        raise SystemExit(f"{path} shows the oracle's verdicts, but none is imported into {set_dir}: import its "
                         f"oracle_review.csv with --by oracle first, so the person's decisions are recorded as "
                         f"confirming or overriding the oracle's")

    problems: list[str] = []
    updates: dict[str, dict] = {}
    skipped_owner: list[str] = []
    skipped_agreed: list[str] = []
    skipped_tiebreak: list[str] = []
    for n, row in enumerate(rows, 2):  # line 1 is the header
        qid, decision = _cell(row, "id"), _cell(row, "decision").lower()
        if not decision:
            continue
        where = f"{path.name} line {n} ({qid})"
        q = by_id.get(qid)
        if q is None or qid not in queued:
            problems.append(f"{where}: not a queued question in this eval set")
            continue
        if decision not in DECISIONS:
            problems.append(f"{where}: decision {decision!r} isn't one of {', '.join(DECISIONS)}")
            continue
        expected = _cell(row, "expected_behavior")
        group = _cell(row, "primary_group") or None
        if expected not in EXPECTED_BEHAVIORS:
            problems.append(f"{where}: expected_behavior {expected!r} isn't one of {', '.join(EXPECTED_BEHAVIORS)}")
            continue
        if group is not None and group not in GROUPS:
            problems.append(f"{where}: primary_group {group!r} isn't one of {', '.join(GROUPS)}")
            continue
        if by in (ORACLE, AGREED, TIEBREAK) and _decided_by(q) == OWNER:
            skipped_owner.append(qid)  # a person already decided it, and a person's answer wins
            continue
        if by == ORACLE and _decided_by(q) == AGREED:
            skipped_agreed.append(qid)  # two reviewers settled it; the oracle's file alone doesn't undo that
            continue
        if by in (ORACLE, AGREED) and _decided_by(q) == TIEBREAK:
            skipped_tiebreak.append(qid)  # a tie-breaker settled it; an earlier reviewer's file doesn't undo that
            continue
        outcome = _cell(row, "tiebreak_outcome")
        if by == TIEBREAK:
            if decision != "verified" or _cell(row, SETTLED) != ORACLE_TIEBREAK or outcome not in ("oracle", "second"):
                problems.append(f"{where}: only a row settled {ORACLE_TIEBREAK}, on the oracle's or the second "
                                "reviewer's gold, takes a decision, and it's verified")
                continue
            if _cell(row, "oracle_verdict") in ("verified", "edited", "rejected") and not (
                    q.get("owner_review") or {}).get("oracle"):
                problems.append(f"{where}: the oracle's decision isn't imported; import oracle_review.csv with "
                                "--by oracle first")
                continue
        if by == AGREED:
            if decision != "verified" or _cell(row, SETTLED) != ORACLE_AGREED:
                problems.append(f"{where}: only a row settled {ORACLE_AGREED} takes a decision, and it's verified")
                continue
            if not (q.get("owner_review") or {}).get("oracle"):
                problems.append(f"{where}: the oracle's decision isn't imported; import oracle_review.csv with "
                                "--by oracle first")
                continue
        review = {"decision": decision, "reviewer": _cell(row, "reviewer") or reviewer,
                  "reviewed_on": _cell(row, "reviewed_on") or today.isoformat(), "notes": _cell(row, "notes"),
                  "imported_on": today.isoformat(), "by": by}
        if by == ORACLE:
            review["oracle"] = {"decision": decision, "verdict": _cell(row, "oracle_verdict"),
                                "confidence": _cell(row, "oracle_confidence"), "reason": _cell(row, "oracle_reason"),
                                "rules": [r.strip() for r in _cell(row, "oracle_rules").replace(";", ",").split(",")
                                          if r.strip()],
                                "imported_on": today.isoformat()}
        if by in (AGREED, TIEBREAK):
            review["second_opinion"] = {
                "verdict": _cell(row, "second_verdict"), "confidence": _cell(row, "second_confidence"),
                "reason": _cell(row, "second_reason"),
                "rules": [r.strip() for r in _cell(row, "second_rules").replace(";", ",").split(",") if r.strip()],
                "model": _cell(row, "second_model"), "first_model": _cell(row, "first_model"),
                "agreement": _cell(row, "agreement_reason"), "imported_on": today.isoformat()}
        if by == TIEBREAK:
            review["tiebreak"] = {
                "outcome": outcome, "verdict": _cell(row, "third_verdict"),
                "confidence": _cell(row, "third_confidence"), "reason": _cell(row, "third_reason"),
                "rules": [r.strip() for r in _cell(row, "third_rules").replace(";", ",").split(",") if r.strip()],
                "model": _cell(row, "third_model"), "why": _cell(row, "tiebreak_reason"),
                "agrees_with_oracle": _cell(row, "agrees_with_oracle"),
                "agrees_with_second": _cell(row, "agrees_with_second"), "imported_on": today.isoformat()}
            # The settled gold is the second reviewer's, not the oracle's (Q170).
            review["overrode_oracle"] = outcome == "second"
        if variants.is_variant(q):
            current = _row(q, [], "variant")
            if any(_cell(row, c) != current[c].strip() for c in ("expected_behavior", "primary_group", "gold_sql",
                                                                  "reference_answer", "assertions")):
                problems.append(f"{where}: a variant shares its source's gold; edit {q['variant_of']} instead")
                continue
            updates[qid] = {"review": review, "changed": []}
            continue
        if decision == "rejected":
            updates[qid] = {"review": review, "changed": []}
            continue
        new_gold, bad, fresh = _new_gold(q, row, expected, engine, dialect)
        if bad:
            problems += [f"{where}: {b}" for b in bad]
            continue
        changed = [name for name, old, new in (("gold", q.get("gold"), new_gold),
                                               ("expected_behavior", q.get("expected_behavior"), expected),
                                               ("primary_group", q.get("primary_group"), group)) if old != new]
        if by == AGREED and changed:
            problems.append(f"{where}: an agreed row confirms the imported gold; it can't change "
                            f"{', '.join(changed)}")
            continue
        if by == TIEBREAK and outcome == "oracle" and changed:
            problems.append(f"{where}: a tie-break on the oracle's gold confirms it; it can't change "
                            f"{', '.join(changed)}")
            continue
        updates[qid] = {"review": review, "changed": changed, "gold": new_gold, "expected_behavior": expected,
                        "primary_group": group, "checks": fresh}
    if problems:
        raise SystemExit("owner review not imported; fix these and import again:\n- " + "\n- ".join(problems))

    def apply(q: dict, u: dict) -> dict:
        old = q.get("owner_review") or {}
        changed = list(dict.fromkeys([*(old.get("changed") or []), *u["changed"]]))  # so a re-import keeps them
        review = {**old, **u["review"], "changed": changed}
        # Only the first import to change it knows the gold as built: after an earlier change with no record (a
        # set imported before Q163), the question's current gold is that import's, not the gold as built.
        if u["changed"] and not old.get("as_built") and not old.get("changed"):
            review["as_built"] = {"gold": q.get("gold"), "expected_behavior": q.get("expected_behavior"),
                                  "primary_group": q.get("primary_group")}
        if by == OWNER and old.get("oracle"):
            # The person overrode the oracle when they decided otherwise or changed what it left. A re-import of
            # the same file keeps the first answer.
            review["overrode_oracle"] = (bool(old.get("overrode_oracle")) if old.get("by") == OWNER else
                                         u["review"]["decision"] != old["oracle"].get("decision") or bool(u["changed"]))
        q = {**q, "verification_status": STATUSES[by][u["review"]["decision"]], "owner_review": review}
        if "gold" in u:
            q.update(gold=u["gold"], expected_behavior=u["expected_behavior"], primary_group=u["primary_group"],
                     checks={**(q.get("checks") or {}), **u["checks"]})
            if "primary_group" in u["changed"]:
                q["traffic_weight"] = shares.get(str(u["primary_group"]), 0.0)
        return q

    main = [apply(q, updates[q["id"]]) if q["id"] in updates else q for q in main]
    new_held = [apply(q, updates[q["id"]]) if q["id"] in updates else q for q in held]
    sources = {q["id"]: q for q in [*main, *new_held]}
    requeue: list[dict] = []
    kept_variants, dropped, followed = [], [], []
    for v in vs:
        if v["id"] in updates:
            v = apply(v, updates[v["id"]])
        src = sources.get(v["variant_of"])
        if (src is None or not held_out.active(src)
                or v.get("variant_kind") not in variants.kinds_for(src)):  # e.g. a paraphrase of a new abstention
            # Kept in the file, marked, so a report's runs of it still resolve; nothing runs it again.
            if not v.get("dropped"):
                dropped.append(v["id"])
            reason = ("source rejected" if src is None or not held_out.active(src)
                      else "source no longer expects an answer")
            kept_variants.append({**v, "dropped": reason})
            continue
        u = updates.get(src["id"])
        if u and "gold" in u:
            v = {**v, "gold": src["gold"], "expected_behavior": src["expected_behavior"],
                 "primary_group": src["primary_group"], "traffic_weight": src.get("traffic_weight")}
            if u["changed"]:
                followed.append(v["id"])
        if v.get("variant_kind") == "typo" and held_out.active(v):
            v["verification_status"] = src.get("verification_status")  # a typo inherits its source's status
        if (v.get("variant_kind") == "paraphrase" and u and "gold" in u["changed"]
                and (src.get("gold") or {}).get("kind") == "sql" and held_out.active(v)):
            # Its round trip matched the old gold, which the owner just changed, so it no longer says anything.
            reasons = [*((v.get("owner_review") or {}).get("reasons") or []), "paraphrase_gold_changed"]
            v = {**v, "verification_status": "needs-owner-review",
                 "owner_review": {"queued": True, "reasons": list(dict.fromkeys(reasons))}}
            requeue.append({"id": v["id"], "reasons": ["paraphrase_gold_changed"], "variant_of": src["id"]})
        kept_variants.append(v)

    saved = _save(set_dir, path)
    held_changed = new_held != held
    if held_changed and (set_dir / held_out.LEDGER).exists():
        print(f"warning: this import changes the held-out set, which has already had a final run "
              f"({set_dir / held_out.LEDGER})", file=sys.stderr)
    write_jsonl(set_dir / "questions.jsonl", main)
    write_jsonl(set_dir / "variants.jsonl", kept_variants)
    if held:
        sha = held_out.write(set_dir, new_held) if held_changed else held_out.sha256_of(held_out.path(set_dir))
        build["held_out"] = {**(build.get("held_out") or {}), "n": len(new_held), "sha256": sha}
    summary = {"file": str(path), "saved": saved, "imported_on": today.isoformat(),
               "verified": sorted(i for i, u in updates.items() if u["review"]["decision"] == "verified"),
               "rejected": sorted(i for i, u in updates.items() if u["review"]["decision"] == "rejected"),
               "edited": {i: u["changed"] for i, u in sorted(updates.items()) if u["changed"]},
               "variants_followed": followed, "variants_dropped": dropped,
               "requeued": [e["id"] for e in requeue], "by": by, "skipped_owner_decided": skipped_owner,
               **({"skipped_agreed": skipped_agreed} if skipped_agreed else {}),
               **({"skipped_tiebreak": skipped_tiebreak} if skipped_tiebreak else {})}
    build["owner_review_queue"] = merge(build.get("owner_review_queue") or [], requeue)
    record = build.setdefault("owner_review", {})
    record["imports"] = [*(record.get("imports") or []), summary]
    (set_dir / "build_config.json").write_text(json.dumps(build, indent=1))
    return summary


def _decided_by(q: dict) -> str | None:
    """Who made a question's latest decision: `owner`, `oracle`, `agreed`, `tiebreak`, or None if nobody has. An import from before
    #28 records no `by`; its decision was a person's."""
    review = q.get("owner_review") or {}
    if not review.get("decision"):
        return None
    return review.get("by") or OWNER


# --- disagreement after a run (#30) -------------------------------------------------------------------------

DISAGREEMENT = "disagreement"
# A question is queued when more than this share of the arms that answered it got it wrong ("most arms").
ARM_SHARE = 0.5
# ...and at least this many arms answered it, so a floor-arm-only run doesn't queue everything the floor misses.
MIN_ARMS = 2


def disagreements(outcomes: list[dict], arm_share: float = ARM_SHARE, min_arms: int = MIN_ARMS) -> dict[str, dict]:
    """{question id: {"arms", "wrong", "share", "queued"}} from graded outcomes.

    Per question and arm: within each model, the share of its trials whose outcome isn't `correct`, leaving out
    run failures (they say nothing about gold); then the mean over the models with any trial left, so a model
    with extra split trials weighs the same as one without. The arm got the question wrong when that mean is
    over one half. An arm with nothing but run failures doesn't count. The question is queued when at least
    `min_arms` arms count and more than `arm_share` of them got it wrong."""
    trials: dict[str, dict[str, dict[str, list[bool]]]] = {}
    for o in outcomes:
        if o["outcome"] == "run_failure":
            continue
        trials.setdefault(o["question_id"], {}).setdefault(o["arm"], {}).setdefault(o["model"], []).append(
            o["outcome"] != "correct")
    out = {}
    for qid, arms in trials.items():
        rates = {arm: sum(sum(t) / len(t) for t in models.values()) / len(models) for arm, models in arms.items()}
        wrong = sorted(a for a, r in rates.items() if r > 0.5)
        share = len(wrong) / len(rates)
        out[qid] = {"arms": len(rates), "wrong": wrong, "share": share,
                    "queued": len(rates) >= min_arms and share > arm_share + 1e-9}
    return out


DRIFT = "drift"


def _drifted(run_dir: Path, questions: dict, variant_of: dict[str, str | None]) -> dict[str, dict]:
    """{question id: its first gold check that wasn't `same`} from the run's gold_drift.jsonl (#22). A variant
    shares its source's gold, so a drifted variant counts for its source."""
    out: dict[str, dict] = {}
    for qid, check in snapshots.drifted(run_dir / snapshots.DRIFT_FILE).items():
        qid = variant_of.get(qid) or qid
        if qid in questions:
            out.setdefault(qid, check)
    return out


MATCHER_GOLD = "matcher_gold"


def _matcher_gold(run_dir: Path, questions: dict) -> dict[str, list[str]]:
    """{question id: keys of its answers a data owner graded `acceptable` with cause `gold`} from the run's
    matcher check (#33), in grade order; the question id comes from the sample's row for each key. A run with
    no imported grades has none. The grades count whatever the matcher version: a wrong gold doesn't depend on
    the matcher."""
    from context_evals import matcher_validation as mv  # here, since it imports this module

    grades_path, sample_path = run_dir / mv.GRADES, run_dir / mv.SAMPLE
    if not grades_path.exists() or not sample_path.exists():
        return {}
    rows = {r["key"]: r for r in json.loads(sample_path.read_text())["rows"]}
    out: dict[str, list[str]] = {}
    for g in read_jsonl(grades_path):
        row = rows.get(g["key"])
        if (row and row["question_id"] in questions and g.get("human_grade") == mv.ACCEPTABLE
                and "gold" in (g.get("cause") or [])):
            out.setdefault(row["question_id"], []).append(g["key"])
    return out


def queue_disagreements(set_dir: Path, run_dir: Path, final: bool = False, arm_share: float = ARM_SHARE,
                        min_arms: int = MIN_ARMS, today: dt.date | None = None) -> dict:
    """Add reason `disagreement` to the owner-review queue for every question most arms got wrong in a graded
    run (ADR 0002, see `disagreements`), reason `drift` for every question whose gold drifted or failed
    when the run re-executed it (#22; a drifted variant counts for its source), and reason `matcher_gold` for
    every question the run's matcher check found with wrong gold (#34, see `_matcher_gold`), then re-export the
    CSV.
    Returns the summary also appended to build_config.json `owner_review.disagreement_runs`.

    - Variants are left out: they measure robustness, and their source is what an owner would check.
    - A held-out question counts only from a final run, given `final` (as `grade` needs it). Its reason goes
      in the queue only; `held_out.jsonl` isn't rewritten, so its hash stays the one the final run saw.
    - A question an owner already decided keeps its decision and isn't queued again: a verified one is recorded
      as flagged (in the summary and, for the main set, in its `owner_review.flagged`); a rejected one is
      skipped, since nothing runs it.
    - Running it again, on the same run or another, queues no question twice and keeps every other reason."""
    today = today or dt.date.today()
    if not 0 <= arm_share < 1:
        raise SystemExit(f"--arm-share must be at least 0 and under 1 (got {arm_share})")
    if min_arms < 1:
        raise SystemExit(f"--min-arms must be 1 or more (got {min_arms})")
    path = run_dir / "outcomes.jsonl"
    if not path.exists():
        raise SystemExit(f"{run_dir} has no outcomes.jsonl; grade it first")
    config_path = run_dir / "run_config.json"
    is_final = config_path.exists() and bool(json.loads(config_path.read_text()).get("final"))
    if is_final and not final:
        raise SystemExit(f"{run_dir} is a final run, which includes the held-out set; queue it with --final")
    build, main, held, vs = _load(set_dir)
    outcomes = read_jsonl(path)
    variant_ids = {v["id"] for v in vs}
    held_ids = {q["id"] for q in held}
    if held_ids & {o["question_id"] for o in outcomes} and not is_final:
        raise SystemExit(f"{run_dir} has outcomes for held-out questions but isn't a final run; held-out "
                         "questions are queued only from a final run")
    questions = {q["id"]: q for q in [*main, *held]}
    unknown = sorted({o["question_id"] for o in outcomes} - set(questions) - variant_ids)
    if unknown:
        raise SystemExit(f"{len(unknown)} questions in {path} aren't in the eval set ({', '.join(unknown[:5])})")
    found = disagreements([o for o in outcomes if o["question_id"] in questions], arm_share, min_arms)
    drift = _drifted(run_dir, questions, {v["id"]: v.get("variant_of") for v in vs})
    bad_gold = _matcher_gold(run_dir, questions)
    if held_ids & set(bad_gold) and not is_final:
        raise SystemExit(f"{run_dir}'s matcher check grades held-out answers but {run_dir} isn't a final run; "
                         "held-out questions are queued only from a final run")

    reasons_of = {q["id"]: [r for r, hit in ((DISAGREEMENT, found.get(q["id"], {}).get("queued")),
                                             (DRIFT, q["id"] in drift), (MATCHER_GOLD, q["id"] in bad_gold))
                            if hit]
                  for q in [*main, *held]}
    order = [i for i, rs in reasons_of.items() if rs]
    status = {i: questions[i].get("verification_status") for i in order}
    flagged = [i for i in order if status[i] == VERIFIED]
    # An oracle's verification (#28, Q157) doesn't settle it: the question is queued for a person.
    skipped = [i for i in order if status[i] in held_out.REJECTED_STATUSES]
    queued = [i for i in order if status[i] not in (VERIFIED, *held_out.REJECTED_STATUSES)]

    before = {e["id"]: e["reasons"] for e in build.get("owner_review_queue") or []}
    build["owner_review_queue"] = merge(build.get("owner_review_queue") or [],
                                        [{"id": i, "reasons": reasons_of[i]} for i in queued])
    newly = [i for i in queued if any(r not in before.get(i, []) for r in reasons_of[i])]
    mark_queued(main, build["owner_review_queue"])
    for q in main:
        if q["id"] in flagged:
            old = q.get("owner_review") or {}
            # Once per run and reason.
            marks = [m for m in old.get("flagged") or []
                     if m.get("run") != str(run_dir) or m.get("reason") not in reasons_of[q["id"]]]
            new = []
            if DISAGREEMENT in reasons_of[q["id"]]:
                new.append({"reason": DISAGREEMENT, "run": str(run_dir), "flagged_on": today.isoformat(),
                            "arms_wrong": found[q["id"]]["wrong"], "arms": found[q["id"]]["arms"]})
            if DRIFT in reasons_of[q["id"]]:
                new.append({"reason": DRIFT, "run": str(run_dir), "flagged_on": today.isoformat(),
                            "status": drift[q["id"]]["status"], "phase": drift[q["id"]]["phase"]})
            if MATCHER_GOLD in reasons_of[q["id"]]:
                new.append({"reason": MATCHER_GOLD, "run": str(run_dir), "flagged_on": today.isoformat(),
                            "answers": bad_gold[q["id"]]})
            q["owner_review"] = {**old, "flagged": [*marks, *new]}
    write_jsonl(set_dir / "questions.jsonl", main)

    def detail(ids: list[str]) -> dict:
        return {i: {k: found[i][k] for k in ("arms", "wrong", "share")} for i in ids
                if found.get(i, {}).get("queued")}

    def drift_detail(ids: list[str]) -> dict:
        return {i: {k: drift[i][k] for k in ("status", "phase")} for i in ids if i in drift}

    def gold_detail(ids: list[str]) -> dict:
        return {i: {"answers": bad_gold[i]} for i in ids if i in bad_gold}

    summary = {"run": str(run_dir), "final": is_final, "queued_on": today.isoformat(), "arm_share": arm_share,
               "min_arms": min_arms, "questions": len(found), "queued": detail(queued),
               "drift_queued": drift_detail(queued), "matcher_gold_queued": gold_detail(queued),
               "newly_queued": newly, "flagged_verified": detail(flagged),
               "drift_flagged_verified": drift_detail(flagged), "matcher_gold_flagged_verified": gold_detail(flagged),
               "skipped_rejected": skipped, "held_out_queued": sum(i in held_ids for i in queued)}
    record = build.setdefault("owner_review", {})
    record["disagreement_runs"] = [*(r for r in record.get("disagreement_runs") or [] if r["run"] != str(run_dir)),
                                   summary]  # the latest pass over each run
    (set_dir / "build_config.json").write_text(json.dumps(build, indent=1))
    export(set_dir)
    return summary


def _save(set_dir: Path, path: Path) -> str:
    """Copy an imported CSV into `<set>/owner_review_imports/`, numbered in import order, and return its path
    relative to the set. Re-importing a saved copy, or the same bytes as the last import, saves nothing new."""
    saved = set_dir / SAVED
    if path.resolve().parent == saved.resolve():
        return str(path.resolve().relative_to(set_dir.resolve()))
    data = path.read_bytes()
    existing = sorted(saved.glob("*.csv")) if saved.exists() else []
    if existing and existing[-1].read_bytes() == data:
        return str(existing[-1].relative_to(set_dir))
    saved.mkdir(exist_ok=True)
    out = saved / f"{len(existing) + 1:03d}-{path.stem}.csv"
    out.write_bytes(data)
    return str(out.relative_to(set_dir))


# --- rebuilding a reviewed set (#31) ------------------------------------------------------------------------

def imported(set_dir: Path) -> dict:
    """What `review-import` has written into an existing set: `ids`, every question, held-out question or
    variant with an owner decision or an owner status, and `files`, the CSVs to import again, in order (the
    saved copy where there is one, else the path the import was given). Both empty for a new or unreviewed
    set."""
    build_file = set_dir / "build_config.json"
    build = json.loads(build_file.read_text()) if build_file.exists() else {}
    questions = read_jsonl(set_dir / "questions.jsonl") if (set_dir / "questions.jsonl").exists() else []
    ids = [q["id"] for q in [*questions, *held_out.read(set_dir), *variants.read(set_dir)]
           if (q.get("owner_review") or {}).get("decision")
           or q.get("verification_status") in {*DECISIONS.values(), *STATUSES[ORACLE].values()}]
    files: list[str] = []
    for record in (build.get("owner_review") or {}).get("imports") or []:
        f = str(set_dir / record["saved"]) if record.get("saved") else record["file"]
        if not files or files[-1] != f:
            files.append(f)
    return {"ids": ids, "files": files}


def check_rebuild(set_dir: Path, overwrite: bool = False) -> None:
    """Refuse to rebuild into a set holding imported owner edits, which a rebuild would lose, unless told to
    overwrite them; then warn. Either way, say how to apply them again. build-set calls this before any model
    call."""
    found = imported(set_dir)
    ids = found["ids"]
    if not ids and not found["files"]:
        return
    what = (f"{len(ids)} questions with imported owner decisions ({', '.join(ids)})" if ids
            else "a record of owner-review imports")
    again = "\n".join(f"  uv run context-evals review-import --set {set_dir} --file {f} --sql ..."
                      for f in found["files"]) or "  (no import is recorded: import the edited CSVs again)"
    how = ("To apply them to the rebuilt set, keep the edited CSVs and import them again, in this order. Question "
           f"ids are stable on a rebuild, importing is idempotent, and build-set leaves {SAVED}/ alone:\n{again}")
    if not overwrite:
        raise SystemExit(f"{set_dir} holds {what}, and rebuilding it would lose them. Rebuild into another "
                         f"directory, or pass --overwrite-reviewed.\n{how}")
    print(f"warning: overwriting {set_dir}, which holds {what}.\n{how}", file=sys.stderr)
