# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The eval-set builder behind `build-set`.

From a query log to SQL questions:

1. Drop machine traffic: DDL, DML, other non-query statements and service-role
   users (`querylog`). Nothing dropped is ever executed.
2. Collapse reruns by query fingerprint, keeping distinct-user counts (`querylog`).
3. Give every fingerprint a primary group and secondary tags through the
   `grouping.Grouper` seam (the LLM grouper batches its calls), and compute
   traffic share per group from distinct users (`sampling`).
4. Draw the sample stratified by group and seeded (`sampling`). For each drawn
   fingerprint the clock is pinned to the day the user ran the query, the gold
   query is executed and its result frozen. When the engine has time travel, every gold is frozen at the data
   snapshot read once at the start, and every question records it (`snapshots`, #22).
5. An LLM writes the question from the SQL and any real phrasing found near it,
   falling back to the data catalog, never from AWS Context (ADR 0003)
   (`writer`). Query-log users never leave memory.
6. The automatic checks (`checks`): the gold runs and returns the same result
   twice, the result isn't empty or trivially large, the question names no
   table or column and has no relative date, it isn't a duplicate, and an
   independent round trip (another model writes SQL from the question alone)
   matches gold. A draw that fails any check but the round trip is excluded,
   logged with the check it failed, and replaced by the next in its group. One
   whose round trip fails stays as needs-owner-review and is queued for a data
   owner (`owner_review_queue` in build_config.json).

From tickets and chat (`--tickets`; the import format is in `tickets`), before the SQL questions, so traffic
share counts their demand too:

7. An LLM turns each answered record into a text question, with a reference answer and atomic assertions
   taken from the data team's reply, and each declined or clarification-requested record into a mined
   negative that expects a decline or a clarification. Every usable record counts as one asker in traffic
   share. A seeded 10% of text questions are queued for owner review, because an LLM wrote their gold; a mined negative isn't,
   because its expected behavior is the data team's own decision.

After the SQL questions:

8. Perturbed negatives (`perturbed`, `negatives`): answerable SQL questions with a constraint removed
   (expects clarification) or asking for an attribute that doesn't exist (expects a decline). Every one is
   queued for owner review.
9. The held-out split (`held_out`): about 50 questions, stratified by primary group and seeded, to
   held_out.jsonl, with its hash in build_config.json. A perturbed negative goes with its base.
10. Robustness variants (`variants`): a paraphrase and a typo copy of about 20% of the main set, sharing
   their source's gold, written to variants.jsonl. Never of a held-out question.
11. The owner-review queue (`review`): everything the steps above queued, plus a seeded 20% of each primary
   group and the whole held-out set, written to build_config.json and owner_review.csv for a data owner.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import sys
from pathlib import Path

from context_evals.backends import Backends, SqlError
from context_evals import gold as gold_mod
from context_evals import checks, held_out, negatives, querylog, review as review_mod, sampling, snapshots
from context_evals import tickets as tickets_mod
from context_evals import models, variants, writer
from context_evals.grouping import Grouper, describe, no_grouping
from context_evals.files import read_jsonl as _read_jsonl, refuse_rule_probes, write_jsonl
from context_evals.llm import sha256

WRITER_MODEL = writer.WRITER_MODEL
DEFAULT_SEED = 0


def read_query_log(path: Path) -> list[dict]:
    """The import format: one JSON object per logged query (sql, timestamp, user, nearby_text, source)."""
    return refuse_rule_probes(_read_jsonl(path), path)


def build_set(log_path: Path, out_dir: Path, backends: Backends, writer_model: str = WRITER_MODEL,
              service_role_patterns: tuple[str, ...] | list[str] = querylog.DEFAULT_SERVICE_ROLE_PATTERNS,
              grouper: Grouper = no_grouping, size: int | None = None, seed: int = DEFAULT_SEED,
              max_gold_rows: int = checks.MAX_GOLD_ROWS,
              round_trip_model: str = checks.ROUND_TRIP_MODEL, tickets_path: Path | None = None,
              perturbed: int | None = 0, variant_fraction: float = 0.0,
              paraphrase_model: str = variants.PARAPHRASE_MODEL, held_out_size: int = 0,
              held_out_max_fraction: float = held_out.MAX_FRACTION,
              review_fraction: float = 0.0, overwrite_reviewed: bool = False) -> list[dict]:
    """Drop machine traffic, collapse reruns by fingerprint, group every fingerprint, compute traffic
    share, then draw `size` questions stratified by primary group (all of them when size is None). Every
    drawn question goes through the automatic checks (`checks`); one that fails is replaced, except that a
    round-trip failure stays, queued for owner review.

    Of the knowledge sources the builder uses only the data catalog (`backends.knowledge.catalog`, the
    same one arm B gets), as the question writer's fallback for queries with no nearby phrasing, and for the
    round trip on the questions written from it. It never gets AWS Context (`for_builder` drops it), and it
    doesn't read documents or any other source.

    `tickets_path` adds text questions and mined negatives from tickets and chat (every record; `size` draws
    only the SQL questions), and `perturbed` adds up to that many perturbed negatives, split evenly between
    the two perturbations (None: PERTURBED_FRACTION of the SQL questions).

    `held_out_size` splits off up to that many held-out questions (`held_out`; at most `held_out_max_fraction`
    of the set) into held_out.jsonl before the variants are made. Returns the main set, as written to
    questions.jsonl. The owner-review queue is written to build_config.json and owner_review.csv (`review`).

    An `out_dir` that holds imported owner edits is refused, since the build would lose them, unless
    `overwrite_reviewed` (`review.check_rebuild`)."""
    review_mod.check_rebuild(out_dir, overwrite_reviewed)
    checks.check_round_trip_model(round_trip_model, writer_model)
    if variant_fraction:
        checks.check_round_trip_model(round_trip_model, paraphrase_model)
    # Every model resolves to a pinned ID before any model call (#28): build_config.json records the names as
    # given and the IDs the completions ran on.
    model_ids = {"writer_model": models.resolve(writer_model), "round_trip_model": models.resolve(round_trip_model),
                 "paraphrase_model": models.resolve(paraphrase_model)}
    requested_writer = writer_model
    writer_model, round_trip_model, paraphrase_model = (
        model_ids["writer_model"], model_ids["round_trip_model"], model_ids["paraphrase_model"])
    if perturbed is not None and perturbed < 0:
        raise ValueError("perturbed must be 0 or more")
    # Read first, so a malformed record stops the build before any model call.
    ticket_records = tickets_mod.read(tickets_path) if tickets_path is not None else None
    backends = backends.for_builder()
    catalog = backends.knowledge.catalog
    engine, llm = backends.require_sql(), backends.require_llm()
    dialect = gold_mod.DIALECTS.get(engine.name)
    # The data snapshot (#22): when the engine has time travel, every gold is frozen and checked at the snapshot
    # the tables are at now, and every question records it so `run` reads the same data.
    snapshot = snapshots.reference(engine)
    engine = snapshots.pinned(engine, snapshot)
    if snapshot is None:
        print(f"note: no data snapshot recorded ({engine.name} has no time travel, or no table it can pin); "
              "`run` re-executes gold and flags questions whose result changed", file=sys.stderr)
    round_trip = checks.RoundTrip(llm, engine, round_trip_model, catalog, dialect)
    excluded_by: dict[str, int] = {}
    round_trip_cost = 0.0
    round_trip_tally: dict[str, dict[str, int]] = {}  # per primary group: round trips run and passed
    review_queue: list[dict] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    questions: list[dict] = []
    build_log: list[dict] = []

    records = read_query_log(log_path)
    dropped: dict[str, int] = {}
    kept = []
    for record in records:
        reason = querylog.drop_reason(record, service_role_patterns, dialect)
        if reason:
            dropped[reason] = dropped.get(reason, 0) + 1
        else:
            kept.append(record)
    # Kept, because some logs (Athena without CloudTrail) never carry a user, but they all count as one
    # unknown user, which understates distinct-user traffic share. Say so.
    no_user = sum(1 for r in kept if not r.get("user"))
    if no_user:
        print(f"warning: {no_user} kept records have no user; they count as one unknown user in traffic share",
              file=sys.stderr)

    candidates = querylog.collapse(kept, dialect)
    groupings = grouper(candidates)
    groups = {c.fingerprint: groupings[c.fingerprint].primary for c in candidates}
    build_date = dt.date.today()
    schema = engine.schema()
    schema_tables, schema_columns = set(schema), {col for cols in schema.values() for col in cols}

    # Tickets and chat come first: their demand counts in traffic share, which every question's weight needs.
    text_questions: list[dict] = []
    ticket_demand: list[tuple[querylog.Candidate, str | None]] = []
    ticket_config = None
    if ticket_records is not None:
        ticket_demand, ticket_config = _from_tickets(
            ticket_records, llm, writer_model, build_date, schema_tables, schema_columns,
            text_questions, build_log, review_queue, seed, snapshot)
        ticket_config = {"path": str(tickets_path), **ticket_config}
    shares = sampling.traffic_share([*candidates, *(c for c, _ in ticket_demand)],
                                    {**groups, **{c.fingerprint: g for c, g in ticket_demand}})
    share_of = {s["primary_group"]: s["share"] for s in shares}
    for q in text_questions:
        q["traffic_weight"] = share_of[q["primary_group"]]

    order = sampling.draw_order(candidates, groups, seed)
    quota = sampling.allocate({g: len(cs) for g, cs in order.items()}, size)
    shortfall: dict[str, int] = {}

    # Gold is frozen and the question written only for drawn candidates; a failed draw is replaced.
    for g, drawn in order.items():
        included = 0
        for c in drawn:
            qid = "q-" + sha256(c.fingerprint)[:10]
            if included >= quota[g]:
                build_log.append({"id": qid, "status": "not_sampled", "primary_group": g})
                continue
            when = writer.as_of(c.timestamp, build_date)
            gold_sql = writer.pin_clock(c.sql, when, dialect)
            passed: dict[str, dict] = {}  # each check this question has passed, in the order they ran

            def exclude(check: str, reason: str, **extra) -> None:
                excluded_by[check] = excluded_by.get(check, 0) + 1
                build_log.append({"id": qid, "status": "excluded", "primary_group": g, "check": check,
                                  "reason": reason, **extra})

            # The SQL checks come first, so a draw they exclude costs no writer or round-trip call.
            try:
                gold, gold_note = gold_mod.freeze(gold_sql, engine)
            except SqlError as e:
                exclude("gold_runs", f"gold SQL failed: {e}")
                continue
            passed["gold_runs"] = {"passed": True}
            failed = checks.same_result_twice(gold, engine)
            if failed:
                exclude("same_result_twice", failed)
                continue
            passed["same_result_twice"] = {"passed": True}
            failed = checks.result_size(gold, max_gold_rows)
            if failed:
                exclude("result_size", failed)
                continue
            passed["result_size"] = {"passed": True, "rows": len(gold["result"]["rows"])}
            tables, names = writer.sql_names(c.sql, dialect)
            # The catalog is the fallback: only when there's no real phrasing near the query (ADR 0003).
            catalog_text = "" if c.nearby_text else writer.catalog_excerpt(catalog, tables)
            prompt, inputs = writer.prompt(gold_sql, when, c.nearby_text, catalog_text)
            # Keyed on the logged SQL, so a recording doesn't depend on how the clock was pinned.
            written = llm.complete(purpose="write_question", subject=c.sql, prompt=prompt,
                                   schema=writer.QUESTION_SCHEMA, model=writer_model)
            text = written.output["question"]
            rejected = writer.check(text, tables | schema_tables, names | schema_columns)
            if rejected:
                exclude("question_text", rejected, question=text, writer_cost_usd=written.cost_usd)
                continue
            passed["question_text"] = {"passed": True}
            twin = checks.duplicate_of(text, gold, [*text_questions, *questions])
            if twin:
                exclude("not_duplicate", f"duplicate of {twin}", question=text, writer_cost_usd=written.cost_usd)
                continue
            passed["not_duplicate"] = {"passed": True}
            rt = round_trip(text, gold, when, use_catalog="catalog" in inputs)
            round_trip_cost += rt.cost_usd
            tally = round_trip_tally.setdefault(str(g), {"run": 0, "passed": 0})
            tally["run"] += 1
            tally["passed"] += rt.passed
            # A round-trip failure doesn't exclude: the question may hinge on a rule or definition the round
            # trip couldn't know, the kind knowledge sources should help with. It stays, queued for an owner.
            passed["round_trip"] = {"passed": rt.passed, **({} if rt.passed else {"reason": rt.reason}),
                                    "model": round_trip_model, "inputs": rt.inputs, "sql": rt.sql}
            review = [] if rt.passed else ["round_trip"]
            if review:
                review_queue.append({"id": qid, "reasons": review})
            questions.append({
                "id": qid,
                "text": text,
                "gold": gold,
                "expected_behavior": "answer",
                "primary_group": g,
                "secondary_tags": list(groupings[c.fingerprint].secondary),
                "source": {"kind": "query_history", "tag": c.source, "timestamp": c.timestamp,
                           "as_of": when.date().isoformat(),
                           "fingerprint": c.fingerprint, "runs": c.runs, "distinct_users": c.distinct_users},
                "negative": None,
                "writer_inputs": inputs,
                "verification_status": checks.verification_status(passed),
                "checks": passed,
                "owner_review": {"queued": bool(review), "reasons": review},
                "traffic_weight": share_of[g],
                "held_out": False,
                "snapshot": snapshot,
            })
            included += 1
            build_log.append({"id": qid, "status": "included", "primary_group": g,
                              "writer_cost_usd": written.cost_usd, "round_trip_cost_usd": rt.cost_usd,
                              "owner_review": bool(review),
                              **({"round_trip_reason": rt.reason} if review else {}),
                              **({"note": gold_note} if gold_note else {})})
        if included < quota[g]:
            shortfall[str(g)] = quota[g] - included

    sql_questions = questions
    if perturbed is None:  # the default: PERTURBED_FRACTION of the SQL questions, rounded down
        perturbed = int(PERTURBED_FRACTION * len(sql_questions))
    perturbed_questions: list[dict] = []
    perturb_config = _perturb(perturbed, sql_questions, [*text_questions, *sql_questions], schema, schema_tables,
                              schema_columns, dialect, llm, writer_model, seed, share_of, perturbed_questions,
                              build_log, review_queue, snapshot)
    questions = [*sql_questions, *text_questions, *perturbed_questions]

    # The held-out split (#11) comes before the variants, so no held-out question gets one.
    questions, held, held_config = held_out.split(questions, held_out_size, seed, held_out_max_fraction)
    for entry in build_log:
        if entry.get("status") == "included" and entry["id"] in {q["id"] for q in held}:
            entry["held_out"] = True

    # Robustness variants of the main set (#24).
    made = variants.make(questions, llm, round_trip, schema, fraction=variant_fraction, seed=seed,
                         model=paraphrase_model, dialect=dialect)
    build_log += made.log
    review_queue += made.review_queue

    # Owner review (#11): a seeded sample of each primary group of the main set and the whole held-out set join
    # the questions the steps above queued.
    sampled = review_mod.sample(questions, seed, review_fraction)
    review_queue = review_mod.merge(review_queue, [*({"id": i, "reasons": ["sample"]} for i in sampled),
                                               *({"id": q["id"], "reasons": ["held_out"]} for q in held)])
    review_mod.mark_queued([*questions, *held, *made.variants], review_queue)
    variants.write(out_dir, made.variants)
    held_config["sha256"] = held_out.write(out_dir, held)

    (out_dir / "build_config.json").write_text(json.dumps({
        "query_log": str(log_path), "writer_model": requested_writer, "model_ids": model_ids,
        "sql_engine": engine.name,
        "snapshot": snapshot,
        "catalog": catalog.describe() if catalog is not None else None, "build_date": build_date.isoformat(),
        "service_role_patterns": list(service_role_patterns), "grouper": describe(grouper),
        **({"grouping": dict(grouper.stats)} if hasattr(grouper, "stats") else {}),
        "filter": {"read": len(records), "dropped": dropped, "kept": len(kept), "no_user": no_user,
                   "fingerprints": len(candidates)},
        "sample": {"size": size, "seed": seed, "allocation": {str(g): n for g, n in quota.items()},
                   "shortfall": shortfall},
        "round_trip_model": round_trip_model,
        "checks": {"max_gold_rows": max_gold_rows, "duplicate_similarity": checks.DUPLICATE_SIMILARITY,
                   "excluded": excluded_by, "round_trip_cost_usd": round_trip_cost,
                   "round_trip_pass_rate": {g: {**t, "rate": t["passed"] / t["run"]}
                                            for g, t in sorted(round_trip_tally.items())}},
        "tickets": ticket_config,
        "perturbation": perturb_config,
        "held_out": held_config,
        # Questions a data owner must review (`review`): every round-trip failure, a sample of text questions
        # (an LLM wrote their gold), every perturbed question, unchecked paraphrases, a sample of each primary
        # group and the whole held-out set.
        "owner_review_queue": review_queue,
        "owner_review": {"file": review_mod.FILE, "sample_fraction": review_fraction, "seed": seed,
                         "sampled": len(sampled), "imports": []},
        "variants": made.config}, indent=1))
    (out_dir / "traffic_share.json").write_text(json.dumps({
        "basis": "distinct users per query fingerprint, summed over the group's fingerprints; each usable ticket "
                 "or chat record counts as one more fingerprint, with one user",
        "total_distinct_users": sum(s["distinct_users"] for s in shares), "groups": shares}, indent=1))
    write_jsonl(out_dir / "questions.jsonl", questions)
    write_jsonl(out_dir / "build_log.jsonl", build_log)
    review_mod.export(out_dir)
    return questions


# Perturbed negatives made when the caller doesn't say how many (agreed with the user): about 10% of the drawn
# SQL questions, split evenly between the two perturbations.
PERTURBED_FRACTION = 0.1

# Share of text questions an owner checks (agreed with the user: every one would be too much owner work).
TEXT_GOLD_SAMPLE = 0.1


def _sample_text_gold(questions: list[dict], seed: int) -> set[str]:
    """A seeded TEXT_GOLD_SAMPLE of the text questions (at least one when there are any), ranked by a hash of
    the seed and the question id, so a rebuild picks the same ones whatever the record order."""
    text = sorted((q for q in questions if q["negative"] is None),
                  key=lambda q: sha256(f"{seed}:{q['id']}"))
    return {q["id"] for q in text[:math.ceil(TEXT_GOLD_SAMPLE * len(text))]}


def _from_tickets(records: list[tickets_mod.Ticket], llm, writer_model: str, build_date: dt.date,
                  schema_tables: set[str], schema_columns: set[str], out: list[dict], build_log: list[dict],
                  review_queue: list[dict], seed: int = DEFAULT_SEED, snapshot: dict | None = None
                  ) -> tuple[list[tuple[querylog.Candidate, str | None]], dict]:
    """Text questions and mined negatives from tickets and chat, appended to `out` (their traffic weights are
    set once traffic share is known). Returns each usable record's demand, as a one-user candidate with its
    primary group, and the summary build_config.json records."""
    demand: list[tuple[querylog.Candidate, str | None]] = []
    excluded: dict[str, int] = {}
    by_resolution: dict[str, int] = {}
    cost = 0.0
    for t in records:
        by_resolution[t.resolution] = by_resolution.get(t.resolution, 0) + 1
        qid = "t-" + sha256(f"{t.channel}:{t.id}")[:10]
        w = tickets_mod.write(t, llm, writer_model, build_date)
        cost += w.completion.cost_usd
        expected = t.expected_behavior
        kind = "text" if expected == "answer" else "mined_negative"

        def exclude(check: str, reason: str, **extra) -> None:
            excluded[check] = excluded.get(check, 0) + 1
            build_log.append({"id": qid, "status": "excluded", "source": t.channel, "ticket": t.id, "kind": kind,
                              "check": check, "reason": reason, "writer_cost_usd": w.completion.cost_usd, **extra})

        if not w.usable:
            exclude("usable", w.output.get("reason") or "the writer found no usable question")
            continue
        grouping = w.grouping()
        # A usable record is real demand whether or not its question survives the checks, as with query logs.
        demand.append((querylog.Candidate(fingerprint=f"{t.channel}:{t.id}", sql="", nearby_text=t.request,
                                          source=t.source, timestamp=t.timestamp, runs=1, distinct_users=1),
                       grouping.primary))
        text = w.text
        passed: dict[str, dict] = {}
        rejected = writer.check(text, schema_tables, schema_columns)
        if rejected:
            exclude("question_text", rejected, question=text)
            continue
        passed["question_text"] = {"passed": True}
        gold = w.gold()
        if gold is not None:
            failed = tickets_mod.assertions_check(gold)
            if failed:
                exclude("assertions", failed, question=text)
                continue
            passed["assertions"] = {"passed": True, "count": len(gold["assertions"])}
        twin = checks.text_duplicate_of(text, expected, out)
        if twin:
            exclude("not_duplicate", f"duplicate of {twin}", question=text)
            continue
        passed["not_duplicate"] = {"passed": True}
        # An LLM wrote a text question's gold from the reply, so an owner checks a seeded sample of them
        # (TEXT_GOLD_SAMPLE, picked once every record is in). A mined negative's expected behavior is the data
        # team's own decision, so it isn't queued.
        review: list[str] = []
        out.append({
            "id": qid,
            "text": text,
            "gold": gold,
            "expected_behavior": expected,
            "primary_group": grouping.primary,
            "secondary_tags": list(grouping.secondary),
            "source": {"kind": t.channel, "id": t.id, "tag": t.source, "timestamp": t.timestamp,
                       "as_of": w.when.date().isoformat(), "resolution": t.resolution},
            "negative": None if gold is not None else {"origin": "mined", "resolution": t.resolution},
            "writer_inputs": w.inputs,
            "verification_status": checks.queued_status(passed, bool(review)),
            "checks": passed,
            "owner_review": {"queued": bool(review), "reasons": review},
            "traffic_weight": None,
            "held_out": False,
            "snapshot": snapshot,
        })
        build_log.append({"id": qid, "status": "included", "source": t.channel, "ticket": t.id, "kind": kind,
                          "writer_cost_usd": w.completion.cost_usd, "owner_review": bool(review)})
    sampled = _sample_text_gold(out, seed)
    for q in out:
        if q["id"] in sampled:
            q["owner_review"] = {"queued": True, "reasons": ["text_gold"]}
            q["verification_status"] = checks.queued_status(q["checks"], True)
            review_queue.append({"id": q["id"], "reasons": ["text_gold"]})
    for entry in build_log:
        if entry.get("id") in sampled and entry.get("status") == "included":
            entry["owner_review"] = True
    return demand, {
        "read": len(records), "by_resolution": by_resolution, "usable": len(demand),
        "text_gold_sample": {"fraction": TEXT_GOLD_SAMPLE, "queued": sorted(sampled)},
        "text_questions": sum(q["negative"] is None for q in out),
        "mined_negatives": sum(q["negative"] is not None for q in out),
        "excluded": excluded, "writer_cost_usd": cost}


def _perturb(n: int, sql_questions: list[dict], included: list[dict], schema: dict[str, list[str]],
             schema_tables: set[str], schema_columns: set[str], dialect: str | None, llm, writer_model: str,
             seed: int, share_of: dict, out: list[dict], build_log: list[dict], review_queue: list[dict],
             snapshot: dict | None = None) -> dict:
    """Up to `n` perturbed negatives from the answerable SQL questions, appended to `out`, split evenly
    between the perturbations (the first gets any odd one). Bases are tried in a seeded order, every base once
    before any base a second time with the other perturbation; a perturbation that fails its checks is logged,
    and the next base is tried. Returns the summary build_config.json records."""
    kinds = list(negatives.PERTURBATIONS)
    wanted = {k: n // len(kinds) + (1 if i < n % len(kinds) else 0) for i, k in enumerate(kinds)}
    made = {k: 0 for k in kinds}
    excluded: dict[str, int] = {}
    cost = 0.0
    order = negatives.bases(sql_questions, seed) if n > 0 else []
    tried: set[tuple[str, str]] = set()
    # Every base once before any base twice, so the negatives come from as many questions as possible.
    for base in [b for _ in kinds for b in order]:
        open_ = [k for k in kinds if made[k] < wanted[k] and (base["id"], k) not in tried]
        if not any(made[k] < wanted[k] for k in kinds):
            break
        if not open_:
            continue
        kind = max(open_, key=lambda k: wanted[k] - made[k])  # the kind furthest from its share; ties go first
        tried.add((base["id"], kind))
        expected, group = negatives.PERTURBATIONS[kind]
        qid = "p-" + sha256(f"{kind}:{base['id']}")[:10]
        done = negatives.perturb(kind, base, schema, llm, writer_model)
        cost += done.cost_usd
        o = done.output
        text, changed = (o.get("question") or "").strip(), (o.get("changed") or "").strip()

        def exclude(check: str, reason: str) -> None:
            excluded[check] = excluded.get(check, 0) + 1
            build_log.append({"id": qid, "status": "excluded", "source": "perturbed", "perturbation": kind,
                              "base_id": base["id"], "check": check, "reason": reason,
                              **({"question": text} if text else {}), "writer_cost_usd": done.cost_usd})

        if not o.get("possible") or not text:
            exclude("perturbable", o.get("why") or "the perturber found no way to perturb it")
            continue
        passed: dict[str, dict] = {"perturbable": {"passed": True}}
        base_tables, base_names = writer.sql_names(base["gold"]["sql"], dialect)
        rejected = writer.check(text, schema_tables | base_tables, schema_columns | base_names)
        if rejected:
            exclude("question_text", rejected)
            continue
        passed["question_text"] = {"passed": True}
        if checks.similarity(text, base["text"]) == 1.0:
            exclude("changed", "the perturbed question has the same words as its base")
            continue
        if kind == "missing_attribute":
            exists = negatives.attribute_exists(changed, schema)
            if exists:
                exclude("changed", f"the missing attribute is in the schema: {exists}")
                continue
        passed["changed"] = {"passed": True}
        twin = checks.text_duplicate_of(text, expected, [*included, *out])
        if twin:
            exclude("not_duplicate", f"duplicate of {twin}")
            continue
        passed["not_duplicate"] = {"passed": True}
        review = ["perturbed"]
        review_queue.append({"id": qid, "reasons": review})
        out.append({
            "id": qid,
            "text": text,
            "gold": None,  # graded on answer status alone
            "expected_behavior": expected,
            "primary_group": group,
            "secondary_tags": [g for g in (base["primary_group"], *base["secondary_tags"]) if g and g != group],
            "source": {"kind": "perturbed", "base_id": base["id"], "base_source": base["source"]["kind"],
                       "as_of": base["source"]["as_of"]},
            "negative": {"origin": "perturbed", "perturbation": kind, "base_id": base["id"], "changed": changed,
                         "why": (o.get("why") or "").strip()},
            "writer_inputs": list(negatives.INPUTS),
            "verification_status": checks.queued_status(passed, True),
            "checks": passed,
            "owner_review": {"queued": True, "reasons": review},
            # Not demand of its own: it takes its group's share, which is 0 when no real question is in the group.
            "traffic_weight": share_of.get(group, 0.0),
            "held_out": False,
            "snapshot": snapshot,
        })
        made[kind] += 1
        build_log.append({"id": qid, "status": "included", "source": "perturbed", "perturbation": kind,
                          "base_id": base["id"], "writer_cost_usd": done.cost_usd, "owner_review": True})
    return {"requested": n, "by_perturbation": {k: {"wanted": wanted[k], "made": made[k]} for k in kinds},
            "shortfall": n - sum(made.values()), "excluded": excluded, "writer_cost_usd": cost}
