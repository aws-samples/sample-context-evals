# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The held-out set (eval-design section 2, #11): about 50 questions split off at build time, stratified by
primary group, into their own file with its hash recorded. Nobody looks at them while tuning: `run` and
`grade` refuse them without `--final`, and `report` prints the hash and whether the set was run before.

Which questions: `min(size, floor(max_fraction x pool))`, where the pool is every question in the set except
perturbed negatives, allocated across primary groups in proportion to their size (largest remainder) and,
within a group, the questions ranked by SHA-256 of the seed, the purpose and their id. So the split is
seeded, stable on rerun, doesn't depend on set order, and a question's rank doesn't depend on the others.
Text questions and mined negatives are in the pool, so the held-out set has them in about the main set's
proportions. A perturbed negative goes wherever its base goes: one left in the main set while its base is
held out would carry the held-out question's text, nearly word for word, into tuning.

Held-out questions carry `held_out: true` and live only in `held_out.jsonl`. `questions.jsonl` stays the main
set. `run_questions` is what `run` and `grade` read.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from context_evals import sampling, variants
from context_evals.files import read_jsonl, refuse_rule_probes, write_jsonl

FILE = "held_out.jsonl"
LEDGER = "held_out_runs.jsonl"
SIZE = 50
# The held-out share of the pool at most (50 of 250: the design's 200-question main set plus 50 held out), so a
# small set keeps most of its questions for tuning.
MAX_FRACTION = 0.2
REJECTED = "owner-rejected"
# Rejected by the oracle agent on the synthetic benchmark (#28, Q157), until a person confirms or overrides it.
ORACLE_REJECTED = "oracle-rejected"
REJECTED_STATUSES = (REJECTED, ORACLE_REJECTED)
# Synthetic benchmark only (#28, Q171): the reviewers couldn't settle its gold. It still runs and is graded, but
# `report` leaves it out of every headline number and scores it against each candidate gold as a sensitivity range.
CONTESTED = "contested"


def _is_perturbed(q: dict) -> bool:
    return (q.get("negative") or {}).get("origin") == "perturbed"


def split(questions: list[dict], size: int = SIZE, seed: int = 0,
          max_fraction: float = MAX_FRACTION) -> tuple[list[dict], list[dict], dict]:
    """(main, held out, summary). Held-out questions are copies marked `held_out: true`; both lists keep set
    order. See the module docstring for which questions are held out."""
    if size < 0:
        raise ValueError("the held-out size must be 0 or more")
    pool = [q for q in questions if not _is_perturbed(q)]
    total = min(size, math.floor(max_fraction * len(pool) + 1e-9))
    by_group: dict[str, list[dict]] = {}
    for q in pool:
        by_group.setdefault(str(q.get("primary_group")), []).append(q)
    quota = sampling.proportional({g: len(qs) for g, qs in by_group.items()}, total)
    held = {q["id"] for g, qs in by_group.items() for q in sampling.ranked(qs, seed, "held_out")[:quota[g]]}
    followers = {q["id"] for q in questions if _is_perturbed(q) and q["negative"].get("base_id") in held}
    held |= followers
    main = [q for q in questions if q["id"] not in held]
    out = [{**q, "held_out": True} for q in questions if q["id"] in held]
    return main, out, {
        "file": FILE, "requested": size, "max_fraction": max_fraction, "seed": seed, "pool": len(pool),
        "stratified": total, "perturbed_with_base": len(followers), "n": len(out),
        "by_group": {g: n for g, n in sorted(quota.items()) if n}}


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(set_dir: Path, held: list[dict]) -> str:
    """Write the held-out file (always, empty when there are none, so a rebuild never keeps a stale one) and
    return its SHA-256."""
    path = set_dir / FILE
    write_jsonl(path, held)
    return sha256_of(path)


def path(set_dir: Path) -> Path:
    build = set_dir / "build_config.json"
    rec = (json.loads(build.read_text()).get("held_out") or {}) if build.exists() else {}
    return set_dir / (rec.get("file") or FILE)


def read(set_dir: Path) -> list[dict]:
    """The held-out questions, each marked held_out; none if the set has no held-out file."""
    p = path(set_dir)
    return [{**q, "held_out": True} for q in refuse_rule_probes(read_jsonl(p), p)] if p.exists() else []


def active(q: dict) -> bool:
    """False for a question a data owner (or, on the synthetic benchmark, the oracle agent) rejected, or a variant
    dropped with its source: it stays in its file, for the record, but nothing runs it."""
    return q.get("verification_status") not in REJECTED_STATUSES and not q.get("dropped")


def run_questions(set_dir: Path, final: bool = False) -> list[dict]:
    """What `run` and `grade` work on: the main set, its variants (#24) and, only with `final`, the held-out
    set. Questions a data owner rejected are left out, with the variants of any question left out.

    Without `final`, a held-out question anywhere in the main files is refused rather than run."""
    main = refuse_rule_probes(read_jsonl(set_dir / "questions.jsonl"), set_dir / "questions.jsonl")
    marked = [q["id"] for q in main if q.get("held_out")]
    if marked and not final:
        raise SystemExit(f"{len(marked)} questions in {set_dir / 'questions.jsonl'} are held out "
                         f"({', '.join(marked[:5])}); the held-out set runs only with --final")
    held = read(set_dir) if final else []
    if final and not held:
        raise SystemExit(f"--final runs the held-out set, and {set_dir} has none ({path(set_dir).name} is "
                         "missing or empty)")
    main = [q for q in main if active(q)]
    sources = {q["id"] for q in main}
    vs = [v for v in variants.read(set_dir) if v.get("variant_of") in sources and active(v)
          and not v.get("held_out")]
    return main + vs + [q for q in held if active(q)]


def held_out_ids(set_dir: Path) -> set[str]:
    return {q["id"] for q in read(set_dir)}


def record_final_run(set_dir: Path, run_dir: Path) -> None:
    """Append this run to the set's ledger of final runs (once per run directory, so a resume isn't a second
    run), with the held-out file's hash at the time. `report` reads it for "run before"."""
    ledger = set_dir / LEDGER
    runs = read_jsonl(ledger) if ledger.exists() else []
    if any(e.get("run") == str(run_dir) for e in runs):
        return
    p = path(set_dir)
    with ledger.open("a") as f:
        f.write(json.dumps({"run": str(run_dir), "sha256": sha256_of(p) if p.exists() else None}) + "\n")


EXPORT_PREFIX = "export-context-eval:"


def record_export(set_dir: Path, out: Path) -> None:
    """Append a final `export-context-eval` (#26) to the ledger as a held-out exposure: the scenarios are meant to
    run through AWS Context's built-in evaluation, whose per-scenario scores anyone curating the context can
    read. Recorded at export, since the tool can't see whether they ran. Its `run` names the export, so `report`
    lists it under "run before"; exporting the same file of the same held-out set again adds nothing."""
    ledger = set_dir / LEDGER
    p = path(set_dir)
    entry = {"run": f"{EXPORT_PREFIX}{out}", "sha256": sha256_of(p) if p.exists() else None,
             "kind": "context_eval_export"}
    runs = read_jsonl(ledger) if ledger.exists() else []
    if any(e.get("run") == entry["run"] and e.get("sha256") == entry["sha256"] for e in runs):
        return
    with ledger.open("a") as f:
        f.write(json.dumps(entry) + "\n")
