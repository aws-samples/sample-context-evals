# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The result-set matcher against human grades (#33): a seeded sample of the SQL answers the matcher rejected,
stratified by arm, exported as a CSV for a data owner to grade acceptable or not, imported back, and turned
into the matcher's false-negative rate with a confidence interval for `report`. It follows the judge's check
(#13, `judge_validation`) and shares its machinery (`human_grades`).

What is sampled. Only the SQL answers the matcher graded `confident_error` that have a result set: answered
runs of SQL questions that expect an answer, whose final SQL ran and whose result differs from the frozen gold.
A false "correct" would need the exact frozen result, so false negatives are where the matcher's tolerances
(`grading.result_sets_match`: rounding, column matching, row order, LIMIT ties) can be wrong. An answer with no
result set (no SQL, or the SQL failed) gave the matcher nothing to compare, and isn't sampled. Variants and
questions an owner rejected are left out. Held-out questions are sampled only from a final run, given
`final` (as `grade` and `review-queue` need it).

The sample (`matcher-sample --run R`): about `--size` (default 100) rejected answers, stratified by arm with
equal allocation capped at what each arm has (`sampling.allocate`), each arm ranked by a hash of the seed and
the answer's key, rows in a seeded order that mixes the arms.

The estimate. `acceptable` is the share of the matcher's rejections a data owner accepts, each arm weighted by
its share of the run's rejections, with a 95% Wilson interval on the sample's effective size (`proportion`).
From it, with the run's counts:

- `false_negative_rate`: FN / (FN + TP), the share of acceptable SQL answers the matcher calls wrong, where FN
  is `acceptable` times the rejections and TP the answers it graded correct (taken as truly correct, since a
  false correct needs the exact frozen result);
- `accuracy_understated_by`: FN over every SQL answer the matcher graded, the points SQL accuracy is too low.

Both are monotonic in `acceptable`, so their intervals are its interval's ends carried through. Each arm gets
the same three, from its own sample, because a matcher that rejects one arm's style more than another's biases
the comparison, not just the level.

Files: `<run>/matcher_sample.json` (the draw), `<run>/matcher_review.csv` (the file the data owner edits),
`<run>/matcher_grades.jsonl` (the imported grades), and the set's ledger `<set>/matcher_validations.json`, one
entry per (run, matcher version), which `report` reads.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

from context_evals import grading, held_out, human_grades, review, sampling, stats
from context_evals.files import read_jsonl, write_jsonl

SIZE = 100
SAMPLE = "matcher_sample.json"
FILE = "matcher_review.csv"
GRADES = "matcher_grades.jsonl"
LEDGER = "matcher_validations.json"
FORMAT = "context-evals.matcher-sample/1"

ACCEPTABLE, NOT_ACCEPTABLE = "acceptable", "not_acceptable"
HUMAN_GRADES = (ACCEPTABLE, NOT_ACCEPTABLE)
# Why an acceptable answer was rejected, optional, one or more: which tolerance was too strict, or the gold.
CAUSES = ("rounding", "columns", "rows", "ties", "types", "gold", "other")
# Rows of a result shown in a CSV cell; the rest are counted. The full result stays in runs.jsonl.
SHOWN_ROWS = 50

COLUMNS = ["key", "set", "arm", "model", "trial", "question_id", "question", "gold_sql", "gold_result", "answer",
           "agent_sql", "agent_result", "human_grade", "cause", "grader", "graded_on", "notes"]
EDITABLE = ("human_grade", "cause", "grader", "graded_on", "notes")

key = human_grades.key


# --- the population -----------------------------------------------------------------------------------------

def _is_sql(q: dict) -> bool:
    return q.get("expected_behavior") == "answer" and (q.get("gold") or {}).get("kind") == "sql"


def scope(set_dir: Path, run_dir: Path, final: bool = False) -> dict:
    """The run's SQL answers the matcher graded, in scope: {final, questions, held_out, runs, sql, rejected}.
    `sql` is every result-set outcome of a main-set question (and, in a final run, a held-out one) still in the
    set; `rejected` those graded `confident_error` with a result set to compare.

    A final run needs `final`; a run that isn't final but has held-out outcomes is refused."""
    path = run_dir / "outcomes.jsonl"
    if not path.exists():
        raise SystemExit(f"{run_dir} has no outcomes.jsonl; grade it first")
    is_final = human_grades.is_final(run_dir)
    if is_final and not final:
        raise SystemExit(f"{run_dir} is a final run, which includes the held-out set; sample it with --final")
    outcomes = read_jsonl(path)
    held = {q["id"]: q for q in held_out.read(set_dir)}
    if set(held) & {o["question_id"] for o in outcomes} and not is_final:
        raise SystemExit(f"{run_dir} has outcomes for held-out questions but isn't a final run; held-out "
                         "questions are sampled only from a final run")
    # Variants live in their own file and aren't read: they're near-copies of main-set questions.
    questions = {q["id"]: q for q in read_jsonl(set_dir / "questions.jsonl")}
    if is_final:
        questions.update(held)
    questions = {i: q for i, q in questions.items() if held_out.active(q) and _is_sql(q)}
    runs = {key(r): r for r in read_jsonl(run_dir / "runs.jsonl")}
    sql = [o for o in outcomes if o.get("method") == "result_set" and o["question_id"] in questions]
    rejected = [o for o in sql if o["outcome"] == "confident_error" and (runs.get(key(o)) or {}).get("result")]
    return {"final": is_final, "questions": questions, "held_out": set(held) & set(questions), "runs": runs,
            "sql": sql, "rejected": rejected}


def counts(sql: list[dict], rejected: list[dict]) -> dict[str, dict]:
    """Per arm: SQL answers the matcher graded, how many it called correct, and how many it rejected with a
    result set to compare."""
    out: dict[str, dict] = defaultdict(lambda: {"sql_answers": 0, "correct": 0, "rejected": 0})
    for o in sql:
        out[o["arm"]]["sql_answers"] += 1
        out[o["arm"]]["correct"] += o["outcome"] == "correct"
    for o in rejected:
        out[o["arm"]]["rejected"] += 1
    return {a: out[a] for a in sorted(out)}


def check_matcher(sc: dict) -> str:
    """The current matcher's version, after checking it's the one that graded the run: every outcome that
    records a version records this one, and the current matcher still rejects every rejected answer. Refuses
    otherwise, since the sample would then check a matcher other than the one that graded the run."""
    now = grading.matcher_version()
    old = sorted({o.get("matcher_version") for o in sc["sql"]} - {None, now})
    if old:
        raise SystemExit(f"the run's SQL answers were graded by result-set matcher version {', '.join(old)}, but "
                         f"the matcher is now version {now} (its code or tolerances changed); regrade the run "
                         "with `grade` before sampling")
    passes = [key(o) for o in sc["rejected"]
              if grading.result_sets_match(sc["questions"][o["question_id"]]["gold"], sc["runs"][key(o)]["result"])]
    if passes:
        raise SystemExit(f"{len(passes)} answers the run graded confident_error now match gold (the matcher "
                         "changed since `grade`); regrade the run before sampling")
    return now


def draw(rejected: list[dict], size: int = SIZE, seed: int = 0, held: set[str] = frozenset()) -> dict:
    """The sample: {strata: {arm: {population, sampled}}, rows: [{key, ..., set}]}, rows in a seeded order that
    mixes the arms."""
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for o in rejected:
        by_arm[o["arm"]].append({**o, "id": key(o)})
    alloc = sampling.allocate({a: len(v) for a, v in by_arm.items()}, size)
    rows = [{"id": o["id"], "key": o["id"], "question_id": o["question_id"], "arm": a, "model": o["model"],
             "trial": o["trial"], "outcome": o["outcome"], "stratum": a,
             "set": "held_out" if o["question_id"] in held else "main"}
            for a, members in by_arm.items() for o in sampling.ranked(members, seed, "matcher_sample", a)[:alloc[a]]]
    rows = [{k: v for k, v in r.items() if k != "id"} for r in sampling.ranked(rows, seed, "matcher_sample_order")]
    return {"strata": {a: {"population": len(by_arm[a]), "sampled": alloc[a]} for a in sorted(by_arm)},
            "rows": rows}


# --- the CSV ------------------------------------------------------------------------------------------------

def _table(result: dict | None) -> str:
    if not result:
        return ""
    rows = result["rows"]
    lines = [" | ".join(result["columns"]),
             *(" | ".join("NULL" if v is None else str(v) for v in r) for r in rows[:SHOWN_ROWS])]
    if len(rows) > SHOWN_ROWS:
        lines.append(f"({len(rows) - SHOWN_ROWS} more rows, {len(rows)} in all)")
    return "\n".join(lines)


def _gold_table(gold: dict) -> str:
    """The frozen result as a `|` table, with the LIMIT tie rule worded as in owner_review.csv."""
    rule = review.tie_rule(gold["ties"]) if gold.get("ties") else ""
    return "\n".join(x for x in (_table(gold["result"]), rule) if x)


def _csv_row(row: dict, question: dict, run: dict, grade: dict | None) -> dict:
    g = question["gold"]
    grade = grade or {}
    return {"key": row["key"], "set": row["set"], "arm": row["arm"], "model": row["model"], "trial": row["trial"],
            "question_id": row["question_id"], "question": question.get("text", ""), "gold_sql": g.get("sql", ""),
            "gold_result": _gold_table(g), "answer": run.get("answer") or "", "agent_sql": run.get("sql") or "",
            "agent_result": _table(run.get("result")), "human_grade": grade.get("human_grade", ""),
            "cause": ", ".join(grade.get("cause") or []), "grader": grade.get("grader") or "",
            "graded_on": grade.get("graded_on") or "", "notes": grade.get("notes") or ""}


def _grades(run_dir: Path) -> dict[str, dict]:
    path = run_dir / GRADES
    return {g["key"]: g for g in read_jsonl(path)} if path.exists() else {}


def sample(set_dir: Path, run_dir: Path, size: int = SIZE, seed: int = 0, final: bool = False,
           redraw: bool = False, out: Path | None = None) -> dict:
    """Draw the sample and write `<run>/matcher_sample.json` and the CSV (default `<run>/matcher_review.csv`),
    with any grades already imported filled in. Drawing again with the same run, size and seed gives the same
    sample, so this is also how to rewrite the CSV. A different draw would orphan imported grades, so it's
    refused unless `redraw`, which discards them."""
    sc = scope(set_dir, run_dir, final)
    if not sc["rejected"]:
        raise SystemExit(f"{run_dir} has no SQL answers the result-set matcher graded confident_error with a "
                         "result set; nothing to check")
    version = check_matcher(sc)
    drawn = draw(sc["rejected"], size, seed, sc["held_out"])
    sample_ = {"format": FORMAT, "run": str(run_dir), "final": sc["final"], "size": size, "seed": seed,
               "matcher_version": version, "decimals": grading.DECIMALS,
               "counts": counts(sc["sql"], sc["rejected"]), **drawn}
    grades = _grades(run_dir)
    old_path = run_dir / SAMPLE
    if grades and old_path.exists():
        old = json.loads(old_path.read_text())
        same = (old.get("matcher_version") == version
                and [r["key"] for r in old["rows"]] == [r["key"] for r in drawn["rows"]])
        if not same:
            if not redraw:
                raise SystemExit(f"{run_dir / GRADES} holds {len(grades)} grades of another draw (a different size "
                                 "or seed, or the run was regraded since); pass --redraw to discard them and draw "
                                 "again")
            (run_dir / GRADES).unlink()
            grades = {}
    old_path.write_text(json.dumps(sample_, indent=1) + "\n")
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS)
    w.writeheader()
    for row in drawn["rows"]:
        w.writerow(_csv_row(row, sc["questions"][row["question_id"]], sc["runs"][row["key"]],
                            grades.get(row["key"])))
    out = out or run_dir / FILE
    out.write_text(buf.getvalue())
    return {"file": out, "rows": len(drawn["rows"]), "arms": len(drawn["strata"]),
            "rejected": len(sc["rejected"]), "held_out": sum(r["set"] == "held_out" for r in drawn["rows"]),
            "graded": len(grades), "matcher_version": version}


# --- import -------------------------------------------------------------------------------------------------

def _norm_grade(text: str) -> str:
    return "_".join(text.lower().replace("-", " ").split())


def parse_causes(text: str) -> list[str]:
    """Comma- or line-separated causes; raises ValueError on one that isn't in `CAUSES`."""
    out = []
    for part in text.replace("\n", ",").split(","):
        part = part.strip().lower()
        if not part:
            continue
        if part not in CAUSES:
            raise ValueError(f"{part!r} isn't one of {', '.join(CAUSES)}")
        out.append(part)
    return out


def import_(set_dir: Path, run_dir: Path, path: Path, grader: str | None = None,
            today: dt.date | None = None) -> dict:
    """Apply a graded matcher-review CSV: every row is checked first, and nothing is written if any is wrong.
    Rows with no `human_grade` are left alone, so a data owner can grade in batches; importing the same file
    again changes nothing more. Writes `<run>/matcher_grades.jsonl`, recomputes the estimate and records it in
    the set's ledger (one entry per run and matcher version, replaced on re-import). Returns that entry."""
    today = today or dt.date.today()
    sample_path = run_dir / SAMPLE
    if not sample_path.exists():
        raise SystemExit(f"{run_dir} has no matcher sample; run `matcher-sample --set {set_dir} --run {run_dir}` "
                         "first")
    sample_ = json.loads(sample_path.read_text())
    sc = scope(set_dir, run_dir, final=sample_["final"])
    records = {key(o): o for o in sc["rejected"]}
    stale = [r["key"] for r in sample_["rows"] if r["key"] not in records
             or records[r["key"]].get("matcher_version", sample_["matcher_version"]) != sample_["matcher_version"]]
    if stale or grading.matcher_version() != sample_["matcher_version"]:
        raise SystemExit(f"{run_dir} was regraded, or the matcher changed, since the matcher sample was drawn "
                         f"({len(stale)} sampled answers changed); draw it again with `matcher-sample --redraw`")
    rows = human_grades.read_csv(path, ("key", *EDITABLE), "matcher-review")
    rows_by_key = {r["key"]: r for r in sample_["rows"]}

    problems: list[str] = []
    new: dict[str, dict] = {}
    for n, row in enumerate(rows, 2):  # line 1 is the header
        k, grade = human_grades.cell(row, "key"), _norm_grade(human_grades.cell(row, "human_grade"))
        where = f"{path.name} line {n} ({k})"
        cause_text = human_grades.cell(row, "cause")
        if not grade:
            if cause_text:
                problems.append(f"{where}: cause given without a human_grade")
            continue
        if k not in rows_by_key:
            problems.append(f"{where}: not an answer in this run's matcher sample")
            continue
        if k in new:
            problems.append(f"{where}: graded twice in this file")
            continue
        if grade not in HUMAN_GRADES:
            problems.append(f"{where}: human_grade {grade!r} isn't one of {', '.join(HUMAN_GRADES)}")
            continue
        try:
            causes = parse_causes(cause_text)
        except ValueError as e:
            problems.append(f"{where}: cause: {e}")
            continue
        if causes and grade != ACCEPTABLE:
            problems.append(f"{where}: cause says why an acceptable answer was rejected; this one is {grade}")
            continue
        new[k] = {"key": k, "human_grade": grade, "cause": causes,
                  "grader": human_grades.cell(row, "grader") or grader,
                  "graded_on": human_grades.cell(row, "graded_on") or today.isoformat(),
                  "notes": human_grades.cell(row, "notes")}
    if problems:
        raise SystemExit("grades not imported; fix these and import again:\n- " + "\n- ".join(problems))

    grades = {**_grades(run_dir), **new}
    order = [r["key"] for r in sample_["rows"]]
    write_jsonl(run_dir / GRADES, [grades[k] for k in order if k in grades])
    entry = {"run": str(run_dir), "imported_on": today.isoformat(), "matcher_version": sample_["matcher_version"],
             "decimals": sample_["decimals"], "final": sample_["final"],
             "sample": {"size": sample_["size"], "seed": sample_["seed"], "rows": len(order),
                        "held_out": sum(r["set"] == "held_out" for r in sample_["rows"])},
             **estimate(sample_, grades)}
    human_grades.record(set_dir / LEDGER, entry, ("run", "matcher_version"))
    return {**entry, "imported": len(new)}


# --- the estimate -------------------------------------------------------------------------------------------

def _carried(acceptable: dict, rejected: int, correct: int, sql_answers: int) -> dict:
    """The false-negative rate and the accuracy understatement implied by an `acceptable` share of `rejected`
    answers, with its interval's ends carried through (both are increasing in it)."""
    def fnr(p):
        fn = p * rejected
        return fn / (fn + correct) if fn + correct else None

    def understated(p):
        return p * rejected / sql_answers if sql_answers else None

    p, ci = acceptable["rate"], acceptable["ci95"]
    out = {}
    for name, f in (("false_negative_rate", fnr), ("accuracy_understated_by", understated)):
        out[name] = {"rate": None if p is None else f(p),
                     "ci95": None if ci is None or f(ci[0]) is None else [f(ci[0]), f(ci[1])]}
    return out


def proportion(values: dict[str, list[float]], weights: dict[str, float]) -> dict:
    """{rate, ci95, n, n_effective}: the stratified share, each stratum at its weight, with a 95% Wilson interval
    on Kish's effective sample size. Not a bootstrap, as the judge's check uses: a matcher's false negatives
    should be rare, and a bootstrap of a sample with none gives an empty interval, [0, 0]."""
    present = {s: v for s, v in values.items() if v}
    n = sum(len(v) for v in present.values())
    if not n:
        return {"rate": None, "ci95": None, "n": 0, "n_effective": 0}
    w = {s: weights[s] for s in present}
    p, n_eff = stats.stratified_mean(present, w), stats.effective_n(present, w)
    return {"rate": p, "ci95": list(stats.wilson(p, n_eff)), "n": n, "n_effective": n_eff}


def estimate(sample_: dict, grades: dict[str, dict]) -> dict:
    """The matcher's false negatives from the graded rows, overall (each arm weighted by its share of the run's
    rejections, `strata[arm].population`) and per arm, with 95% intervals (`proportion`):

    - `acceptable`: the share of the matcher's rejections a data owner accepts;
    - `false_negative_rate`, `accuracy_understated_by`: carried from it (module docstring);
    - `causes`: how often each cause was given, over the acceptable answers;
    - `counts`: the run's SQL answers, correct and rejected, per arm and in all."""
    population = {a: v["population"] for a, v in sample_["strata"].items()}
    graded = [r for r in sample_["rows"] if r["key"] in grades]
    values: dict[str, list[float]] = defaultdict(list)
    causes: Counter = Counter()
    for r in graded:
        g = grades[r["key"]]
        values[r["stratum"]].append(float(g["human_grade"] == ACCEPTABLE))
        if g["human_grade"] == ACCEPTABLE:
            causes.update(g.get("cause") or ["not given"])
    c = sample_["counts"]
    total = {f: sum(v[f] for v in c.values()) for f in ("sql_answers", "correct", "rejected")}
    acceptable = proportion(values, population)
    by_arm = {}
    for arm in sorted(population):
        a = proportion({arm: values.get(arm, [])}, {arm: 1.0})
        by_arm[arm] = {"acceptable": a, **_carried(a, c[arm]["rejected"], c[arm]["correct"], c[arm]["sql_answers"]),
                       "population": population[arm], "sampled": sample_["strata"][arm]["sampled"],
                       "graded": len(values.get(arm, []))}
    return {"graded": len(graded), "acceptable": acceptable,
            **_carried(acceptable, total["rejected"], total["correct"], total["sql_answers"]),
            "by_arm": by_arm, "causes": dict(sorted(causes.items())), "counts": {"all": total, **c},
            "interval": {"method": "wilson", "level": stats.LEVEL}}


# --- what the report shows ----------------------------------------------------------------------------------

def ledger(set_dir: Path) -> list[dict]:
    return human_grades.ledger(set_dir / LEDGER)


def status(set_dir: Path, run_dir: Path) -> dict:
    """What `report` says about the matcher's check: the current matcher version, the run's, the validation to
    show (the latest of the current matcher, else the last), and warnings, each a sentence."""
    graded = [o for o in read_jsonl(run_dir / "outcomes.jsonl") if o.get("method") == "result_set"]
    now = grading.matcher_version()
    base = {"matcher_version": now, "run_matcher_versions": sorted({o.get("matcher_version") or "not recorded"
                                                                    for o in graded})}
    if not graded:
        return {**base, "validation": None, "matches_matcher": None, "warnings": []}
    warnings = []
    old = [v for v in base["run_matcher_versions"] if v not in (now, "not recorded")]
    if old:
        warnings.append(f"this run was graded by result-set matcher version {', '.join(old)}, but the matcher is "
                        f"now version {now}; regrade the run")
    entries = ledger(set_dir)
    if not entries:
        warnings.append("the result-set matcher has never been checked against human grades on this eval set; "
                        "run `matcher-sample` and `matcher-import`")
        return {**base, "validation": None, "matches_matcher": False, "warnings": warnings}
    own = next((e for e in reversed(entries) if e["matcher_version"] == now), None)
    if own is None:
        last = entries[-1]
        warnings.append(f"the result-set matcher changed since it was last checked (version "
                        f"{last['matcher_version']}, now {now}); check it again")
    return {**base, "validation": own or entries[-1], "matches_matcher": own is not None, "warnings": warnings}
