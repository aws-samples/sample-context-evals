# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Judge validation against human grades (#13): a seeded, stratified sample of a graded run's judged answers,
exported as a CSV people grade in a spreadsheet, imported back, and turned into judge-human agreement with a
confidence interval for `report`.

What is sampled. Only answers the LLM judge graded (`method: judge`): answered runs of text questions in the
main set. SQL answers are graded by result-set match and abstentions by answer status, with no judge, so they
say nothing about it. Held-out questions (untouched until reporting), variants and questions an owner
rejected are left out.

The sample (`judge-sample --run R`) has two parts:

- `stratified`: about `--size` (default 150) answers, stratified by (arm, judge outcome) with equal
  allocation capped at what each stratum has (`sampling.allocate`), each stratum ranked by a hash of the seed
  and the answer's key. Agreement is estimated from this part only, each stratum weighted by its share of the
  run's judged answers, so the estimate is for the run's judged answers as a whole.
- `self_contradiction`: every judged answer whose recorded judgement contradicts itself (`contradictions`).
  These are a census, not a sample, so they're reported apart and never enter the agreement estimate. An
  answer can be in both parts.

Files: `<run>/judge_sample.json` (the draw), `<run>/judge_review.csv` (the file people edit),
`<run>/judge_grades.jsonl` (the imported human grades), and the set's ledger `<set>/judge_validations.json`,
one entry per (run, judge version), which `report` reads to show agreement and to warn when the run's judge
isn't the last one validated.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from context_evals import held_out, human_grades, judge, sampling, stats
from context_evals.files import read_jsonl, write_jsonl

SIZE = 150
SAMPLE = "judge_sample.json"
FILE = "judge_review.csv"
GRADES = "judge_grades.jsonl"
LEDGER = "judge_validations.json"
FORMAT = "context-evals.judge-sample/1"

STRATIFIED = "stratified"
SELF_CONTRADICTION = "self_contradiction"
# A judged answer's outcome, from its match (`assign_outcome` on an answered text question).
OUTCOME_OF_MATCH = {"full": "correct", "partial": "partial", "none": "confident_error"}
JUDGED_OUTCOMES = tuple(OUTCOME_OF_MATCH.values())

COLUMNS = ["key", "reasons", "arm", "model", "trial", "question_id", "question", "reference_answer", "assertions",
           "answer", "judge_ratings", "judge_reason", "judge_outcome",
           "human_outcome", "human_ratings", "grader", "graded_on", "notes"]
EDITABLE = ("human_outcome", "human_ratings", "grader", "graded_on", "notes")
JUDGE_COLUMNS = ("judge_ratings", "judge_reason", "judge_outcome")


# --- self-contradicting judgements --------------------------------------------------------------------------

# A reason saying a fact isn't in the answer, or is wrong.
NEGATIVE = re.compile(
    r"\b(not (stated|mentioned|given|included|provided|specified)"
    r"|(does not|doesn't|did not|didn't|fails to|never) (state|mention|say|give|include|provide|specify)"
    r"|missing|omits|omitted|absent|incorrect|incorrectly|wrong|contradicts|contradicted|conflicts with"
    r"|inconsistent with)\b")
# A reason saying a fact is in the answer, or the answer is right.
POSITIVE = re.compile(
    r"\b(correctly (states|says|gives|reports|identifies|lists|notes|mentions)"
    r"|fully (correct|supported)|completely correct|entirely correct"
    r"|all (the )?(facts|assertions) (are )?(stated|supported|covered)"
    r"|matches the (reference|assertion|fact)|is (stated|supported))\b")
# The overall reason only: the answer as a whole called correct.
POSITIVE_OVERALL = re.compile(r"\banswer is (fully |completely |entirely )?correct\b")
# A cue is negated, and doesn't count, when one of these is among the 3 words before it in its sentence, so
# "nothing is missing", "no facts are missing" and "not fully correct" don't count.
NEGATORS = {"no", "not", "nothing", "none", "never", "isn't", "aren't", "without", "neither", "nor"}
WINDOW = 3


def _cue(pattern: re.Pattern, text: str) -> str | None:
    text = (text or "").lower()
    for m in pattern.finditer(text):
        sentence = re.split(r"[.;:!?]", text[:m.start()])[-1]
        before = [w.strip(",()\"'") for w in sentence.split()[-WINDOW:]]
        if not NEGATORS & set(before):
            return m.group(0)
    return None


def judge_reason(o: dict) -> str:
    """The judge's overall reason. Outcomes graded before #13 don't record it, so it's read back from the end of
    the outcome reason `judge.describe` wrote: "judge: ... (<the judge's reason>)"."""
    if "judge_reason" in o:
        return o.get("judge_reason") or ""
    reason = o.get("reason") or ""
    head, sep, tail = reason.partition(" (")
    return tail[:-1] if sep and head.startswith("judge:") and tail.endswith(")") else ""


def contradictions(o: dict) -> list[str]:
    """Where a judged outcome record contradicts itself; empty when it doesn't. Deterministic, from what the
    judge recorded, checked in this order:

    1. the outcome isn't the one its assertion ratings give (`judge.match`), which the harness's own rule
       rules out unless the record was edited or graded by another rule;
    2. an assertion rated `supported` whose reason says the fact is missing or wrong (a `NEGATIVE` cue), or
       one rated `missing` or `contradicted` whose reason says it's stated (a `POSITIVE` cue);
    3. a `correct` outcome whose overall reason has a `NEGATIVE` cue, or a `partial` or `confident_error`
       outcome whose overall reason has a `POSITIVE` or `POSITIVE_OVERALL` cue.

    The cues are deliberately broad: a false alarm costs one more answer for a person to grade, and a missed
    one hides the kind of judge error the prototype had (an answer marked partial while its explanation said
    it was correct)."""
    ratings = o.get("assertions") or []
    out = []
    if ratings and OUTCOME_OF_MATCH[judge.match(ratings)] != o.get("outcome"):
        out.append(f"outcome {o.get('outcome')} but the ratings give {OUTCOME_OF_MATCH[judge.match(ratings)]}")
    for r in ratings:
        if r["verdict"] == "supported":
            cue = _cue(NEGATIVE, r.get("reason"))
            if cue:
                out.append(f"#{r['id']} rated supported but its reason says {cue!r}")
        else:
            cue = _cue(POSITIVE, r.get("reason"))
            if cue:
                out.append(f"#{r['id']} rated {r['verdict']} but its reason says {cue!r}")
    overall = judge_reason(o)
    if o.get("outcome") == "correct":
        cue = _cue(NEGATIVE, overall)
    else:
        cue = _cue(POSITIVE, overall) or _cue(POSITIVE_OVERALL, overall)
    if cue:
        out.append(f"outcome {o.get('outcome')} but the judge's reason says {cue!r}")
    return out


# --- the sample ---------------------------------------------------------------------------------------------

key = human_grades.key


def stratum(o: dict) -> str:
    return f"{o['arm']}/{o['outcome']}"


def _questions(set_dir: Path) -> dict[str, dict]:
    # The main set only: held-out questions and variants live in their own files and aren't sampled.
    return {q["id"]: q for q in read_jsonl(set_dir / "questions.jsonl") if held_out.active(q)}


def judged(set_dir: Path, run_dir: Path) -> list[dict]:
    """The run's outcome records the judge graded, for main-set questions still in the set."""
    questions = _questions(set_dir)
    return [o for o in read_jsonl(run_dir / "outcomes.jsonl")
            if o.get("method") == "judge" and o.get("assertions") and o["question_id"] in questions]


def identity(records: list[dict]) -> dict:
    """The one judge that graded `records`: model, version and prompt hash. Refuses a run graded with more than
    one judge, or with a judge whose prompt or schema has changed since (its version no longer matches)."""
    judges = sorted({(o.get("judge_model"), o.get("judge_version")) for o in records})
    if len(judges) != 1:
        raise SystemExit(f"the run's text answers were graded by {len(judges)} judges "
                         f"({', '.join(f'{m} {v}' for m, v in judges)}); regrade it with one `grade --judge-model`")
    model, ver = judges[0]
    if ver != judge.version(model):
        raise SystemExit(f"the run was graded by judge {model} version {ver}, but that model's judge is now "
                         f"version {judge.version(model)} (its prompt or schema changed); regrade it with `grade` "
                         "before sampling")
    return {"judge_model": model, "judge_version": ver, "prompt_schema_sha256": judge.prompt_hash()}


def draw(records: list[dict], size: int = SIZE, seed: int = 0) -> dict:
    """The sample: {strata: {stratum: {population, sampled}}, rows: [{key, ..., reasons}]}, rows in a seeded
    order that mixes the strata, so a grader can't tell a row's stratum from where it is."""
    by_stratum: dict[str, list[dict]] = defaultdict(list)
    for o in records:
        by_stratum[stratum(o)].append({**o, "id": key(o)})
    alloc = sampling.allocate({s: len(v) for s, v in by_stratum.items()}, size)
    chosen = {r["id"] for s, members in by_stratum.items()
              for r in sampling.ranked(members, seed, "judge_sample", s)[:alloc[s]]}
    rows = []
    for o in records:
        found = contradictions(o)
        reasons = [*([STRATIFIED] if key(o) in chosen else []), *([SELF_CONTRADICTION] if found else [])]
        if reasons:
            rows.append({"id": key(o), "key": key(o), "question_id": o["question_id"], "arm": o["arm"],
                         "model": o["model"], "trial": o["trial"], "outcome": o["outcome"], "stratum": stratum(o),
                         "reasons": reasons, "contradictions": found})
    rows = [{k: v for k, v in r.items() if k != "id"} for r in sampling.ranked(rows, seed, "judge_sample_order")]
    return {"strata": {s: {"population": len(by_stratum[s]), "sampled": alloc[s]} for s in sorted(by_stratum)},
            "rows": rows}


def _ratings_text(ratings: list[dict]) -> str:
    return "\n".join(f"{r['id']}. {r['verdict']}: {r.get('reason', '')}" for r in ratings)


def _csv_row(row: dict, o: dict, question: dict, run: dict, grade: dict | None, blind: bool) -> dict:
    g = question.get("gold") or {}
    out = {"key": row["key"], "reasons": "; ".join(row["reasons"]), "arm": row["arm"], "model": row["model"],
           "trial": row["trial"], "question_id": row["question_id"], "question": question.get("text", ""),
           "reference_answer": g.get("reference_answer", ""),
           "assertions": "\n".join(f"{i}. {a}" for i, a in enumerate(g.get("assertions") or [], 1)),
           "answer": run.get("answer") or "",
           "judge_ratings": _ratings_text(o.get("assertions") or []), "judge_reason": judge_reason(o),
           "judge_outcome": o["outcome"]}
    if blind:
        # Blind grading: the grader sees neither the judge's ratings nor its outcome, nor why the row was drawn.
        out.update({c: "" for c in JUDGE_COLUMNS}, reasons="")
    grade = grade or {}
    out.update({"human_outcome": grade.get("human_outcome", ""),
                "human_ratings": "\n".join(grade.get("human_ratings") or []),
                "grader": grade.get("grader") or "", "graded_on": grade.get("graded_on") or "",
                "notes": grade.get("notes") or ""})
    return out


def _grades(run_dir: Path) -> dict[str, dict]:
    path = run_dir / GRADES
    return {g["key"]: g for g in read_jsonl(path)} if path.exists() else {}


def sample(set_dir: Path, run_dir: Path, size: int = SIZE, seed: int = 0, blind: bool = False,
           redraw: bool = False, out: Path | None = None) -> dict:
    """Draw the sample and write `<run>/judge_sample.json` and the CSV (default `<run>/judge_review.csv`), with
    any human grades already imported filled in. Drawing again with the same run, size and seed gives the same
    sample, so this is also how to rewrite the CSV. A different draw (another size or seed, or the run regraded
    since) would orphan imported grades, so it's refused unless `redraw`, which discards them."""
    records = judged(set_dir, run_dir)
    if not records:
        raise SystemExit(f"{run_dir} has no answers graded by the judge (text questions in the main set); "
                         "nothing to validate")
    ident = identity(records)
    drawn = draw(records, size, seed)
    sample_ = {"format": FORMAT, "run": str(run_dir), "size": size, "seed": seed, "blind": blind, **ident,
               **drawn}
    grades = _grades(run_dir)
    old_path = run_dir / SAMPLE
    if grades and old_path.exists():
        old = json.loads(old_path.read_text())
        same = (old.get("judge_version") == ident["judge_version"]
                and [(r["key"], r["outcome"], r["reasons"]) for r in old["rows"]]
                == [(r["key"], r["outcome"], r["reasons"]) for r in drawn["rows"]])
        if not same:
            if not redraw:
                raise SystemExit(f"{run_dir / GRADES} holds {len(grades)} human grades of another draw (a different "
                                 "size or seed, or the run was regraded since); pass --redraw to discard them and "
                                 "draw again")
            (run_dir / GRADES).unlink()
            grades = {}
    old_path.write_text(json.dumps(sample_, indent=1) + "\n")
    questions = _questions(set_dir)
    runs = {key(r): r for r in read_jsonl(run_dir / "runs.jsonl")}
    outcomes = {key(o): o for o in records}
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS)
    w.writeheader()
    for row in drawn["rows"]:
        w.writerow(_csv_row(row, outcomes[row["key"]], questions[row["question_id"]], runs.get(row["key"], {}),
                            grades.get(row["key"]), blind))
    out = out or run_dir / FILE
    out.write_text(buf.getvalue())
    return {"file": out, "rows": len(drawn["rows"]),
            "stratified": sum(STRATIFIED in r["reasons"] for r in drawn["rows"]),
            "self_contradiction": sum(SELF_CONTRADICTION in r["reasons"] for r in drawn["rows"]),
            "strata": len(drawn["strata"]), "graded": len(grades), **ident}


# --- import -------------------------------------------------------------------------------------------------

_cell = human_grades.cell


_NUMBER = re.compile(r"^\s*#?\d+\s*[.:)\-]?\s*")


def parse_ratings(text: str) -> list[str]:
    """One verdict per line (or comma-separated), in assertion order; a leading "1." or "#1:" is allowed, and
    anything after the verdict word is ignored. Raises ValueError on a word that isn't a verdict."""
    out = []
    for part in re.split(r"[\n,]", text):
        part = _NUMBER.sub("", part).strip().lower()
        if not part:
            continue
        word = re.split(r"[\s:]", part, maxsplit=1)[0]
        if word not in judge.VERDICTS:
            raise ValueError(f"{word!r} isn't one of {', '.join(judge.VERDICTS)}")
        out.append(word)
    return out


def import_(set_dir: Path, run_dir: Path, path: Path, grader: str | None = None,
            today: dt.date | None = None) -> dict:
    """Apply a graded judge-review CSV: every row is checked first, and nothing is written if any is wrong.
    Rows with no `human_outcome` are left alone, so people can grade in batches; importing the same file again
    changes nothing more. Writes `<run>/judge_grades.jsonl`, recomputes the agreement and records it in the
    set's ledger (one entry per run and judge version, replaced on re-import). Returns that entry."""
    today = today or dt.date.today()
    sample_path = run_dir / SAMPLE
    if not sample_path.exists():
        raise SystemExit(f"{run_dir} has no judge sample; run `judge-sample --set {set_dir} --run {run_dir}` first")
    sample_ = json.loads(sample_path.read_text())
    records = {key(o): o for o in judged(set_dir, run_dir)}
    rows_by_key = {r["key"]: r for r in sample_["rows"]}
    stale = [k for k, r in rows_by_key.items() if k not in records or records[k]["outcome"] != r["outcome"]
             or records[k].get("judge_version") != sample_["judge_version"]]
    if stale:
        raise SystemExit(f"{run_dir} was regraded since the judge sample was drawn ({len(stale)} sampled answers "
                         f"changed, e.g. {stale[0]}); draw it again with `judge-sample --redraw`")
    rows = human_grades.read_csv(path, ("key", *EDITABLE), "judge-review")

    problems: list[str] = []
    new: dict[str, dict] = {}
    for n, row in enumerate(rows, 2):  # line 1 is the header
        k, outcome = _cell(row, "key"), _cell(row, "human_outcome").lower()
        where = f"{path.name} line {n} ({k})"
        ratings_text = _cell(row, "human_ratings")
        if not outcome:
            if ratings_text:
                problems.append(f"{where}: human_ratings given without a human_outcome")
            continue
        if k not in rows_by_key:
            problems.append(f"{where}: not an answer in this run's judge sample")
            continue
        if k in new:
            problems.append(f"{where}: graded twice in this file")
            continue
        if outcome not in JUDGED_OUTCOMES:
            problems.append(f"{where}: human_outcome {outcome!r} isn't one of {', '.join(JUDGED_OUTCOMES)}")
            continue
        try:
            ratings = parse_ratings(ratings_text)
        except ValueError as e:
            problems.append(f"{where}: human_ratings: {e}")
            continue
        n_assertions = len(records[k].get("assertions") or [])
        if ratings and len(ratings) != n_assertions:
            problems.append(f"{where}: human_ratings has {len(ratings)} verdicts; the question has {n_assertions} "
                            "assertions")
            continue
        new[k] = {"key": k, "human_outcome": outcome, "human_ratings": ratings,
                  "grader": _cell(row, "grader") or grader, "graded_on": _cell(row, "graded_on") or today.isoformat(),
                  "notes": _cell(row, "notes")}
    if problems:
        raise SystemExit("human grades not imported; fix these and import again:\n- " + "\n- ".join(problems))

    grades = {**_grades(run_dir), **new}
    order = [r["key"] for r in sample_["rows"]]
    write_jsonl(run_dir / GRADES, [grades[k] for k in order if k in grades])
    entry = {"run": str(run_dir), "imported_on": today.isoformat(), "judge_model": sample_["judge_model"],
             "judge_version": sample_["judge_version"], "prompt_schema_sha256": sample_["prompt_schema_sha256"],
             "sample": {"size": sample_["size"], "seed": sample_["seed"], "blind": sample_.get("blind", False),
                        "rows": len(order),
                        "stratified": sum(STRATIFIED in r["reasons"] for r in sample_["rows"]),
                        "self_contradiction": sum(SELF_CONTRADICTION in r["reasons"] for r in sample_["rows"])},
             **agreement(sample_, grades, records)}
    human_grades.record(set_dir / LEDGER, entry, ("run", "judge_version"))
    return {**entry, "imported": len(new)}


# --- agreement ----------------------------------------------------------------------------------------------

def _rate(strata: dict[str, list[float]], weights: dict[str, float], seed: int, resamples: int) -> dict:
    present = {s: v for s, v in strata.items() if v}
    n = sum(len(v) for v in present.values())
    if not n:
        return {"rate": None, "ci95": None, "n": 0}
    w = {s: weights[s] for s in present}
    return {"rate": stats.stratified_mean(present, w),
            "ci95": list(stats.bootstrap_ci(present, w, seed=seed, resamples=resamples)), "n": n}


def kappa(pairs: list[tuple[str, str, float]]) -> float | None:
    """Cohen's kappa for (judge, human, weight) outcome pairs, from the weighted confusion matrix; None when the
    expected agreement is already 1 (every answer in one outcome), where kappa is undefined."""
    total = sum(w for _, _, w in pairs)
    if not total:
        return None
    po = sum(w for j, h, w in pairs if j == h) / total
    pj, ph = Counter(), Counter()
    for j, h, w in pairs:
        pj[j] += w / total
        ph[h] += w / total
    pe = sum(pj[c] * ph[c] for c in JUDGED_OUTCOMES)
    return None if pe >= 1 - 1e-12 else (po - pe) / (1 - pe)


def agreement(sample_: dict, grades: dict[str, dict], records: dict[str, dict], seed: int = 0,
              resamples: int = stats.RESAMPLES) -> dict:
    """Judge-human agreement over the graded stratified rows, each stratum weighted by its share of the run's
    judged answers (`strata[s].population`), with 95% bootstrap intervals that resample answers within strata:

    - `outcome`: same outcome (correct, partial or confident error);
    - `correct`: same call on correct versus not, which is what accuracy counts;
    - `kappa`: Cohen's kappa on the outcome, design-weighted, no interval;
    - `assertions`: share of assertion verdicts that match, over answers a person rated assertion by assertion;
    - `by_judge_outcome`: outcome agreement among answers the judge gave each outcome;
    - `confusion`: unweighted counts, judge outcome by human outcome;
    - `self_contradiction`: unweighted outcome agreement over the graded self-contradicting cases."""
    population = {s: v["population"] for s, v in sample_["strata"].items()}
    strat = [r for r in sample_["rows"] if STRATIFIED in r["reasons"] and r["key"] in grades]
    graded_in = Counter(r["stratum"] for r in strat)
    same, correct, assertions = defaultdict(list), defaultdict(list), defaultdict(list)
    confusion: dict[str, Counter] = defaultdict(Counter)
    pairs = []
    for r in strat:
        g, o = grades[r["key"]], records[r["key"]]
        s, j, h = r["stratum"], o["outcome"], g["human_outcome"]
        same[s].append(float(j == h))
        correct[s].append(float((j == "correct") == (h == "correct")))
        confusion[j][h] += 1
        pairs.append((j, h, population[s] / graded_in[s]))
        if g.get("human_ratings"):
            judge_v = [a["verdict"] for a in o["assertions"]]
            assertions[s].append(sum(a == b for a, b in zip(judge_v, g["human_ratings"])) / len(judge_v))
    by_outcome = {}
    for outcome in JUDGED_OUTCOMES:
        sub = {s: v for s, v in same.items() if s.endswith(f"/{outcome}")}
        if sub:
            by_outcome[outcome] = _rate(sub, population, seed, resamples)
    contra = [r for r in sample_["rows"] if SELF_CONTRADICTION in r["reasons"]]
    contra_graded = [r for r in contra if r["key"] in grades]
    return {
        "graded": len(grades), "stratified_graded": len(strat),
        "strata": {s: {"population": population[s], "sampled": v["sampled"], "graded": graded_in.get(s, 0)}
                   for s, v in sample_["strata"].items()},
        "outcome": _rate(same, population, seed, resamples),
        "correct": _rate(correct, population, seed, resamples),
        "kappa": kappa(pairs),
        "assertions": _rate(assertions, population, seed, resamples),
        "by_judge_outcome": by_outcome,
        "confusion": {j: dict(c) for j, c in sorted(confusion.items())},
        "self_contradiction": {
            "cases": len(contra), "graded": len(contra_graded),
            "agreement": (sum(records[r["key"]]["outcome"] == grades[r["key"]]["human_outcome"] for r in contra_graded)
                          / len(contra_graded)) if contra_graded else None},
        "bootstrap": {"seed": seed, "resamples": resamples, "level": stats.LEVEL},
    }


# --- what the report shows ----------------------------------------------------------------------------------

def ledger(set_dir: Path) -> list[dict]:
    return human_grades.ledger(set_dir / LEDGER)


def run_judges(run_dir: Path) -> list[dict]:
    """Every judge that graded a run's text answers: {judge_model, judge_version, current}, where `current` says
    whether the version still matches the judge's prompt, schema and model in the code."""
    seen = sorted({(o.get("judge_model"), o.get("judge_version")) for o in read_jsonl(run_dir / "outcomes.jsonl")
                   if o.get("method") == "judge" and o.get("judge_model")})
    return [{"judge_model": m, "judge_version": v, "current": v == judge.version(m)} for m, v in seen]


def status(set_dir: Path, run_dir: Path) -> dict:
    """What `report` says about the judge's validation: the run's judges, the validation to show (the latest of
    the run's own judge, else the last one), and warnings, each a sentence."""
    judges = run_judges(run_dir)
    entries = ledger(set_dir)
    if not judges:
        return {"run_judges": [], "validation": None, "matches_run": None, "warnings": []}
    warnings = [f"judge {j['judge_model']} version {j['judge_version']} graded this run, but its prompt or schema "
                f"has changed since (now version {judge.version(j['judge_model'])}); regrade the run and validate "
                "the judge again" for j in judges if not j["current"]]
    versions = {j["judge_version"] for j in judges}
    if not entries:
        warnings.append("the judge has never been validated against human grades on this eval set; run "
                        "`judge-sample` and `judge-import`")
        return {"run_judges": judges, "validation": None, "matches_run": False, "warnings": warnings}
    last = entries[-1]
    own = next((e for e in reversed(entries) if e["judge_version"] in versions), None)
    if last["judge_version"] not in versions or len(versions) > 1:
        was = f"{last['judge_model']} version {last['judge_version']}"
        now = ", ".join(f"{j['judge_model']} version {j['judge_version']}" for j in judges)
        changed = [*(["model"] if last["judge_model"] not in {j["judge_model"] for j in judges} else []),
                   *(["prompt or schema"] if any(j["current"] for j in judges)
                     and last.get("prompt_schema_sha256") != judge.prompt_hash() else [])]
        warnings.append(f"this run's judge ({now}) isn't the last one validated ({was}; "
                        f"{' and '.join(changed) or 'version'} differs); validate the judge again on this run")
    return {"run_judges": judges, "validation": own or last, "matches_run": own is not None,
            "warnings": warnings}
