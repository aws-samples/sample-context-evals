# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The report behind `report`: accuracy, cost per correct answer and the other outcomes per (arm, model), with
statistics, calibration and disclosures.

The question is the unit. Each question's trials are averaged first, then questions are averaged, so a
question with 5 trials (the arms split on it) weighs the same as one with 3. That holds for accuracy, pass@1,
pass^k, every outcome rate, and cost per correct answer (mean cost per question over mean accuracy).

Besides report.txt, `report` writes report.json: the same numbers, unrounded, per (arm, model) cell and per
primary group, with the traffic shares and the AWS rates' source. `economics` reads it rather than re-deriving
anything.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from context_evals import (grading, held_out, judge, judge_validation, matcher_validation, router, snapshots,
                           stats, variants)
from context_evals import models as models_mod
from context_evals.backends import Backends
from context_evals.files import read_jsonl

REPORT_JSON_FORMAT = "context-evals.report/1"
OUTCOMES = ("correct", "partial", "wrong_abstention", "confident_error", "run_failure")
RATE_COLUMNS = {"partial": "partial", "wrong_abstention": "wrong_abst", "confident_error": "conf_err",
                "run_failure": "run_fail"}


def _key(r: dict) -> tuple:
    return (r["question_id"], r["arm"], r["model"], r["trial"])


@dataclass
class Question:
    """One question's trials in one (arm, model) cell."""

    id: str
    group: str
    runs: list[dict] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.runs)

    def count(self, outcome: str) -> int:
        return sum(r["outcome"] == outcome for r in self.runs)

    def share(self, outcome: str) -> float:
        return self.count(outcome) / self.n

    @property
    def cost(self) -> float:
        return sum(r["cost_usd"] for r in self.runs) / self.n


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _usd(x: float | None) -> str:
    return "n/a" if x is None else f"${x:.4f}"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    widths = [max(len(str(c)) for c in col) for col in zip(header, *rows)]
    fmt = lambda cells: "  ".join(str(c).ljust(w) if i < 2 else str(c).rjust(w)
                                  for i, (c, w) in enumerate(zip(cells, widths))).rstrip()
    return [fmt(header), *(fmt(r) for r in rows)]


def _read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def _load(set_dir: Path, run_dir: Path) -> tuple[dict, list[dict], dict, set[str]]:
    questions = {q["id"]: q for q in read_jsonl(set_dir / "questions.jsonl")}
    # The held-out set may live in its own file (docs/eval-design.md section 2); its questions are held out.
    held_file = set_dir / (((_read_json(set_dir / "build_config.json") or {}).get("held_out") or {})
                           .get("file") or "held_out.jsonl")
    if held_file.exists():
        questions.update({q["id"]: {**q, "held_out": True} for q in read_jsonl(held_file)})
    questions.update({q["id"]: q for q in variants.read(set_dir)})  # reported apart, in the robustness section
    runs ={_key(r): r for r in read_jsonl(run_dir / "runs.jsonl")}
    # Questions a data owner rejected after the run (#11), and the variants of any such question, aren't graded
    # and are left out of every table; the disclosures count them.
    rejected = {i for i, q in questions.items() if not held_out.active(q)
                or (variants.is_variant(q) and (q["variant_of"] not in questions
                                                or not held_out.active(questions[q["variant_of"]])))}
    left_out = {k[0] for k in runs if k[0] in rejected}
    runs = {k: r for k, r in runs.items() if k[0] not in rejected}
    outcomes = {_key(o): o for o in read_jsonl(run_dir / "outcomes.jsonl")}
    missing = set(runs) - set(outcomes)
    if missing:
        raise SystemExit(f"{len(missing)} runs are ungraded; run `grade` first")
    unknown = sorted({k[0] for k in runs} - set(questions))
    if unknown:
        raise SystemExit(f"{len(unknown)} questions in the run aren't in the eval set ({', '.join(unknown[:5])})")
    config = json.loads((run_dir / "run_config.json").read_text())
    # A serial run's order (the main set, its variants, then the held-out set, as `run` runs them), whatever
    # order --concurrency wrote runs.jsonl in (Q173): the bootstrap resamples questions in the order they're
    # listed, so the intervals mustn't depend on which cell finished first.
    from context_evals.runner import in_run_order

    run_order = ([i for i, q in questions.items() if not q.get("held_out") and not variants.is_variant(q)]
                 + [i for i, q in questions.items() if variants.is_variant(q)]
                 + [i for i, q in questions.items() if q.get("held_out") and not variants.is_variant(q)])
    records = []
    for r in in_run_order(list(runs.values()), run_order, config):
        k = _key(r)
        o = outcomes[k]
        judged = {"model": o.get("judge_model"), "cost_usd": o.get("judge_cost_usd") or 0,
                  "cached": bool(o.get("judge_cached"))} if o.get("judge_model") else None
        records.append({**r, "outcome": o["outcome"], "judge": judged,
                        "cost_usd": (r.get("model_cost_usd") or 0) + (r.get("aws_cost_usd") or 0)})
    return questions, records, config, left_out


def _cells(records: list[dict], questions: dict) -> dict[tuple[str, str], dict[str, Question]]:
    cells: dict[tuple[str, str], dict[str, Question]] = defaultdict(dict)
    for r in records:
        qs = cells[(r["arm"], r["model"])]
        q = qs.get(r["question_id"])
        if q is None:
            q = qs[r["question_id"]] = Question(r["question_id"], str(questions[r["question_id"]].get("primary_group")))
        q.runs.append(r)
    return cells


def _strata(qs: dict[str, Question], value) -> dict[str, list[float]]:
    out: dict[str, list[float]] = defaultdict(list)
    for q in qs.values():
        out[q.group].append(value(q))
    return out


def _pass_k(qs: dict[str, Question]) -> int:
    return min(q.n for q in qs.values())


@dataclass(frozen=True)
class Bootstrap:
    seed: int = 0
    resamples: int = stats.RESAMPLES

    def interval(self, strata: dict[str, list[float]], weights: dict | None) -> list[float]:
        return list(stats.bootstrap_ci(strata, weights, seed=self.seed, resamples=self.resamples))

    def ci(self, strata: dict[str, list[float]], weights: dict | None) -> str:
        return _ci(self.interval(strata, weights))


def _ci(interval: list[float]) -> str:
    lo, hi = interval
    return f"[{100 * lo:.1f},{100 * hi:.1f}]"


def _accuracy(q: Question) -> float:
    return q.share("correct")


def _summary_numbers(qs: dict[str, Question], k: int, weights: dict | None, boot: Bootstrap) -> dict:
    """One (arm, model) cell's summary, every question counting once (or at its group's traffic weight)."""
    mean = lambda f: stats.stratified_mean(_strata(qs, f), weights)
    pass_k = lambda q: stats.pass_hat_k(q.count("correct"), q.n, k)
    acc = mean(_accuracy)
    cost = mean(lambda q: q.cost)
    return {"accuracy": acc, "accuracy_ci95": boot.interval(_strata(qs, _accuracy), weights),
            "pass_k": mean(pass_k), "pass_k_ci95": boot.interval(_strata(qs, pass_k), weights),
            "cost_per_question": cost, "cost_per_correct": cost / acc if acc else None,
            **{o: mean(lambda q, o=o: q.share(o)) for o in RATE_COLUMNS}}


def _summary_rows(cells: dict, numbers: list[dict], part: str) -> list[list[str]]:
    rows = []
    for ((arm, model), qs), n in zip(cells.items(), numbers):
        s = n[part]
        rows.append([arm, model, str(n["questions"]), str(n["runs"]), str(n["correct"]),
                     _pct(s["accuracy"]), _ci(s["accuracy_ci95"]), _pct(s["pass_k"]), _ci(s["pass_k_ci95"]),
                     _usd(s["cost_per_question"]), _usd(s["cost_per_correct"]),
                     *(_pct(s[o]) for o in RATE_COLUMNS)])
    return rows


def _arm_order(cells: dict, config: dict) -> list[str]:
    configured = list(config.get("arms") or {})
    present = {arm for arm, _ in cells}
    simulated = sorted(a for a in present if a.startswith("H:"))
    return ([a for a in configured if a in present] + sorted(present - set(configured) - set(simulated))
            + simulated)


def _p(p: float) -> str:
    return f"{p:.4f}" if p >= 1e-4 else "<0.0001"


def _pp(x: float) -> str:
    return f"{100 * x:+.1f}pp"


def _paired_rows(cells: dict, arms: list[str], weights: dict | None, boot: Bootstrap) -> list[list[str]]:
    """Every pair of arms within each model, on the questions both ran: the later arm minus the earlier one."""
    rows = []
    for model in sorted({m for _, m in cells}):
        model_rows, pvalues = [], []
        present = [a for a in arms if (a, model) in cells]
        for j, arm in enumerate(present):
            for vs in present[:j]:
                a, b = cells[(arm, model)], cells[(vs, model)]
                shared = sorted(set(a) & set(b))
                diff = {i: _accuracy(a[i]) - _accuracy(b[i]) for i in shared}
                strata: dict[str, list[float]] = defaultdict(list)
                for i in shared:
                    strata[a[i].group].append(diff[i])
                p = stats.sign_test(list(diff.values()))
                pvalues.append(p)
                weighted = ["n/a", "n/a"] if weights is None else \
                    [_pp(stats.stratified_mean(strata, weights)), boot.ci(strata, weights)]
                model_rows.append([model, arm, vs, str(len(shared)), _pp(stats.stratified_mean(strata)),
                                   boot.ci(strata, None), *weighted,
                                   str(sum(d > 0 for d in diff.values())), str(sum(d < 0 for d in diff.values())),
                                   str(sum(d == 0 for d in diff.values())), _p(p)])
        for r, adj in zip(model_rows, stats.holm(pvalues)):
            rows.append([*r, _p(adj)])
    return rows


def _traffic_weights(questions: list[dict]) -> dict[str, float] | None:
    """Each primary group's traffic share, from its questions' traffic_weight; None if any question has none."""
    weights: dict[str, float] = {}
    for q in questions:
        w, g = q.get("traffic_weight"), str(q.get("primary_group"))
        if w is None:
            return None
        if weights.setdefault(g, w) != w:
            raise SystemExit(f"questions in primary group {g} carry different traffic weights")
    return weights if sum(weights.values()) > 0 else None


def _coverage_numbers(set_dir: Path, weights: dict[str, float]) -> dict | None:
    """The share of all traffic (from traffic_share.json) the set's groups cover, and the groups it misses with
    their shares, largest first; None without traffic_share.json."""
    path = set_dir / "traffic_share.json"
    if not path.exists():
        return None
    shares = {str(s["primary_group"]): s["share"] for s in json.loads(path.read_text()).get("groups", [])}
    total = sum(shares.values()) or 1.0
    missing = sorted((g for g in shares if g not in weights), key=lambda g: -shares[g])
    return {"covered": sum(s for g, s in shares.items() if g in weights) / total,
            "groups_without_questions": {g: shares[g] / total for g in missing}}


def _coverage(set_dir: Path, weights: dict[str, float]) -> str:
    cov = _coverage_numbers(set_dir, weights)
    if cov is None:
        return "traffic_share.json not found, so uncovered traffic is unknown"
    text = f"the groups in the set cover {_pct(cov['covered'])} of traffic"
    if cov["groups_without_questions"]:
        text += "; groups with no questions: " + ", ".join(
            f"{g} ({_pct(s)} of traffic)" for g, s in cov["groups_without_questions"].items())
    return text


def _traffic_numbers(set_dir: Path, weights: dict[str, float] | None) -> dict | None:
    if weights is None:
        return None
    total = sum(weights.values())
    return {"share": {g: w / total for g, w in sorted(weights.items())},
            "share_of_all_traffic": dict(sorted(weights.items())),
            "coverage": _coverage_numbers(set_dir, weights)}


def _sub_numbers(sub: dict[str, Question], boot: Bootstrap) -> dict:
    """A breakdown's numbers, every question counting once."""
    # One stratum: a breakdown cuts across primary groups, and resampling within them would leave groups of one
    # question with no spread at all.
    together = {"all": [_accuracy(q) for q in sub.values()]}
    acc = stats.stratified_mean(together)
    cost = sum(q.cost for q in sub.values()) / len(sub)
    return {"questions": len(sub), "accuracy": acc, "accuracy_ci95": boot.interval(together, None),
            "confident_error": sum(q.share("confident_error") for q in sub.values()) / len(sub),
            "cost_per_question": cost, "cost_per_correct": cost / acc if acc else None}


def _by_numbers(cells: dict, key, boot: Bootstrap) -> dict[tuple[str, str, str], dict]:
    """{(key, arm, model): numbers} for each value of key(question id) in each cell, in key order."""
    out = {}
    for k in sorted({key(i) for qs in cells.values() for i in qs}):
        for (arm, model), qs in cells.items():
            sub = {i: q for i, q in qs.items() if key(i) == k}
            if sub:
                out[(k, arm, model)] = _sub_numbers(sub, boot)
    return out


def _by(numbers: dict[tuple[str, str, str], dict]) -> list[tuple[str, list[str]]]:
    """(key, row) for each breakdown: arm, model, questions, accuracy, its interval, the confident error rate,
    cost per question and cost per correct answer."""
    return [(k, [arm, model, str(n["questions"]), _pct(n["accuracy"]), _ci(n["accuracy_ci95"]),
                 _pct(n["confident_error"]), _usd(n["cost_per_question"]), _usd(n["cost_per_correct"])])
            for (k, arm, model), n in numbers.items()]


BY_HEADER = ["arm", "model", "questions", "accuracy", "acc_ci95", "conf_err", "$/question", "$/correct"]


def _group_key(questions: dict):
    return lambda i: str(questions[i].get("primary_group"))


def _group_section(groups: dict, weights: dict | None) -> list[str]:
    total = sum(weights.values()) if weights else None
    rows = [[g, _pct(weights[g] / total) if weights else "n/a", *r] for g, r in _by(groups)]
    return ["Accuracy by primary group (share: the group's share of the traffic the set covers)",
            *_table(["group", "share", *BY_HEADER], rows)]


ABSTENTIONS = ("needs_clarification", "cannot_answer")


def _run_ratio(qs: dict[str, Question], num, den) -> float | None:
    """Share of runs meeting num among runs meeting den, each run weighted 1/(its question's trials), so every
    question counts once however many trials it had."""
    top = bottom = 0.0
    for q in qs.values():
        for r in q.runs:
            if den(r):
                bottom += 1 / q.n
                top += num(r) / q.n
    return top / bottom if bottom else None


def _calibration_section(cells: dict, questions: dict) -> list[str]:
    expected = lambda r: questions[r["question_id"]].get("expected_behavior")
    rows = []
    for (arm, model), qs in cells.items():
        rows.append([arm, model,
                     _pct(_run_ratio(qs, lambda r: r["outcome"] == "correct",
                                     lambda r: r.get("answer_status") == "answered")),
                     _pct(_run_ratio(qs, lambda r: r.get("answer_status") in ABSTENTIONS,
                                     lambda r: expected(r) != "answer")),
                     _pct(_run_ratio(qs, lambda r: r.get("answer_status") in ABSTENTIONS,
                                     lambda r: expected(r) == "answer")),
                     _pct(stats.stratified_mean(_strata(qs, lambda q: q.share("confident_error"))))])
    return ["Calibration: does the agent abstain when it should, and how often is it confidently wrong?",
            *_table(["arm", "model", "right_when_answered", "abstained_when_should", "abstained_when_answerable",
                     "conf_err"], rows),
            "right_when_answered: correct among runs that answered. abstained_when_should: asked for "
            "clarification or declined, among runs",
            "of questions that expect either (whichever it chose). abstained_when_answerable: either abstention, "
            "among runs of questions",
            "that expect an answer. conf_err: answered and wrong, among all runs. Run failures count in the "
            "denominators they belong to."]


def _per_run(qs: dict[str, Question], f) -> float:
    """Mean of f over runs, each question's runs averaged first."""
    return sum(sum(f(r) or 0 for r in q.runs) / q.n for q in qs.values()) / len(qs)


TOKENS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")


def _cost_numbers(qs: dict[str, Question]) -> dict:
    """Cost totals, and means per run with each question's trials averaged first."""
    runs = [(r, 1 / q.n) for q in qs.values() for r in q.runs]
    latency = [(r["latency_ms"], w) for r, w in runs if r.get("latency_ms") is not None]
    p = lambda x: stats.quantile([v for v, _ in latency], [w for _, w in latency], x) if latency else None
    apis = sorted({a for r, _ in runs for a in (r.get("api_calls") or {})})
    return {"model_cost_total": sum(r.get("model_cost_usd") or 0 for r, _ in runs),
            "aws_cost_total": sum(r.get("aws_cost_usd") or 0 for r, _ in runs),
            "model_cost_per_run": _per_run(qs, lambda r: r.get("model_cost_usd")),
            "aws_cost_per_run": _per_run(qs, lambda r: r.get("aws_cost_usd")),
            **{f"{t}_per_run": _per_run(qs, lambda r, t=t: r.get(t)) for t in TOKENS},
            "turns_per_run": _per_run(qs, lambda r: r.get("turns")),
            "latency_ms_p50": p(0.5), "latency_ms_p95": p(0.95),
            # the concurrencies the cells ran at (Q173); runs from before it was recorded ran one at a time
            "concurrency": concurrencies(r for r, _ in runs),
            "api_calls_per_run": {a: _per_run(qs, lambda r, a=a: (r.get("api_calls") or {}).get(a, 0))
                                  for a in apis}}


def concurrencies(records) -> list[int]:
    """The `run --concurrency` values the records ran at (Q173). Records from before it was recorded ran serially."""
    return sorted({r.get("concurrency") or 1 for r in records})


def _concurrency_note(cells: dict) -> str:
    seen = concurrencies(r for qs in cells.values() for q in qs.values() for r in q.runs)
    if seen == [1]:
        return "latency measured one cell at a time (concurrency 1)"
    note = ("latency measured at concurrency " + " and ".join(map(str, seen))
            + "; latency rises with concurrency (Athena queues queries), so compare it only between runs at the "
              "same concurrency")
    return note + (", and this run mixes them" if len(seen) > 1 else "")


def _cost_section(cells: dict, numbers: list[dict]) -> list[str]:
    rows = []
    for ((arm, model), qs), n in zip(cells.items(), numbers):
        c = n["cost"]
        p = lambda x: "n/a" if x is None else str(round(x))
        calls = ",".join(f"{a}={v:.1f}" for a, v in c["api_calls_per_run"].items()) or "-"
        rows.append([arm, model, str(n["runs"]), _usd(c["model_cost_total"]), _usd(c["aws_cost_total"]),
                     *(f"{c[f'{t}_per_run']:.0f}" for t in TOKENS),
                     f"{c['turns_per_run']:.1f}", p(c["latency_ms_p50"]), p(c["latency_ms_p95"]), calls])
    return ["Cost and latency per run (model_$ and aws_$ are totals; the rest are means per run, each question's "
            "trials averaged first; turns are the SDK's num_turns, the question plus one per tool result, not the "
            "model turns the turn cap counts, so they can exceed it; " + _concurrency_note(cells) + ")",
            *_table(["arm", "model", "runs", "model_$", "aws_$", "in_tok", "out_tok", "cache_rd", "cache_wr",
                     "turns", "p50_ms", "p95_ms", "calls_per_run"], rows)]


def _judge_models(records: list[dict]) -> list[str]:
    return sorted({r["judge"]["model"] for r in records if r["judge"]})


def _overhead_section(set_dir: Path, records: list[dict]) -> list[str]:
    judged = [r["judge"] for r in records if r["judge"]]
    lines = ["Eval overhead (not charged to any arm, and not in any $/correct)"]
    if judged:
        lines.append(f"- judge: {len(judged)} judgements ({sum(j['cached'] for j in judged)} from the cache), "
                     f"{_usd(sum(j['cost_usd'] for j in judged))}, judge model {', '.join(_judge_models(records))}")
    else:
        lines.append("- judge: no text answers were judged")
    build = _read_json(set_dir / "build_config.json") or {}
    log_path = set_dir / "build_log.jsonl"
    if log_path.exists():
        written = [e for e in read_jsonl(log_path) if e.get("status") == "included"]
        lines.append(f"- question writer: {len(written)} questions, "
                     f"{_usd(sum(e.get('writer_cost_usd') or 0 for e in written))}, "
                     f"writer model {build.get('writer_model', 'not recorded')}"
                     + (f" = {pinned}" if (pinned := (build.get("model_ids") or {}).get("writer_model"))
                        and pinned != build.get("writer_model") else ""))
    else:
        lines.append("- question writer: cost not recorded (no build_log.jsonl)")
    return lines


def _judge_validation_section(set_dir: Path, run_dir: Path) -> tuple[list[str], dict]:
    """Judge-human agreement from the set's last validation of this run's judge (#13), and a warning when the
    judge changed since the last validation or was never validated. report.json gets the same, as
    `judge_validation`."""
    s = judge_validation.status(set_dir, run_dir)
    lines = ["Judge validation against human grades"]
    if not s["run_judges"]:
        return [*lines, "- no text answers were judged in this run, so there is no judge to validate"], s
    lines.append("- this run's judge: " + ", ".join(f"{j['judge_model']} version {j['judge_version']}"
                                                   for j in s["run_judges"]))
    lines += [f"- WARNING: {w}" for w in s["warnings"]]
    v = s["validation"]
    if v is None:
        return lines, s
    smp = v["sample"]
    lines.append(f"- {'validated' if s['matches_run'] else 'last validated, with another judge'}: "
                 f"{v['judge_model']} version {v['judge_version']} (prompt and schema {v['prompt_schema_sha256']}), "
                 f"on {v['run']}, imported {v['imported_on']}. {v['graded']} of {smp['rows']} sampled answers "
                 f"graded by people; {v['stratified_graded']} of the {smp['stratified']} drawn stratified by arm "
                 f"and judge outcome{' (graded blind)' if smp.get('blind') else ''}, plus "
                 f"{v['self_contradiction']['graded']} of {v['self_contradiction']['cases']} self-contradicting "
                 "judgements.")
    rows = [[name, _pct(m["rate"]), _ci(m["ci95"]) if m["ci95"] else "n/a", str(m["n"])]
            for name, m in (("same outcome", v["outcome"]), ("same correct/not", v["correct"]),
                            ("same assertion verdicts", v["assertions"]))]
    rows.append(["Cohen's kappa (outcome)", "n/a" if v["kappa"] is None else f"{v['kappa']:.2f}", "", ""])
    lines += _table(["agreement", "rate", "ci95", "answers"], rows)
    lines += ["", *_table(["judge_outcome", "agreement", "ci95", "answers"],
                          [[o, _pct(m["rate"]), _ci(m["ci95"]) if m["ci95"] else "n/a", str(m["n"])]
                           for o, m in v["by_judge_outcome"].items()])]
    sc = v["self_contradiction"]
    lines.append("")
    lines.append("Rates weigh each (arm, judge outcome) stratum by its share of the validated run's judged "
                 f"answers; ci95 resamples answers within strata (seed {v['bootstrap']['seed']}, "
                 f"{v['bootstrap']['resamples']} resamples). Self-contradicting judgements are a census, kept "
                 f"out of these rates: people agreed with the judge on {_pct(sc['agreement'])} of them.")
    return lines, s


def _matcher_validation_section(set_dir: Path, run_dir: Path) -> tuple[list[str], dict]:
    """The result-set matcher's false negatives from the set's last check of the current matcher against a data
    owner's grades (#33), and a warning when the matcher changed since or was never checked. report.json gets
    the same, as `matcher_validation`."""
    s = matcher_validation.status(set_dir, run_dir)
    lines = ["Result-set matcher against human grades"]
    if not s["run_matcher_versions"]:
        return [*lines, "- no SQL answers were graded by result-set match in this run, so there is no matcher to "
                        "check"], s
    lines.append(f"- result-set matcher: version {s['matcher_version']} (numbers rounded to "
                 f"{grading.DECIMALS} decimals)")
    lines += [f"- WARNING: {w}" for w in s["warnings"]]
    v = s["validation"]
    if v is None:
        return lines, s
    total = v["counts"]["all"]
    lines.append(f"- {'checked' if s['matches_matcher'] else 'last checked, with another matcher version'}: "
                 f"version {v['matcher_version']}, on {v['run']}{' (a final run)' if v.get('final') else ''}, "
                 f"imported {v['imported_on']}. A data owner graded {v['graded']} of {v['sample']['rows']} sampled "
                 f"answers, drawn by arm from the {total['rejected']} SQL answers the matcher rejected with a result "
                 f"set ({total['sql_answers']} SQL answers graded, {total['correct']} correct).")

    def row(name: str, m: dict, n: int) -> list[str]:
        return [name, _pct(m["acceptable"]["rate"]), _ci(m["acceptable"]["ci95"]) if m["acceptable"]["ci95"] else "n/a",
                _pct(m["false_negative_rate"]["rate"]),
                _ci(m["false_negative_rate"]["ci95"]) if m["false_negative_rate"]["ci95"] else "n/a",
                _pct(m["accuracy_understated_by"]["rate"]),
                _ci(m["accuracy_understated_by"]["ci95"]) if m["accuracy_understated_by"]["ci95"] else "n/a", str(n)]

    lines += _table(["arm", "rejections_acceptable", "ci95", "false_negative_rate", "ci95",
                     "sql_accuracy_understated_by", "ci95", "graded"],
                    [row("all", v, v["graded"]), *(row(a, m, m["graded"]) for a, m in v["by_arm"].items())])
    if v["causes"]:
        lines.append("Causes given for acceptable answers: "
                     + ", ".join(f"{c} {n}" for c, n in v["causes"].items()) + ".")
    lines.append("")
    lines.append("rejections_acceptable is the share of the matcher's rejections the data owner accepted, each arm "
                 "weighted by its share of them. false_negative_rate is acceptable answers the matcher rejected over "
                 "all acceptable answers, taking its correct calls as right (a false correct needs the exact frozen "
                 "result); sql_accuracy_understated_by is the same false negatives over every SQL answer graded. ci95 "
                 "is a Wilson interval on the sample's effective size, so it isn't empty when no rejection was "
                 "accepted. Accuracy above isn't adjusted for these false negatives.")
    return lines, s


def _router_section(cells: dict, routers: list[tuple[str, str]], escalate_on: tuple[str, ...]) -> list[str]:
    if not routers:
        return ["Arm H (router): not simulated; pass --router CHEAP EXPENSIVE to simulate it from two arms."]
    rule = ",".join(s for s in router.ESCALATE_ON if s in escalate_on)
    rows = []
    for cheap, expensive in routers:
        h = router.name(cheap, expensive)
        for (arm, model), qs in cells.items():
            if arm == h:
                esc = stats.stratified_mean(_strata(qs, lambda q: sum(r["escalated"] for r in q.runs) / q.n))
                rows.append([h, model, cheap, expensive, str(len(qs)), _pct(esc), rule])
    kept = [s for s in router.ESCALATE_ON if s not in escalate_on]
    return [f"Arm H (router), simulated offline: the cheap arm's answer, escalated to the expensive arm when it "
            f"reports {' or '.join(s for s in router.ESCALATE_ON if s in escalate_on)}"
            + (f" (--router-escalate; a {kept[0]} is kept, not escalated)" if kept else ""),
            *_table(["router", "model", "cheap", "expensive", "questions", "escalated", "escalate_on"], rows),
            "Its rows above are graded like any arm. An escalated question pays for, and waits for, both calls. "
            "A run failure is never escalated."]


NOT_MEASURED = ("permission-aware retrieval as the caller; one governed definition shared by many agents and "
                "teams; curation from traces, so the context improves over time; lineage and provenance in "
                "answers; multi-turn follow-ups (deferred past v1); fixed and ongoing costs (setup, upkeep, curation "
                "hours), which belong to the TCO model, not to $/correct")


def _counts(values) -> str:
    return ", ".join(f"{k} {n}" for k, n in sorted(Counter(values).items()))


def _verification(qs: list[dict]) -> str:
    c = Counter(q.get("verification_status") or "not recorded" for q in qs)
    mix = ", ".join(f"{n} {k}" for k, n in sorted(c.items()))
    oracle = f", {_pct(c['oracle-verified'] / len(qs))} oracle-verified" if c["oracle-verified"] else ""
    for status in ("oracle-agreed", "oracle-tiebreak"):
        if c[status]:
            oracle += f", {_pct(c[status] / len(qs))} {status}"
    return f"{mix} ({_pct(c['owner-verified'] / len(qs))} owner-verified{oracle})"


def _oracle_review(set_dir: Path) -> dict | None:
    """Who reviewed the gold on a synthetic set (#28, Q157): the oracle agent's decisions, and how many of them a
    person then reviewed and overrode. None when no oracle decision is imported. Counted over the whole set (main,
    held out and variants), since a question either side rejected isn't in the run."""
    from context_evals import held_out as held_mod, variants as variants_mod

    qs = [*read_jsonl(set_dir / "questions.jsonl"), *held_mod.read(set_dir), *variants_mod.read(set_dir)]
    decided = [q for q in qs if (q.get("owner_review") or {}).get("oracle")]
    if not decided:
        return None
    by_person = [q for q in decided if q["owner_review"].get("by") == "owner"]
    summary = _read_json(set_dir / "oracle_summary.json") or {}
    second = _read_json(set_dir / "second_opinion_summary.json") or {}
    agreed = [q for q in qs if q.get("verification_status") == "oracle-agreed"]
    second_models = sorted({str((q["owner_review"].get("second_opinion") or {}).get("model") or "")
                            for q in agreed} - {""}) or ([second["model"]] if second.get("model") else [])
    third = _read_json(set_dir / "tiebreak_summary.json") or {}
    tied = [q for q in qs if q.get("verification_status") == "oracle-tiebreak"]
    third_models = sorted({str((q["owner_review"].get("tiebreak") or {}).get("model") or "")
                           for q in tied} - {""}) or ([third["model_id"]] if third.get("model_id") else [])
    return {"oracle": len(decided), "person": len(by_person),
            "overrides": sum(bool(q["owner_review"].get("overrode_oracle")) for q in by_person),
            "oracle_still": sum(q.get("verification_status") in ("oracle-verified", "oracle-rejected") for q in qs),
            "model": (f"{summary['model']} = {summary['model_id']}"
                      if summary.get("model_id") and summary.get("model") != summary.get("model_id")
                      else summary.get("model")), "cost_usd": summary.get("cost_usd"),
            # Q163: settled by the oracle and an independent second reviewer agreeing.
            "agreed": len(agreed), "second_models": second_models, "second_cost_usd": second.get("cost_usd"),
            # Q170: settled by a third, blind tie-breaker siding with the oracle or the second reviewer.
            "tiebreak": len(tied), "tiebreak_models": third_models, "tiebreak_cost_usd": third.get("cost_usd"),
            "tiebreak_second": sum(((q["owner_review"].get("tiebreak") or {}).get("outcome") == "second")
                                   for q in tied)}


def _oracle_line(o: dict) -> str:
    model = f", {o['model']}" if o.get("model") else ""
    cost = f", ${o['cost_usd']:.2f} model cost" if o.get("cost_usd") is not None else ""
    line = (f"gold verified by an oracle agent with the generator's answer key ({o['oracle']} questions{model}"
            f"{cost}); a person reviewed {o['person']} ({o['overrides']} overrides). A departure from data-owner "
            f"verification for the synthetic benchmark only (Q157); {o['oracle_still']} questions carry only the "
            "oracle's decision")
    if o.get("agreed"):
        models = ", ".join([*([o["model"]] if o.get("model") else []), *o.get("second_models", [])])
        second_cost = (f", ${o['second_cost_usd']:.2f} second-opinion model cost"
                       if o.get("second_cost_usd") is not None else "")
        line += (f"; {o['agreed']} golds settled by agreement of two independent reviewers ({models}{second_cost}; "
                 "Q163)")
    if o.get("tiebreak"):
        cost = (f", ${o['tiebreak_cost_usd']:.2f} tie-break model cost"
                if o.get("tiebreak_cost_usd") is not None else "")
        line += (f"; {o['tiebreak']} settled by a third, blind tie-breaker ({', '.join(o['tiebreak_models'])}"
                 f"{cost}; {o['tiebreak_second']} on the second reviewer's gold over the oracle's; Q170)")
    return line


def _writer_inputs(q: dict) -> str:
    return "+".join(q.get("writer_inputs") or ["not recorded"])


def _judge_writer(records: list[dict], build: dict) -> str:
    judges = _judge_models(records)
    writer = build.get("writer_model")
    if not judges:
        return f"no text answers were judged (writer {writer or 'not recorded'})"
    if not writer:
        return f"judge {', '.join(judges)}; writer model not recorded, so whether they share a family is unknown"
    shared = sorted({judge.family(j) for j in judges} & {judge.family(writer)})
    who = f"judge {', '.join(judges)}, writer {writer}"
    if shared:
        return (f"share a model family ({', '.join(shared)}): {who}. The judge may favor answers phrased the way "
                f"its family writes questions; the human check of the judge is what bounds this.")
    return f"different model families: {who}"


def _held_out(set_dir: Path, run_dir: Path, build: dict, config: dict, n_in_run: int) -> str:
    rec = build.get("held_out") or {}
    path = set_dir / (rec.get("file") or "held_out.jsonl")
    parts = []
    if rec.get("sha256"):
        if path.exists():
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            check = f"matches {path.name}" if actual == rec["sha256"] else \
                f"DOES NOT MATCH {path.name} (now {actual}): the held-out set changed after it was split off"
        else:
            check = f"{path.name} not found"
        parts.append(f"sha256 {rec['sha256']} ({check})")
    else:
        parts.append("hash not recorded")
    parts.append(f"{rec['n']} questions" if rec.get("n") is not None else "size not recorded")
    parts.append(f"{n_in_run} held-out questions in this run")
    if "final" in config:
        parts.append(f"final run: {'yes' if config['final'] else 'no'}")
    ledger = set_dir / "held_out_runs.jsonl"
    if ledger.exists():
        me = {str(run_dir), str(run_dir.resolve())}
        earlier = [e.get("run") for e in read_jsonl(ledger) if e.get("run") not in me]
        parts.append(f"run before: yes ({', '.join(map(str, earlier))})" if earlier else "run before: no")
    else:
        parts.append("run before: not recorded")
    return "; ".join(parts)


def _left_out(left_out: set[str], questions: dict) -> str:
    if not left_out:
        return "none of this run's questions"
    n_variants = sum(variants.is_variant(questions[i]) for i in left_out)
    return (f"{len(left_out) - n_variants} questions and {n_variants} variants in this run were rejected (or "
            f"dropped with their source) after it ran, and are left out of every table: "
            f"{', '.join(sorted(left_out)[:10])}")


def _truncation(config: dict) -> str:
    arms = config.get("arms") or {}
    recorded = {a: c for a, c in arms.items() if isinstance(c, dict) and "truncated" in c}
    if not recorded:
        return "not recorded (no arm in this run records it)"
    shown = {a: c for a, c in recorded.items() if a == "docs" or c["truncated"]}
    if not shown:
        return "no arm was truncated (arm C, docs, isn't in this run)"
    parts = []
    for a, c in shown.items():
        src = dict(c.get("source") or {})
        omitted = src.pop("omitted", None) or []
        src.pop("truncated", None)
        src.pop("token_estimate", None)  # how tokens are estimated, not a result
        bits = []
        if "documents_used" in src and "documents_total" in src:
            bits.append(f"{src.pop('documents_used')} of {src.pop('documents_total')} documents")
        if "tokens" in src and "token_cap" in src:
            bits.append(f"about {src.pop('tokens')} tokens of a {src.pop('token_cap')}-token cap")
        if "sha256" in src:
            bits.append(f"documents sha256 {src.pop('sha256')[:12]}")
        bits += [f"{k}={v}" for k, v in src.items()]
        if omitted:
            bits.append("omitted " + ", ".join(omitted))
        state = "truncated" if c["truncated"] else "not truncated"
        parts.append(f"{a}: {state}" + (f" ({'; '.join(bits)})" if bits else ""))
    return "; ".join(parts) + ". A truncated arm C saw only the documents a person picked to fit the cap."


def _aws_prices(rates) -> str:
    """The run's AWS rates in one line: a pricing run's measured rates, or the estimates' label as recorded."""
    if not (isinstance(rates, dict) and rates.get("pricing_run")):
        return str(rates)
    from context_evals.pricing import estimated_apis

    fallback = estimated_apis(rates)
    return (f"measured in pricing run {rates['pricing_run']} for {', '.join(sorted(rates.get('usd_per_call', {})))}"
            + (f"; estimated for {', '.join(fallback)}" if fallback else ""))


def _aws_context(config: dict, run_dir: Path) -> str | None:
    """Arms F and G's Agent Context, its mappings hash and its curated state's hash with the run's checks of it
    (#28). None when neither arm is in the run, so other runs' disclosures are unchanged."""
    from context_evals.context_state import read_checks

    arms = config.get("arms") or {}
    if not {"context", "agentic"} & set(arms):
        return None
    source = next((arms[a].get("source") for a in ("context", "agentic")
                   if isinstance(arms.get(a), dict) and arms[a].get("source")), None) or {}
    head = (f"Agent Context {source.get('name', 'not recorded')} "
            f"({source.get('agent_context_id', 'not recorded')}), mappings sha256 {str(source.get('mappings_sha256', 'not recorded'))[:12]}")
    state = config.get("context_state")
    if not state:
        return (f"{head}; curated state not recorded (run without --context-state), so a curation change during "
                f"the run wouldn't be caught")
    checks = read_checks(run_dir)
    changed = [c for c in checks if c.get("same") is False]
    failed = [c for c in checks if c.get("error")]
    if changed:
        seen = (f"CHANGED at {len(changed)} of {len(checks)} checks "
                f"({', '.join(sorted({c['phase'] for c in changed}))}; sections "
                f"{', '.join(sorted({s for c in changed for s in c.get('sections', [])}))}), so some cells may "
                f"have read a different Agent Context")
    elif checks:
        seen = f"checked {len(checks)} times (start and end of each `run`), unchanged"
    else:
        seen = "no checks recorded"
    if failed:
        seen += f"; {len(failed)} checks couldn't read the state ({', '.join(c['phase'] for c in failed)})"
    return f"{head}; curated state sha256 {state['state_sha256'][:12]} (recorded {state.get('recorded_at')}), {seen}"


def _snapshot(config: dict) -> str:
    snap = config.get("snapshot")
    if snap is None:
        return "not recorded (the run predates #22)"
    if snap.get("pinned"):
        extra = (f"; {snap['unpinned_questions']} questions record no snapshot and read the current data"
                 if snap.get("unpinned_questions") else "")
        return (f"pinned to {', '.join(snap.get('snapshots') or [])}: every arm's SQL, the final-SQL rerun and the "
                f"gold checks read the tables at the snapshot the gold was frozen at{extra}")
    return f"not pinned ({snap.get('reason')}): every arm read the current data"


def _drift_default(config: dict) -> bool:
    """Whether `report` leaves drifted questions out when not told: yes unless the run was pinned (#22)."""
    return not (config.get("snapshot") or {}).get("pinned")


def _drift_numbers(run_dir: Path, questions: dict, excluded: bool) -> dict | None:
    path = run_dir / snapshots.DRIFT_FILE
    if not path.exists():
        return None
    checks = read_jsonl(path)
    flagged = snapshots.drifted(path)
    return {"file": snapshots.DRIFT_FILE, "questions_checked": len({c["question_id"] for c in checks}),
            "checks": len(checks), "phases": sorted({c["phase"] for c in checks}),
            "drifted": sorted(i for i, c in flagged.items() if c["status"] == "drifted"),
            "failed": sorted(i for i, c in flagged.items() if c["status"] == "failed"),
            "by_group": dict(sorted(Counter(str((questions.get(i) or {}).get("primary_group"))
                                            for i in flagged).items())),
            "excluded": excluded}


def _drift(numbers: dict | None) -> str:
    if numbers is None:
        return "not recorded (the run predates #22, so gold wasn't re-executed)"
    flagged = numbers["drifted"] + numbers["failed"]
    head = (f"{numbers['questions_checked']} SQL golds re-executed ({numbers['checks']} checks, at the start and "
            f"end of each `run`)")
    if not flagged:
        return f"{head}; none drifted"
    what = ("left out of every table (the default for a run not pinned to a snapshot; `report --keep-drifted` "
            "keeps them)" if numbers["excluded"] else
            "flagged only: they stay in every table, graded against the frozen gold (the default for a pinned run; "
            "`report --exclude-drifted` leaves them out)")
    return (f"{head}; {len(numbers['drifted'])} returned a different result and {len(numbers['failed'])} failed to "
            f"run, so their frozen gold may no longer describe the data the agents read; by group: "
            f"{', '.join(f'{g} {n}' for g, n in numbers['by_group'].items())}; {', '.join(flagged[:10])}"
            f"{' ...' if len(flagged) > 10 else ''}. {what}")


def _disclosures(set_dir: Path, run_dir: Path, records: list[dict], questions: dict, config: dict,
                 left_out: set[str] = frozenset(), drift: dict | None = None,
                 curation: dict | None = None, contested: list[dict] = ()) -> list[str]:
    from context_evals import curation_record

    build = _read_json(set_dir / "build_config.json") or {}
    curated = curation_record.disclosure(curation, (curation or {}).get("review"), config)
    in_run = [questions[i] for i in sorted({r["question_id"] for r in records})]
    oracle = _oracle_review(set_dir)
    return ["Disclosures",
            f"- Verification status: {_verification(in_run)}",
            *([f"- Gold review: {_oracle_line(oracle)}"] if oracle else []),
            *([f"- Contested gold: {len({r['question_id'] for r in contested})} questions the reviewers couldn't "
               "settle are left out of every headline number and scored as a sensitivity range (Q171); no person "
               "reviewed the gold or checked a sample of it"] if contested else []),
            f"- Question-writer inputs: {_counts(_writer_inputs(q) for q in in_run)}. A question written with the "
            "catalog as a fallback favors arm B (ADR 0003); accuracy by input is above.",
            f"- Judge and question writer: {_judge_writer(records, build)}",
            f"- Rejected by a data owner: {_left_out(left_out, questions)}",
            f"- Held-out set: {_held_out(set_dir, run_dir, build, config, sum(bool(q.get('held_out')) for q in in_run))}",
            f"- Arm C truncation: {_truncation(config)}",
            f"- Data snapshot: {_snapshot(config)}",
            *([f"- AWS Context: {line}"] if (line := _aws_context(config, run_dir)) else []),
            *([f"- Curation: {curated}"] if curated else []),
            f"- Gold drift: {_drift(drift)}",
            f"- Run settings: agent models {_agent_models(config, records)}; trials "
            f"{config.get('trials', 'not recorded')}, {config.get('split_trials', 'not recorded')} where the arms "
            f"split; cells run at concurrency {' and '.join(map(str, concurrencies(records)))}; shared by every arm: "
            + (', '.join(f'{k}={v}' for k, v in (config.get('shared') or {}).items()) or 'not recorded'),
            f"- AWS prices: {_aws_prices(config.get('aws_rates'))}",
            f"- Not measured: {NOT_MEASURED}"]


def model_ids(config: dict, records: list[dict]) -> dict[str, dict]:
    """Each agent model as requested, the pinned ID it ran on, and the models the SDK reported its cells used
    (#28). A run from before pinning recorded no IDs (None)."""
    ids = config.get("agent_model_ids") or {}
    ran = config.get("arms") or {}
    records = [r for r in records if r.get("arm") in ran]  # the cells that ran, not the simulated router arms
    out = {}
    for m in config.get("agent_models") or []:
        seen = sorted({o for r in records if r.get("model") == m for o in r.get("models_observed") or []})
        usage: dict[str, dict] = {}
        for r in records:
            if r.get("model") == m:
                models_mod.add_usage(usage, r.get("models_usage"))
        out[m] = {"model_id": ids.get(m), "observed": seen,
                  "mismatched_cells": sum(bool(r.get("model_mismatch")) for r in records if r.get("model") == m)}
        if usage:  # absent for runs recorded before per-model usage
            # each observed model's share of the cells' model cost: the runtime's background model shows here
            # (#28), not as a mismatch
            out[m]["cost_share"] = {o: u["share"] for o, u in usage.items()}
    return out


def _agent_models(config: dict, records: list[dict]) -> str:
    """The disclosure's agent models: each name, its pinned ID, and what the SDK reported (#28)."""
    parts = []
    for m, v in model_ids(config, records).items():
        if v["model_id"] is None:
            parts.append(f"{m} (model ID not recorded: the run predates pinning)")
            continue
        shares = v.get("cost_share") or {}
        seen = (f"observed {', '.join(o + (f' {shares[o]:.0%} of cost' if o in shares else '') for o in v['observed'])}"
                if v["observed"] else "observed model not recorded")
        bad = (f"; {v['mismatched_cells']} cells ran on a model other than the pinned one"
               if v["mismatched_cells"] else "")
        parts.append(f"{m} = {v['model_id']} ({seen}{bad})")
    return ", ".join(parts) or "not recorded"


def _numbers(cells: dict, questions: dict, k: int, weights: dict | None, boot: Bootstrap) -> tuple[list[dict], dict]:
    """Every number the text report prints per (arm, model) cell, in the cells' order, and the primary-group
    breakdown keyed (group, arm, model). report.json is these numbers."""
    groups = _by_numbers(cells, _group_key(questions), boot)
    out = []
    for (arm, model), qs in cells.items():
        runs = [r for q in qs.values() for r in q.runs]
        out.append({"arm": arm, "model": model, "questions": len(qs), "runs": len(runs),
                    "correct": sum(r["outcome"] == "correct" for r in runs),
                    "unweighted": _summary_numbers(qs, k, None, boot),
                    "traffic_weighted": None if weights is None else _summary_numbers(qs, k, weights, boot),
                    "groups": {g: n for (g, a, m), n in groups.items() if (a, m) == (arm, model)},
                    "cost": _cost_numbers(qs)})
    return out, groups


def _summaries(title: str, weighted_title: str, cells: dict, numbers: list[dict], k: int, weights: dict | None,
               set_dir: Path) -> list[str]:
    header = ["arm", "model", "questions", "runs", "correct", "accuracy", "acc_ci95", f"pass^{k}",
              f"pass^{k}_ci95", "$/question", "$/correct", *RATE_COLUMNS.values()]
    lines = [f"{title}: every question counts once", *_table(header, _summary_rows(cells, numbers, "unweighted")),
             ""]
    if weights is None:
        lines.append(f"{weighted_title}: not available (some questions carry no traffic_weight)")
    else:
        lines += [f"{weighted_title}: each primary group at its share of real demand, renormalized over "
                  f"the groups in the set ({_coverage(set_dir, weights)})",
                  *_table(header, _summary_rows(cells, numbers, "traffic_weighted"))]
    return lines


def _robustness_section(set_dir: Path, cells: dict, variant_records: list[dict], questions: dict, config: dict,
                        boot: Bootstrap) -> tuple[list[str], dict]:
    """Robustness (#24): each variant's accuracy next to its source question's, per arm and model, as text
    lines and as report.json's `robustness` (the same numbers). The variants' runs are in no other table;
    `cells` are the main-set cells, where the sources' accuracy comes from."""
    title = "Robustness: paraphrase and typo variants of main-set questions, kept out of every number above"
    gen = (_read_json(set_dir / "build_config.json") or {}).get("variants")
    made = (f"Variant generation (eval overhead, not charged to any arm): {gen.get('sources')} of "
            f"{gen.get('eligible')} eligible questions got variants (fraction {gen.get('fraction')}, seed "
            f"{gen.get('seed')}); paraphrases {_usd(gen.get('paraphrase_cost_usd'))}, their round trips "
            f"{_usd(gen.get('round_trip_cost_usd'))}, paraphrase model {gen.get('paraphrase_model')}"
            if gen else "Variant generation: not recorded in build_config.json")
    data: dict = {"generation": gen, "pairs": [], "variants": {}}
    if not variant_records:
        return [f"{title}: no variants in this run (build-set --variant-fraction writes them)", made], data
    vcells, _ = _ordered_cells(variant_records, questions, config)
    summary, detail = [], {}
    for (arm, model), vqs in vcells.items():
        sources = cells.get((arm, model), {})
        for kind in variants.KINDS:
            pairs = [(sources[questions[i]["variant_of"]], v) for i, v in vqs.items()
                     if questions[i]["variant_kind"] == kind and questions[i]["variant_of"] in sources]
            if not pairs:
                continue
            diffs = [_accuracy(v) - _accuracy(s) for s, v in pairs]
            together = {"all": diffs}
            data["pairs"].append({
                "arm": arm, "model": model, "kind": kind, "pairs": len(pairs),
                "source_accuracy": sum(_accuracy(s) for s, _ in pairs) / len(pairs),
                "variant_accuracy": sum(_accuracy(v) for _, v in pairs) / len(pairs),
                "delta_accuracy": stats.stratified_mean(together), "delta_ci95": boot.interval(together, None),
                "worse": sum(d < 0 for d in diffs), "better": sum(d > 0 for d in diffs),
                "tied": sum(d == 0 for d in diffs)})
            summary.append([arm, model, kind, str(len(pairs)),
                            _pct(sum(_accuracy(s) for s, _ in pairs) / len(pairs)),
                            _pct(sum(_accuracy(v) for _, v in pairs) / len(pairs)),
                            _pp(stats.stratified_mean(together)), boot.ci(together, None),
                            str(sum(d < 0 for d in diffs)), str(sum(d > 0 for d in diffs)),
                            str(sum(d == 0 for d in diffs))])
        for i, v in vqs.items():
            src = sources.get(questions[i]["variant_of"])
            detail.setdefault(i, {})[(arm, model)] = \
                f"{'n/a' if src is None else round(100 * _accuracy(src))}→{round(100 * _accuracy(v))}"
            entry = data["variants"].setdefault(i, {
                "kind": questions[i]["variant_kind"], "source": questions[i]["variant_of"],
                "status": questions[i].get("verification_status"), "cells": {}})
            entry["cells"][f"{arm}:{model}"] = {"source_accuracy": None if src is None else _accuracy(src),
                                                "variant_accuracy": _accuracy(v)}
    columns = list(vcells)
    rows = [[i, questions[i]["variant_kind"], questions[i]["variant_of"],
             questions[i].get("verification_status") or "not recorded",
             *(detail[i].get(am, "-") for am in columns)]
            for i in sorted(detail, key=lambda i: (questions[i]["variant_of"], questions[i]["variant_kind"]))]
    return [f"{title}. Each variant shares its source's gold.",
            *_table(["arm", "model", "kind", "pairs", "source_acc", "variant_acc", "Δacc", "Δacc_ci95", "worse",
                     "better", "tied"], summary),
            "pairs: variants whose source ran in the same arm and model. source_acc is the sources' accuracy in "
            "the main run, variant_acc the",
            "variants'; Δacc is variant minus source in percentage points, every pair counting once, unweighted; "
            "its interval resamples",
            "pairs. worse/better/tied count pairs by per-question accuracy.",
            "",
            "Each variant next to its source: source accuracy → variant accuracy (%), per arm:model",
            *_table(["variant", "kind", "source", "status", *(f"{a}:{m}" for a, m in columns)], rows),
            made], data


# --- contested questions: a sensitivity range (#28, Q171) ------------------------------------------------------

def contested_ids(questions: dict) -> set[str]:
    """Questions whose gold the synthetic benchmark's reviewers couldn't settle (status `contested`), and the
    variants of any such question."""
    out = {i for i, q in questions.items() if q.get("verification_status") == held_out.CONTESTED}
    return out | {i for i, q in questions.items() if variants.is_variant(q) and q.get("variant_of") in out}


def _run_bounds(c: dict, q: dict, r: dict) -> tuple[float, float]:
    """(worst, best) correctness of one run against one candidate gold, by the normal grader on the candidate's
    stored frozen result; nothing is run again. The candidate that is the question's own gold keeps the run's
    recorded outcome (a text gold's is the judge's). A text candidate no judge has seen bounds an answered run
    at (0, 1)."""
    if c.get("current"):
        v = float(r["outcome"] == "correct")
        return v, v
    expected = c.get("expected_behavior")
    gold = c.get("gold") or {}
    if expected != "answer" or gold.get("kind") == "sql":
        v = float(grading.outcome({"id": q["id"], "expected_behavior": expected, "gold": gold}, r)[0] == "correct")
        return v, v
    return (0.0, 1.0) if r.get("answer_status") == "answered" else (0.0, 0.0)


def _candidate_accuracy(q: dict, runs: list[dict]) -> list[tuple[float, float]]:
    """Per candidate gold, the question's (worst, best) accuracy over its runs. No candidate: (0, 1)."""
    cands = (q.get("owner_review") or {}).get("candidates") or []
    if not cands:
        return [(0.0, 1.0)]
    out = []
    for c in cands:
        b = [_run_bounds(c, q, r) for r in runs]
        out.append((sum(x for x, _ in b) / len(b), sum(y for _, y in b) / len(b)))
    return out


def _sensitivity(cells: dict, records: list[dict], questions: dict, order: list[str], title: str
                 ) -> tuple[list[str], dict]:
    """Every (arm, model)'s accuracy and cost per correct answer over the headline questions plus the contested
    ones, each contested question scored worst-case and best-case over its candidate golds; and, for every pair
    of arms within a model, the range of their accuracy difference when both are graded against the same
    candidate, so whether the ranking holds."""
    ccells = _cells(records, questions) if records else {}
    data: dict = {"contested_questions": len({r["question_id"] for r in records}), "cells": [], "pairs": [],
                  "by_primary_group": {}, "ranking_holds": {}}
    if not records:
        return [], data
    total = Counter(str(questions[i].get("primary_group")) for qs in cells.values() for i in qs)
    contested_groups = Counter(str(questions[i].get("primary_group")) for i in {r["question_id"] for r in records})
    groups = sorted(set(total) | set(contested_groups))
    data["by_primary_group"] = {g: {"contested": contested_groups.get(g, 0),
                                    "headline": len({i for qs in cells.values() for i in qs
                                                     if str(questions[i].get("primary_group")) == g})}
                                for g in groups}
    bounds = {am: {i: _candidate_accuracy(questions[i], q.runs) for i, q in qs.items()} for am, qs in ccells.items()}
    rows = []
    for am in sorted(set(cells) | set(ccells), key=lambda am: (order.index(am[0]) if am[0] in order else 99, am[1])):
        head, cont = cells.get(am, {}), ccells.get(am, {})
        n = len(head) + len(cont)
        base = sum(_accuracy(q) for q in head.values())
        lo = (base + sum(min(x for x, _ in bounds[am][i]) for i in cont)) / n
        hi = (base + sum(max(y for _, y in bounds[am][i]) for i in cont)) / n
        cost = (sum(q.cost for q in head.values()) + sum(q.cost for q in cont.values())) / n
        acc = base / len(head) if head else None
        entry = {"arm": am[0], "model": am[1], "headline_questions": len(head), "contested_questions": len(cont),
                 "headline_accuracy": acc, "accuracy_range": [lo, hi], "cost_per_question": cost,
                 "cost_per_correct_range": [cost / hi if hi else None, cost / lo if lo else None]}
        data["cells"].append(entry)
        rows.append([am[0], am[1], str(len(head)), str(len(cont)), _pct(acc), f"{_pct(lo)} to {_pct(hi)}",
                     _usd(cost), f"{_usd(entry['cost_per_correct_range'][0])} to "
                                 f"{_usd(entry['cost_per_correct_range'][1])}"])
    pair_rows = []
    for model in sorted({m for _, m in [*cells, *ccells]}):
        present = [a for a in order if (a, model) in cells]
        flips = []
        for j, arm in enumerate(present):
            for vs in present[:j]:
                a, b = cells[(arm, model)], cells[(vs, model)]
                shared = sorted(set(a) & set(b))
                ca, cb = ccells.get((arm, model), {}), ccells.get((vs, model), {})
                cshared = sorted(set(ca) & set(cb))
                d = sum(_accuracy(a[i]) - _accuracy(b[i]) for i in shared)
                low = high = d
                for i in cshared:  # the same candidate gold for both arms: the true gold is one of them
                    pairs = list(zip(bounds[(arm, model)][i], bounds[(vs, model)][i]))
                    low += min(x[0] - y[1] for x, y in pairs)
                    high += max(x[1] - y[0] for x, y in pairs)
                n = len(shared) + len(cshared)
                delta = d / len(shared) if shared else 0.0
                lo, hi = (low / n, high / n) if n else (0.0, 0.0)
                holds = (lo > 0) if delta > 0 else (hi < 0) if delta < 0 else None
                floor = vs == "floor" or arm == "floor"
                data["pairs"].append({"model": model, "arm": arm, "vs": vs, "headline_questions": len(shared),
                                      "contested_questions": len(cshared), "headline_delta": delta,
                                      "delta_range": [lo, hi], "holds": holds, "vs_floor": floor})
                if holds is False:
                    flips.append(f"{arm} vs {vs}")
                pair_rows.append([model, arm, vs, str(len(shared)), str(len(cshared)), _pp(delta),
                                  f"{_pp(lo)} to {_pp(hi)}",
                                  "tied" if holds is None else "yes" if holds else "NO"])
        ranked = sorted(present, key=lambda a: -sum(_accuracy(q) for q in cells[(a, model)].values())
                        / len(cells[(a, model)]))
        data["ranking_holds"][model] = {"ranking": ranked, "holds": not flips, "can_flip": flips}
    by_group = ", ".join(f"{g} {v['contested']} of {v['contested'] + v['headline']}"
                         for g, v in data["by_primary_group"].items() if v["contested"])
    verdicts = [f"{m}: the ranking {' > '.join(v['ranking'])} "
                + ("holds across the range" if v["holds"] else f"can change ({', '.join(v['can_flip'])} can flip)")
                for m, v in data["ranking_holds"].items()]
    floor_pairs = [p for p in data["pairs"] if p["vs_floor"]]
    def against_floor(p: dict) -> str:
        arm, ahead = (p["arm"], p["headline_delta"] > 0) if p["vs"] == "floor" else (p["vs"], p["headline_delta"] < 0)
        if p["holds"] is None:
            return f"{p['model']} {arm} ties floor in the headline"
        if not p["holds"]:
            return f"{p['model']} {arm} can change sides against floor"
        return f"{p['model']} {arm} stays {'ahead of' if ahead else 'behind'} floor"

    floor_line = ("Each arm against floor: " + "; ".join(against_floor(p) for p in floor_pairs)
                  if floor_pairs else None)
    lines = [f"{title}: {data['contested_questions']} contested questions, whose gold the reviewers couldn't "
             "settle (Q171), are left out of every number above. Here each is scored against each of its",
             "candidate golds (the normal matcher on the stored frozen results; no re-run), worst case and best "
             "case for each arm, unweighted.",
             f"Contested by primary group (contested of headline + contested): {by_group}",
             *_table(["arm", "model", "headline_q", "contested_q", "headline_acc", "accuracy_range", "$/question",
                      "$/correct_range"], rows),
             "",
             "Each pair of arms within a model, graded against the same candidate gold per contested question: "
             "Δacc is arm minus vs",
             *_table(["model", "arm", "vs", "headline_q", "contested_q", "headline_Δacc", "Δacc_range", "holds"],
                     pair_rows),
             *verdicts, *([floor_line] if floor_line else [])]
    return lines, data


def _ordered_cells(records: list[dict], questions: dict, config: dict) -> tuple[dict, list[str]]:
    cells = _cells(records, questions)
    order = _arm_order(cells, config)
    return {am: cells[am] for am in sorted(cells, key=lambda am: (order.index(am[0]), am[1]))}, order


INTRO = """Accuracy counts only 'correct'. Each question's trials are averaged first, then questions, so a
question with 5 trials weighs the same as one with 3. accuracy is pass@1; pass^k is the share of
questions answered correctly on all k of k trials (estimated as C(correct, k) / C(trials, k)).
$/question is the mean cost of one question (model + AWS), and $/correct = $/question / accuracy, so it
includes the cost of failed runs. The other outcomes are rates, and none is correct: partial: part of the
answer is right; wrong_abst: abstained the wrong way; conf_err: confident errors; run_fail: runs that
errored or timed out without an answer status (not counted as confident errors)."""


def report(set_dir: Path, run_dir: Path, backends: Backends, *, seed: int = 0,
           resamples: int = stats.RESAMPLES, routers: list[tuple[str, str]] = (),
           escalate_on: tuple[str, ...] = router.ESCALATE_ON, exclude_drifted: bool | None = None,
           curation: Path | None = None, hours: Path | None = None) -> str:
    """`exclude_drifted` leaves the questions whose gold drifted during the run (#22) out of every table;
    otherwise they're only flagged in the disclosures. None (the default) excludes them from a run that wasn't
    pinned to a snapshot and keeps them in a pinned one: unpinned, a drifted gold grades every arm against data
    none of them read; pinned, drift is rare and points to a broken pin an owner should look at.

    `curation` is the curation directory (curation_record), disclosed when arm F or G ran and written to
    report.json for `economics`; `hours`, the curation-hours log, gives its human review hours (#28)."""
    from context_evals import curation_record
    from context_evals.economics import load_hours

    boot = Bootstrap(seed, resamples)
    questions, graded, config, left_out = _load(set_dir, run_dir)
    curated = None
    if curation is not None:
        curated = {**curation_record.load(curation, config.get("aws_rates")),
                   "review": curation_record.review_hours(load_hours(hours) if hours else None)}
    if exclude_drifted is None:
        exclude_drifted = _drift_default(config)
    drift = _drift_numbers(run_dir, questions, exclude_drifted)
    if exclude_drifted and drift:
        flagged = set(drift["drifted"]) | set(drift["failed"])
        graded = [r for r in graded if r["question_id"] not in flagged]
    # Contested questions (Q171) are out of every headline number, main and held out, and the routers; the
    # sensitivity section scores them against each candidate gold.
    contested = contested_ids(questions)
    all_graded = graded
    contested_records = [r for r in graded if r["question_id"] in contested
                         and not variants.is_variant(questions[r["question_id"]])]
    graded = [r for r in graded if r["question_id"] not in contested]
    records = graded + [r for cheap, expensive in routers for r in router.simulate(graded, cheap, expensive, escalate_on)]
    # Robustness variants never enter the main tables, tests or intervals; they get their own section (#24).
    variant_records = [r for r in records if variants.is_variant(questions[r["question_id"]])]
    records = [r for r in records if not variants.is_variant(questions[r["question_id"]])]
    held =[r for r in records if questions[r["question_id"]].get("held_out")]
    main = [r for r in records if not questions[r["question_id"]].get("held_out")]
    title = "Unweighted"
    if not main:  # a run of the held-out set alone
        main, held, title = held, [], "Unweighted (held-out set)"

    cells, order = _ordered_cells(main, questions, config)
    k = config.get("trials") or min(_pass_k(qs) for qs in cells.values())
    weights = _traffic_weights([questions[i] for i in sorted({r["question_id"] for r in main})])
    numbers, groups = _numbers(cells, questions, k, weights, boot)
    lines = [f"Eval set: {set_dir}", f"Run: {run_dir}", "", INTRO,
             f"Intervals (ci95) are 95% percentile bootstrap intervals: {boot.resamples} resamples of questions "
             f"(not runs) within primary groups, seed {boot.seed}."]
    sizes = Counter(str(questions[i].get("primary_group")) for i in {r["question_id"] for r in main})
    small = sorted(g for g, n in sizes.items() if n < 5)
    if small:
        lines.append("They understate the uncertainty of primary groups with fewer than 5 questions: "
                     + ", ".join(f"{g} ({sizes[g]})" for g in small) + ".")
    lines.append("")
    lines += _summaries(title, "Traffic-weighted", cells, numbers, k, weights, set_dir)
    lines += ["", *_group_section(groups, weights)]
    lines += ["", *_calibration_section(cells, questions)]
    lines += ["", *_cost_section(cells, numbers)]
    paired = _paired_rows(cells, order, weights, boot)
    if paired:
        lines += ["", "Paired tests within each model, on the questions both arms ran: Δacc is arm minus vs in "
                  "percentage points",
                  *_table(["model", "arm", "vs", "questions", "Δacc", "Δacc_ci95", "Δacc_weighted",
                           "Δacc_weighted_ci95", "better", "worse", "tied", "sign_p", "holm_p"], paired),
                  "better/worse/tied count questions by their per-question accuracy. sign_p is an exact two-sided "
                  "sign test",
                  "over the questions that differ (unweighted); holm_p adjusts it for every pair in the model "
                  "(Holm)."]
    sens_main = [r for r in contested_records if bool(questions[r["question_id"]].get("held_out")) ==
                 (title == "Unweighted (held-out set)")]
    sens_lines, sens_data = _sensitivity(cells, sens_main, questions, order, "Sensitivity to contested gold")
    lines += ["", *sens_lines] if sens_lines else []
    lines += ["", *_router_section(cells, list(routers), tuple(escalate_on))]
    lines += ["", "Accuracy by question-writer input (ADR 0003)",
              *_table(["inputs", *BY_HEADER], [[key, *r] for key, r in _by(
                  _by_numbers(cells, lambda i: _writer_inputs(questions[i]), boot))])]
    lines += ["", "Accuracy by verification status",
              *_table(["status", *BY_HEADER], [[key, *r] for key, r in _by(_by_numbers(
                  cells, lambda i: questions[i].get("verification_status") or "not recorded", boot))])]
    data = {"format": REPORT_JSON_FORMAT, "eval_set": str(set_dir), "run": str(run_dir),
            "aws_rates": config.get("aws_rates"), "agent_models": config.get("agent_models"),
            "agent_model_ids": model_ids(config, records), "pass_k": k,
            "bootstrap": {"resamples": boot.resamples, "seed": boot.seed, "level": stats.LEVEL},
            "router": {"escalate_on": [s for s in router.ESCALATE_ON if s in escalate_on],
                       "routers": [{"arm": router.name(c, e), "cheap": c, "expensive": e} for c, e in routers]},
            "main": {"title": title, "traffic": _traffic_numbers(set_dir, weights),
                     "small_groups": {g: sizes[g] for g in small}, "cells": numbers},
            "held_out": None, "sensitivity": {"main": sens_data, "held_out": None,
                                              "excluded_contested": sorted({r["question_id"] for r in
                                                                            contested_records})}}
    if held:
        held_cells, _ = _ordered_cells(held, questions, config)
        held_weights = _traffic_weights([questions[i] for i in sorted({r["question_id"] for r in held})])
        held_numbers, _ = _numbers(held_cells, questions, k, held_weights, boot)
        lines += ["", *_summaries("Held-out set results", "Held-out set results, traffic-weighted", held_cells,
                                  held_numbers, k, held_weights, set_dir)]
        data["held_out"] = {"title": "Held-out set results", "traffic": _traffic_numbers(set_dir, held_weights),
                            "cells": held_numbers}
        held_sens = [r for r in contested_records if questions[r["question_id"]].get("held_out")]
        held_lines, data["sensitivity"]["held_out"] = _sensitivity(
            held_cells, held_sens, questions, _arm_order(held_cells, config), "Held-out set sensitivity to contested gold")
        lines += ["", *held_lines] if held_lines else []
    robustness_lines, data["robustness"] = _robustness_section(set_dir, cells, variant_records, questions, config,
                                                               boot)
    lines += ["", *robustness_lines]
    judge_lines, data["judge_validation"] = _judge_validation_section(set_dir, run_dir)
    lines += ["", *judge_lines]
    matcher_lines, data["matcher_validation"] = _matcher_validation_section(set_dir, run_dir)
    lines += ["", *matcher_lines]
    lines += ["", *_overhead_section(set_dir, all_graded)]
    lines += ["", *_disclosures(set_dir, run_dir, records, questions, config, left_out, drift, curated,
                                contested_records)]
    data["gold_drift"] = {"snapshot": config.get("snapshot"), **(drift or {"recorded": False})}
    data["curation"] = curated
    data["oracle_review"] = _oracle_review(set_dir)
    text = "\n".join(lines)
    (run_dir / "report.txt").write_text(text + "\n")
    (run_dir / "report.json").write_text(json.dumps(data, indent=1) + "\n")
    return text


