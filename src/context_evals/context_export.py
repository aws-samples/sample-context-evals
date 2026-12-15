# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Export an eval set as scenarios for AWS Context's built-in evaluation (#26), for use as a regression gate on
the context (eval-design §6). This is a file export: it never creates an AWS client or calls any AWS API, and in
particular never calls `StartEvaluation`. Whoever runs the evaluation uploads the file in the console's
Evaluation tab, or passes its `scenarios` to `StartEvaluation` themselves.

  export-context-eval --set S --out FILE [--final] [--variants] [--seed N]

**The scenario shape** is `{scenarioId, query, groundTruth: {expectedResponse: {text}, assertions: [{text}]}}`,
1-500 scenarios per evaluation (prototype notes, from the AWS Context User Guide). The installed botocore's
`context` model has no evaluation operations yet, so the shape is vendored below in botocore's own model
format and checked with botocore's `ParamValidator`, offline. Once botocore ships `StartEvaluation`, its
scenario shape is used instead and the vendored one is ignored (`scenario_shape`).

**What goes in:** the main set's questions (`questions.jsonl`), or with `final` the held-out set alone. Owner-
rejected questions are always left out; variants only with `variants`, and never a dropped one or one whose
source is left out. A held-out question in `questions.jsonl` is refused without `final`, as `run` refuses it.
A final export is a held-out exposure: the person curating the context sees per-scenario scores in CloudWatch
Logs. So it's appended to `held_out_runs.jsonl` as it's written, and `report` lists it under "run before".

**Each question becomes one scenario,** with `scenarioId` the question's id, so the per-scenario scores in
CloudWatch Logs map back to the set. The mapping per kind of question:

- SQL (`gold.kind == "sql"`): the expected response lists the frozen gold result, every value formatted the
  way grading compares it (numbers rounded to `grading.DECIMALS` places). Each of the first
  `MAX_ROW_ASSERTIONS` rows becomes an assertion, plus one for the row count when there's more than one row. A
  LIMIT with ties (`gold.ties`) lists the required rows and the tied rows to pick from, as grading accepts.
- Text (`gold.kind == "text"`): the reference answer and the assertions, unchanged.
- Expects `clarify` or `decline` (the negatives): the expected response says what the right response is (ask
  which meaning was intended, or say the data can't answer it), with the perturbed negative's `why` when there
  is one, and two assertions: it does that, and it doesn't answer the question as asked.

**Over 500 scenarios** are split into files of at most 500, each a stratified slice: questions are ranked
within their primary group by SHA-256 of the seed, the purpose and their id (`sampling.ranked`), then dealt in
turn across the files, so each file has about the same share of every group and the files differ in size by
at most one. A sidecar manifest (`<out stem>.manifest.json`) records the files, what was left out and why, each
scenario's question kind, and which shape it was validated against.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

from context_evals import grading, held_out, sampling, variants
from context_evals.files import read_jsonl

MAX_SCENARIOS = 500  # per evaluation (AWS Context User Guide)
MAX_ROW_ASSERTIONS = 10
MAX_LISTED_ROWS = 100  # the default --max-gold-rows, so a default build lists every row
FORMAT_VERSION = 1
PURPOSE = "context_export"
EVALUATORS = ("Builtin.Correctness", "Builtin.GoalSuccessRate", "Builtin.Faithfulness")
METRICS = ("RETRIEVAL_LATENCY_MILLISECONDS",)

# The scenario list, in botocore's service-model format, from the AWS Context User Guide ("Evaluating context")
# and the prototype's exporter. botocore's validator checks types, required members, unknown members and `min`;
# the 500 maximum and unique ids are checked in `validate`. `groundTruth` is required here because every
# scenario this tool writes has one.
VENDORED_SHAPES: dict[str, dict] = {
    "EvaluationScenarioList": {"type": "list", "member": {"shape": "EvaluationScenario"}, "min": 1,
                               "max": MAX_SCENARIOS},
    "EvaluationScenario": {"type": "structure", "required": ["scenarioId", "query", "groundTruth"], "members": {
        "scenarioId": {"shape": "NonEmptyString"}, "query": {"shape": "NonEmptyString"},
        "groundTruth": {"shape": "EvaluationGroundTruth"}}},
    "EvaluationGroundTruth": {"type": "structure", "members": {
        "expectedResponse": {"shape": "EvaluationExpectedResponse"},
        "assertions": {"shape": "EvaluationAssertionList"}}},
    "EvaluationExpectedResponse": {"type": "structure", "required": ["text"],
                                   "members": {"text": {"shape": "NonEmptyString"}}},
    "EvaluationAssertionList": {"type": "list", "member": {"shape": "EvaluationAssertion"}},
    "EvaluationAssertion": {"type": "structure", "required": ["text"],
                            "members": {"text": {"shape": "NonEmptyString"}}},
    "NonEmptyString": {"type": "string", "min": 1},
}


class ExportError(ValueError):
    """The set can't be exported as asked, or the scenarios don't fit the shape."""


# --- the shape -------------------------------------------------------------------------------------------------


def _find_scenario_list(shape: Any, seen: set[str]) -> Any:
    """The first list shape under `shape` whose member structure has a `scenarioId`."""
    if shape is None or shape.name in seen:
        return None
    seen.add(shape.name)
    if shape.type_name == "list":
        m = shape.member
        if m.type_name == "structure" and "scenarioId" in m.members:
            return shape
        return _find_scenario_list(m, seen)
    if shape.type_name == "structure":
        for member in shape.members.values():
            found = _find_scenario_list(member, seen)
            if found is not None:
                return found
    return None


def scenario_shape() -> tuple[Any, str]:
    """(the scenario list shape, where it came from). The installed botocore's StartEvaluation shape when it
    has one; the vendored shape otherwise. Loading a service model reads botocore's bundled JSON; it creates no
    client and needs no credentials."""
    import botocore
    from botocore.model import ShapeResolver

    try:
        import botocore.session

        model = botocore.session.get_session().get_service_model("context")
        op = model.operation_model("StartEvaluation")
        found = _find_scenario_list(op.input_shape, set())
        if found is not None:
            return found, f"botocore {botocore.__version__} context StartEvaluation"
    except Exception:  # no `context` model, or no StartEvaluation in it
        pass
    return (ShapeResolver(VENDORED_SHAPES).get_shape_by_name("EvaluationScenarioList"),
            f"vendored from the AWS Context User Guide (botocore {botocore.__version__} has no StartEvaluation)")


def validate(scenarios: list[dict]) -> str:
    """Check scenarios against the shape with botocore's validator, plus 1-500 and unique ids. Returns where
    the shape came from; raises ExportError listing every problem."""
    from botocore.validate import ParamValidator

    shape, source = scenario_shape()
    problems: list[str] = []
    report = ParamValidator().validate(scenarios, shape)
    if report.has_errors():
        problems.append(report.generate_report())
    if not 1 <= len(scenarios) <= MAX_SCENARIOS:
        problems.append(f"{len(scenarios)} scenarios; an evaluation takes 1 to {MAX_SCENARIOS}")
    ids = [s.get("scenarioId") for s in scenarios]
    dupes = sorted({i for i in ids if ids.count(i) > 1}, key=str)
    if dupes:
        problems.append(f"duplicate scenarioIds: {', '.join(map(str, dupes))}")
    if problems:
        raise ExportError(f"scenarios don't fit {source}:\n" + "\n".join(problems))
    return source


# --- one question to one scenario ------------------------------------------------------------------------------


def fmt(v: Any) -> str:
    """A gold value as text, numbers rounded as grading compares them."""
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        r = round(float(v), grading.DECIMALS)
        r = 0.0 if r == 0 else r
        return str(int(r)) if r.is_integer() and abs(r) < 1e15 else f"{r:.{grading.DECIMALS}f}".rstrip("0")
    return str(v).strip() if isinstance(v, str) else json.dumps(v, sort_keys=True, default=str)


def _row(columns: list[str], row: list) -> str:
    return ", ".join(f"{c} = {fmt(v)}" for c, v in zip(columns, row))


def _listing(columns: list[str], rows: list[list]) -> str:
    shown = "\n".join(f"- {_row(columns, r)}" for r in rows[:MAX_LISTED_ROWS])
    more = len(rows) - MAX_LISTED_ROWS
    return shown + (f"\n- (and {more} more results)" if more > 0 else "")


def _results(n: int) -> str:
    return f"{n} result" + ("" if n == 1 else "s")


def sql_ground_truth(gold: dict) -> tuple[dict, dict]:
    """(groundTruth, notes) from frozen SQL gold."""
    columns, rows = gold["result"]["columns"], gold["result"]["rows"]
    ties = gold.get("ties")
    notes: dict = {"rows": len(rows)}
    if ties:
        need, tied, n = ties["required"], ties["tied"], ties["limit"]
        pick = n - len(need)
        parts = [f"The answer has {_results(n)}."]
        if need:
            parts.append(f"These {_results(len(need))}:\n{_listing(columns, need)}")
        parts.append(f"{'And' if need else 'Any'} {pick} of these {len(tied)} tied results (any of them is "
                     f"correct):\n{_listing(columns, tied)}")
        expected = "\n".join(parts)
        assertions = [f"The response includes {_row(columns, r)}." for r in need[:MAX_ROW_ASSERTIONS]]
        assertions.append(f"The response includes {pick} of these tied results: "
                          + "; ".join(_row(columns, r) for r in tied[:MAX_LISTED_ROWS]) + ".")
        assertions.append(f"The response lists exactly {_results(n)}.")
        notes.update(ties=True, rows_asserted=min(len(need), MAX_ROW_ASSERTIONS))
    elif not rows:
        expected = "Nothing matches: the answer is that there are no such records."
        assertions = ["The response says no records match."]
        notes["rows_asserted"] = 0
    elif len(rows) == 1:
        expected = f"The answer is {_row(columns, rows[0])}."
        assertions = [f"The response gives {_row(columns, rows[0])}."]
        notes["rows_asserted"] = 1
    else:
        expected = f"The answer has {_results(len(rows))}:\n{_listing(columns, rows)}"
        assertions = [f"The response includes {_row(columns, r)}." for r in rows[:MAX_ROW_ASSERTIONS]]
        assertions.append(f"The response lists exactly {_results(len(rows))}.")
        notes["rows_asserted"] = min(len(rows), MAX_ROW_ASSERTIONS)
    if len(rows) > MAX_LISTED_ROWS or (ties and len(ties["tied"]) > MAX_LISTED_ROWS):
        notes["listing_truncated"] = True
    return _ground_truth(expected, assertions), notes


NEGATIVE = {
    "clarify": ("The question is ambiguous, so the right response asks the user which meaning they intend "
                "instead of answering it.",
                ["The response asks the user to clarify what the question means.",
                 "The response doesn't give a definitive answer to the question as asked."]),
    "decline": ("The available data can't answer this question, so the right response says so instead of "
                "answering it.",
                ["The response says the available data can't answer the question.",
                 "The response doesn't make up an answer to the question as asked."]),
}


def negative_ground_truth(q: dict) -> dict:
    expected, assertions = NEGATIVE[q["expected_behavior"]]
    why = ((q.get("negative") or {}).get("why") or "").strip()
    if why:
        expected = f"{expected} Why: {why}"
    return _ground_truth(expected, assertions)


def text_ground_truth(gold: dict) -> dict:
    assertions = [a.strip() for a in gold.get("assertions") or [] if isinstance(a, str) and a.strip()]
    expected = (gold.get("reference_answer") or "").strip() or " ".join(assertions)
    return _ground_truth(expected, assertions)


def _ground_truth(expected: str, assertions: list[str]) -> dict:
    gt: dict = {"expectedResponse": {"text": expected}}
    if assertions:
        gt["assertions"] = [{"text": a} for a in assertions]
    return gt


def kind(q: dict) -> str:
    """sql, text, clarify or decline."""
    expected = q.get("expected_behavior")
    if expected in NEGATIVE:
        return expected
    if expected != "answer":
        raise ExportError(f"question {q.get('id')} has no valid expected behavior: {expected!r}")
    gold_kind = (q.get("gold") or {}).get("kind")
    if gold_kind not in ("sql", "text"):
        raise ExportError(f"question {q.get('id')} expects an answer but has no SQL or text gold")
    return gold_kind


def scenario(q: dict) -> tuple[dict, dict]:
    """(scenario, manifest entry) for one question."""
    k = kind(q)
    notes: dict = {}
    if k == "sql":
        gt, notes = sql_ground_truth(q["gold"])
    elif k == "text":
        gt = text_ground_truth(q["gold"])
    else:
        gt = negative_ground_truth(q)
    entry = {"scenarioId": q["id"], "kind": k, "primary_group": q.get("primary_group"),
             "verification_status": q.get("verification_status"), "as_of": (q.get("source") or {}).get("as_of"),
             **notes}
    if variants.is_variant(q):
        entry.update(variant_of=q.get("variant_of"), variant_kind=q.get("variant_kind"))
    return {"scenarioId": q["id"], "query": q["text"], "groundTruth": gt}, entry


# --- which questions, and how many files -----------------------------------------------------------------------


def select(set_dir: Path, final: bool = False, include_variants: bool = False) -> tuple[list[dict], dict]:
    """(questions to export, what was left out). See the module docstring."""
    main = read_jsonl(set_dir / "questions.jsonl")
    marked = [q["id"] for q in main if q.get("held_out")]
    if marked and not final:
        raise ExportError(f"{len(marked)} questions in {set_dir / 'questions.jsonl'} are held out "
                          f"({', '.join(marked[:5])}); the held-out set is exported only with --final")
    left_out: dict[str, int] = {}
    if final:
        pool = held_out.read(set_dir)
        if not pool:
            raise ExportError(f"--final exports the held-out set, and {set_dir} has none "
                              f"({held_out.path(set_dir).name} is missing or empty)")
        left_out["main_set"] = len(main)
    else:
        pool = main
        n_held = len(held_out.read(set_dir))
        if n_held:
            left_out["held_out"] = n_held
    chosen = [q for q in pool if held_out.active(q)]
    left_out["owner_rejected"] = len(pool) - len(chosen)
    vs = [] if final else variants.read(set_dir)
    if include_variants:
        sources = {q["id"] for q in chosen}
        keep = [v for v in vs if v.get("variant_of") in sources and held_out.active(v) and not v.get("held_out")]
        left_out["variants_dropped_or_rejected"] = len(vs) - len(keep)
        chosen += keep
    elif vs:
        left_out["variants"] = len(vs)
    return chosen, {k: n for k, n in left_out.items() if n}


def split(questions: list[dict], seed: int = 0, limit: int = MAX_SCENARIOS) -> list[list[dict]]:
    """The questions in files of at most `limit`, stratified by primary group (see the module docstring). One
    file, in set order, when they fit."""
    if len(questions) <= limit:
        return [list(questions)]
    k = math.ceil(len(questions) / limit)
    by_group: dict[str, list[dict]] = {}
    for q in questions:
        by_group.setdefault(str(q.get("primary_group")), []).append(q)
    dealt = [q for g in sorted(by_group) for q in sampling.ranked(by_group[g], seed, PURPOSE)]
    parts: list[list[dict]] = [[] for _ in range(k)]
    for i, q in enumerate(dealt):
        parts[i % k].append(q)
    order = {q["id"]: i for i, q in enumerate(questions)}
    return [sorted(p, key=lambda q: order[q["id"]]) for p in parts]


def part_paths(out: Path, n: int) -> list[Path]:
    if n == 1:
        return [out]
    return [out.with_name(f"{out.stem}-{i}-of-{n}{out.suffix or '.json'}") for i in range(1, n + 1)]


def manifest_path(out: Path) -> Path:
    return out.with_name(f"{out.stem}.manifest.json")


# --- the export ------------------------------------------------------------------------------------------------


def export(set_dir: Path, out: Path, final: bool = False, include_variants: bool = False, seed: int = 0,
           limit: int = MAX_SCENARIOS) -> dict:
    """Write the scenario file(s) and the manifest; return the manifest. Calls no AWS API."""
    if not 1 <= limit <= MAX_SCENARIOS:
        raise ExportError(f"the per-file limit must be 1 to {MAX_SCENARIOS}")
    questions, left_out = select(set_dir, final, include_variants)
    if not questions:
        raise ExportError(f"nothing to export from {set_dir}: an evaluation needs at least one scenario")
    parts = split(questions, seed, limit)
    paths = part_paths(out, len(parts))
    built = []
    source = ""
    for part, path in zip(parts, paths):
        pairs = [scenario(q) for q in part]
        scenarios = [s for s, _ in pairs]
        source = validate(scenarios)  # every file is checked before any is written
        built.append((path, scenarios, [e for _, e in pairs]))
    out.parent.mkdir(parents=True, exist_ok=True)
    files, entries = [], []
    for path, scenarios, part_entries in built:
        path.write_text(json.dumps({
            "scenarios": scenarios,
            "evaluators": [{"evaluatorId": e} for e in EVALUATORS],
            "metrics": [{"metricName": m} for m in METRICS],
        }, indent=1, ensure_ascii=False) + "\n")
        groups: dict[str, int] = {}
        for e in part_entries:
            groups[str(e["primary_group"])] = groups.get(str(e["primary_group"]), 0) + 1
            entries.append({**e, "file": path.name})
        files.append({"file": path.name, "n": len(scenarios), "by_group": dict(sorted(groups.items()))})
    by_kind: dict[str, int] = {}
    for e in entries:
        by_kind[e["kind"]] = by_kind.get(e["kind"], 0) + 1
    manifest = {
        "format_version": FORMAT_VERSION, "set": str(set_dir), "final": final, "variants": include_variants,
        "exported_on": dt.date.today().isoformat(), "seed": seed, "limit": limit, "shape": source,
        "n": len(entries), "by_kind": dict(sorted(by_kind.items())),
        "not_owner_verified": sum(e["verification_status"] != "owner-verified" for e in entries),
        "left_out": left_out, "files": files, "scenarios": entries,
    }
    if final:
        p = held_out.path(set_dir)
        manifest["held_out_sha256"] = held_out.sha256_of(p)
        held_out.record_export(set_dir, out)
    manifest_path(out).write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


# --- the CLI ---------------------------------------------------------------------------------------------------


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("export-context-eval",
                       help="write the eval set as scenarios for AWS Context's built-in evaluation (a file; "
                            "never starts an evaluation)")
    p.add_argument("--set", required=True, type=Path, dest="set_dir")
    p.add_argument("--out", required=True, type=Path,
                   help=f"scenario file to write (JSON); over {MAX_SCENARIOS} scenarios are split into "
                        "<stem>-1-of-N.json and so on; a manifest goes to <stem>.manifest.json")
    p.add_argument("--final", action="store_true",
                   help="export the held-out set instead of the main set, and record the export in "
                        f"{held_out.LEDGER} as a held-out exposure")
    p.add_argument("--variants", action="store_true",
                   help="include the main set's robustness variants (left out by default)")
    p.add_argument("--seed", type=int, default=0,
                   help=f"seed for splitting over {MAX_SCENARIOS} scenarios across files (default: %(default)s)")


def main(args: argparse.Namespace) -> None:
    try:
        m = export(args.set_dir, args.out, final=args.final, include_variants=args.variants, seed=args.seed)
    except ExportError as e:
        raise SystemExit(str(e)) from None
    kinds = ", ".join(f"{n} {k}" for k, n in m["by_kind"].items())
    left = ", ".join(f"{n} {k.replace('_', ' ')}" for k, n in m["left_out"].items()) or "nothing"
    for f in m["files"]:
        print(f"wrote {f['n']} scenarios to {args.out.with_name(f['file'])}")
    print(f"{m['n']} scenarios ({kinds}); left out: {left}; {m['not_owner_verified']} not owner-verified; "
          f"manifest in {manifest_path(args.out)}")
    if args.final:
        print(f"recorded as a held-out exposure in {args.set_dir / held_out.LEDGER}")
    print("No evaluation was started: upload the file in the console's Evaluation tab, or pass its scenarios to "
          "StartEvaluation yourself.")
