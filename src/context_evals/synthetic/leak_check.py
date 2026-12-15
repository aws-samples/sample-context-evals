# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""tallgrass-leak-check: flag written questions that state a rule's mechanics (synthetic benchmark only).

  tallgrass-leak-check --set DIR --generator-out DIR [--out FILE]

A question should state the business intent ("rental revenue by branch for
FY2025"), not the filters that implement policy ("excluding branch 900, at the
plan rate"). A question that states the mechanics hands every arm the rule, so
the arms that hold it in their knowledge source can't show it. This reads the
set's questions.jsonl, checks each question's text against markers for every
rule and metric in the generator's hidden knowledge map, writes the result to
DIR/leak_check.json (or --out), prints the flagged questions, and exits 1 if
any is flagged.

It reads hidden/knowledge_map.json, which is allowed because it's a check on
the output, not an input to the question writer or the persona generator. It
uses the map for the rule and metric list (a rule with no markers here is an
error, so a new rule can't go unchecked), each rule's statement in the report,
and the plan-rate values R7 keeps out of every other source.

It only works for the synthetic benchmark: a customer's eval set has no
knowledge map. It isn't wired into build-set.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from context_evals.files import read_jsonl

_GAP = r"[^.?!]{0,60}"  # within the same sentence

# Phrases that state how a rule or a governed metric works, rather than what the asker wants.
MARKERS: dict[str, list[str]] = {
    "R1": [r"\bsaturday and sunday\b", r"\bweekends?\b[^.?!]{0,30}\bas (one|a single|1) (billable )?day\b"],
    "R2": [rf"\bbill(ing|ed|s)?\b{_GAP}\b(stops?|ends?|ceases?|until|through|up to)\b{_GAP}\bcall(ed)?[- ]?off",
           rf"\bcall(ed)?[- ]?off\b{_GAP}\b(stops?|ends?)\b{_GAP}\bbill", r"\bphysical return\b",
           r"\bCC1\b"],  # the call-off's opaque event code, named only in the handbook (#3)
    "R4": [r"\bZZ\b", r"\binternal (customer|account|rental)s?\b", r"\bsegment '?INT'?\b",
           r"\bservice department\b"],
    "R5": [r"\b900\b", r"\btraining (branch|data|rows?|activity)\b"],
    "R6": [r"\bsending branch\b", rf"\btransfer(s|red)?\b{_GAP}\bcredit", rf"\bcredit\w*{_GAP}\btransfer",
           r"\b30 days (after|of|from) (the |a )?transfer"],
    "R7": [r"\bplan(ned)? (exchange |fx |conversion )?rates?\b", r"\bbudget(ed)? (exchange |fx )?rates?\b",
           r"\bfiscal[- ]year (exchange |fx )?rates?\b", r"\bdaily (exchange |fx )?rates?\b"],
    "R8": [r"\brebill", r"\bsupersed", r"\bre-?issued invoices?\b", r"\blatest invoice in (the|a|each) chain\b"],
    "R9": [r"\b15 ?%", r"\b15 percent\b", r"\bfifteen percent\b",
           r"\bcap(ped|s)?\b[^.?!]{0,30}\b(liability|replacement cost)\b", r"\bliability cap\b"],
    "R10": [r"\b(2|two) business days\b", r"\b(10|ten|5|five) calendar days\b", r"\bgrace period\b"],
    "M1": [r"\bexclud\w* (the )?damage waiver\b", r"\bfuel and environmental\b", r"\bincluding delivery\b"],
    "M2": [r"\binspection day\b", r"\bavailable days\b", r"\bowned days\b",
           r"\bwork orders? (longer|more) than\b", r"\bin the shop (for )?(longer|more) than\b"],
    "M3": [r"\b36[45][- ]day\b", r"\bpro[- ]rata\b", r"\bannuali[sz]ed\b", r"\bperiod[- ]average\b",
           r"\bbook value\b"],
    "M4": [r"\b(13|thirteen) (fiscal )?periods\b", r"\b12 calendar months\b",
           r"\broll(ed|s|ing)? up to (the |its )?parent\b"],
}


def _patterns(knowledge_map: dict) -> dict[str, list[re.Pattern]]:
    ids = list(knowledge_map.get("rules", {})) + list(knowledge_map.get("metrics", {}))
    missing = [i for i in ids if i not in MARKERS]
    if missing:
        raise ValueError(f"no leak markers for {', '.join(missing)}; add them to leak_check.MARKERS")
    out = {i: [re.compile(p, re.IGNORECASE) for p in MARKERS[i]] for i in ids}
    # R7's rates live only in the finance wiki; a question quoting one has the rule.
    for rate in knowledge_map.get("plan_rates_usd_per_cad", {}).values():
        digits = f"{rate:.4f}".rstrip("0")
        out.setdefault("R7", []).append(re.compile(rf"(?<![\d.]){re.escape(digits)}\d*\b"))
    return out


def _statement(knowledge_map: dict, rule: str) -> str:
    entry = knowledge_map.get("rules", {}).get(rule) or knowledge_map.get("metrics", {}).get(rule) or {}
    return entry.get("statement", "")


def leaks(text: str, knowledge_map: dict) -> list[dict]:
    """Every rule or metric whose mechanics `text` states: [{rule, match, statement}], in rule order."""
    found = []
    for rule, patterns in _patterns(knowledge_map).items():
        for p in patterns:
            m = p.search(text)
            if m:
                found.append({"rule": rule, "match": m.group(0), "statement": _statement(knowledge_map, rule)})
                break
    return found


def check_set(set_dir: Path, knowledge_map: dict) -> dict:
    questions = read_jsonl(set_dir / "questions.jsonl")
    flagged = []
    for q in questions:
        found = leaks(q["text"], knowledge_map)
        if found:
            flagged.append({"id": q["id"], "text": q["text"], "leaks": found})
    return {"set": str(set_dir), "checked": len(questions), "flagged": len(flagged), "questions": flagged}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="tallgrass-leak-check", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", type=Path, required=True, help="an eval set directory (questions.jsonl)")
    p.add_argument("--generator-out", type=Path, required=True,
                   help="the tallgrass-generate output the set was built from (reads hidden/knowledge_map.json)")
    p.add_argument("--out", type=Path, default=None, help="report path (default <set>/leak_check.json)")
    args = p.parse_args(argv)
    kmap = json.loads((args.generator_out / "hidden" / "knowledge_map.json").read_text())
    report = check_set(args.set, kmap)
    (args.out or args.set / "leak_check.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"{report['flagged']} of {report['checked']} questions state a rule's mechanics")
    for q in report["questions"]:
        rules = ", ".join(f"{f['rule']} ({f['match']!r})" for f in q["leaks"])
        print(f"  {q['id']}: {rules}\n    {q['text']}")
    if report["flagged"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
