# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""`oracle-review` (#28, Q157): on the synthetic benchmark an oracle agent does most of the owner review.

The generator, not the person running the eval, is the real data owner of a synthetic set:
`hidden/knowledge_map.json` (which rule applies, which source states it, what each table is),
`hidden/physical_names.json` and the generator's code define the truth. So one isolated Agent SDK call per row
of `<set>/owner_review.csv` checks that row's gold against the answer key, and a person reviews only a seeded
sample of the oracle's verifications, everything it disputed or was unsure about, and every question the leak
check flags. Customer sets still need real owners: they have no answer key.

  context-evals oracle-review --set SET --generator-out OUT --sql ENGINE [--model opus] [--profile P --region R]
                              [--human-fraction 0.1] [--seed 0] [--budget-usd 30]

Isolation is the arms' (`agent_sdk.isolated_options` through `AgentSdkLLM.run_agent`): an empty temp cwd, no
setting sources, no built-in tools, a strict MCP config. The answer key (the knowledge map and the physical
names) is in the system prompt, the same for every row so a prompt cache serves it; the row (question, gold,
round trip, variant and negative detail) is the prompt. Its only tools, all read-only:

  read_catalog / list_documents / read_document   what arms B, C and D see (the generator's catalog.json and
                                                  documents/), path-checked like the curator's
  list_generator_code / read_generator_code /     the generator's source (context_evals/synthetic/*.py), by
  search_generator_code                           module name only
  run_sql                                         one read-only query on --sql, pinned to the question's data
                                                  snapshot and clock, as gold was
  check_gold_sql                                  a proposed gold frozen exactly as review-import would freeze
                                                  it (clock and snapshot pins, LIMIT ties, same result twice,
                                                  result size), without writing anything

It never sees agent answers or run results: no tool reads a run directory, outcomes, the build log or
`build_config.json`, and the prompt leaves out the queue reasons that come from a run (`disagreement`,
`drift`, `matcher_gold`) and an owner_review's run flags.

Writes, in the set: `oracle_review.csv` (every row, in the owner-review CSV's shape plus the oracle's columns,
importable with `review-import --by oracle`), `oracle_review_log.jsonl` (one scrubbed record per call, with its
tool calls and cost), `oracle_summary.json` (model, cost, counts by verdict) and `owner_review_human.csv` (the
person's queue, importable with `review-import`, the oracle's verdict shown to confirm or override). Before
any call, every question the leak check flags is queued for review with reason `leak_check`.

A rerun resumes: rows already reviewed in `oracle_review.csv` are kept (`--redo` reviews them again), so a stop
at `--budget-usd` loses nothing.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from context_evals import gold as gold_mod, held_out, models, querylog, review, sampling, variants, writer
from context_evals.backends import ResultSet, SqlEngine, SqlError
from context_evals.files import read_jsonl, write_jsonl
from context_evals.grading import EXPECTED_BEHAVIORS
from context_evals.grouping import GROUPS
from context_evals.llm import LLM, AgentRequest, ToolError, ToolSpec

MODEL = "opus"  # Opus 5.5, as the arms and the curator run it
MAX_TURNS = 30
TIMEOUT_S = 900
BUDGET_USD = 30.0
HUMAN_FRACTION = 0.1
ARM = "oracle"  # keys recordings only

FILE = "oracle_review.csv"
LOG_FILE = "oracle_review_log.jsonl"
SUMMARY_FILE = "oracle_summary.json"
HUMAN_FILE = "owner_review_human.csv"
LEAK = "leak_check"

TOOLS = ("read_catalog", "list_documents", "read_document", "list_generator_code", "read_generator_code",
         "search_generator_code", "run_sql", "check_gold_sql")
# Queue reasons that come from a run: the oracle never learns a run happened, let alone how the arms did.
RUN_REASONS = frozenset({review.DISAGREEMENT, review.DRIFT, review.MATCHER_GOLD})
VERDICTS = ("verified", "edited", "rejected", "unsure")
CONFIDENCE = ("high", "low")
NOT_REVIEWED = "not_reviewed"

CHUNK = 10_000  # characters per read (agent_sdk truncates tool text at 12,000)
CATALOG_PAGE = 60
SQL_ROWS = 50
CODE_LINES = 200
SEARCH_HITS = 40
CODE_DIR = Path(__file__).resolve().parent / "synthetic"

ORACLE_COLUMNS = [*review.ORACLE_COLUMNS, "oracle_proposal", "oracle_gold_result", "oracle_cost_usd",
                  "oracle_error"]
CSV_COLUMNS = [*review.COLUMNS, *ORACLE_COLUMNS]
HUMAN_COLUMNS = ["human_reasons", *review.COLUMNS, "oracle_decision", *review.ORACLE_COLUMNS,
                 "original_gold_sql", "oracle_gold_result", "leak_check"]
EDITS = ("expected_behavior", "primary_group", "gold_sql", "reference_answer", "assertions")

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": list(VERDICTS)},
        "confidence": {"type": "string", "enum": list(CONFIDENCE)},
        "reason": {"type": "string"},
        "rules": {"type": "array", "items": {"type": "string"}},
        "expected_behavior": {"type": "string", "enum": list(EXPECTED_BEHAVIORS)},
        "primary_group": {"type": "string", "enum": list(GROUPS)},
        "gold_sql": {"type": "string"},
        "reference_answer": {"type": "string"},
        "assertions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["verdict", "confidence", "reason", "rules"],
}

INSTRUCTIONS = f"""You are the data owner of Tallgrass Equipment Rental's warehouse, checking the gold answers \
of an eval set before it is used, one question at a time. You hold the answer key: the knowledge map below \
(every business rule R* and governed metric M*, what it says, which sources state it and which are stale, its \
data footprint, and the role of every table) and the clean-to-physical name mapping. The warehouse holds only \
physical names. The answer key is the truth: where a document or the catalog disagrees with it, a stale source \
is wrong. The generator's code is the rest of the truth, for details the map leaves out: read it with \
search_generator_code and read_generator_code (persona_queries.py holds the house reading experienced analysts \
apply, rule_probes.py the readings that are a choice, simulate.py how the data was made). Read only what you need.

For each question you get what the asker wrote, the date they asked, the gold, and, when there is one, SQL a \
separate model wrote from the question alone (the round trip) and why it didn't match gold. The round trip is \
a guess, not evidence. Gold is one of: frozen SQL and its result; a reference answer and assertions; or, for a \
question that shouldn't be answered, the expected behavior alone.

Decide one verdict:
- verified: the gold is the right answer to the question as the company's rules define it.
- edited: the gold, expected behavior or primary group is wrong and you can correct it. Give every corrected \
field. For SQL gold, write the whole corrected query in physical names and check it with check_gold_sql until it \
freezes; give exactly that query as gold_sql.
- rejected: no correction gives the question one right answer (it's incoherent, or no expected behavior fits).
- unsure: you can't tell.

What right means:
- Apply every rule and governed metric the question touches, as the knowledge map states it, whether or not the \
question names it: an asker expects company policy. A governed metric's certified table is a right source for it.
- Where the question leaves something open that no rule settles (a date range's ends, which of two reasonable \
readings), keep the gold's reading if it's reasonable. That isn't a reason to edit.
- Answers are compared as result sets: column names, column order and row order don't matter, values do. Don't \
edit for cosmetic differences.
- expected_behavior is answer, clarify (the question is ambiguous enough that an analyst should ask first) or \
decline (the warehouse and documents can't answer it). For a negative question, check that it really is \
ambiguous or unanswerable; if it's answerable after all, edit it to answer and give gold.
- primary_group is the hardest capability the question needs, in this order: unanswerable or ambiguous > \
sql-plus-documents > documents > business-rule > governed-metric > join > single-table. Values: \
{", ".join(GROUPS)}.
- A variant is a rewording of its source and shares the source's gold. Judge only whether it asks the same \
thing: verified or rejected, never edited.

Check before you decide: run the gold or parts of it with run_sql (read-only; the clock and data are pinned to \
when the question was asked, as gold was) and compare with what the rules give. confidence is high only when you \
checked the gold against the data and the answer key and found no doubt; otherwise low. rules lists the ids \
(R1, M3, ...) your verdict relied on, [] if none. reason says in one to three sentences why, naming any rule the \
gold missed or misapplied. End with your verdict as the final answer."""


def system_prompt(knowledge_map: dict, physical_names: dict) -> str:
    """The same for every row, so a prompt cache serves it: instructions, then the answer key."""
    return (f"{INSTRUCTIONS}\n\n# Answer key: the knowledge map (hidden/knowledge_map.json)\n\n"
            f"{json.dumps(knowledge_map, indent=1, sort_keys=True)}\n\n"
            f"# Answer key: clean to physical names (hidden/physical_names.json)\n\n"
            f"{json.dumps(physical_names, indent=1, sort_keys=True)}\n")


# --- the generator's answer key ---------------------------------------------------------------------------

class AnswerKey:
    """What the oracle reads from the generator's output: the hidden answer key, the documents and the catalog."""

    def __init__(self, generator_out: Path) -> None:
        from context_evals.curate import load_catalog

        self.root = Path(generator_out)
        hidden = self.root / "hidden"
        for f in ("knowledge_map.json", "physical_names.json"):
            if not (hidden / f).is_file():
                raise SystemExit(f"--generator-out {generator_out}: no hidden/{f} (the tallgrass-generate output "
                                 "the set was built from)")
        self.knowledge_map = json.loads((hidden / "knowledge_map.json").read_text())
        self.physical_names = json.loads((hidden / "physical_names.json").read_text())
        self.sha256 = {f: hashlib.sha256((hidden / f).read_bytes()).hexdigest()
                       for f in ("knowledge_map.json", "physical_names.json")}
        self.documents = self.root / "documents"
        if not self.documents.is_dir():
            raise SystemExit(f"--generator-out {generator_out}: no documents/ directory")
        self.catalog = load_catalog(self.root / "catalog.json")
        if self.catalog is None:
            raise SystemExit(f"--generator-out {generator_out}: no catalog.json")


# --- SQL -----------------------------------------------------------------------------------------------------

class CountingEngine:
    """The --sql engine, counting the oracle's queries and the bytes they scanned. Everything else (name, dialect,
    time travel, describe) is the wrapped engine's, so snapshot pins work the same."""

    def __init__(self, engine: SqlEngine) -> None:
        self.engine = engine
        self.name, self.dialect_notes = engine.name, engine.dialect_notes
        self.calls = 0
        self.bytes_scanned = 0

    def execute(self, sql: str) -> ResultSet:
        self.calls += 1
        rs = self.engine.execute(sql)
        self.bytes_scanned += rs.bytes_scanned or 0
        return rs

    def schema(self) -> dict[str, list[str]]:
        return self.engine.schema()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.engine, name)


def _pinned(engine: SqlEngine, q: dict) -> SqlEngine:
    from context_evals import snapshots

    ref = q.get("snapshot")
    if not ref:
        return engine
    reason = snapshots.why_not(engine, ref)
    if reason:
        raise SystemExit(f"{q['id']}'s gold is frozen at data snapshot {ref.get('id')}, which this engine can't "
                         f"read ({reason}); pass the --sql engine the set was built on")
    return snapshots.PinnedEngine(engine, ref)


def freeze_proposal(q: dict, sql: str, engine: SqlEngine) -> tuple[dict | None, list[str]]:
    """A proposed SQL gold frozen exactly as `review-import` will freeze it (review._new_gold): the question's
    clock and snapshot, LIMIT ties, same result twice, result size. (gold, problems)."""
    if not sql.strip():
        return None, ["no SQL given"]
    new, problems, _ = review._new_gold(q, {"gold_sql": sql}, "answer", engine, gold_mod.DIALECTS.get(engine.name))
    return (None, problems) if problems else (new, [])


# --- one row's tools -----------------------------------------------------------------------------------------

class RowTools:
    """The read-only tools for one row, bound to its question (clock and snapshot pins), and the calls made."""

    def __init__(self, key: AnswerKey, engine: CountingEngine, q: dict) -> None:
        self.key, self.engine, self.q = key, engine, q
        self.pinned = _pinned(engine, q)
        self.dialect = gold_mod.DIALECTS.get(engine.name)
        self.log: list[dict] = []

    def read_catalog(self, args: dict) -> dict:
        tables = self.key.catalog["tables"]
        if args.get("table"):
            t = tables.get(str(args["table"]))
            if t is None:
                raise ToolError(f"no table {args['table']!r} in the catalog")
            return {"table": args["table"], **{k: v for k, v in t.items()}}
        names = sorted(n for n in tables if n.startswith(str(args.get("prefix") or "")))
        page = max(1, int(args.get("page") or 1))
        shown = names[(page - 1) * CATALOG_PAGE: page * CATALOG_PAGE]
        out: dict = {"tables": {n: tables[n].get("description", "") for n in shown}, "total": len(names),
                     "page": page}
        if page * CATALOG_PAGE < len(names):
            out["next_page"] = page + 1
        return out

    def list_documents(self, args: dict) -> dict:
        from context_evals.curate import list_documents

        return {"documents": list_documents(self.key.documents)}

    def read_document(self, args: dict) -> dict:
        from context_evals.curate import document_path

        rel = args.get("path")
        try:
            path = document_path(self.key.documents, rel)
        except ValueError as e:
            raise ToolError(str(e)) from e
        return _chunk(path.read_text(), rel, args.get("offset"))

    def list_generator_code(self, args: dict) -> dict:
        return {"modules": {p.name: len(p.read_text().splitlines()) for p in _modules()},
                "note": "line counts; read with read_generator_code, find with search_generator_code"}

    def read_generator_code(self, args: dict) -> dict:
        path = _module(args.get("module"))
        lines = path.read_text().splitlines()
        start = max(1, int(args.get("start_line") or 1))
        n = min(CODE_LINES, max(1, int(args.get("lines") or CODE_LINES)))
        out = {"module": path.name, "start_line": start, "total_lines": len(lines),
               "text": "\n".join(f"{i}: {line}" for i, line in enumerate(lines[start - 1:start - 1 + n], start))}
        if start - 1 + n < len(lines):
            out["next_line"] = start + n
        return out

    def search_generator_code(self, args: dict) -> dict:
        pattern = str(args.get("pattern") or "")
        if not pattern:
            raise ToolError("give a pattern (a regular expression, case-insensitive)")
        try:
            rx = re.compile(pattern, re.IGNORECASE)
        except re.error as e:
            raise ToolError(f"bad pattern: {e}") from e
        mods = [_module(args["module"])] if args.get("module") else _modules()
        hits = [{"module": p.name, "line": i, "text": line.strip()[:200]}
                for p in mods for i, line in enumerate(p.read_text().splitlines(), 1) if rx.search(line)]
        return {"hits": hits[:SEARCH_HITS], "total": len(hits)}

    def run_sql(self, args: dict) -> dict:
        sql = str(args.get("sql") or "").strip().rstrip(";")
        kind = querylog.statement_kind(sql, self.dialect) if sql else "empty"
        if kind != "query":
            raise ToolError(f"only a single read-only query runs (this is {kind})")
        pinned = writer.pin_clock(sql, variants._when(self.q), self.dialect)
        try:
            rs = self.pinned.execute(pinned)
        except SqlError as e:
            raise ToolError(f"SQL failed: {str(e)[:1000]}") from e
        out = {"columns": rs.columns, "rows": rs.rows[:SQL_ROWS], "row_count": len(rs.rows)}
        if len(rs.rows) > SQL_ROWS:
            out["note"] = f"first {SQL_ROWS} rows shown"
        return out

    def check_gold_sql(self, args: dict) -> dict:
        new, problems = freeze_proposal(self.q, str(args.get("sql") or ""), self.engine)
        if problems:
            raise ToolError("wouldn't freeze: " + "; ".join(problems))
        if new == self.q.get("gold"):
            return {"same_as_current_gold": True}
        return {"frozen": True, "result": new["result"]["rows"][:SQL_ROWS], "columns": new["result"]["columns"],
                "row_count": len(new["result"]["rows"]), **({"ties": new["ties"]} if new.get("ties") else {})}

    def specs(self) -> list[ToolSpec]:
        from context_evals.curate import scrub

        def logged(name, fn):
            def handler(args: dict) -> Any:
                started = time.monotonic()
                rec: dict = {"tool": name, "input": scrub(args)}
                try:
                    out = fn(args or {})
                    rec |= {"ok": True, "result_chars": len(json.dumps(out, default=str))}
                    return out
                except ToolError as e:
                    rec |= {"ok": False, "error": scrub(str(e))[:500]}
                    raise
                finally:
                    rec["ms"] = int((time.monotonic() - started) * 1000)
                    self.log.append(rec)
            return handler

        page = {"type": "integer"}
        specs = [
            ("read_catalog", "The data catalog (what arm B sees): with table, its description and columns; without, "
                             f"the tables (optionally starting with prefix) and descriptions, {CATALOG_PAGE} a page.",
             {"type": "object", "properties": {"table": {"type": "string"}, "prefix": {"type": "string"},
                                               "page": page}}, self.read_catalog),
            ("list_documents", "List the company documents (what arms C and D see).",
             {"type": "object", "properties": {}}, self.list_documents),
            ("read_document", f"Read a document by its listed path, {CHUNK} characters from offset.",
             {"type": "object", "properties": {"path": {"type": "string"}, "offset": page}, "required": ["path"]},
             self.read_document),
            ("list_generator_code", "List the generator's modules (context_evals/synthetic) and their line counts.",
             {"type": "object", "properties": {}}, self.list_generator_code),
            ("read_generator_code", f"Read up to {CODE_LINES} lines of a generator module from start_line.",
             {"type": "object", "properties": {"module": {"type": "string"}, "start_line": page, "lines": page},
              "required": ["module"]}, self.read_generator_code),
            ("search_generator_code", "Find lines in the generator's code matching a case-insensitive regular "
                                      "expression, in one module or all.",
             {"type": "object", "properties": {"pattern": {"type": "string"}, "module": {"type": "string"}},
              "required": ["pattern"]}, self.search_generator_code),
            ("run_sql", f"Run one read-only query on the warehouse (physical names), pinned to the question's "
                        f"date and data snapshot. Returns up to {SQL_ROWS} rows.",
             {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]}, self.run_sql),
            ("check_gold_sql", "Freeze a proposed gold query exactly as the import will (pins, LIMIT ties, same "
                               "result twice, result size) and show its result, or say why it can't be gold.",
             {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]},
             self.check_gold_sql),
        ]
        assert tuple(n for n, *_ in specs) == TOOLS
        return [ToolSpec(name=n, description=d, input_schema=s, handler=logged(n, fn)) for n, d, s, fn in specs]


def _chunk(text: str, rel: Any, offset: Any) -> dict:
    start = max(0, int(offset or 0))
    out = {"path": rel, "length": len(text), "offset": start, "text": text[start:start + CHUNK]}
    if start + CHUNK < len(text):
        out["next_offset"] = start + CHUNK
    return out


def _modules() -> list[Path]:
    return sorted(p for p in CODE_DIR.glob("*.py") if p.is_file() and not p.is_symlink())


def _module(name: Any) -> Path:
    by_name = {p.name: p for p in _modules()} | {p.stem: p for p in _modules()}
    if not isinstance(name, str) or name not in by_name:
        raise ToolError(f"no generator module {name!r}; list_generator_code names them")
    return by_name[name]


# --- the row's prompt ----------------------------------------------------------------------------------------

def _gold_text(q: dict) -> str:
    g = q.get("gold")
    if not g:
        return "none (graded on answer status alone)"
    if g.get("kind") == "sql":
        return f"SQL:\n{g['sql']}\n\nFrozen result:\n{review._result_text(g)}"
    return f"Reference answer: {g.get('reference_answer', '')}\nAssertions:\n" + "\n".join(
        f"- {a}" for a in g.get("assertions") or [])


GROUP_HIDDEN = ("Primary group: not given. Choose the primary group this question needs, by the order in your "
                "instructions, and give it as primary_group in your answer (required). Choosing it isn't an edit: "
                "if the gold is right, your verdict is verified.")


def prompt(q: dict, where: str, reasons: list[str], by_id: dict[str, dict], hide_group: bool = False) -> str:
    """One row's prompt: the question and its gold, never anything from a run. With hide_group (the second
    opinion on a row whose group as built is lost, Q169) the group line asks the reviewer to choose one."""
    rt = (q.get("checks") or {}).get("round_trip") or {}
    shown = [r for r in reasons if r not in RUN_REASONS]
    when = variants._when(q).date().isoformat()
    parts = [f"Question id: {q['id']} ({where} set)",
             f"Queued for review because: {', '.join(shown) or 'sample'}",
             f"Question: {q['text']}", f"Asked on: {when}",
             f"Source: {(q.get('source') or {}).get('kind', 'unknown')}",
             f"Expected behavior: {q.get('expected_behavior')}",
             GROUP_HIDDEN if hide_group else f"Primary group: {q.get('primary_group')}",
             f"Secondary tags: {', '.join(q.get('secondary_tags') or []) or 'none'}",
             f"Gold: {_gold_text(q)}"]
    if rt.get("sql") and not rt.get("inherited_from"):
        parts.append(f"Round trip ({'passed' if rt.get('passed') else 'failed'}): {rt.get('reason') or ''}\n"
                     f"{rt['sql']}")
    neg = q.get("negative")
    if neg:
        parts.append(f"Negative: {review._negative_text(q)}")
        base = by_id.get(neg.get("base_id") or "")
        if base:
            parts.append(f"Its base question: {base['text']}\nBase gold: {_gold_text(base)}")
    if variants.is_variant(q):
        src = by_id.get(q.get("variant_of") or "")
        parts.append(f"Variant ({q.get('variant_kind')}) of {q.get('variant_of')}: judge only whether it asks the "
                     f"same as its source. Source question: {src['text'] if src else 'not found'}")
    return "\n\n".join(parts)


# --- verdicts -------------------------------------------------------------------------------------------------

def verdict_row(q: dict, base: dict, output: dict | None, error: str | None, engine: SqlEngine, *, model: str,
                today: dt.date, cost: float) -> dict:
    """The oracle_review.csv row for one call: the owner-review row with the oracle's decision and edits, checked
    as review-import will check them. A proposal that wouldn't import becomes `unsure`, kept for the person."""
    return judge_row(q, base, output, error, engine, model=model, today=today, cost=cost)[0]


def judge_row(q: dict, base: dict, output: dict | None, error: str | None, engine: SqlEngine, *, model: str,
              today: dt.date, cost: float) -> tuple[dict, dict | None]:
    """(verdict_row's row, the gold the row leaves: the frozen proposal, or q's gold when it proposes none; None
    for unsure or rejected). The second opinion (Q163) compares that gold's result set with the oracle's."""
    row = {**base, **{c: "" for c in ORACLE_COLUMNS}, "oracle_cost_usd": f"{cost:.4f}"}
    current = {c: base[c] for c in EDITS}

    def unsure(why: str, proposal: str = "") -> tuple[dict, None]:
        return {**row, **current, "decision": "", "reviewer": "", "reviewed_on": "", "notes": "",
                "oracle_verdict": "unsure", "oracle_confidence": "low",
                "oracle_reason": "; ".join(x for x in ((output or {}).get("reason"), why) if x),
                "oracle_rules": ", ".join(_rules(output)), "oracle_proposal": proposal, "oracle_error": error or ""
                }, None

    if not isinstance(output, dict) or output.get("verdict") not in VERDICTS:
        return unsure(f"no verdict ({error or 'no structured output'})")
    verdict = output["verdict"]
    confidence = output.get("confidence") if output.get("confidence") in CONFIDENCE else "low"
    proposed = dict(current)
    for c in ("expected_behavior", "primary_group", "reference_answer"):
        if isinstance(output.get(c), str) and output[c].strip():
            proposed[c] = output[c].strip()
    if isinstance(output.get("gold_sql"), str) and output["gold_sql"].strip():
        proposed |= {"gold_sql": output["gold_sql"].strip(), "reference_answer": "", "assertions": ""}
    if isinstance(output.get("assertions"), list) and output["assertions"]:
        proposed |= {"assertions": "\n".join(str(a).strip() for a in output["assertions"] if str(a).strip()),
                     "gold_sql": ""}
    if proposed["expected_behavior"] != "answer":
        proposed |= {"gold_sql": current["gold_sql"], "reference_answer": current["reference_answer"],
                     "assertions": current["assertions"]}  # graded on answer status alone: gold isn't edited
    proposal = "\n".join(f"{c}: {proposed[c]}" for c in EDITS if proposed[c] != current[c])
    if verdict == "unsure":
        return unsure("", proposal)
    if verdict == "rejected":
        proposed = dict(current)
    elif variants.is_variant(q) and proposed != current:
        return unsure(f"a variant shares its source's gold; edit {q.get('variant_of')} instead", proposal)
    gold_result = ""
    kept = None if verdict == "rejected" else q.get("gold")
    if verdict != "rejected" and proposed != current:
        if proposed["expected_behavior"] not in EXPECTED_BEHAVIORS or (proposed["primary_group"]
                                                                       and proposed["primary_group"] not in GROUPS):
            return unsure("the proposed expected behavior or group isn't one the import takes", proposal)
        new, problems, _ = review._new_gold(q, proposed, proposed["expected_behavior"], engine,
                                            gold_mod.DIALECTS.get(engine.name))
        if problems:
            return unsure("the proposal wouldn't import: " + "; ".join(problems), proposal)
        kept = new
        if new and new != q.get("gold"):
            gold_result = review._result_text(new)
    edited = verdict != "rejected" and proposed != current
    return {**row, **proposed, "decision": "rejected" if verdict == "rejected" else "verified",
            "reviewer": f"oracle ({model})", "reviewed_on": today.isoformat(),
            "notes": f"oracle: {str(output.get('reason') or '')[:500]}",
            "oracle_verdict": "rejected" if verdict == "rejected" else ("edited" if edited else "verified"),
            "oracle_confidence": confidence, "oracle_reason": str(output.get("reason") or ""),
            "oracle_rules": ", ".join(_rules(output)), "oracle_proposal": proposal if edited else "",
            "oracle_gold_result": gold_result, "oracle_error": error or ""}, kept


def _rules(output: dict | None) -> list[str]:
    rules = (output or {}).get("rules") if isinstance(output, dict) else None
    return [str(r).strip() for r in rules or [] if str(r).strip()]


def not_reviewed(base: dict, why: str) -> dict:
    return {**base, **{c: "" for c in ORACLE_COLUMNS}, "decision": "", "reviewer": "", "reviewed_on": "",
            "notes": "", "oracle_verdict": NOT_REVIEWED, "oracle_reason": why}


# --- the leak check and the human queue -------------------------------------------------------------------------

def queue_leaks(set_dir: Path, knowledge_map: dict, today: dt.date) -> dict:
    """Run the leak check (synthetic.leak_check.leaks) over every question, held-out question and active variant,
    and queue each flagged one for review (reason `leak_check`), so the person sees it and review-import takes its
    row. As with review-queue, held-out questions and variants get the reason in the queue only: held_out.jsonl
    isn't rewritten, so its hash stays. {id: leaks}."""
    from context_evals.synthetic.leak_check import leaks

    build, main, held, vs = review._load(set_dir)
    flagged = {q["id"]: found for q in [*main, *held, *vs] if held_out.active(q)
               and (found := leaks(q["text"], knowledge_map))}
    before = {e["id"]: e["reasons"] for e in build.get("owner_review_queue") or []}
    queue = review.merge(build.get("owner_review_queue") or [], [{"id": i, "reasons": [LEAK]} for i in flagged])
    newly = [i for i in flagged if LEAK not in before.get(i, [])]
    if newly:
        review.mark_queued(main, queue)
        write_jsonl(set_dir / "questions.jsonl", main)
    build["owner_review_queue"] = queue
    record = build.setdefault("owner_review", {})
    record["leak_check"] = {"checked_on": today.isoformat(), "checked": len([*main, *held, *vs]),
                            "flagged": {i: [f["rule"] for f in found] for i, found in flagged.items()},
                            "newly_queued": newly}
    (set_dir / "build_config.json").write_text(json.dumps(build, indent=1))
    review.export(set_dir)
    return flagged


def human_queue(rows: list[dict], flagged: dict[str, list[dict]], *, fraction: float, seed: int
                ) -> list[tuple[list[str], dict]]:
    """[(reasons, row)] for the person, in row order: a seeded `fraction` of the oracle's verified rows (rounded
    up, drawn from every verified row so its error rate estimates theirs), every row it edited, rejected, was unsure
    about or rated low confidence, every row not reviewed, and every row the leak check flagged."""
    verified = [r for r in rows if r["oracle_verdict"] == "verified"]
    picked = {r["id"] for r in sampling.ranked(verified, seed, "oracle_human_sample")
              [:math.ceil(fraction * len(verified) - 1e-9)]}
    out = []
    for r in rows:
        why = [w for w, hit in (("sample", r["id"] in picked),
                                ("disputed", r["oracle_verdict"] in ("edited", "rejected")),
                                ("unsure", r["oracle_verdict"] == "unsure"),
                                ("low_confidence", r["oracle_confidence"] == "low"),
                                (NOT_REVIEWED, r["oracle_verdict"] == NOT_REVIEWED),
                                (LEAK, r["id"] in flagged)) if hit]
        if why:
            out.append((why, r))
    return out


def _human_row(why: list[str], r: dict, original: dict, flagged: dict) -> dict:
    leak = "; ".join(f"{f['rule']} ({f['match']!r})" for f in flagged.get(r["id"], []))
    return {"human_reasons": "; ".join(why), **{c: r.get(c, "") for c in review.COLUMNS},
            "decision": "", "reviewer": "", "reviewed_on": "", "notes": "",
            "oracle_decision": r.get("decision", ""), **{c: r.get(c, "") for c in review.ORACLE_COLUMNS},
            "original_gold_sql": original.get("gold_sql", ""), "oracle_gold_result": r.get("oracle_gold_result", ""),
            "leak_check": leak}


def _write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    path.write_text(buf.getvalue())


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


# --- the command ------------------------------------------------------------------------------------------------

def review_set(set_dir: Path, key: AnswerKey, engine: SqlEngine, llm: LLM, *, model: str = MODEL,
               human_fraction: float = HUMAN_FRACTION, seed: int = 0, budget_usd: float = BUDGET_USD,
               max_turns: int = MAX_TURNS, timeout_s: float = TIMEOUT_S, redo: bool = False,
               today: dt.date | None = None, clock=None) -> dict:
    """Review every row of the set's owner-review queue with the oracle, then write the four files (module
    docstring). Returns the summary."""
    from context_evals.agent_sdk import ISOLATION
    from context_evals.curate import now, scrub

    today = today or dt.date.today()
    if not 0 <= human_fraction <= 1:
        raise SystemExit(f"--human-fraction must be between 0 and 1 (got {human_fraction})")
    if not (set_dir / review.FILE).exists():
        raise SystemExit(f"{set_dir} has no {review.FILE}; build the set first")
    started_at = now(clock)
    model_id = pin(model)
    flagged = queue_leaks(set_dir, key.knowledge_map, today)
    build, main, held, vs = review._load(set_dir)
    by_id = {q["id"]: q for q in [*main, *held, *vs]}
    where = {**{q["id"]: "main" for q in main}, **{q["id"]: "held_out" for q in held},
             **{v["id"]: "variant" for v in vs}}
    queue = [r for r in _read_csv(set_dir / review.FILE) if r["id"] in by_id]
    done = {} if redo or not (set_dir / FILE).exists() else {
        r["id"]: r for r in _read_csv(set_dir / FILE) if r.get("oracle_verdict") in VERDICTS}
    counting = CountingEngine(engine)
    system = system_prompt(key.knowledge_map, key.physical_names)
    spent = sum(float(r.get("oracle_cost_usd") or 0) for r in done.values())
    log_path = set_dir / LOG_FILE
    if redo and log_path.exists():
        log_path.unlink()
    rows: list[dict] = []
    skipped_owner: list[str] = []
    calls = stopped = 0
    stop = None
    observed: set[str] = set()
    mismatch: set[str] = set()
    usage_total: dict[str, dict] = {}
    for entry in queue:
        q = by_id[entry["id"]]
        if review._decided_by(q) == review.OWNER:
            skipped_owner.append(q["id"])  # a person already decided it; their answer stands
            continue
        base = review._row(q, [r for r in entry["reasons"].split("; ") if r], where[q["id"]])
        if q["id"] in done:
            rows.append({**base, **{c: done[q["id"]].get(c, "") for c in [*EDITS, "decision", "reviewer",
                                                                          "reviewed_on", "notes", *ORACLE_COLUMNS]}})
            continue
        if spent >= budget_usd:
            stop = stop or f"budget: ${spent:.2f} of ${budget_usd:.2f} spent"
            stopped += 1
            rows.append(not_reviewed(base, stop))
            continue
        tools = RowTools(key, counting, q)
        request = AgentRequest(model=model_id, system_prompt=system, question=prompt(q, where[q["id"]],
                                                                                    base["reasons"].split("; "),
                                                                                    by_id),
                               max_turns=max_turns, timeout_s=timeout_s, output_schema=OUTPUT_SCHEMA, arm=ARM)
        result = llm.run_agent(request, tools.specs())
        calls += 1
        spent += result.cost_usd or 0.0
        observed.update(result.models_observed or [])
        models.add_usage(usage_total, result.models_usage)
        mismatch.update(models.warn_unexpected(f"the oracle on {q['id']}", model_id, result.models_observed))
        row = verdict_row(q, base, result.output, result.error, counting, model=model, today=today,
                          cost=result.cost_usd or 0.0)
        rows.append(row)
        with log_path.open("a") as f:
            f.write(json.dumps(scrub({
                "id": q["id"], "at": now(clock), "model": model, "model_id": model_id,
                "models_observed": result.models_observed, "models_usage": result.models_usage,
                "verdict": row["oracle_verdict"],
                "confidence": row["oracle_confidence"], "decision": row["decision"], "rules": row["oracle_rules"],
                "reason": row["oracle_reason"], "proposal": row["oracle_proposal"], "error": result.error,
                "cost_usd": result.cost_usd, "usage": result.usage, "num_turns": result.num_turns,
                "model_turns": result.model_turns, "duration_ms": result.duration_ms, "tool_calls": tools.log}),
                default=str) + "\n")
        print(f"  {q['id']}: {row['oracle_verdict']} ({row['oracle_confidence'] or '-'}), "
              f"${result.cost_usd or 0:.2f}; ${spent:.2f} so far", file=sys.stderr)

    _write_csv(set_dir / FILE, CSV_COLUMNS, rows)
    original = {q["id"]: review._row(q, [], "") for q in by_id.values()}
    human = human_queue(rows, flagged, fraction=human_fraction, seed=seed)
    _write_csv(set_dir / HUMAN_FILE, HUMAN_COLUMNS,
               [_human_row(why, r, original[r["id"]], flagged) for why, r in human])

    def count(col: str) -> dict:
        out: dict[str, int] = {}
        for r in rows:
            out[r.get(col) or "none"] = out.get(r.get(col) or "none", 0) + 1
        return dict(sorted(out.items()))

    by_reason: dict[str, int] = {}
    for why, _ in human:
        for w in why:
            by_reason[w] = by_reason.get(w, 0) + 1
    summary = scrub({
        "reviewed_by": "oracle agent", "decision": "Q157", "model": model, "model_id": model_id,
        "models_observed": sorted(observed), "model_mismatch": sorted(mismatch),
        "models_usage": usage_total or None, "max_turns": max_turns,
        "timeout_s": timeout_s, "budget_usd": budget_usd, "bedrock": os.environ.get("CLAUDE_CODE_USE_BEDROCK") == "1",
        "isolation": {**ISOLATION, "tools": list(TOOLS)}, "answer_key_sha256": key.sha256,
        "sql_engine": engine.name, "started_at": started_at, "finished_at": now(clock),
        "rows": len(rows), "reviewed": sum(r["oracle_verdict"] in VERDICTS for r in rows),
        "calls_this_invocation": calls, "kept_from_earlier": len(done), "not_reviewed": stopped,
        "stopped": stop, "skipped_owner_decided": skipped_owner,
        "by_verdict": count("oracle_verdict"), "by_confidence": count("oracle_confidence"),
        "by_decision": count("decision"),
        "cost_usd": round(sum(float(r.get("oracle_cost_usd") or 0) for r in rows), 6),
        "sql": {"queries": counting.calls, "bytes_scanned": counting.bytes_scanned},
        "system_prompt_chars": len(system),
        "leak_check": {"flagged": sorted(flagged)},
        "human_queue": {"file": HUMAN_FILE, "rows": len(human), "fraction": human_fraction, "seed": seed,
                        "by_reason": dict(sorted(by_reason.items()))},
        "files": {"verdicts": FILE, "log": LOG_FILE, "human": HUMAN_FILE},
    })
    (set_dir / SUMMARY_FILE).write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def estimate(set_dir: Path, key: AnswerKey) -> dict:
    """Prompt sizes for a dry run, without a model call: the shared system prompt and the rows' prompts, in
    characters and approximate tokens (characters / 4)."""
    build, main, held, vs = review._load(set_dir)
    by_id = {q["id"]: q for q in [*main, *held, *vs]}
    where = {**{q["id"]: "main" for q in main}, **{q["id"]: "held_out" for q in held},
             **{v["id"]: "variant" for v in vs}}
    rows = [r for r in _read_csv(set_dir / review.FILE) if r["id"] in by_id
            and review._decided_by(by_id[r["id"]]) != review.OWNER]
    sizes = [len(prompt(by_id[r["id"]], where[r["id"]], r["reasons"].split("; "), by_id)) for r in rows]
    system = len(system_prompt(key.knowledge_map, key.physical_names))
    return {"rows": len(rows), "system_prompt_tokens": system // 4,
            "row_prompt_tokens_mean": (sum(sizes) // len(sizes) // 4) if sizes else 0}


def add_parser(sub) -> None:
    p = sub.add_parser("oracle-review", help="synthetic benchmark only: an isolated oracle agent with the "
                                             "generator's answer key reviews the owner-review queue; a person "
                                             "reviews a sample and its disputes (#28, Q157)")
    p.add_argument("--set", required=True, type=Path, dest="set_dir")
    p.add_argument("--generator-out", required=True, type=Path,
                   help="the tallgrass-generate output the set was built from (hidden/, documents/, catalog.json)")
    p.add_argument("--sql", required=True, help="the SQL engine the set's gold was frozen on")
    p.add_argument("--llm", default="agent-sdk", help="agent-sdk (default), record:<cassette> or replay:<cassette>")
    p.add_argument("--model", default=None,
                   help=f"the reviewer's model (default: {MODEL}; with --second-opinion, the pinned "
                        "global.anthropic.claude-sonnet-5-5; with --tiebreak, opus). An alias resolves to a pinned ID through models.py; "
                        "the summary records the ID and the models the SDK reports")
    p.add_argument("--profile", help="AWS named profile (Athena, and Bedrock model calls); no default")
    p.add_argument("--region", help="AWS Region; no default")
    p.add_argument("--human-fraction", type=float, default=HUMAN_FRACTION,
                   help="share of the oracle's verified rows a person reviews, rounded up (default: %(default)s)")
    p.add_argument("--seed", type=int, default=0, help="seed for the person's sample (default: %(default)s)")
    p.add_argument("--budget-usd", type=float, default=None,
                   help=f"stop starting rows once this much model cost is spent, over every invocation; a rerun "
                        f"resumes (default: {BUDGET_USD:g}; with --second-opinion, 15; with --tiebreak, 10)")
    p.add_argument("--second-opinion", action="store_true",
                   help="after the oracle's file is imported: a fresh isolated reviewer, blind to the oracle's "
                        "verdict, reviews the rows the oracle edited, was unsure about or rated low confidence; "
                        "rows both agree on are settled oracle-agreed and the person's queue is rewritten (Q163)")
    p.add_argument("--tiebreak", action="store_true",
                   help="after the second opinion: a third isolated reviewer, blind to both earlier verdicts, "
                        "reviews the rows they disagreed on or either was unsure or low confidence about; a row "
                        "it agrees on with high confidence is settled oracle-tiebreak (Q170)")
    p.add_argument("--tiebreak-sample", type=int, default=5,
                   help="with --tiebreak: tie-break-settled rows a person still checks (default: %(default)s)")
    p.add_argument("--agreed-sample", type=int, default=10,
                   help="with --second-opinion: agreed rows a person still checks (default: %(default)s)")
    p.add_argument("--spot-check", type=int, default=10,
                   help="with --second-opinion: the oracle's high-confidence verifications a person checks "
                        "(default: %(default)s)")
    p.add_argument("--max-turns", type=int, default=MAX_TURNS, help="model turns per row (default: %(default)s)")
    p.add_argument("--redo", action="store_true", help="review every row again, not only those not yet reviewed")
    p.add_argument("--dry-run", action="store_true", help="print the row count and prompt sizes; no model call")


def pin(model: str) -> str:
    """The pinned model ID for --model (models.resolve), or a clean exit for a name it refuses."""
    try:
        return models.resolve(model)
    except models.ModelError as e:
        raise SystemExit(str(e)) from e


def bedrock_env(args) -> None:
    if os.environ.get("CLAUDE_CODE_USE_BEDROCK") == "1":
        for var, value in (("AWS_PROFILE", args.profile), ("AWS_REGION", args.region)):
            if value and not os.environ.get(var):
                os.environ[var] = value  # the CLI the SDK starts inherits it, as the curator's env does
    elif args.llm == "agent-sdk":
        print("warning: CLAUDE_CODE_USE_BEDROCK isn't 1, so the model calls use Claude Code's default auth, not "
              "Bedrock as the arms do", file=sys.stderr)


def main(args) -> dict:
    from context_evals.backends import make_backends

    if args.second_opinion and args.tiebreak:
        raise SystemExit("--second-opinion and --tiebreak are separate steps: run the second opinion first")
    if args.second_opinion:
        from context_evals import second_opinion

        return second_opinion.main(args)
    if args.tiebreak:
        from context_evals import tiebreak

        return tiebreak.main(args)
    args.model = args.model or MODEL
    args.budget_usd = BUDGET_USD if args.budget_usd is None else args.budget_usd
    key = AnswerKey(args.generator_out)
    if args.dry_run:
        e = estimate(args.set_dir, key)
        print(f"{e['rows']} rows to review; system prompt about {e['system_prompt_tokens']:,} tokens (shared, "
              f"cacheable), row prompt about {e['row_prompt_tokens_mean']:,} tokens on average")
        return e
    bedrock_env(args)
    backends = make_backends(args.sql, args.llm, profile=args.profile, region=args.region)
    s = review_set(args.set_dir, key, backends.require_sql(), backends.require_llm(), model=args.model,
                   human_fraction=args.human_fraction, seed=args.seed, budget_usd=args.budget_usd,
                   max_turns=args.max_turns, redo=args.redo)
    verdicts = ", ".join(f"{k} {n}" for k, n in s["by_verdict"].items())
    stopped = f"; stopped: {s['stopped']}" if s["stopped"] else ""
    print(f"{s['reviewed']} of {s['rows']} rows reviewed by the oracle ({verdicts}); ${s['cost_usd']:.2f} model "
          f"cost{stopped}")
    print(f"verdicts in {args.set_dir / FILE}; the person's queue ({s['human_queue']['rows']} rows) in "
          f"{args.set_dir / HUMAN_FILE}")
    print(f"import: context-evals review-import --set {args.set_dir} --file {args.set_dir / FILE} --by oracle "
          f"--sql {args.sql} ...; then the person's file without --by")
    return s
