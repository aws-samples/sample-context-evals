# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Robustness variants (eval-design §4 "Robustness", #24): paraphrase and typo copies of about 20% of the
main set, run like any question and reported apart from it.

A variant is a new question record that keeps its source's gold, expected behavior and primary group, and
carries `variant_of` (the source's id) and `variant_kind` (`paraphrase` or `typo`). Variants live in their own
file, `<set>/variants.jsonl`, so `questions.jsonl` stays the main set: the held-out split and the owner-review
sample work on it without knowing about variants, and no variant can reach the main accuracy, cost per
correct answer, sign tests or bootstrap intervals. `run` and `grade` read both files (`with_variants`).

Which questions get variants: `floor(fraction x eligible)`, allocated across primary groups by size (largest
remainder) and, within a group, the questions ranked by a hash of the seed and their id. So the choice is
seeded, stable on rerun, and a question's rank doesn't depend on the rest of the set. Eligible means in the
main set and expecting an answer: never a held-out question (`held_out: true`), and never one that expects
an abstention, because rewording an ambiguous question can resolve the ambiguity its gold depends on.

Each chosen question gets one variant of each kind:

- `paraphrase`: an LLM rewrites the question with the same meaning. It sees the question text and nothing
  else (no SQL, gold, catalog or AWS Context).
- `typo`: deterministic keyboard slips in a few lowercase words of four or more letters. Capitalized words,
  quoted text and anything touching a digit are left alone, so names, filter values, numbers and dates
  survive.

The checks a variant gets (see docs/eval-design.md, #24): the gold checks are inherited from the source (the
gold is the same query and result); `question_text` and `not_duplicate` run on the variant's own text; and a
paraphrase of a SQL question gets its own round trip, because a paraphrase that drifted in meaning no longer
shares its source's gold. A typo variant inherits the round trip and verification status of its source.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from context_evals import checks, sampling, writer
from context_evals.files import read_jsonl, refuse_rule_probes, write_jsonl
from context_evals.llm import LLM

FRACTION = 0.2
KINDS = ("paraphrase", "typo")
PARAPHRASE_MODEL = writer.WRITER_MODEL
FILE = "variants.jsonl"

PARAPHRASE_SCHEMA = writer.QUESTION_SCHEMA

PARAPHRASE_PROMPT = """Below is a question a user asked a data analyst. Rewrite it the way a different colleague
might ask for exactly the same thing.

- Use different wording and sentence structure, not just one or two swapped words.
- Keep the meaning exactly: every number, date, name, value and condition stays, and nothing is added or
  dropped. The rewritten question must have the same answer as the original.
- Don't make it more or less specific, and don't add an explanation.
- Don't mention table or column names, SQL or databases. Don't use relative dates such as "last month" or
  "today".

<question>
{question}
</question>"""


def read(set_dir: Path) -> list[dict]:
    """The set's variants; none if it has no variants file."""
    path = set_dir / FILE
    return refuse_rule_probes(read_jsonl(path), path) if path.exists() else []


def with_variants(set_dir: Path) -> list[dict]:
    """The main set's questions followed by its variants: what `run` and `grade` work on."""
    return read_jsonl(set_dir / "questions.jsonl") + read(set_dir)


def is_variant(question: dict) -> bool:
    return bool(question.get("variant_of"))


def _rank(*parts: object) -> str:
    return hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()


def eligible(question: dict) -> str | None:
    """Why a question can't get variants, or None if it can."""
    if question.get("held_out"):
        return "held_out"
    if is_variant(question):
        return "is_variant"
    return None


def kinds_for(question: dict) -> tuple[str, ...]:
    """The variant kinds a question gets. A question that expects an abstention gets only a typo: rewording
    an ambiguous or unanswerable question can remove the ambiguity its expected behavior depends on, and a
    typo keeps it (agreed with the user)."""
    return KINDS if question.get("expected_behavior") == "answer" else ("typo",)


def select(questions: list[dict], fraction: float = FRACTION, seed: int = 0) -> list[dict]:
    """The questions that get variants: floor(fraction x eligible), allocated across primary groups in
    proportion to their size (largest remainder, ties by group name), the highest-ranked within each group,
    in set order."""
    pool = [q for q in questions if eligible(q) is None]
    total = math.floor(fraction * len(pool) + 1e-9)
    by_group: dict[str, list[dict]] = {}
    for q in pool:
        by_group.setdefault(str(q.get("primary_group")), []).append(q)
    quota = sampling.proportional({g: len(qs) for g, qs in by_group.items()}, total)
    chosen = {q["id"] for g, qs in by_group.items()
              for q in sorted(qs, key=lambda q: _rank(seed, q["id"]))[:quota[g]]}
    return [q for q in questions if q["id"] in chosen]


# Keyboard neighbors (QWERTY) for substitution typos.
_NEIGHBORS = {
    "a": "qwsz", "b": "vghn", "c": "xdfv", "d": "serfcx", "e": "wsdr", "f": "drtgvc", "g": "ftyhbv",
    "h": "gyujnb", "i": "ujko", "j": "huikmn", "k": "jiolm", "l": "kop", "m": "njk", "n": "bhjm", "o": "iklp",
    "p": "ol", "q": "wa", "r": "edft", "s": "awedxz", "t": "rfgy", "u": "yhji", "v": "cfgb", "w": "qase",
    "x": "zsdc", "y": "tghu", "z": "asx",
}
# Words a typo may touch: lowercase letters only, four or more, not joined to digits, apostrophes or other
# word characters. Capitalized words (names, sentence starts) and acronyms are left alone.
_WORD = re.compile(r"(?<![\w'])[a-z]{4,}(?![\w'])")
_QUOTED = re.compile(r"\"[^\"]*\"|'[^']*'|“[^”]*”|‘[^’]*’")
EDITS = ("swap", "drop", "double", "neighbor")


def _typo_word(word: str, h: str) -> tuple[str, str]:
    """One edit to word, chosen by the hex digest h, never to its first letter. Returns (typo, edit)."""
    n = int(h, 16)
    edit = EDITS[n % len(EDITS)]
    i = 1 + (n // 4) % (len(word) - 1)  # 1 .. len-1
    if edit == "swap":
        i = min(i, len(word) - 2)
        if word[i] == word[i + 1]:
            edit = "drop"
        else:
            return word[:i] + word[i + 1] + word[i] + word[i + 2:], edit
    if edit == "drop":
        return word[:i] + word[i + 1:], edit
    if edit == "double":
        return word[:i] + word[i] + word[i:], edit
    options = _NEIGHBORS.get(word[i], "")
    return word[:i] + options[(n // 64) % len(options)] + word[i + 1:], edit


def typo(text: str, seed: int, qid: str, attempt: int = 0) -> tuple[str, list[dict]]:
    """The text with one typo per 8 eligible words (at least 1, at most 3), deterministic for (seed, id,
    attempt). Returns (text, edits); the text is unchanged and edits empty if no word is eligible."""
    quoted = [m.span() for m in _QUOTED.finditer(text)]
    words = [m for m in _WORD.finditer(text) if not any(a <= m.start() < b for a, b in quoted)]
    if not words:
        return text, []
    count = min(3, 1 + len(words) // 8)
    picked = sorted(sorted(words, key=lambda m: _rank(seed, qid, attempt, "word", m.start()))[:count],
                    key=lambda m: m.start())
    out, edits, last = [], [], 0
    for m in picked:
        new, edit = _typo_word(m.group(0), _rank(seed, qid, attempt, "edit", m.start()))
        out += [text[last:m.start()], new]
        edits.append({"word": m.group(0), "typo": new, "edit": edit})
        last = m.end()
    return "".join(out) + text[last:], edits


TYPO_ATTEMPTS = 5


@dataclass
class Made:
    """What `make` produced: the variants, their build log entries, owner-review queue entries, and the
    summary for build_config.json."""

    variants: list[dict] = field(default_factory=list)
    log: list[dict] = field(default_factory=list)
    review_queue: list[dict] = field(default_factory=list)
    config: dict = field(default_factory=dict)


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _when(question: dict) -> dt.datetime:
    src = question.get("source") or {}
    as_of = src.get("as_of")
    return writer.as_of(src.get("timestamp"), dt.date.fromisoformat(as_of) if as_of else dt.date.today())


def make(questions: list[dict], llm: LLM, round_trip: checks.RoundTrip, schema: dict[str, list[str]], *,
         fraction: float = FRACTION, seed: int = 0, model: str = PARAPHRASE_MODEL,
         dialect: str | None = None) -> Made:
    """Variants of the selected questions (`select`), each checked; see the module docstring.

    `schema` is the engine's table -> columns, for the question_text check. `round_trip` is the builder's
    round trip, run on paraphrases of SQL questions. A variant that fails question_text or not_duplicate is
    left out and logged; its source isn't replaced, so it may end up with only one variant."""
    made = Made()
    skipped: dict[str, int] = {}
    for q in questions:
        why = eligible(q)
        if why:
            skipped[why] = skipped.get(why, 0) + 1
    sources = select(questions, fraction, seed)
    schema_tables, schema_columns = set(schema), {c for cols in schema.values() for c in cols}
    excluded: dict[str, int] = {}
    written = {k: 0 for k in KINDS}
    paraphrase_cost = round_trip_cost = 0.0
    by_group: dict[str, int] = {}
    accepted: list[dict] = []  # variants so far, so two can't duplicate each other

    for src in sources:
        by_group[str(src.get("primary_group"))] = by_group.get(str(src.get("primary_group")), 0) + 1
        gold = src.get("gold") or {}
        is_sql = gold.get("kind") == "sql"
        tables, names = writer.sql_names(gold["sql"], dialect) if is_sql else (set(), set())
        # Every other main question and other sources' variants (a copy, taken before this source's own
        # variants are accepted): resembling its own source is the point of a variant, not a duplicate.
        others = [o for o in questions if o["id"] != src["id"] and not o.get("held_out")] + accepted

        def text_check(text: str) -> tuple[str, str] | None:
            """(check, reason) for a variant text that fails question_text or not_duplicate, else None."""
            bad = writer.check(text, tables | schema_tables, names | schema_columns)
            if bad:
                return "question_text", bad
            if _words(text) == _words(src["text"]):
                return "not_duplicate", f"same words as its source {src['id']}"
            twin = next((o["id"] for o in others if _words(text) == _words(o["text"])), None)
            if twin is None and is_sql:
                twin = checks.duplicate_of(text, gold, [o for o in others if (o.get("gold") or {}).get("kind") == "sql"])
            if twin:
                return "not_duplicate", f"duplicate of {twin}"
            return None

        for kind in kinds_for(src):
            vid = f"{src['id']}-{kind}"
            entry = {"id": vid, "variant_of": src["id"], "variant_kind": kind,
                     "primary_group": src.get("primary_group")}
            detail: dict
            if kind == "paraphrase":
                done = llm.complete(purpose="paraphrase", subject=src["text"],
                                    prompt=PARAPHRASE_PROMPT.format(question=src["text"]),
                                    schema=PARAPHRASE_SCHEMA, model=model)
                paraphrase_cost += done.cost_usd
                text = (done.output.get("question") or "").strip()
                detail = {"model": model}
                entry["paraphrase_cost_usd"] = done.cost_usd
                failed = ("question_text", "paraphrase is empty") if not text else text_check(text)
            else:
                failed = ("question_text", "no word a typo may change")
                text, edits = src["text"], []
                for attempt in range(TYPO_ATTEMPTS):
                    text, edits = typo(src["text"], seed, src["id"], attempt)
                    if not edits:
                        break
                    failed = text_check(text)
                    if failed is None:
                        detail = {"edits": edits, "attempt": attempt}
                        break
            if failed:
                excluded[failed[0]] = excluded.get(failed[0], 0) + 1
                made.log.append({**entry, "status": "variant_excluded", "check": failed[0], "reason": failed[1],
                                 "question": text})
                continue

            # The gold checks are the source's (same query, same result); the text checks are the variant's own.
            results = {c: {**r, "inherited_from": src["id"]} for c, r in (src.get("checks") or {}).items()}
            results.update({"question_text": {"passed": True}, "not_duplicate": {"passed": True}})
            review: list[str] = []
            if kind == "paraphrase":
                if is_sql:
                    rt = round_trip(text, gold, _when(src), use_catalog="catalog" in (src.get("writer_inputs") or []))
                    round_trip_cost += rt.cost_usd
                    entry["round_trip_cost_usd"] = rt.cost_usd
                    results["round_trip"] = {"passed": rt.passed, **({} if rt.passed else {"reason": rt.reason}),
                                             "model": round_trip.model, "inputs": rt.inputs, "sql": rt.sql}
                    review = [] if rt.passed else ["paraphrase_round_trip"]
                else:
                    # Nothing checks a text question's paraphrase automatically, so a data owner must.
                    results.pop("round_trip", None)
                    review = ["paraphrase_unchecked"]
                status = "needs-owner-review" if review else "auto-checked"
            else:
                status = src.get("verification_status")
            ordered = {c: results[c] for c in checks.CHECKS if c in results}
            variant = {**src, "id": vid, "text": text, "variant_of": src["id"], "variant_kind": kind,
                       "variant": detail, "verification_status": status,
                       "checks": {**ordered, **{c: r for c, r in results.items() if c not in ordered}},
                       "owner_review": {"queued": bool(review), "reasons": review}}
            if review:
                made.review_queue.append({"id": vid, "reasons": review, "variant_of": src["id"]})
            made.variants.append(variant)
            accepted.append(variant)
            written[kind] += 1
            made.log.append({**entry, "status": "variant_included", "owner_review": bool(review)})

    made.config = {"file": FILE, "fraction": fraction, "seed": seed, "kinds": list(KINDS),
                   "paraphrase_model": model, "eligible": len(questions) - sum(skipped.values()),
                   "skipped": skipped, "sources": len(sources), "sources_by_group": dict(sorted(by_group.items())),
                   "written": written, "excluded": excluded, "paraphrase_cost_usd": paraphrase_cost,
                   "round_trip_cost_usd": round_trip_cost}
    return made


def write(out_dir: Path, variants: list[dict]) -> None:
    """Always written, empty when there are none, so a rebuilt set never keeps stale variants."""
    write_jsonl(out_dir / FILE, variants)
