# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The seam where each candidate question gets its primary group.

A grouper takes every candidate (`querylog.Candidate`: one query fingerprint's
representative SQL plus nearby text, never AWS Context) at once and returns a
`Grouping` per fingerprint: its primary group, or None when it can't tell, and
secondary tags. `build_set` calls it on every human fingerprint before sampling,
because traffic share and stratified sampling both need the whole population
grouped. It takes them all at once so the LLM grouper can batch its calls.

`LlmGrouper` is the real one. `no_grouping` puts everything in one stratum, and
`per_candidate` turns a function of one candidate into a grouper.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from context_evals import models
from context_evals.llm import LLM
from context_evals.querylog import Candidate

# The question groups, hardest first (eval-design §2). Unanswerable and ambiguous share the top rank; a
# question can't really be both, and listing order breaks the tie.
GROUPS = ("unanswerable", "ambiguous", "sql-plus-documents", "documents", "business-rule",
          "governed-metric", "join", "single-table")
GROUPER_MODEL = "sonnet"
GROUP_BATCH = 25  # candidates per LLM call; every human fingerprint is grouped, so one call each is too dear


@dataclass(frozen=True)
class Grouping:
    primary: str | None
    secondary: tuple[str, ...] = ()


def from_capabilities(capabilities: Sequence[str]) -> Grouping:
    """The primary group is the hardest capability needed; the others are secondary tags, hardest first."""
    ranked = sorted({c for c in capabilities if c in GROUPS}, key=GROUPS.index)
    return Grouping(ranked[0], tuple(ranked[1:])) if ranked else Grouping(None)


GROUP_SCHEMA = {
    "type": "object",
    "properties": {"items": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "integer"},
                       "capabilities": {"type": "array", "items": {"type": "string", "enum": list(GROUPS)}}},
        "required": ["id", "capabilities"],
        "additionalProperties": False}}},
    "required": ["items"],
    "additionalProperties": False,
}


GROUP_PROMPT = """Each item below is a query a user ran against their company's data warehouse, with any text
found near it (a ticket, chat message or dashboard title). For each item, list every capability a data
analyst would need to answer the question the user was asking:

- single-table: a lookup, filter or aggregate over one table
- join: combining two or more tables
- governed-metric: a business metric with an official definition (revenue, utilization, churn, ...)
- business-rule: a company-specific rule or policy that decides which rows count or how (exclusions,
  status codes, thresholds, effective dates)
- documents: facts found only in documents, not in the data
- sql-plus-documents: combining data with facts from documents
- ambiguous: the question could reasonably mean different things, so the analyst should ask
- unanswerable: the data can't answer it

Answer with one entry per item, using the item's id.

{items}"""


def _prompt(batch: Sequence[Candidate]) -> str:
    items = []
    for i, c in enumerate(batch):
        item = f"<item id=\"{i + 1}\">\n<sql>\n{c.sql}\n</sql>\n"
        if c.nearby_text:
            item += f"<text>\n{c.nearby_text}\n</text>\n"
        items.append(item + "</item>")
    return GROUP_PROMPT.format(items="\n".join(items))


class LlmGrouper:
    """Groups candidates with an LLM, `batch_size` per call. The LLM lists the capabilities each one
    needs; the code picks the primary group by precedence, so the order is applied the same way every
    time. A candidate the LLM leaves out, or gives no known group, is ungrouped (primary group None)."""

    def __init__(self, llm: LLM, model: str = GROUPER_MODEL, batch_size: int = GROUP_BATCH) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        # Pinned before any call (#28); the config records the name as given and the ID.
        self.llm, self.model, self.batch_size = llm, models.resolve(model), batch_size
        self.config = {"kind": "llm", "model": model, "model_id": self.model, "batch_size": batch_size}
        self.stats = {"calls": 0, "cost_usd": 0.0, "ungrouped": 0}

    def __call__(self, candidates: Sequence[Candidate]) -> dict[str, Grouping]:
        out: dict[str, Grouping] = {}
        candidates = list(candidates)
        for start in range(0, len(candidates), self.batch_size):
            batch = candidates[start:start + self.batch_size]
            # The subject keys replay: the batch's fingerprints, one per line.
            done = self.llm.complete(purpose="group", subject="\n".join(c.fingerprint for c in batch),
                                     prompt=_prompt(batch), schema=GROUP_SCHEMA, model=self.model)
            self.stats["calls"] += 1
            self.stats["cost_usd"] += done.cost_usd
            for item in done.output.get("items", []):
                i = item.get("id")
                if isinstance(i, int) and 1 <= i <= len(batch) and batch[i - 1].fingerprint not in out:
                    out[batch[i - 1].fingerprint] = from_capabilities(item.get("capabilities", []))
            for c in batch:
                out.setdefault(c.fingerprint, Grouping(None))
        self.stats["ungrouped"] += sum(1 for c in candidates if out[c.fingerprint].primary is None)
        return out


Grouper = Callable[[Sequence[Candidate]], "dict[str, Grouping]"]


def per_candidate(fn: Callable[[Candidate], str | None]) -> Grouper:
    """A grouper from a function giving one candidate's primary group (no secondary tags)."""

    def grouper(candidates: Sequence[Candidate]) -> dict[str, Grouping]:
        return {c.fingerprint: Grouping(fn(c)) for c in candidates}

    grouper.__name__ = getattr(fn, "__name__", "per_candidate")
    return grouper


def no_grouping(candidates: Sequence[Candidate]) -> dict[str, Grouping]:
    return {c.fingerprint: Grouping(None) for c in candidates}


def describe(grouper: Grouper) -> dict | str:
    """What build_config.json records about the grouper."""
    return getattr(grouper, "config", None) or getattr(grouper, "__name__", repr(grouper))
