# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""What the checks of a grader against people's grades share: the judge's (#13, `judge_validation`) and the
result-set matcher's (#33, `matcher_validation`). Each draws a seeded, stratified sample of a graded run's
answers into a CSV, takes people's grades back from it and records an estimate, with an interval, in a per-set
ledger that `report` reads."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable


def key(o: dict) -> str:
    """An answer's key in a run: question, arm, model and trial."""
    return f"{o['question_id']}|{o['arm']}|{o['model']}|{o['trial']}"


def cell(row: dict, col: str) -> str:
    return (row.get(col) or "").replace("\r\n", "\n").strip()


def read_csv(path: Path, required: Iterable[str], kind: str) -> list[dict]:
    """The rows of a CSV people edited, refusing one without the `required` columns. A spreadsheet may add a
    byte-order mark, which is accepted."""
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = [c for c in required if c not in (reader.fieldnames or [])]
        if missing:
            raise SystemExit(f"{path} isn't a {kind} file: missing columns {', '.join(missing)}")
        return list(reader)


def ledger(path: Path) -> list[dict]:
    return json.loads(path.read_text())["validations"] if path.exists() else []


def record(path: Path, entry: dict, same: tuple[str, ...]) -> None:
    """Add `entry` to the ledger at `path`, replacing in place an entry that agrees with it on every field in
    `same` (a re-import of the same validation)."""
    entries = ledger(path)
    match = [i for i, e in enumerate(entries) if all(e.get(f) == entry.get(f) for f in same)]
    if match:
        entries[match[0]] = entry
    else:
        entries.append(entry)
    path.write_text(json.dumps({"validations": entries}, indent=1) + "\n")


def is_final(run_dir: Path) -> bool:
    path = run_dir / "run_config.json"
    return path.exists() and bool(json.loads(path.read_text()).get("final"))
