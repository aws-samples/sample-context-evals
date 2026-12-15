# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

from __future__ import annotations

import json
from pathlib import Path

# Every rule-probe record (#3) carries this key, set to true. Rule probes are design-time checks on the synthetic
# benchmark, never eval questions, so the eval-set readers refuse any record that has it.
RULE_PROBE_KEY = "rule_probe"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))


def refuse_rule_probes(records: list[dict], path: Path) -> list[dict]:
    """Return `records`, or stop if any is a rule probe: probes must never become, or feed, eval questions."""
    probes = [n for n, r in enumerate(records, 1) if isinstance(r, dict) and r.get(RULE_PROBE_KEY)]
    if probes:
        raise SystemExit(f"{path} holds rule probes (line {probes[0]}); rule probes are design-time checks on the "
                         "rules, never eval questions or their sources")
    return records
