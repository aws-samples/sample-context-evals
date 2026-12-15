# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Seeded generator for the synthetic benchmark business, Tallgrass Equipment Rental.

The business is specified in docs/eval-design.md ("Synthetic benchmark
business"). The simulation builds the clean core (issue #15): 18 tables with
data, written under obfuscated physical names (naming.py). Issue #17 adds the
mess: governed and conflicting metric tables (marts.py), distractor copies
(distractors.py) and adjacent-domain tables (adjacent.py), 211 tables in all,
plus stale documents and a corpus of about 40 Markdown documents (corpus.py).
The catalog, the metrics YAML and the knowledge map describe all of it.
Personas (#18) build on this output.

    generate(out_dir, seed=0, scale=1.0)

`scale=1.0` is full size (about 5.7M invoice lines); tests use about 0.01.
"""

from __future__ import annotations

import json
from pathlib import Path

from context_evals.synthetic import adjacent, distractors, knowledge, marts, naming, schema
from context_evals.synthetic.documents import documents
from context_evals.synthetic.metrics import metrics_yaml
from context_evals.synthetic.profile import END, START
from context_evals.synthetic.simulate import simulate
from context_evals.synthetic.write import TableSink

GENERATOR_VERSION = 2


def generate(out_dir: str | Path, *, seed: int = 0, scale: float = 1.0) -> dict:
    """Write the benchmark to `out_dir`. Returns the manifest."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    side = adjacent.tables()
    sink = TableSink(out_dir, {**{t.name: schema.physical(t) for t in schema.TABLES},
                               **{t.name: t for t, _ in side}})
    simulate(seed, scale, sink)
    for t, _ in side:
        sink.add_all(t.name, adjacent.rows(seed, t))
    counts = sink.close(marts.marts() + [d for d, _ in distractors.distractors()])
    _write_json(out_dir / "catalog.json", sink.catalog)
    _write_json(out_dir / "hidden" / "physical_names.json", naming.names())
    for rel, (_, text) in documents().items():
        (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        (out_dir / rel).write_text(text)
    (out_dir / "metrics").mkdir(exist_ok=True)
    (out_dir / "metrics" / "metrics.yaml").write_text(metrics_yaml())
    _write_json(out_dir / "hidden" / "knowledge_map.json", knowledge.knowledge_map())
    manifest = {
        "generator": "tallgrass",
        "generator_version": GENERATOR_VERSION,
        "seed": seed,
        "scale": scale,
        "history": {"start": START.isoformat(), "end": END.isoformat()},
        "row_counts": counts,
    }
    _write_json(out_dir / "manifest.json", manifest)
    return manifest


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
