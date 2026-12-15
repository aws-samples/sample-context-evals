# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""tallgrass-generate: write the synthetic benchmark business.

  tallgrass-generate [--seed N] [--scale S] [--out DIR]

The output directory (default results/synthetic/tallgrass-seed<N>-scale<S>,
git-ignored) holds:

  tallgrass.duckdb            every table, for --sql duckdb:<path>
  tables/<table>.parquet      the same tables, byte-identical for a seed
  catalog.json                table and column descriptions and tags (arm B)
  documents/                  Markdown policy documents, memos and ticket threads (arms C, D)
  metrics/metrics.yaml        governed metric definitions (arm E)
  hidden/knowledge_map.json   which source states which rule, and each table's role
  hidden/physical_names.json  the clean core's names and their physical (obfuscated) names
  manifest.json               seed, scale and row counts

Never give hidden/ to the persona generator or the question writer.

The warehouse holds only physical names (ord_hdr, c_stat_cd): the 18 core
tables, governed and conflicting metric tables, distractor copies and
adjacent-domain tables, 211 in all. Scale 1.0 is full size, about 5.7M invoice
lines (about 80 seconds); 0.01 runs in about a second.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from context_evals.synthetic import generate, naming


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="tallgrass-generate", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--scale", type=float, default=1.0, help="1.0 = full size (about 5.7M invoice lines)")
    p.add_argument("--out", type=Path, default=None, help="output directory")
    args = p.parse_args(argv)
    out = args.out or Path("results") / "synthetic" / f"tallgrass-seed{args.seed}-scale{args.scale:g}"
    started = time.monotonic()
    manifest = generate(out, seed=args.seed, scale=args.scale)
    counts = manifest["row_counts"]
    print(f"wrote {out} in {time.monotonic() - started:.1f}s: {len(counts)} tables, "
          f"{sum(counts.values()):,} rows")
    print("core tables:")
    for clean, table in naming.TABLES.items():
        print(f"  {table:<12} {clean:<20} {counts[table]:>10,}")


if __name__ == "__main__":
    main()
