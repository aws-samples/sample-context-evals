# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Read and check one tallgrass-generate output directory.

The directory (results/synthetic/tallgrass-seed<N>-scale<S>/) holds tables/*.parquet,
catalog.json, documents/, metrics/, hidden/ and manifest.json. Only tables/,
documents/ and metrics/metrics.yaml are uploaded. hidden/ holds the knowledge
map, which must never reach AWS: nothing here ever reads from it, and every
upload path that resolves inside it is refused.
"""

from __future__ import annotations

import atexit
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from tallgrass_infra import names

HIDDEN = "hidden"


class GeneratorOutputError(ValueError):
    pass


@dataclass(frozen=True)
class GeneratorOutput:
    root: Path
    catalog: dict
    manifest: dict

    @property
    def tables_dir(self) -> Path:
        return self.root / "tables"

    @property
    def documents_dir(self) -> Path:
        return self.root / "documents"

    @property
    def metrics_file(self) -> Path:
        return self.root / "metrics" / "metrics.yaml"

    @property
    def table_names(self) -> list[str]:
        return sorted(self.catalog["tables"])

    @property
    def label(self) -> str:
        """seed<N>-scale<S>, from the manifest."""
        return f"seed{self.manifest['seed']}-scale{self.manifest['scale']:g}"


def read(root: str | Path) -> GeneratorOutput:
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise GeneratorOutputError(f"generator output directory not found: {root}")
    for name in ("catalog.json", "manifest.json", "tables", "documents", "metrics/metrics.yaml"):
        if not (root / name).exists():
            raise GeneratorOutputError(f"{root} is missing {name}; run tallgrass-generate first")
    catalog = json.loads((root / "catalog.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    out = GeneratorOutput(root, catalog, manifest)
    parquet = {p.stem for p in out.tables_dir.glob("*.parquet")}
    missing = set(out.table_names) - parquet
    extra = parquet - set(out.table_names)
    if missing or extra:
        raise GeneratorOutputError(
            f"tables/ and catalog.json disagree: missing parquet {sorted(missing)}, "
            f"parquet not in the catalog {sorted(extra)}"
        )
    _check_not_hidden(out, out.documents_dir)
    if not out.metrics_file.is_file() or _is_hidden(out, out.metrics_file):
        raise GeneratorOutputError(f"refusing to upload {out.metrics_file}: not a file outside {HIDDEN}/")
    return out


def _is_hidden(out: GeneratorOutput, path: Path) -> bool:
    hidden = (out.root / HIDDEN).resolve()
    resolved = path.resolve()
    return resolved == hidden or hidden in resolved.parents


def _check_not_hidden(out: GeneratorOutput, directory: Path) -> None:
    """Refuse a directory that is, or contains anything that resolves into, hidden/."""
    if _is_hidden(out, directory):
        raise GeneratorOutputError(f"refusing to upload {directory}: it is inside {HIDDEN}/")
    for dirpath, dirnames, filenames in os.walk(directory, followlinks=True):
        for name in dirnames + filenames:
            p = Path(dirpath) / name
            if _is_hidden(out, p):
                raise GeneratorOutputError(f"refusing to upload {p}: it resolves inside {HIDDEN}/")


def staged_tables_dir(out: GeneratorOutput) -> Path:
    """A directory laid out as <table>/<table>.parquet, one folder per table.

    Athena needs one S3 folder per table, and the generator writes them side by
    side, so this builds that layout from symlinks (the asset step follows them)
    in a temporary directory. CDK copies the asset into cdk.out during synth.
    """
    staging = Path(tempfile.mkdtemp(prefix="tallgrass-tables-"))
    atexit.register(shutil.rmtree, staging, True)
    for name in out.table_names:
        src = (out.tables_dir / f"{name}.parquet").resolve()
        if _is_hidden(out, src):
            raise GeneratorOutputError(f"refusing to upload {src}: it is inside {HIDDEN}/")
        (staging / name).mkdir()
        (staging / name / f"{name}.parquet").symlink_to(src)
    return staging


def tree_bytes(path: str | Path) -> int:
    """Total size of the files under `path`, following symlinks (as the asset step does)."""
    total = 0
    for dirpath, _, filenames in os.walk(path, followlinks=True):
        for name in filenames:
            total += (Path(dirpath) / name).stat().st_size
    return total


def staged_metrics_dir(out: GeneratorOutput) -> Path:
    """A directory holding only the metrics YAML, as names.METRICS_OBJECT.

    The metrics knowledge base indexes only this file, so nothing else from
    metrics/ is staged. The name ends in .txt because Bedrock knowledge bases
    don't list .yaml as a supported file type; the bytes are unchanged.
    """
    src = out.metrics_file.resolve()
    if not src.is_file() or _is_hidden(out, src):
        raise GeneratorOutputError(f"refusing to upload {src}: not a file outside {HIDDEN}/")
    staging = Path(tempfile.mkdtemp(prefix="tallgrass-metrics-"))
    atexit.register(shutil.rmtree, staging, True)
    (staging / names.METRICS_OBJECT).symlink_to(src)
    return staging
