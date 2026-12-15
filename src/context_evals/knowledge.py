# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Knowledge sources read from files: the data catalog (arm B), the documents (arm C) and the metrics YAML (arm E).

The formats are the ones the synthetic generator writes (`catalog.json`,
`documents/` and `metrics/metrics.yaml`). Real backends plug in behind the same methods: `glue.GlueCatalog`
for the catalog (DataZone could too).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from pathlib import Path


class FileCatalog:
    """A data catalog from a `catalog.json`: table and column descriptions, and an optional glossary.

        {"database": ..., "tables": {name: {"description": ..., "columns": {name: {"type": ..., "description": ...}}}},
         "glossary": {term: definition}}

    It stands in for the Glue Data Catalog, so its calls are counted and priced as the Glue calls they replace.
    """

    LIST_API = "glue:GetTables"
    DESCRIBE_API = "glue:GetTable"

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        raw = self.path.read_text()
        data = json.loads(raw)
        if not isinstance(data.get("tables"), dict):
            raise SystemExit(f"{self.path}: not a catalog (expected a 'tables' object)")
        self.tables: dict[str, dict] = data["tables"]
        self.glossary: dict[str, str] = dict(data.get("glossary") or {})
        self._sha256 = hashlib.sha256(raw.encode()).hexdigest()

    def describe(self) -> dict:
        """What the run config records about arm B's catalog. The hash makes a resume with another catalog fail."""
        return {"tables": len(self.tables), "glossary_terms": len(self.glossary), "sha256": self._sha256}

    def list_tables(self) -> dict:
        out: dict = {"tables": {n: t.get("description", "") for n, t in self.tables.items()}}
        if self.glossary:
            out["glossary"] = self.glossary
        return out

    def describe_table(self, name: str) -> dict | None:
        t = self.tables.get(name)
        if t is None:
            return None
        return {"table": name, "description": t.get("description", ""), "columns": t.get("columns", {})}


_PARAMETER = re.compile(r"\{\{\s*(\w+)\s*\}\}")


class MetricsLayer:
    """Arm E's semantic layer: a metrics YAML in the synthetic generator's format (dbt MetricFlow style).

        {"semantic_models": [{"name": ..., "measures": [{"name": ...}], ...}],
         "metrics": [{"name": ..., "label": ..., "description": ..., "type": ..., "type_params": {...},
                      "meta": {"parameters": {name: {"type": ..., "default": ...}}, "sql": ...}}]}

    It serves the file's definitions as they are, adding and dropping none, so arm E holds the same governed
    definitions AWS Context ingests from the same file. `meta.sql` is each metric's query, already in the
    warehouse's names; compiling it only fills in its `{{ name }}` parameters. Calls are counted and priced
    as semantic-layer lookups.
    """

    LIST_API = "semantic-layer:ListMetrics"
    GET_API = "semantic-layer:GetMetric"

    def __init__(self, path: str | Path) -> None:
        import yaml

        self.path = Path(path)
        raw = self.path.read_text()
        try:
            data = yaml.safe_load(raw)
        except yaml.YAMLError as e:
            raise SystemExit(f"{self.path}: not valid YAML: {e}") from e
        if not isinstance(data, dict) or not isinstance(data.get("metrics"), list):
            raise SystemExit(f"{self.path}: not a metrics YAML (expected a 'metrics' list)")
        data = json.loads(json.dumps(data, default=str))  # tool results are JSON; unquoted YAML dates become ISO text
        self.metrics: dict[str, dict] = {}
        for m in data["metrics"]:
            if not isinstance(m, dict) or not m.get("name"):
                raise SystemExit(f"{self.path}: every metric needs a name")
            if m["name"] in self.metrics:
                raise SystemExit(f"{self.path}: metric {m['name']!r} is defined twice")
            self.metrics[m["name"]] = m
        self.semantic_models: list[dict] = list(data.get("semantic_models") or [])
        self._sha256 = hashlib.sha256(raw.encode()).hexdigest()

    def describe(self) -> dict:
        """What the run config records about arm E's YAML. The hash makes a resume with another YAML fail."""
        return {"metrics": len(self.metrics), "semantic_models": len(self.semantic_models), "sha256": self._sha256}

    def list_metrics(self) -> dict:
        return {"metrics": [{k: m[k] for k in ("name", "label", "type", "description") if k in m}
                            for m in self.metrics.values()]}

    def get_metric(self, name: str, parameters: dict | None = None) -> dict | None:
        """The metric's definition as the YAML has it, the semantic models holding the measures it uses, and its
        SQL compiled: each `{{ name }}` filled from `parameters`, else from the parameter's declared default.
        Placeholders with neither stay in the SQL and are listed in `unresolved_parameters`."""
        metric = self.metrics.get(name)
        if metric is None:
            return None
        meta = metric.get("meta") or {}
        sql = str(meta.get("sql", ""))
        declared = meta.get("parameters") or {}
        in_sql = list(dict.fromkeys(_PARAMETER.findall(sql)))
        given = dict(parameters or {})
        unknown = sorted(set(given) - set(in_sql))
        if unknown:
            raise ValueError(f"metric {name!r} has no parameters {unknown}; its SQL takes {in_sql}")
        values = {p: given[p] if p in given else (declared.get(p) or {}).get("default") for p in in_sql}
        for p, v in values.items():
            if v is not None and (declared.get(p) or {}).get("type") == "date":
                try:
                    dt.date.fromisoformat(str(v))
                except ValueError as e:
                    raise ValueError(f"parameter {p!r} must be an ISO date (YYYY-MM-DD), not {v!r}") from e
        compiled = _PARAMETER.sub(lambda m: str(values[m.group(1)]) if values[m.group(1)] is not None
                                  else m.group(0), sql)
        return {"definition": metric, "semantic_models": self._models_for(metric),
                "compiled_sql": compiled,
                "parameters_used": {p: v for p, v in values.items() if v is not None},
                "unresolved_parameters": [p for p, v in values.items() if v is None]}

    def _models_for(self, metric: dict) -> list[dict]:
        """The semantic models holding a measure the metric uses, directly or through the metrics it derives
        from, in the YAML's order."""
        measures: set[str] = set()
        seen: set[str] = set()

        def walk(m: dict) -> None:
            if m["name"] in seen:
                return
            seen.add(m["name"])
            params = m.get("type_params") or {}
            refs = [params.get(k) for k in ("measure", "numerator", "denominator")]
            refs += list(params.get("metrics") or [])
            for ref in refs:
                ref_name = ref.get("name") if isinstance(ref, dict) else ref
                if not ref_name:
                    continue
                if ref_name in self.metrics:
                    walk(self.metrics[ref_name])
                else:
                    measures.add(ref_name)

        walk(metric)
        return [sm for sm in self.semantic_models
                if any(ms.get("name") in measures for ms in sm.get("measures") or [])]


DOCUMENT_SUFFIXES = (".md", ".txt")
# Arm C's cap on the documents block in the system prompt (docs/eval-design.md section 3).
DOCUMENT_CAP_TOKENS = 100_000
CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    """A rough token count (4 characters a token), so the cap needs no tokenizer or model call."""
    return -(-len(text) // CHARS_PER_TOKEN)


def _block(documents: dict[str, str], intro: str = "") -> str:
    parts = [f'<document path="{path}">\n{text.rstrip()}\n</document>' for path, text in documents.items()]
    return "<documents>\n" + (intro + "\n" if intro else "") + "\n".join(parts) + "\n</documents>\n"


class DocumentSet:
    """Arm C's documents: every `.md` and `.txt` file under a directory, recursively, in path order.

    Paths are relative to the directory, with `/` separators, so a prompt doesn't depend on where it lives.
    If the documents are over the token cap, a person picks the subset to use (`subset`: a file listing
    relative paths, one a line, `#` comments allowed), and the set is flagged truncated. A subset is only
    accepted when it's needed, and it must fit under the cap.
    """

    def __init__(self, root: str | Path, subset: str | Path | None = None,
                 cap_tokens: int = DOCUMENT_CAP_TOKENS) -> None:
        self.root = Path(root)
        self.cap_tokens = cap_tokens
        self.subset_file = Path(subset) if subset else None
        if not self.root.is_dir():
            raise SystemExit(f"--documents {self.root}: not a directory")
        files = sorted(p for p in self.root.rglob("*") if p.is_file() and p.suffix in DOCUMENT_SUFFIXES)
        self.all_documents: dict[str, str] = {p.relative_to(self.root).as_posix(): p.read_text() for p in files}
        if not self.all_documents:
            raise SystemExit(f"--documents {self.root}: no {' or '.join(DOCUMENT_SUFFIXES)} files")
        total = estimate_tokens(_block(self.all_documents))

        if self.subset_file is None:
            if total > cap_tokens:
                raise SystemExit(
                    f"--documents {self.root}: about {total} tokens, over the {cap_tokens}-token cap. Have a "
                    f"person pick the documents to use and list them in a file for --documents-subset.")
            self.documents = dict(self.all_documents)
        else:
            if total <= cap_tokens:
                raise SystemExit(f"--documents {self.root}: every document fit under the cap (about {total} "
                                 f"tokens); drop --documents-subset so arm C uses them all")
            picked = [ln.strip() for ln in self.subset_file.read_text().splitlines()
                      if ln.strip() and not ln.strip().startswith("#")]
            missing = [p for p in picked if p not in self.all_documents]
            if missing:
                raise SystemExit(f"--documents-subset {self.subset_file}: not under {self.root}: {missing}")
            self.documents = {p: t for p, t in self.all_documents.items() if p in set(picked)}
            used = estimate_tokens(_block(self.documents))
            if used > cap_tokens:
                raise SystemExit(f"--documents-subset {self.subset_file}: about {used} tokens, still over the "
                                 f"{cap_tokens}-token cap; pick fewer documents")
        self.tokens = estimate_tokens(_block(self.documents))

    @property
    def truncated(self) -> bool:
        return len(self.documents) < len(self.all_documents)

    def prompt_block(self, intro: str = "") -> str:
        return _block(self.documents, intro)

    def describe(self) -> dict:
        """What the run config records about arm C's documents, including the truncation flag for the report."""
        return {
            "truncated": self.truncated,
            "documents_used": len(self.documents),
            "documents_total": len(self.all_documents),
            "omitted": [p for p in self.all_documents if p not in self.documents],
            "tokens": self.tokens,
            "token_cap": self.cap_tokens,
            "token_estimate": f"{CHARS_PER_TOKEN} characters a token",
            "sha256": hashlib.sha256(_block(self.documents).encode()).hexdigest(),
        }
