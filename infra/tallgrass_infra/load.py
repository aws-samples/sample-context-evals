# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""tallgrass-load: load the deployed benchmark from a generator output directory.

  tallgrass-load tables  --out-dir DIR --profile P --region R [--replace]
  tallgrass-load tables  --out-dir DIR --dry-run
  tallgrass-load sync-kb --profile P --region R
  tallgrass-load verify  --out-dir DIR --profile P --region R

`cdk deploy` has already put the Parquet under raw/<table>/, the documents
under documents/ and the metrics YAML under metrics/. This finishes the job:

- tables: for each table, an Athena CTAS from a transient Parquet table in
  tallgrass_staging into an Iceberg table in tallgrass, then a Glue UpdateTable
  that sets the table description and column comments from catalog.json, then
  the staging table is dropped. --dry-run prints the statements and makes no
  AWS calls (the bucket name is a placeholder).
- sync-kb: starts an ingestion job on each knowledge base (the shared
  documents one, then the metrics one) and waits for them.
- verify (read-only): row counts against manifest.json, Glue comments against
  catalog.json, the S3 keys against the local tables, documents and metrics
  YAML (and that nothing from hidden/ is there), and each data source's last
  sync, which must have indexed without failures.

Glue caps a column comment at 255 characters. A longer catalog description is
cut at a word boundary with a pointer, and its full text is appended to the
table description, so nothing in catalog.json is lost from the catalog.
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
import time
from pathlib import Path

from tallgrass_infra import aws, generator_output, names
from tallgrass_infra.names import Outputs

GLUE_COMMENT_MAX = 255
GLUE_DESCRIPTION_MAX = 2048
CONTINUED = " (continued in the table description)"

_ATHENA_TYPES = {
    "INTEGER": "int",
    "BIGINT": "bigint",
    "SMALLINT": "smallint",
    "VARCHAR": "string",
    "DATE": "date",
    "TIMESTAMP": "timestamp",
    "BOOLEAN": "boolean",
    "DOUBLE": "double",
}
_DECIMAL = re.compile(r"^DECIMAL\((\d+),\s*(\d+)\)$")


def athena_type(duckdb_type: str) -> str:
    t = duckdb_type.strip().upper()
    if t in _ATHENA_TYPES:
        return _ATHENA_TYPES[t]
    m = _DECIMAL.match(t)
    if m:
        return f"decimal({m.group(1)},{m.group(2)})"
    raise ValueError(f"no Athena type for catalog type {duckdb_type!r}")


def _ident(name: str) -> str:
    if not re.fullmatch(r"[a-z_][a-z0-9_]*", name):
        raise ValueError(f"unexpected identifier {name!r}")
    return name


def column_order(out: generator_output.GeneratorOutput, table: str) -> list[str]:
    """The table's columns in the Parquet file's order (catalog.json's keys are sorted)."""
    import duckdb

    path = out.tables_dir / f"{table}.parquet"
    with duckdb.connect() as con:
        cols = [r[0] for r in con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(path)]).fetchall()]
    expected = set(out.catalog["tables"][table]["columns"])
    if set(cols) != expected:
        raise ValueError(f"{table}: Parquet columns {sorted(cols)} differ from catalog.json {sorted(expected)}")
    return cols


def staging_ddl(table: str, columns: list[str], catalog_entry: dict, location: str) -> str:
    cols = ",\n  ".join(f"`{_ident(c)}` {athena_type(catalog_entry['columns'][c]['type'])}" for c in columns)
    return (
        f"CREATE EXTERNAL TABLE `{names.STAGING_DATABASE}`.`{_ident(table)}` (\n  {cols}\n)\n"
        f"STORED AS PARQUET\nLOCATION '{location}'"
    )


def ctas_sql(table: str, columns: list[str], location: str) -> str:
    select = ", ".join(f'"{_ident(c)}"' for c in columns)
    return (
        f'CREATE TABLE "{names.DATABASE}"."{_ident(table)}"\n'
        f"WITH (table_type = 'ICEBERG', is_external = false, location = '{location}', "
        f"format = 'PARQUET', write_compression = 'ZSTD')\n"
        f'AS SELECT {select} FROM "{names.STAGING_DATABASE}"."{table}"'
    )


def drop_sql(database: str, table: str) -> str:
    return f"DROP TABLE IF EXISTS `{database}`.`{_ident(table)}`"


def count_sql(table: str) -> str:
    return f'SELECT count(*) FROM "{names.DATABASE}"."{_ident(table)}"'


def _cut(text: str, limit: int) -> str:
    """Cut text to at most `limit` characters, at a word boundary."""
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:")


def glue_text(catalog_entry: dict) -> tuple[str, dict[str, str]]:
    """(table description, {column: comment}) as they go into Glue."""
    comments: dict[str, str] = {}
    overflow: list[str] = []
    for col, spec in catalog_entry["columns"].items():
        text = spec["description"]
        if len(text) <= GLUE_COMMENT_MAX:
            comments[col] = text
        else:
            comments[col] = _cut(text, GLUE_COMMENT_MAX - len(CONTINUED)) + CONTINUED
            overflow.append(f"{col}: {text}")
    description = catalog_entry["description"]
    if overflow:
        description += "\n\nColumn notes:\n" + "\n".join(f"- {o}" for o in overflow)
    if len(description) > GLUE_DESCRIPTION_MAX:
        raise ValueError(f"table description is {len(description)} characters; Glue allows {GLUE_DESCRIPTION_MAX}")
    return description, comments


def overflowing_columns(catalog: dict) -> list[str]:
    return [
        f"{t}.{c}"
        for t, entry in sorted(catalog["tables"].items())
        for c, spec in entry["columns"].items()
        if len(spec["description"]) > GLUE_COMMENT_MAX
    ]


_TABLE_INPUT_KEYS = (
    "Name", "Description", "Owner", "LastAccessTime", "LastAnalyzedTime", "Retention", "StorageDescriptor",
    "PartitionKeys", "ViewOriginalText", "ViewExpandedText", "TableType", "Parameters", "TargetTable",
    "ViewDefinition",
)


def table_input_with_comments(glue_table: dict, catalog_entry: dict) -> dict:
    """A Glue TableInput that keeps everything from GetTable and sets the catalog text."""
    description, comments = glue_text(catalog_entry)
    ti = {k: glue_table[k] for k in _TABLE_INPUT_KEYS if k in glue_table}
    ti["Description"] = description
    sd = dict(ti["StorageDescriptor"])
    cols = []
    for c in sd["Columns"]:
        c = dict(c)
        if c["Name"] not in comments:
            raise ValueError(f"{glue_table['Name']}: Glue column {c['Name']} is not in catalog.json")
        c["Comment"] = comments[c["Name"]]
        cols.append(c)
    sd["Columns"] = cols
    ti["StorageDescriptor"] = sd
    return ti


# --- AWS calls ---------------------------------------------------------------


def _athena(sess, outputs: dict, sql: str, *, fetch: bool = False):
    athena = sess.client("athena")
    qid = athena.start_query_execution(QueryString=sql, WorkGroup=outputs[Outputs.WORKGROUP])["QueryExecutionId"]
    while True:
        state = athena.get_query_execution(QueryExecutionId=qid)["QueryExecution"]["Status"]
        if state["State"] in ("SUCCEEDED", "FAILED", "CANCELLED"):
            break
        time.sleep(1)
    if state["State"] != "SUCCEEDED":
        raise RuntimeError(f"Athena query {qid} {state['State']}: {state.get('StateChangeReason')}\n{sql}")
    if fetch:
        rows = athena.get_query_results(QueryExecutionId=qid)["ResultSet"]["Rows"]
        return [[d.get("VarCharValue") for d in r["Data"]] for r in rows[1:]]
    return None


def _table_exists(glue, database: str, table: str) -> bool:
    try:
        glue.get_table(DatabaseName=database, Name=table)
        return True
    except glue.exceptions.EntityNotFoundException:
        return False


def cmd_tables(args) -> int:
    out = generator_output.read(args.out_dir)
    if args.dry_run:
        sess = outputs = glue = None
        lake = f"<{Outputs.DATA_LAKE_BUCKET}>"
    else:
        sess = aws.session(args)
        outputs = aws.stack_outputs(sess)
        lake = outputs[Outputs.DATA_LAKE_BUCKET]
        glue = sess.client("glue")
    load_id = f"{out.label}-{dt.datetime.now(dt.UTC):%Y%m%dT%H%M%SZ}"

    long_cols = overflowing_columns(out.catalog)
    if long_cols:
        print(
            f"note: {len(long_cols)} column description(s) exceed Glue's {GLUE_COMMENT_MAX}-character comment "
            f"limit; the full text goes into the table description: {', '.join(long_cols)}",
            file=sys.stderr,
        )

    for table in out.table_names:
        entry = out.catalog["tables"][table]
        columns = column_order(out, table)
        raw = f"s3://{lake}/{names.RAW_PREFIX}{table}/"
        warehouse = f"s3://{lake}/{names.ICEBERG_PREFIX}{table}/{load_id}/"
        statements = [
            drop_sql(names.STAGING_DATABASE, table),
            staging_ddl(table, columns, entry, raw),
            ctas_sql(table, columns, warehouse),
            drop_sql(names.STAGING_DATABASE, table),
        ]
        if args.dry_run:
            print(f"-- {table}")
            for s in statements:
                print(s + ";\n")
            print(f"-- then glue:UpdateTable {names.DATABASE}.{table} with catalog.json's description and comments\n")
            continue
        if _table_exists(glue, names.DATABASE, table):
            if not args.replace:
                print(f"{table}: already loaded; skipping (use --replace to reload)")
                continue
            _athena(sess, outputs, drop_sql(names.DATABASE, table))
        for s in statements:
            _athena(sess, outputs, s)
        glue_table = glue.get_table(DatabaseName=names.DATABASE, Name=table)["Table"]
        glue.update_table(DatabaseName=names.DATABASE, TableInput=table_input_with_comments(glue_table, entry))
        print(f"{table}: loaded into {names.DATABASE}.{table} ({warehouse})")
    return 0


def knowledge_bases(outputs: dict) -> dict[str, tuple[str, str]]:
    """{label: (knowledge base ID, data source ID)} for both knowledge bases."""
    return {
        "documents": (outputs[Outputs.KNOWLEDGE_BASE_ID], outputs[Outputs.DATA_SOURCE_ID]),
        "metrics": (outputs[Outputs.METRICS_KNOWLEDGE_BASE_ID], outputs[Outputs.METRICS_DATA_SOURCE_ID]),
    }


def sync_problems(label: str, job: dict | None) -> list[str]:
    """A sync counts only if it completed and no document failed to index."""
    if not job or job["status"] != "COMPLETE":
        return [f"{label} knowledge base has no completed sync; run tallgrass-load sync-kb"]
    failed = (job.get("statistics") or {}).get("numberOfDocumentsFailed", 0)
    if failed:
        return [f"{label} knowledge base's last sync failed to index {failed} document(s)"]
    return []


def cmd_sync_kb(args) -> int:
    sess = aws.session(args)
    outputs = aws.stack_outputs(sess)
    agent = sess.client("bedrock-agent")
    problems = []
    for label, (kb, ds) in knowledge_bases(outputs).items():
        job = agent.start_ingestion_job(knowledgeBaseId=kb, dataSourceId=ds)["ingestionJob"]
        print(f"{label}: ingestion job {job['ingestionJobId']} started")
        while job["status"] not in ("COMPLETE", "FAILED", "STOPPED"):
            time.sleep(10)
            job = agent.get_ingestion_job(
                knowledgeBaseId=kb, dataSourceId=ds, ingestionJobId=job["ingestionJobId"]
            )["ingestionJob"]
        print(f"{label}: ingestion job {job['status']}: {job.get('statistics')}")
        for reason in job.get("failureReasons", []):
            print(f"  {reason}", file=sys.stderr)
        problems += sync_problems(label, job)
    for p in problems:
        print(f"PROBLEM: {p}", file=sys.stderr)
    return 1 if problems else 0


def _list_keys(s3, bucket: str, prefix: str) -> list[str]:
    keys = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        keys += [o["Key"] for o in page.get("Contents", [])]
    return keys


def expected_keys(out: generator_output.GeneratorOutput) -> tuple[set[str], set[str], set[str]]:
    """The raw/, documents/ and metrics/ keys a correct deploy holds."""
    raw = {f"{names.RAW_PREFIX}{t}/{t}.parquet" for t in out.table_names}
    docs = {
        names.DOCUMENTS_PREFIX + p.relative_to(out.documents_dir).as_posix()
        for p in out.documents_dir.rglob("*")
        if p.is_file()
    }
    metrics = {names.METRICS_PREFIX + names.METRICS_OBJECT}
    return raw, docs, metrics


def documents_bucket_problems(keys: set[str], docs: set[str], metrics: set[str]) -> list[str]:
    """The documents bucket holds exactly the documents under documents/ and the metrics YAML under metrics/.

    Anything else, anywhere in the bucket, is a problem: the shared knowledge base
    must see only documents/, and the metrics knowledge base only the YAML.
    """
    problems = []
    for label, prefix, want in (("documents", names.DOCUMENTS_PREFIX, docs), ("metrics", names.METRICS_PREFIX, metrics)):
        got = {k for k in keys if k.startswith(prefix)}
        if got != want:
            problems.append(f"{label} keys differ: missing {sorted(want - got)}, unexpected {sorted(got - want)}")
    elsewhere = {k for k in keys if not k.startswith((names.DOCUMENTS_PREFIX, names.METRICS_PREFIX))}
    if elsewhere:
        problems.append(f"documents bucket has keys outside documents/ and metrics/: {sorted(elsewhere)}")
    return problems


def cmd_verify(args) -> int:
    out = generator_output.read(args.out_dir)
    sess = aws.session(args)
    outputs = aws.stack_outputs(sess)
    s3, glue, agent = sess.client("s3"), sess.client("glue"), sess.client("bedrock-agent")
    problems: list[str] = []

    raw_expected, docs_expected, metrics_expected = expected_keys(out)
    raw_keys = set(_list_keys(s3, outputs[Outputs.DATA_LAKE_BUCKET], names.RAW_PREFIX))
    doc_keys = set(_list_keys(s3, outputs[Outputs.DOCUMENTS_BUCKET], ""))
    if raw_keys != raw_expected:
        problems.append(
            f"raw keys differ: missing {sorted(raw_expected - raw_keys)}, unexpected {sorted(raw_keys - raw_expected)}"
        )
    problems += documents_bucket_problems(doc_keys, docs_expected, metrics_expected)
    hidden_names = {p.name for p in (out.root / generator_output.HIDDEN).rglob("*") if p.is_file()}
    for key in raw_keys | doc_keys:
        if f"{generator_output.HIDDEN}/" in key or key.rsplit("/", 1)[-1] in hidden_names:
            problems.append(f"hidden file uploaded: {key}")

    for table in out.table_names:
        entry = out.catalog["tables"][table]
        try:
            gt = glue.get_table(DatabaseName=names.DATABASE, Name=table)["Table"]
        except glue.exceptions.EntityNotFoundException:
            problems.append(f"{table}: not in {names.DATABASE}")
            continue
        if gt.get("Parameters", {}).get("table_type", "").upper() != "ICEBERG":
            problems.append(f"{table}: not an Iceberg table")
        description, comments = glue_text(entry)
        if gt.get("Description") != description:
            problems.append(f"{table}: table description differs from catalog.json")
        for c in gt["StorageDescriptor"]["Columns"]:
            if c.get("Comment") != comments.get(c["Name"]):
                problems.append(f"{table}.{c['Name']}: column comment differs from catalog.json")
        rows = _athena(sess, outputs, count_sql(table), fetch=True)
        got, want = int(rows[0][0]), out.manifest["row_counts"][table]
        if got != want:
            problems.append(f"{table}: {got} rows, manifest says {want}")
        print(f"{table}: {got} rows")
    for staging in glue.get_tables(DatabaseName=names.STAGING_DATABASE).get("TableList", []):
        problems.append(f"staging table left behind: {names.STAGING_DATABASE}.{staging['Name']}")

    for label, (kb, ds) in knowledge_bases(outputs).items():
        status = agent.get_data_source(knowledgeBaseId=kb, dataSourceId=ds)["dataSource"]["status"]
        jobs = agent.list_ingestion_jobs(
            knowledgeBaseId=kb, dataSourceId=ds, sortBy={"attribute": "STARTED_AT", "order": "DESCENDING"}, maxResults=1
        ).get("ingestionJobSummaries", [])
        last = jobs[0] if jobs else None
        print(f"{label} knowledge base data source: {status}; last sync: "
              f"{last['status'] if last else 'never'} {last.get('statistics') if last else ''}")
        problems += sync_problems(label, last)

    for p in problems:
        print(f"PROBLEM: {p}", file=sys.stderr)
    print("verify: OK" if not problems else f"verify: {len(problems)} problem(s)")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="tallgrass-load", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tables", help="load the Iceberg tables and their catalog comments")
    t.add_argument("--out-dir", type=Path, required=True, help="tallgrass-generate output directory")
    t.add_argument("--dry-run", action="store_true", help="print the statements; no AWS calls")
    t.add_argument("--replace", action="store_true", help="drop and reload tables that already exist")
    t.add_argument("--profile", help="AWS named profile (required unless --dry-run)")
    t.add_argument("--region", help="AWS Region (required unless --dry-run)")
    k = sub.add_parser("sync-kb", help="sync both knowledge bases (documents/ and metrics/)")
    aws.add_session_args(k)
    v = sub.add_parser("verify", help="read-only checks of the loaded benchmark")
    v.add_argument("--out-dir", type=Path, required=True, help="tallgrass-generate output directory")
    aws.add_session_args(v)
    args = p.parse_args(argv)
    if args.cmd == "tables" and not args.dry_run and not (args.profile and args.region):
        p.error("tables needs --profile and --region (or --dry-run)")
    return {"tables": cmd_tables, "sync-kb": cmd_sync_kb, "verify": cmd_verify}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
