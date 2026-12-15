# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The loader's SQL and Glue requests, built offline (no AWS calls)."""

import json
import shutil
from pathlib import Path

import boto3
import duckdb
import pytest
from botocore.validate import ParamValidator

from conftest import FIXTURE
from tallgrass_infra import generator_output, load, names

REPO_RESULTS = Path(__file__).resolve().parents[2] / "results" / "synthetic"


def _glue_model():
    return boto3.session.Session(region_name="us-east-1")._session.get_service_model("glue")


def _real_output(tmp_path):
    """The fixture with real Parquet whose column order differs from catalog.json's sorted keys."""
    root = tmp_path / "out"
    shutil.copytree(FIXTURE, root)
    with duckdb.connect() as con:
        con.execute(
            "COPY (SELECT 1::INTEGER AS asset_id, DATE '2024-01-02' AS acquired_date, 12.5::DECIMAL(12,2) AS oec, "
            f"'N' AS del_flg) TO '{root / 'tables' / 'asset.parquet'}' (FORMAT parquet)"
        )
        con.execute(
            "COPY (SELECT 1::INTEGER AS event_id, TIMESTAMP '2024-01-02 03:04:05' AS event_ts, true AS is_billable) "
            f"TO '{root / 'tables' / 'rental_event.parquet'}' (FORMAT parquet)"
        )
    return generator_output.read(root)


@pytest.mark.parametrize(
    "duck,athena",
    [("INTEGER", "int"), ("VARCHAR", "string"), ("DATE", "date"), ("TIMESTAMP", "timestamp"),
     ("BOOLEAN", "boolean"), ("DECIMAL(12,2)", "decimal(12,2)"), ("DECIMAL(6, 1)", "decimal(6,1)")],
)
def test_athena_types(duck, athena):
    assert load.athena_type(duck) == athena


def test_unknown_type_is_an_error():
    with pytest.raises(ValueError):
        load.athena_type("HUGEINT")


def test_columns_follow_the_parquet_order(tmp_path):
    out = _real_output(tmp_path)
    assert load.column_order(out, "asset") == ["asset_id", "acquired_date", "oec", "del_flg"]


def test_staging_ddl_and_ctas(tmp_path):
    out = _real_output(tmp_path)
    cols = load.column_order(out, "asset")
    ddl = load.staging_ddl("asset", cols, out.catalog["tables"]["asset"], "s3://amzn-s3-demo-lake/raw/asset/")
    assert ddl.startswith(f"CREATE EXTERNAL TABLE `{names.STAGING_DATABASE}`.`asset` (")
    assert "`asset_id` int,\n  `acquired_date` date,\n  `oec` decimal(12,2),\n  `del_flg` string" in ddl
    assert ddl.endswith("STORED AS PARQUET\nLOCATION 's3://amzn-s3-demo-lake/raw/asset/'")
    assert "COMMENT" not in ddl  # comments go through Glue, so no SQL escaping of catalog text
    ctas = load.ctas_sql("asset", cols, "s3://amzn-s3-demo-lake/iceberg/asset/x/")
    assert f'CREATE TABLE "{names.DATABASE}"."asset"' in ctas
    assert "table_type = 'ICEBERG'" in ctas and "is_external = false" in ctas
    assert f'AS SELECT "asset_id", "acquired_date", "oec", "del_flg" FROM "{names.STAGING_DATABASE}"."asset"' in ctas


def test_short_descriptions_go_in_unchanged():
    entry = json.loads((FIXTURE / "catalog.json").read_text())["tables"]["asset"]
    description, comments = load.glue_text(entry)
    assert description == entry["description"]
    assert comments["del_flg"] == entry["columns"]["del_flg"]["description"]


def test_a_long_column_description_keeps_its_full_text_in_the_table_description():
    long = ("Customer segment: CON contractor, IND industrial, GOV government. " * 4) + "Ends with the ZZ prefix rule."
    entry = {"description": "Customers.", "columns": {"segment_cd": {"description": long, "type": "VARCHAR"}}}
    description, comments = load.glue_text(entry)
    assert len(comments["segment_cd"]) <= load.GLUE_COMMENT_MAX
    assert comments["segment_cd"].endswith(load.CONTINUED)
    assert description.startswith("Customers.\n\nColumn notes:\n- segment_cd: ")
    assert long in description
    assert load.overflowing_columns({"tables": {"customer": entry}}) == ["customer.segment_cd"]


def test_update_table_request_is_valid_and_keeps_iceberg_parameters():
    entry = json.loads((FIXTURE / "catalog.json").read_text())["tables"]["asset"]
    get_table = {  # the shape of glue.get_table()["Table"] for an Athena-created Iceberg table
        "Name": "asset",
        "DatabaseName": names.DATABASE,
        "CreateTime": "2026-12-08T00:00:00Z",
        "CatalogId": "x",
        "VersionId": "1",
        "TableType": "EXTERNAL_TABLE",
        "Parameters": {"table_type": "ICEBERG", "metadata_location": "s3://amzn-s3-demo-lake/iceberg/asset/x/metadata/1.json"},
        "StorageDescriptor": {
            "Columns": [
                {"Name": c, "Type": "string", "Parameters": {"iceberg.field.id": str(i)}}
                for i, c in enumerate(["asset_id", "acquired_date", "oec", "del_flg"], 1)
            ],
            "Location": "s3://amzn-s3-demo-lake/iceberg/asset/x",
        },
    }
    ti = load.table_input_with_comments(get_table, entry)
    assert ti["Parameters"] == get_table["Parameters"]
    assert ti["Description"] == entry["description"]
    assert [c["Comment"] for c in ti["StorageDescriptor"]["Columns"]] == [
        entry["columns"][c]["description"] for c in ["asset_id", "acquired_date", "oec", "del_flg"]
    ]
    assert ti["StorageDescriptor"]["Columns"][0]["Parameters"] == {"iceberg.field.id": "1"}
    report = ParamValidator().validate(
        {"DatabaseName": names.DATABASE, "TableInput": ti}, _glue_model().operation_model("UpdateTable").input_shape
    )
    assert not report.has_errors(), report.generate_report()


def test_update_table_refuses_a_column_missing_from_the_catalog():
    entry = {"description": "d", "columns": {"a": {"description": "x", "type": "INTEGER"}}}
    gt = {"Name": "t", "StorageDescriptor": {"Columns": [{"Name": "b", "Type": "int"}]}}
    with pytest.raises(ValueError, match="not in catalog.json"):
        load.table_input_with_comments(gt, entry)


def test_expected_keys():
    out = generator_output.read(FIXTURE)
    raw, docs, metrics = load.expected_keys(out)
    assert raw == {"raw/asset/asset.parquet", "raw/rental_event/rental_event.parquet"}
    assert docs == {"documents/handbook.md", "documents/tickets/TKT-1.md"}
    assert metrics == {"metrics/metrics.yaml.txt"}


def test_documents_bucket_holds_exactly_the_documents_and_the_metrics_yaml():
    _, docs, metrics = load.expected_keys(generator_output.read(FIXTURE))
    assert load.documents_bucket_problems(docs | metrics, docs, metrics) == []
    # The metrics YAML under documents/ would put it in arm D's knowledge base.
    misplaced = docs | {"documents/metrics.yaml.txt"}
    assert load.documents_bucket_problems(misplaced, docs, metrics) == [
        "documents keys differ: missing [], unexpected ['documents/metrics.yaml.txt']",
        "metrics keys differ: missing ['metrics/metrics.yaml.txt'], unexpected []",
    ]
    stray = docs | metrics | {"hidden/knowledge_map.json"}
    assert load.documents_bucket_problems(stray, docs, metrics) == [
        "documents bucket has keys outside documents/ and metrics/: ['hidden/knowledge_map.json']"
    ]


def test_a_sync_counts_only_if_complete_with_no_failed_documents():
    ok = {"status": "COMPLETE", "statistics": {"numberOfDocumentsFailed": 0, "numberOfNewDocumentsIndexed": 1}}
    assert load.sync_problems("metrics", ok) == []
    assert load.sync_problems("metrics", None) == [
        "metrics knowledge base has no completed sync; run tallgrass-load sync-kb"
    ]
    assert load.sync_problems("metrics", {"status": "FAILED"}) == load.sync_problems("metrics", None)
    # An unsupported file type shows up as a failed document, not a failed job.
    skipped = {"status": "COMPLETE", "statistics": {"numberOfDocumentsFailed": 1}}
    assert load.sync_problems("metrics", skipped) == [
        "metrics knowledge base's last sync failed to index 1 document(s)"
    ]


def test_both_knowledge_bases_are_synced_and_verified():
    from tallgrass_infra.names import Outputs

    outputs = {Outputs.KNOWLEDGE_BASE_ID: "KB1", Outputs.DATA_SOURCE_ID: "DS1",
               Outputs.METRICS_KNOWLEDGE_BASE_ID: "KB2", Outputs.METRICS_DATA_SOURCE_ID: "DS2"}
    assert load.knowledge_bases(outputs) == {"documents": ("KB1", "DS1"), "metrics": ("KB2", "DS2")}


def test_dry_run_makes_no_aws_calls(tmp_path, monkeypatch, capsys):
    out = _real_output(tmp_path)
    monkeypatch.setattr(boto3, "Session", lambda *a, **k: pytest.fail("dry run created an AWS session"))
    assert load.main(["tables", "--out-dir", str(out.root), "--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert "-- asset" in printed and "-- rental_event" in printed
    assert "s3://<DataLakeBucketName>/raw/asset/" in printed


def test_tables_needs_profile_and_region_unless_dry_run():
    with pytest.raises(SystemExit):
        load.main(["tables", "--out-dir", str(FIXTURE)])


@pytest.mark.skipif(not REPO_RESULTS.is_dir(), reason="no generator output under results/synthetic")
def test_every_real_catalog_fits_glue():
    for catalog in REPO_RESULTS.glob("*/catalog.json"):
        cat = json.loads(catalog.read_text())
        for entry in cat["tables"].values():
            description, comments = load.glue_text(entry)
            assert all(len(c) <= load.GLUE_COMMENT_MAX for c in comments.values())
            assert len(description) <= load.GLUE_DESCRIPTION_MAX
