# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Arm B over the Glue Data Catalog: the same tools and the same shape as the file catalog."""

import pytest

from context_evals.arms import ARMS, Usage
from context_evals.backends import make_backends
from context_evals.llm import ToolError

from aws_stubs import StubSession
from conftest import FIXTURE, KNOWLEDGE

SEED = f"duckdb:{FIXTURE / 'seed.sql'}"


def glue_table(name, description, columns, partitions=()):
    t = {"Name": name, "DatabaseName": "tallgrass",
         "StorageDescriptor": {"Columns": [{"Name": c, "Type": ty, **({"Comment": cm} if cm else {})}
                                           for c, ty, cm in columns]}}
    if description:
        t["Description"] = description
    if partitions:
        t["PartitionKeys"] = [{"Name": c, "Type": ty, "Comment": cm} for c, ty, cm in partitions]
    return t


def stub_get_tables(session, pages):
    stub = session.stub("glue")
    for i, tables in enumerate(pages):
        response = {"TableList": tables}
        if i + 1 < len(pages):
            response["NextToken"] = f"p{i + 2}"
        params = {"DatabaseName": "tallgrass"}
        if i:
            params["NextToken"] = f"p{i + 1}"
        stub.add_response("get_tables", response, params)


def tools(backends, usage):
    return {t.name: t for t in ARMS["catalog"].tools(backends, usage)}


def test_arm_b_reads_table_descriptions_and_column_comments_from_glue(no_aws):
    session = StubSession()
    stub_get_tables(session, [
        [glue_table("customers", "One row per customer.",
                    [("customer_id", "int", "Customer key."), ("region", "string", "Sales region: north or south.")])],
        [glue_table("orders", "One row per order.",
                    [("order_id", "int", "Order key."), ("status", "string", None)],
                    partitions=[("order_month", "string", "Month the order was placed.")])],
    ])
    backends = make_backends(SEED, None, catalog="glue:tallgrass", aws_session=session)
    usage = Usage()
    t = tools(backends, usage)

    assert t["list_tables"].handler({}) == {
        "tables": {"customers": "One row per customer.", "orders": "One row per order."}}
    assert t["describe_table"].handler({"table": "orders"}) == {
        "table": "orders", "description": "One row per order.",
        "columns": {"order_id": {"type": "int", "description": "Order key."},
                    "status": {"type": "string", "description": ""},
                    "order_month": {"type": "string", "description": "Month the order was placed."}}}
    with pytest.raises(ToolError, match="no table 'nope'"):
        t["describe_table"].handler({"table": "nope"})
    assert dict(usage.api_calls) == {"glue:GetTables": 1, "glue:GetTable": 2}
    session.assert_no_pending_responses()


def test_the_glue_catalog_has_the_same_shape_as_the_file_catalog(no_aws):
    """The fixture catalog.json loaded into Glue gives arm B exactly what the file gives it, up to type names."""
    import json

    data = json.loads((KNOWLEDGE / "catalog.json").read_text())
    session = StubSession()
    stub_get_tables(session, [[
        glue_table(name, t["description"], [(c, spec["type"], spec["description"]) for c, spec in t["columns"].items()])
        for name, t in data["tables"].items()]])
    glue = make_backends(SEED, None, catalog="glue:tallgrass", aws_session=session)
    files = make_backends(SEED, None, catalog=KNOWLEDGE / "catalog.json")
    for name in ("list_tables",):
        from_glue = tools(glue, Usage())[name].handler({})
        from_file = tools(files, Usage())[name].handler({})
        from_file.pop("glossary")  # Glue has no glossary
        assert from_glue == from_file
    for table in data["tables"]:
        assert (tools(glue, Usage())["describe_table"].handler({"table": table})
                == tools(files, Usage())["describe_table"].handler({"table": table}))


def test_the_run_config_records_the_glue_database_and_a_hash_of_what_arm_b_saw(no_aws):
    session = StubSession()
    stub_get_tables(session, [[glue_table("customers", "One row per customer.", [("customer_id", "int", "Key.")])]])
    backends = make_backends(SEED, None, catalog="glue:tallgrass", aws_session=session)
    config = ARMS["catalog"].config(backends)
    assert config["knowledge_source"] == "catalog"
    assert config["source"]["glue_database"] == "tallgrass"
    assert config["source"]["tables"] == 1
    assert len(config["source"]["sha256"]) == 64
    # Read once: describing again, and the tools, reuse the same snapshot.
    assert ARMS["catalog"].config(backends) == config
    tools(backends, Usage())["list_tables"].handler({})
    session.assert_no_pending_responses()


def test_glue_needs_an_explicit_profile_and_region(no_aws):
    with pytest.raises(SystemExit, match="--profile and --region"):
        make_backends(SEED, None, catalog="glue:tallgrass")
