# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Smoke tests against the deployed synthetic benchmark. Skipped unless a profile and Region are given:

    CONTEXT_EVALS_AWS_PROFILE=<profile> CONTEXT_EVALS_AWS_REGION=<region> uv run pytest tests/test_aws_smoke.py

Optionally CONTEXT_EVALS_DOCUMENTS=<generator output>/documents also checks the knowledge base holds exactly
those documents. Every call is read-only except the Athena queries, which scan a few MB (Athena's 10 MB
minimum each) and write results to the workgroup's results bucket, and one Bedrock KB Retrieve.

The AWS Context tests (they need `tallgrass-context create` to have run) are read-only too, but spend
agent-units: one SearchAgentContext, one TraverseAgentContext and one AgenticRetrieve (about 1.05 agent-units,
$0.04, at the estimated rates), plus one Retrieve per mapped knowledge base and two ExecuteSql queries.
AgenticRetrieve runs with trace emission off.
"""

import os

import pytest

PROFILE = os.environ.get("CONTEXT_EVALS_AWS_PROFILE")
REGION = os.environ.get("CONTEXT_EVALS_AWS_REGION")

pytestmark = pytest.mark.skipif(not (PROFILE and REGION),
                                reason="set CONTEXT_EVALS_AWS_PROFILE and CONTEXT_EVALS_AWS_REGION to smoke-test AWS")


@pytest.fixture(scope="module")
def deployed():
    from context_evals import aws

    session = aws.session(PROFILE, REGION, needed_by="the smoke test")
    return session, aws.benchmark_outputs(session)


def test_athena_runs_a_read_only_query_and_refuses_anything_else(deployed):
    from context_evals.athena import AthenaEngine
    from context_evals.backends import SqlError

    session, out = deployed
    engine = AthenaEngine(session.client("athena"), out["workgroup"], out["database"])
    schema = engine.schema()
    # The benchmark's physical (obfuscated) names: ord_hdr holds rental contracts, brnch the branches.
    assert "ord_hdr" in schema and "brnch_id" in schema["brnch"]
    rs = engine.execute('SELECT count(*) AS n FROM "brnch"')
    assert rs.columns == ["n"] and rs.rows[0][0] > 0
    assert rs.query_id
    with pytest.raises(SqlError, match="read-only"):
        engine.execute('DROP TABLE "brnch"')


def test_glue_gives_arm_b_the_catalog_comments(deployed):
    from context_evals.glue import GlueCatalog

    session, out = deployed
    catalog = GlueCatalog(session.client("glue"), out["database"])
    assert "ord_hdr" in catalog.list_tables()["tables"]
    described = catalog.describe_table("ord_hdr")
    assert described["description"] and any(c["description"] for c in described["columns"].values())


def test_the_knowledge_base_holds_the_documents_and_retrieves_from_them(deployed):
    from context_evals.kb import BedrockKnowledgeBase

    session, out = deployed
    kb = BedrockKnowledgeBase(session.client("bedrock-agent-runtime"), session.client("bedrock-agent"),
                              out["knowledge_base_id"])
    described = kb.describe()
    assert described["documents"] and not described["not_indexed"]
    hits = kb.retrieve("damage waiver liability cap")
    assert hits and all(h["source"] and h["text"] for h in hits)
    assert {h["source"] for h in hits} <= set(described["documents"])
    if os.environ.get("CONTEXT_EVALS_DOCUMENTS"):
        from context_evals.knowledge import DocumentSet

        kb.check_same_documents(DocumentSet(os.environ["CONTEXT_EVALS_DOCUMENTS"]))


@pytest.fixture(scope="module")
def context(deployed):
    from context_evals import aws
    from context_evals.agent_context import AgentContext

    session, _ = deployed
    try:
        agent_context_id = aws.agent_context_id(session)
    except SystemExit as e:
        pytest.skip(str(e))
    return AgentContext.from_session(session, agent_context_id)


def test_aws_context_is_the_benchmarks_and_records_its_identity(context):
    described = context.describe()
    assert {c["type"] for c in described["connections"]} == {"GLUE_DATA_CATALOG", "BEDROCK_KNOWLEDGE_BASE"}
    assert len(described["knowledge_bases"]) == 2  # tallgrass-documents and tallgrass-metrics
    assert len(described["mappings_sha256"]) == 64


def test_arm_fs_tools_search_traverse_and_retrieve_5_passages(context):
    from context_evals.agent_context import context_tools
    from context_evals.arms import Usage

    usage = Usage()
    tools = {t.name: t for t in context_tools(context, usage)}
    found = tools["search_context"].handler({"query": "damage waiver liability cap"})
    assert found and all(f.get("nodeId") for f in found)
    tools["explore_context"].handler({"node_id": found[0]["nodeId"]})
    passages = tools["search_documents"].handler({"query": "damage waiver liability cap"})["results"]
    assert len(passages) == 5 and all(p["source"] and p["text"] for p in passages)
    assert dict(usage.api_calls) == {"SearchAgentContext": 1, "TraverseAgentContext": 1, "RetrieveKnowledgeBase": 2}


def test_arm_gs_ask_context_answers_through_agentic_retrieve(context):
    from context_evals.agent_context import agentic_tools
    from context_evals.arms import Usage

    usage = Usage()
    out = agentic_tools(context, usage)[0].handler({"question": "What is the damage waiver liability cap?"})
    assert out["answer"]
    assert dict(usage.api_calls) == {"AgenticRetrieve": 1}


def test_execute_sql_runs_plain_table_names_through_the_quirk_handling(deployed, context):
    from context_evals.backends import SqlError
    from context_evals.execute_sql import ExecuteSqlEngine

    session, out = deployed
    engine = ExecuteSqlEngine(context, session.client("glue"), out["database"])
    rs = engine.execute("SELECT count(*) AS n FROM brnch")
    assert rs.columns == ["n"] and rs.rows[0][0] > 0
    rs = engine.execute("SELECT b.brnch_id FROM brnch b ORDER BY b.brnch_id LIMIT 1")
    assert len(rs.rows) == 1
    with pytest.raises(SqlError, match="read-only"):
        engine.execute("DELETE FROM brnch")
