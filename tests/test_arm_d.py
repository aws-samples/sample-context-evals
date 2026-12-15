# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Arm D: the floor arm plus plain RAG over a Bedrock knowledge base holding the same documents as arm C."""

import pytest

from context_evals.agent_sdk import isolated_options
from context_evals.arms import ARMS, Usage, available_arms
from context_evals.backends import make_backends
from context_evals.llm import ToolError
from context_evals.pricing import aws_cost

from aws_stubs import DOCUMENTS_URI, StubSession, stub_kb_documents
from conftest import FIXTURE, KNOWLEDGE

SEED = f"duckdb:{FIXTURE / 'seed.sql'}"
KB = "KBTEST0001"
DS = "DSTEST0001"


def retrieve_response(*hits):
    return {"retrievalResults": [
        {"content": {"type": "TEXT", "text": text}, "score": score,
         "location": {"type": "S3", "s3Location": {"uri": f"{DOCUMENTS_URI}/{path}"}}}
        for path, score, text in hits]}


def stub_retrieve(session, query, response):
    session.stub("bedrock-agent-runtime").add_response("retrieve", response, {
        "knowledgeBaseId": KB, "retrievalQuery": {"text": query},
        "retrievalConfiguration": {"managedSearchConfiguration": {"numberOfResults": 5}}})


def stub_documents(session, paths, status="INDEXED"):
    stub_kb_documents(session, KB, paths, status=status, ds=DS)


FIXTURE_DOCS = ["finance-definitions.md", "tickets/TKT-1.md"]


def kb_backends(session, **kw):
    return make_backends(SEED, None, knowledge_base=KB, aws_session=session, **kw)


def test_arm_d_is_the_floor_arm_plus_one_retrieve_tool(no_aws):
    session = StubSession()
    backends = kb_backends(session)
    arm = ARMS["kb"]
    assert arm.knowledge_source == "knowledge_base"
    assert [t.name for t in arm.tools(backends, Usage())] == ["run_sql", "search_documents"]
    # Its prompt is the floor prompt plus a pointer to the tool; the documents themselves aren't in it.
    floor = ARMS["floor"].system_prompt(backends)
    prompt = arm.system_prompt(backends)
    assert "search_documents" in prompt and "Pending and cancelled" not in prompt
    without_pointer = "\n".join(ln for ln in prompt.split("\n") if "search_documents" not in ln)
    assert without_pointer.replace("\n\n\n", "\n\n") == floor.replace("\n\n\n", "\n\n")
    request = arm.request("q", backends)
    opts = isolated_options(model=request.model, system_prompt=request.system_prompt,
                            max_turns=request.max_turns, output_schema=request.output_schema,
                            tools=arm.tools(backends, Usage()))
    assert (opts.setting_sources, opts.tools, opts.strict_mcp_config) == ([], [], True)
    assert opts.allowed_tools == ["mcp__warehouse__run_sql", "mcp__warehouse__search_documents"]


def test_arm_d_retrieves_passages_from_the_knowledge_base_and_counts_each_call(no_aws):
    session = StubSession()
    stub_retrieve(session, "what counts as revenue", retrieve_response(
        ("finance-definitions.md", 0.82, "Pending and cancelled orders are not revenue."),
        ("tickets/TKT-1.md", 0.41, "Only north and south.")))
    backends = kb_backends(session)
    usage = Usage()
    search = {t.name: t for t in ARMS["kb"].tools(backends, usage)}["search_documents"]

    assert search.handler({"query": "what counts as revenue"}) == {"results": [
        {"source": "finance-definitions.md", "score": 0.82, "text": "Pending and cancelled orders are not revenue."},
        {"source": "tickets/TKT-1.md", "score": 0.41, "text": "Only north and south."}]}
    assert dict(usage.api_calls) == {"bedrock-agent-runtime:Retrieve": 1}
    assert aws_cost(usage.api_calls) == 0.0  # priced like AWS Context's KB retrieval until the pricing run
    session.assert_no_pending_responses()


def test_a_failed_retrieve_is_a_tool_error_and_still_counted(no_aws):
    session = StubSession()
    session.stub("bedrock-agent-runtime").add_client_error("retrieve", "ThrottlingException", "Rate exceeded")
    backends = kb_backends(session)
    usage = Usage()
    search = {t.name: t for t in ARMS["kb"].tools(backends, usage)}["search_documents"]
    with pytest.raises(ToolError, match="Rate exceeded"):
        search.handler({"query": "x"})
    assert dict(usage.api_calls) == {"bedrock-agent-runtime:Retrieve": 1}


def test_the_run_config_records_the_knowledge_base_and_what_it_holds(no_aws):
    session = StubSession()
    stub_documents(session, FIXTURE_DOCS)
    backends = kb_backends(session)
    config = ARMS["kb"].config(backends)
    assert config["knowledge_source"] == "knowledge_base"
    assert config["truncated"] is False
    source = config["source"]
    assert source["knowledge_base_id"] == KB
    assert source["documents"] == FIXTURE_DOCS
    assert source["last_sync"]["ingestion_job_id"] == "JOB0000001"
    assert len(source["sha256"]) == 64
    assert ARMS["kb"].config(backends) == config  # read once
    session.assert_no_pending_responses()


def test_with_arm_cs_documents_the_knowledge_base_must_hold_exactly_the_same_documents(no_aws):
    session = StubSession()
    stub_documents(session, FIXTURE_DOCS)
    backends = kb_backends(session, documents=KNOWLEDGE / "documents")
    assert set(available_arms(backends)) == {"floor", "docs", "kb"}
    session.assert_no_pending_responses()


@pytest.mark.parametrize("paths, status, message", [
    (["finance-definitions.md"], "INDEXED", "only in --documents: tickets/TKT-1.md"),
    ([*FIXTURE_DOCS, "stale-wiki.md"], "INDEXED", "only in the knowledge base: stale-wiki.md"),
    (FIXTURE_DOCS, "FAILED", "not indexed"),
])
def test_a_knowledge_base_that_differs_from_arm_cs_documents_is_refused(no_aws, paths, status, message):
    session = StubSession()
    stub_documents(session, paths, status=status)
    with pytest.raises(SystemExit, match=message):
        kb_backends(session, documents=KNOWLEDGE / "documents")


def test_the_knowledge_base_needs_an_explicit_profile_and_region(no_aws):
    with pytest.raises(SystemExit, match="--profile and --region"):
        make_backends(SEED, None, knowledge_base=KB)


def test_arm_d_without_a_knowledge_base_is_refused():
    with pytest.raises(SystemExit, match="pass --knowledge-base"):
        ARMS["kb"].request("q", make_backends(SEED, None))


def test_sources_are_relative_whether_s3_uris_or_https_urls():
    from context_evals.kb import relative_path

    # A managed knowledge base's Retrieve gives virtual-hosted HTTPS URLs; ingestion gives s3:// URIs.
    assert relative_path("s3://amzn-s3-demo-bucket/documents/tickets/TKT-1.md") == "tickets/TKT-1.md"
    assert relative_path("https://amzn-s3-demo-bucket.s3.us-east-1.amazonaws.com/documents/tickets/TKT-1.md") == "tickets/TKT-1.md"
    assert relative_path("https://s3.us-east-1.amazonaws.com/amzn-s3-demo-bucket/documents/a%20b.md") == "a b.md"
    assert relative_path("https://example.com/documents/x.md") == "https://example.com/documents/x.md"
