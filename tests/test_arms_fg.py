# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Arms F and G: the floor arm plus AWS Context, through its tools (F) or AgenticRetrieve (G). No AWS calls."""

import dataclasses
import inspect
import re

import pytest

from context_evals import agent_context
from context_evals.agent_sdk import isolated_options
from context_evals.arms import ARMS, Usage, available_arms
from context_evals.backends import make_backends
from context_evals.kb import NUMBER_OF_RESULTS
from context_evals.llm import AgentResult, ToolError
from context_evals.pricing import AGENT_UNIT_USD, aws_cost

from aws_stubs import DOCUMENTS_URI, StubSession, context_arn, stub_agent_context, stub_kb_documents
from conftest import FIXTURE

SEED = f"duckdb:{FIXTURE / 'seed.sql'}"
AC = "ac-test"
KB_DOCS, KB_METRICS = "KBDOCS0001", "KBMETRICS1"
TWO_KBS = {"conn-docs": KB_DOCS, "conn-metrics": KB_METRICS}


def context_backends(session, **kw):
    return make_backends(SEED, None, agent_context=AC, aws_session=session, **kw)


def tools(arm, backends, usage=None):
    return {t.name: t for t in ARMS[arm].tools(backends, usage or Usage())}


def without_lines_naming(prompt, *names):
    return "\n".join(ln for ln in prompt.split("\n") if not any(n in ln for n in names)).replace("\n\n\n", "\n\n")


@pytest.mark.parametrize("arm, expected, named", [
    ("context", ["run_sql", "search_context", "explore_context", "search_documents"],
     ("search_context", "explore_context", "search_documents")),
    ("agentic", ["run_sql", "ask_context"], ("ask_context",)),
])
def test_arms_f_and_g_are_the_floor_arm_plus_aws_context(no_aws, arm, expected, named):
    session = StubSession()
    backends = context_backends(session)
    assert ARMS[arm].knowledge_source == "context"
    assert list(tools(arm, backends)) == expected
    # The prompt is the floor prompt plus one line naming the arm's tools.
    floor = ARMS["floor"].system_prompt(backends)
    prompt = ARMS[arm].system_prompt(backends)
    added = [ln for ln in prompt.split("\n") if any(n in ln for n in named)]
    assert len(added) == 1
    assert without_lines_naming(prompt, *named) == floor.replace("\n\n\n", "\n\n")
    request = ARMS[arm].request("q", backends)
    opts = isolated_options(model=request.model, system_prompt=request.system_prompt, max_turns=request.max_turns,
                            output_schema=request.output_schema, tools=ARMS[arm].tools(backends, Usage()))
    assert (opts.setting_sources, opts.tools, opts.strict_mcp_config) == ([], [], True)
    assert list(opts.mcp_servers) == ["warehouse"]  # the harness's in-process tools, no AWS Context MCP server
    assert opts.allowed_tools == [f"mcp__warehouse__{t}" for t in expected]
    session.assert_no_pending_responses()  # building the prompt and tools calls nothing


def test_with_an_agent_context_the_default_arms_include_f_and_g(no_aws):
    assert set(available_arms(context_backends(StubSession()))) == {"floor", "context", "agentic"}


def test_the_builder_never_sees_aws_context(no_aws):
    assert context_backends(StubSession()).for_builder().knowledge.context is None


def test_search_context_calls_search_agent_context_and_flattens_the_results(no_aws):
    session = StubSession()
    session.stub("context").add_response("search_agent_context", {"items": [{
        "nodeId": "term-1", "entityType": "NODE", "score": 0.9, "summary": "A governed metric.",
        "properties": {"nodeType": {"stringValue": "GlossaryTerm"}, "name": {"stringValue": "net revenue"},
                       "longDescription": {"stringValue": "Excludes pending and cancelled orders."}}}]},
        {"agentContextId": AC, "query": "net revenue", "searchType": "AUTO", "maxResults": 8})
    usage = Usage()
    out = tools("context", context_backends(session), usage)["search_context"].handler({"query": "net revenue"})
    assert out == [{"nodeId": "term-1", "type": "GlossaryTerm", "name": "net revenue",
                    "description": "Excludes pending and cancelled orders.", "summary": "A governed metric."}]
    assert dict(usage.api_calls) == {"SearchAgentContext": 1}
    assert aws_cost(usage.api_calls) == pytest.approx(0.1875 * AGENT_UNIT_USD)
    session.assert_no_pending_responses()


def test_explore_context_traverses_one_level_both_ways(no_aws):
    session = StubSession()
    session.stub("context").add_response("traverse_agent_context", {"items": [{
        "nodeId": "col-1", "depth": 1,
        "properties": {"nodeType": {"stringValue": "Column"}, "name": {"stringValue": "status"}},
        "pathEdges": [{"edgeId": {"from": "term-1", "to": "col-1"},
                       "properties": {"edgeType": {"stringValue": "data::DESCRIBES"}}}]}]},
        {"agentContextId": AC, "nodeId": "term-1", "maxResults": 40,
         "traversalStrategy": {"direction": "BOTH", "maxDepth": 1}})
    usage = Usage()
    out = tools("context", context_backends(session), usage)["explore_context"].handler({"node_id": "term-1"})
    assert out == [{"nodeId": "col-1", "edge": "DESCRIBES", "type": "Column", "name": "status"}]
    assert dict(usage.api_calls) == {"TraverseAgentContext": 1}
    session.assert_no_pending_responses()


def stub_retrieve(session, kb, query, hits):
    session.stub("bedrock-agent-runtime").add_response("retrieve", {"retrievalResults": [
        {"content": {"type": "TEXT", "text": text}, "score": score,
         "location": {"type": "S3", "s3Location": {"uri": uri}}} for uri, score, text in hits]}, {
        "knowledgeBaseId": kb, "retrievalQuery": {"text": query},
        "retrievalConfiguration": {"managedSearchConfiguration": {"numberOfResults": 5}}})


def test_search_documents_returns_5_passages_like_arm_d_from_every_mapped_knowledge_base(no_aws):
    session = StubSession()
    stub_agent_context(session, AC, kbs=TWO_KBS)
    q = "how is net revenue defined"
    stub_retrieve(session, KB_DOCS, q, [(f"{DOCUMENTS_URI}/doc-{i}.md", 0.9 - i / 10, f"doc {i}") for i in range(5)])
    stub_retrieve(session, KB_METRICS, q, [("s3://amzn-s3-demo-bucket/metrics/metrics.yaml.txt", 0.85, "net_revenue: ...")])
    usage = Usage()
    out = tools("context", context_backends(session), usage)["search_documents"].handler({"query": q})
    # Parity with arm D: the same number of passages per search, merged by score across the knowledge bases.
    assert NUMBER_OF_RESULTS == 5
    assert [r["source"] for r in out["results"]] == [
        "doc-0.md", "metrics/metrics.yaml.txt", "doc-1.md", "doc-2.md", "doc-3.md"]
    assert dict(usage.api_calls) == {"RetrieveKnowledgeBase": 2}  # one Retrieve per knowledge base
    assert aws_cost(usage.api_calls) == aws_cost({"bedrock-agent-runtime:Retrieve": 2})  # priced like arm D
    session.assert_no_pending_responses()


def test_ask_context_calls_agentic_retrieve_without_emitting_a_trace_and_charges_it_to_arm_g(no_aws):
    session = StubSession()
    session.stub("context").add_response("agentic_retrieve", {
        "answer": "Net revenue excludes pending and cancelled orders.",
        "retrievedContext": [{"entityType": "DOCUMENT", "documentId": "finance-definitions.md"},
                             {"entityType": "NODE", "nodeId": "term-1"}]},
        {"agentContextId": AC, "messages": [{"role": "USER", "content": "what is net revenue?"}],
         "analysisConfiguration": {"emitTrace": "DISABLED"}})
    usage = Usage()
    out = tools("agentic", context_backends(session), usage)["ask_context"].handler({"question": "what is net revenue?"})
    assert out == {"answer": "Net revenue excludes pending and cancelled orders.",
                   "sources": ["finance-definitions.md", "term-1"]}
    assert dict(usage.api_calls) == {"AgenticRetrieve": 1}
    # AgenticRetrieve's model calls are billed as agent-units: an estimated 0.83 per call.
    assert aws_cost(usage.api_calls) == pytest.approx(0.83 * AGENT_UNIT_USD)
    session.assert_no_pending_responses()


@pytest.mark.parametrize("arm, tool, op, args, api", [
    ("context", "search_context", "search_agent_context", {"query": "x"}, "SearchAgentContext"),
    ("context", "explore_context", "traverse_agent_context", {"node_id": "n"}, "TraverseAgentContext"),
    ("agentic", "ask_context", "agentic_retrieve", {"question": "x"}, "AgenticRetrieve"),
])
def test_a_failed_context_call_is_a_tool_error_and_still_counted(no_aws, arm, tool, op, args, api):
    session = StubSession()
    session.stub("context").add_client_error(op, "ThrottlingException", "Rate exceeded")
    usage = Usage()
    with pytest.raises(ToolError, match="Rate exceeded"):
        tools(arm, context_backends(session), usage)[tool].handler(args)
    assert dict(usage.api_calls) == {api: 1}


def test_the_context_client_makes_one_request_per_call(no_aws):
    """No SDK retries, so a counted call is one billed call (a retried AgenticRetrieve would bill twice)."""
    client = context_backends(StubSession()).knowledge.context.client
    assert client.meta.config.retries["total_max_attempts"] == 1
    assert client.meta.config.read_timeout == agent_context.READ_TIMEOUT_S


def test_a_run_record_charges_agentic_retrieve_to_arm_g(no_aws):
    from context_evals.runner import run_one

    session = StubSession()
    stub = session.stub("context")
    stub.add_response("agentic_retrieve", {"answer": "a", "retrievedContext": []}, {
        "agentContextId": AC, "messages": [{"role": "USER", "content": "rule?"}],
        "analysisConfiguration": {"emitTrace": "DISABLED"}})
    stub.add_client_error("agentic_retrieve", "ThrottlingException", "Rate exceeded")

    class AsksTwice:
        def run_agent(self, request, tools):
            ask = {t.name: t for t in tools}["ask_context"]
            ask.handler({"question": "rule?"})
            with pytest.raises(ToolError):  # the second call fails and is still counted
                ask.handler({"question": "rule?"})
            return AgentResult(output={"answer_status": "answered", "answer": "3", "sql": "SELECT 3 AS n"},
                               cost_usd=0.01)

    backends = dataclasses.replace(context_backends(session), llm=AsksTwice())
    rec = run_one({"id": "q1", "text": "q"}, ARMS["agentic"], "opus", 1, backends)
    assert rec["api_calls"] == {"AgenticRetrieve": 2}  # the harness's rerun of the final SQL isn't charged
    assert rec["aws_cost_usd"] == pytest.approx(2 * 0.83 * AGENT_UNIT_USD)
    assert rec["model_cost_usd"] == 0.01  # the agent's own model cost stays separate


def describe_with(kbs):
    session = StubSession()
    stub_agent_context(session, AC, kbs=kbs)
    for cid, kb in kbs.items():
        stub_kb_documents(session, kb, ["finance-definitions.md"], ds=f"DS{cid[-4:].upper()}")
    backends = context_backends(session)
    return {"context": ARMS["context"].config(backends), "agentic": ARMS["agentic"].config(backends)}, session


def test_the_run_config_records_the_agent_contexts_identity_and_no_account_id(no_aws):
    configs, session = describe_with(TWO_KBS)
    assert configs["context"] == configs["agentic"]  # the same knowledge source, read once
    source = configs["context"]["source"]
    assert configs["context"]["knowledge_source"] == "context"
    assert source["agent_context_id"] == AC and source["name"] == "tallgrass"
    assert [c["connection_id"] for c in source["connections"]] == ["conn-glue", "conn-docs", "conn-metrics"]
    assert source["connections"][1]["ontologies"] == ["business-process", "enterprise"]
    assert set(source["knowledge_bases"]) == {KB_DOCS, KB_METRICS}
    assert source["tools"]["retrieve_knowledge_base"]["number_of_results"] == 5
    assert source["tools"]["agentic_retrieve"]["emit_trace"] == "DISABLED"
    assert len(source["mappings_sha256"]) == 64
    assert "123456789012" not in repr(source)
    session.assert_no_pending_responses()


def test_a_resume_against_a_changed_agent_context_is_refused(no_aws, tmp_path):
    from context_evals.runner import _extend_config

    before, _ = describe_with(TWO_KBS)
    after, _ = describe_with({"conn-docs": KB_DOCS})  # the metrics knowledge base was unmapped
    assert before["context"]["source"]["mappings_sha256"] != after["context"]["source"]["mappings_sha256"]
    base = {"eval_set": "s", "agent_models": ["opus"]}
    _extend_config({**base, "arms": before}, {**base, "arms": before}, tmp_path / "run_config.json")
    with pytest.raises(SystemExit, match="different configuration"):
        _extend_config({**base, "arms": before}, {**base, "arms": after}, tmp_path / "run_config.json")


def test_an_agent_context_that_isnt_active_is_refused(no_aws):
    session = StubSession()
    stub_agent_context(session, AC, status="UPDATING")
    with pytest.raises(SystemExit, match="UPDATING, not ACTIVE"):
        ARMS["context"].config(context_backends(session))


def test_aws_context_needs_an_explicit_profile_and_region(no_aws):
    with pytest.raises(SystemExit, match="--profile and --region"):
        make_backends(SEED, None, agent_context=AC)


def test_arms_f_and_g_without_an_agent_context_are_refused():
    for arm in ("context", "agentic"):
        with pytest.raises(SystemExit, match="pass --agent-context"):
            ARMS[arm].request("q", make_backends(SEED, None))


def test_the_cli_passes_the_agent_context_to_the_backends(no_aws, monkeypatch, tmp_path):
    from context_evals import cli

    seen = {}

    def fake_make_backends(sql, llm, **kw):
        seen.update(kw)
        raise SystemExit("stop")

    monkeypatch.setattr(cli, "make_backends", fake_make_backends)
    with pytest.raises(SystemExit, match="stop"):
        cli.main(["run", "--set", str(tmp_path), "--agent-context", AC, "--profile", "evals",
                  "--region", "us-west-2"])
    assert seen == {"agent_context": AC, "profile": "evals", "region": "us-west-2"}


# State-changing or money-spending AWS Context operations an arm must never call.
FORBIDDEN = ["put_trace", "start_evaluation", "create_change_set", "update_change_set", "accept_curation_proposal",
             "reject_curation_proposal", "start_task", "start_ontology_induction", "update_agent_context",
             "create_connection", "update_connection", "delete_"]


def test_the_aws_context_code_calls_only_read_only_operations():
    from context_evals import context_state, curate, curate_agent, execute_sql, pricing_run

    # curate is `curate plan` (and apply's reads); its one write is in curate_apply (tests/test_curate.py).
    for module in (agent_context, execute_sql, pricing_run, context_state, curate, curate_agent):
        called = set(re.findall(r"\.(\w+)\(", inspect.getsource(module)))
        assert not [op for op in called if any(op.startswith(f) for f in FORBIDDEN)], module.__name__


def test_the_context_state_reader_calls_only_get_and_list_operations():
    """Stricter for context_state (#28): every AWS Context operation it names, called directly or through a
    paginator, is a Get* or List* operation of the service model."""
    from botocore import xform_name

    from context_evals import context_state

    model = StubSession().client("context").meta.service_model
    methods = {xform_name(op): op for op in model.operation_names}
    source = inspect.getsource(context_state)
    named = {m for m in methods if re.search(rf"[.\"']{m}[(\"']", source)}
    assert named >= {"get_ontology", "list_change_sets", "list_change_set_operations", "list_curation_proposals",
                     "list_ontologies", "list_curation_policies", "list_tasks"}
    assert all(methods[m].startswith(("Get", "List")) for m in named), sorted(named)


def test_the_benchmark_agent_context_name_matches_tallgrass_context(monkeypatch):
    from pathlib import Path

    from context_evals import aws

    infra = Path(__file__).resolve().parent.parent / "infra"
    monkeypatch.syspath_prepend(str(infra))
    from tallgrass_infra import context_setup

    default_prefix = re.search(r'"--prefix", default="([\w-]+)"', inspect.getsource(context_setup)).group(1)
    assert aws.BENCHMARK_AGENT_CONTEXT == context_setup.resource_names(default_prefix)["context"]


def test_benchmark_agent_context_id_finds_it_by_name(no_aws):
    from context_evals import aws

    session = StubSession()
    stub = session.stub("context")
    stub.add_response("list_agent_contexts", {"items": [
        {"id": "ac-other", "name": "other", "updatedAt": "2026-12-01T00:00:00Z"}], "nextToken": "p2"}, {})
    stub.add_response("list_agent_contexts", {"items": [
        {"id": AC, "name": "tallgrass", "arn": context_arn("agent-context", AC),
         "updatedAt": "2026-12-01T00:00:00Z"}]}, {"nextToken": "p2"})
    assert aws.agent_context_id(session) == AC
    session.assert_no_pending_responses()
