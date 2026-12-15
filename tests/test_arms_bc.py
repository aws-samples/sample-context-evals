# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Arms B (catalog) and C (documents in the prompt): each is the floor arm plus exactly one knowledge source."""

import dataclasses

import pytest

from context_evals.agent_sdk import isolated_options
from context_evals.arms import ARMS, Usage
from context_evals.backends import make_backends
from context_evals.llm import AgentResult, RecordingLLM, ReplayLLM, ToolError
from context_evals.pricing import aws_cost

from conftest import FIXTURE, KNOWLEDGE, KNOWLEDGE_SOURCES, every_arm_backends

SEED = f"duckdb:{FIXTURE / 'seed.sql'}"


def tool(arm, backends, name, usage=None):
    return {t.name: t for t in arm.tools(backends, usage or Usage())}[name]


def test_catalog_arm_lists_and_describes_tables_from_the_catalog():
    backends = make_backends(SEED, None, catalog=KNOWLEDGE / "catalog.json")
    arm = ARMS["catalog"]
    assert arm.knowledge_source == "catalog"
    assert [t.name for t in arm.tools(backends, Usage())] == ["run_sql", "list_tables", "describe_table"]

    listed = tool(arm, backends, "list_tables").handler({})
    assert listed["tables"] == {"customers": "One row per customer.", "orders": "One row per order."}
    described = tool(arm, backends, "describe_table").handler({"table": "orders"})
    assert described["columns"]["status"] == {
        "type": "VARCHAR", "description": "shipped, pending or cancelled. Only shipped orders count toward spend."}


def test_catalog_arm_reads_the_synthetic_generators_catalog(tmp_path):
    from context_evals.synthetic import generate, naming

    generate(tmp_path / "gen", seed=7, scale=0.01)
    backends = make_backends(SEED, None, catalog=tmp_path / "gen" / "catalog.json")
    contracts = naming.table("rental_contract")  # the warehouse uses physical (obfuscated) names only
    listed = tool(ARMS["catalog"], backends, "list_tables").handler({})
    assert contracts in listed["tables"] and "rental_contract" not in listed["tables"]
    described = tool(ARMS["catalog"], backends, "describe_table").handler({"table": contracts})
    assert naming.column("status_cd") in described["columns"]


def test_catalog_calls_are_counted_and_priced_as_glue_calls():
    backends = make_backends(SEED, None, catalog=KNOWLEDGE / "catalog.json")
    usage = Usage()
    tool(ARMS["catalog"], backends, "list_tables", usage).handler({})
    tool(ARMS["catalog"], backends, "describe_table", usage).handler({"table": "orders"})
    with pytest.raises(ToolError, match="no table 'nope'"):
        tool(ARMS["catalog"], backends, "describe_table", usage).handler({"table": "nope"})
    assert dict(usage.api_calls) == {"glue:GetTables": 1, "glue:GetTable": 2}
    assert aws_cost(usage.api_calls) == pytest.approx(3e-6)


def test_the_catalog_glossary_comes_with_the_table_list():
    backends = make_backends(SEED, None, catalog=KNOWLEDGE / "catalog.json")
    listed = tool(ARMS["catalog"], backends, "list_tables").handler({})
    assert set(listed["glossary"]) == {"customer spend"}


DOCS = KNOWLEDGE / "documents"


def test_docs_arm_puts_every_document_in_the_system_prompt_and_adds_no_tools():
    backends = make_backends(SEED, None, documents=DOCS)
    arm = ARMS["docs"]
    assert arm.knowledge_source == "documents"
    assert [t.name for t in arm.tools(backends, Usage())] == ["run_sql"]
    prompt = arm.system_prompt(backends)
    assert '<document path="finance-definitions.md">' in prompt
    assert '<document path="tickets/TKT-1.md">' in prompt
    assert "Pending and cancelled orders are not revenue" in prompt
    assert "Only north and south." in prompt


def test_docs_arm_prompt_is_the_floor_prompt_plus_the_documents_block():
    with_docs = make_backends(SEED, None, documents=DOCS)
    floor_prompt = ARMS["floor"].system_prompt(make_backends(SEED, None))
    # Loading documents doesn't change any other arm's prompt.
    assert ARMS["floor"].system_prompt(with_docs) == floor_prompt
    docs_prompt = ARMS["docs"].system_prompt(with_docs)
    start, end = docs_prompt.index("<documents>"), docs_prompt.index("</documents>") + len("</documents>\n")
    assert docs_prompt[:start] + docs_prompt[end:] == floor_prompt


def test_docs_arm_reads_the_synthetic_generators_documents(tmp_path):
    from context_evals.synthetic.documents import documents

    for rel, (_, text) in documents().items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    backends = make_backends(SEED, None, documents=tmp_path / "documents")
    prompt = ARMS["docs"].system_prompt(backends)
    assert '<document path="credit-policy.md">' in prompt
    assert '<document path="tickets/' in prompt
    assert backends.knowledge.documents.describe()["documents_used"] == len(documents())


def test_arms_b_and_c_run_isolated_with_only_their_own_tools():
    backends = every_arm_backends()
    for name, expected in [("catalog", ["run_sql", "list_tables", "describe_table"]), ("docs", ["run_sql"])]:
        arm = ARMS[name]
        request = arm.request("q", backends)
        opts = isolated_options(model=request.model, system_prompt=request.system_prompt,
                                max_turns=request.max_turns, output_schema=request.output_schema,
                                tools=arm.tools(backends, Usage()))
        assert (opts.setting_sources, opts.tools, opts.strict_mcp_config) == ([], [], True)
        assert opts.allowed_tools == [f"mcp__warehouse__{t}" for t in expected]


def big_corpus(root):
    """About 125k tokens at 4 characters a token: two 62.5k-token documents and a small one."""
    (root / "tickets").mkdir(parents=True)
    (root / "wiki.md").write_text("w" * 250_000)
    (root / "handbook.md").write_text("h" * 250_000)
    (root / "tickets" / "TKT-9.md").write_text("A short ticket.\n")
    return root


def test_documents_under_the_cap_are_used_whole_and_not_truncated():
    docs = make_backends(SEED, None, documents=DOCS).knowledge.documents
    assert docs.describe()["truncated"] is False
    assert docs.describe()["omitted"] == []


def test_documents_over_the_cap_need_a_person_picked_subset(tmp_path):
    corpus = big_corpus(tmp_path / "docs")
    with pytest.raises(SystemExit, match="over the 100000-token cap.*--documents-subset"):
        make_backends(SEED, None, documents=corpus)


def test_over_the_cap_the_picked_subset_is_used_and_the_arm_is_flagged_truncated(tmp_path):
    corpus = big_corpus(tmp_path / "docs")
    subset = tmp_path / "subset.txt"
    subset.write_text("# picked by the data owner\nwiki.md\ntickets/TKT-9.md\n")
    backends = make_backends(SEED, None, documents=corpus, documents_subset=subset)
    prompt = ARMS["docs"].system_prompt(backends)
    assert '<document path="wiki.md">' in prompt and '<document path="tickets/TKT-9.md">' in prompt
    assert "handbook.md" not in prompt
    described = backends.knowledge.documents.describe()
    assert described["truncated"] is True
    assert described["omitted"] == ["handbook.md"]
    assert (described["documents_used"], described["documents_total"]) == (2, 3)
    assert described["token_cap"] == 100_000
    assert 62_500 <= described["tokens"] < 100_000


def test_a_subset_that_is_still_over_the_cap_is_refused(tmp_path):
    corpus = big_corpus(tmp_path / "docs")
    subset = tmp_path / "subset.txt"
    subset.write_text("wiki.md\nhandbook.md\n")
    with pytest.raises(SystemExit, match="still over the 100000-token cap"):
        make_backends(SEED, None, documents=corpus, documents_subset=subset)


def test_a_subset_naming_a_missing_document_is_refused(tmp_path):
    corpus = big_corpus(tmp_path / "docs")
    subset = tmp_path / "subset.txt"
    subset.write_text("wiki.md\nnot-there.md\n")
    with pytest.raises(SystemExit, match="not-there.md"):
        make_backends(SEED, None, documents=corpus, documents_subset=subset)


def test_a_subset_is_refused_when_every_document_fits(tmp_path):
    subset = tmp_path / "subset.txt"
    subset.write_text("finance-definitions.md\n")
    with pytest.raises(SystemExit, match="fit under the cap"):
        make_backends(SEED, None, documents=DOCS, documents_subset=subset)


class ToolCountingLLM:
    """Answers with the number of tools it was given, so each arm records a different answer."""

    def run_agent(self, request, tools):
        return AgentResult(output={"answer_status": "answered", "answer": str(len(tools)), "sql": ""})


def test_each_arm_replays_its_own_recording_of_the_same_question(tmp_path):
    cassette = tmp_path / "c.jsonl"
    recorder = make_backends(SEED, None, **KNOWLEDGE_SOURCES)
    recorder = dataclasses.replace(recorder, llm=RecordingLLM(ToolCountingLLM(), cassette))
    for name in ("floor", "catalog", "docs"):
        recorder.llm.run_agent(ARMS[name].request("q", recorder), ARMS[name].tools(recorder, Usage()))

    replayer = dataclasses.replace(recorder, llm=ReplayLLM(cassette))
    answers = {name: replayer.llm.run_agent(ARMS[name].request("q", replayer),
                                            ARMS[name].tools(replayer, Usage())).output["answer"]
               for name in ("docs", "catalog", "floor")}
    assert answers == {"floor": "1", "catalog": "3", "docs": "1"}


def test_an_arm_without_its_knowledge_source_is_refused():
    backends = make_backends(SEED, None)
    with pytest.raises(SystemExit, match="pass --catalog"):
        ARMS["catalog"].request("q", backends)
