# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Curation by file (#28, Q152-Q154): the edits file, plan (read-only), apply (CreateChangeSet only) and the
isolated curator agent. Every AWS client is stubbed; no test makes an AWS call or runs a model."""

import argparse
import inspect
import json
import re
import shutil
from pathlib import Path

import pytest

from context_evals import cli, curate, curate_agent, curate_apply
from context_evals.curate import TABLE_TYPE

from aws_stubs import ACCOUNT, REGION, StubSession
from conftest import KNOWLEDGE

AC = "ac-test"
DOCS = KNOWLEDGE / "documents"
CATALOG = KNOWLEDGE / "catalog.json"
EDITS = Path(__file__).resolve().parent.parent / "fixtures" / "curation" / "edits.yaml"
COLUMN_TYPE = "AWS::CONTEXT::COLUMN"


def table_id(t):
    return f"glueTable:arn%3Aaws%3Aglue%3A{REGION}%3A{ACCOUNT}%3Atable%2Fplaceholder%2F{t}"


def column_id(t, c):
    return f"glueColumn:arn%3Aaws%3Aglue%3A{REGION}%3A{ACCOUNT}%3Atable%2Fplaceholder%2F{t}%2F{c}"


def s(v):
    return {"stringValue": v}


def search_item(node_id, name, type_=TABLE_TYPE, **props):
    return {"nodeId": node_id, "entityType": "NODE", "score": 1.0,
            "properties": {"nodeType": s(type_), "name": s(name), **{k: s(v) for k, v in props.items()}}}


def neighbor(seed, node_id, name, edge="AWS::CONTEXT::HAS_COLUMN", type_=COLUMN_TYPE, **props):
    return {"nodeId": node_id, "depth": 1,
            "properties": {"nodeType": s(type_), "name": s(name), **{k: s(v) for k, v in props.items()}},
            "pathEdges": [{"edgeId": {"from": seed, "to": node_id}, "properties": {"edgeType": s(edge)}}]}


def stub_search(stub, query, items, search_type="AUTO"):
    stub.add_response("search_agent_context", {"items": items},
                      {"agentContextId": AC, "query": query, "searchType": search_type, "maxResults": 50})


def stub_traverse(stub, node_id, items):
    stub.add_response("traverse_agent_context", {"items": items},
                      {"agentContextId": AC, "nodeId": node_id, "maxResults": 1000,
                       "traversalStrategy": {"direction": "OUTGOING", "maxDepth": 1}})


def stub_fixture_reads(stub, *, orders_desc="One row per order.", status_desc="shipped, pending or cancelled.",
                       region_desc="Sales region: north or south.", refs_edge=False):
    """What planning fixtures/curation/edits.yaml reads, in order."""
    o, c = table_id("orders"), table_id("customers")
    stub_search(stub, "orders", [search_item(table_id("orders_test"), "orders_test", description="test copy"),
                                 search_item(o, "orders", description=orders_desc, tableArn="arn-placeholder")])
    stub_traverse(stub, o, [neighbor(o, column_id("orders", n), n, description=d) for n, d in
                            [("status", status_desc), ("customer_id", "The customer."), ("order_id", "Order key.")]])
    stub_search(stub, "customers", [search_item(c, "customers")])
    stub_traverse(stub, c, [neighbor(c, column_id("customers", n), n, description=d) for n, d in
                            [("customer_id", "Customer key."), ("region", region_desc)]])
    stub_traverse(stub, column_id("orders", "customer_id"),
                  [neighbor(column_id("orders", "customer_id"), column_id("customers", "customer_id"),
                            "customer_id", edge="REFERENCES")] if refs_edge else [])
    stub_traverse(stub, column_id("orders", "order_id"),
                  [neighbor(column_id("orders", "order_id"), column_id("customers", "customer_id"), "customer_id",
                            edge="REFERENCES")])


def args(step, edits=EDITS, **kw):
    ns = dict(command="curate", step=step, edits=edits, documents=DOCS, catalog=CATALOG, profile="p",
              region=REGION, agent_context_id=AC, yes=False)
    return argparse.Namespace(**{**ns, **kw})


# ---------------------------------------------------------------- the edits file

def test_the_example_edits_file_is_valid():
    edits = curate.load_edits(EDITS, DOCS, curate.load_catalog(CATALOG))
    assert [e.op for e in edits] == ["update", "update", "update", "put", "delete"]
    assert edits[1].entity == curate.Ref("orders.status", column=True)
    assert ACCOUNT not in EDITS.read_text()


def test_a_bad_edits_file_is_refused_with_every_problem(tmp_path):
    bad = tmp_path / "edits.yaml"
    bad.write_text("""
- op: update
  entity: {name: orders, type: "AWS::CONTEXT::TABLE"}
  set: {description: "fine"}
- op: update
  entity: {name: orders, type: "AWS::CONTEXT::TABLE"}
  set: {description: "x", nodeType: "y", tableArn: "z"}
  source: ../catalog.json
- op: update
  entity: {column: orders}
  set: {description: "x"}
  source: nope.md
- op: put
  from: {column: orders.customer_id}
  to: {column: customers.customer_id}
  edgeType: references
  source: catalog:orders.nope
- op: delete
  from: {column: orders.customer_id}
  to: {column: orders.customer_id}
  edgeType: MAPPED_TO
  source: catalog:nope
- op: rename
  source: finance-definitions.md
""")
    with pytest.raises(SystemExit) as e:
        curate.load_edits(bad, DOCS, curate.load_catalog(CATALOG))
    msg = str(e.value)
    for expected in ["entry 1: source is required", "entry 2: source: '../catalog.json': '..' isn't allowed",
                     "'nodeType' can't be set", "'tableArn' can't be set", "column must be table.column",
                     "'nope.md': no such document", "has no column 'nope'", "edgeType must be",
                     "MAPPED_TO is reserved", "no table 'nope'", "from and to are the same",
                     "op must be one of"]:
        assert expected in msg, expected


def test_an_attribute_set_twice_is_refused(tmp_path):
    dup = tmp_path / "edits.yaml"
    entry = ('- op: update\n  entity: {column: orders.status}\n  set: {description: "%s"}\n'
             '  source: catalog:orders.status\n')
    dup.write_text(entry % "a" + entry % "b")
    with pytest.raises(SystemExit, match="entry 2: repeats entry 1"):
        curate.load_edits(dup, DOCS, curate.load_catalog(CATALOG))


def test_document_paths_stay_under_the_documents_directory(tmp_path):
    docs = tmp_path / "documents"
    docs.mkdir()
    (docs / "a.md").write_text("a")
    (tmp_path / "secret.md").write_text("s")
    (docs / "link.md").symlink_to(tmp_path / "secret.md")
    (docs / "data.json").write_text("{}")
    assert curate.document_path(docs, "a.md") == docs / "a.md"
    for bad in ["../secret.md", str(tmp_path / "secret.md"), "link.md", "data.json", "", "~/x.md"]:
        with pytest.raises(ValueError):
            curate.document_path(docs, bad)
    assert curate.list_documents(docs) == ["a.md"]


# ---------------------------------------------------------------- plan

def test_plan_resolves_exactly_prints_current_and_new_and_calls_only_reads(no_aws, capsys):
    session = StubSession()
    stub_fixture_reads(session.stub("context"))
    curate.main(args("plan"), session)  # a Stubber with no write queued fails any write
    session.assert_no_pending_responses()
    out = capsys.readouterr().out
    assert ACCOUNT not in out and "%3A" not in out
    assert "glueTable:arn:aws:glue:us-west-2:<account>:table/placeholder/orders" in out
    assert "orders_test" not in out  # the look-alike is never taken
    assert '"One row per order."\n      -> "One row per order. Only shipped' in out
    assert "source: tickets/TKT-1.md" in out
    assert "-> add REFERENCES" in out and "-> remove REFERENCES" in out
    assert "sent back unchanged (the node's identity isn't known offline): name, tableArn" in out
    assert "5 operations to send" in out


def test_plan_refuses_no_match_and_ambiguity_listing_every_entry(no_aws, tmp_path):
    edits = tmp_path / "edits.yaml"
    edits.write_text("""
- op: update
  entity: {name: orders, type: "AWS::CONTEXT::TABLE"}
  set: {description: "x"}
  source: finance-definitions.md
- op: update
  entity: {name: customers, type: "AWS::CONTEXT::TABLE"}
  set: {description: "y"}
  source: finance-definitions.md
""")
    session = StubSession()
    stub = session.stub("context")
    stub_search(stub, "orders", [search_item(table_id("orders"), "orders"),
                                 search_item(table_id("orders") + "2", "orders")])
    stub_search(stub, "customers", [search_item(table_id("customers_v2"), "customers_v2")])
    stub_search(stub, "customers", [], search_type="KEYWORD")
    with pytest.raises(SystemExit) as e:
        curate.main(args("plan", edits=edits), session)
    msg = str(e.value)
    assert "entry 1: 2 AWS::CONTEXT::TABLE nodes are named 'orders'" in msg and "refusing to guess" in msg
    assert "entry 2: no AWS::CONTEXT::TABLE named 'customers'" in msg and "near: customers_v2" in msg
    assert ACCOUNT not in msg


def test_plan_warns_when_a_long_description_would_hide_the_edit(no_aws, tmp_path, capsys):
    edits = tmp_path / "edits.yaml"
    edits.write_text('- op: update\n  entity: {name: orders, type: "AWS::CONTEXT::TABLE"}\n'
                     '  set: {description: "x"}\n  source: finance-definitions.md\n')
    session = StubSession()
    stub_search(session.stub("context"), "orders",
                [search_item(table_id("orders"), "orders", longDescription="ingested")])
    curate.main(args("plan", edits=edits), session)
    assert "warning: the node also has longDescription" in capsys.readouterr().out


# ---------------------------------------------------------------- apply

def expected_operations():
    o, oc = table_id("orders"), column_id("orders", "customer_id")
    return [
        {"update": {"entity": {"nodeId": o}, "properties": {
            "nodeType": s(TABLE_TYPE), "name": s("orders"), "tableArn": s("arn-placeholder"),
            "description": s("One row per order. Only shipped orders count toward customer spend; pending and "
                             "cancelled orders aren't revenue.")}}},
        {"update": {"entity": {"nodeId": column_id("orders", "status")}, "properties": {
            "nodeType": s(COLUMN_TYPE), "name": s("status"),
            "description": s("shipped, pending or cancelled. Only shipped orders count toward spend.")}}},
        {"update": {"entity": {"nodeId": column_id("customers", "region")}, "properties": {
            "nodeType": s(COLUMN_TYPE), "name": s("region"),
            "description": s("Sales region, north or south: the only two reported. Assigned once, at sign-up.")}}},
        {"put": {"entity": {"edgeId": {"from": oc, "to": column_id("customers", "customer_id")}},
                 "properties": {"edgeType": s("REFERENCES")}}},
        {"delete": {"entity": {"edgeId": {"from": column_id("orders", "order_id"),
                                          "to": column_id("customers", "customer_id")}},
                    "properties": {"edgeType": s("REFERENCES")}}},
    ]


def copy_edits(tmp_path):
    edits = tmp_path / "curation" / "edits.yaml"
    edits.parent.mkdir()
    shutil.copy(EDITS, edits)
    return edits


def stub_change_sets(stub, ops, status):
    """Queue one CreateChangeSet per source, in the order apply sends them; returns the groups."""
    groups: dict = {}
    for op in ops:
        groups.setdefault(curate_apply.sources(op), []).append(op)
    for n, group in enumerate(groups.values(), 1):
        stub.add_response("create_change_set", {"id": f"cs-{n}", "status": status},
                          {"agentContextId": AC, "operations": group,
                           "clientToken": curate_apply.client_token(AC, group)})
    return list(groups.values())


def test_apply_sends_one_change_set_per_source_and_records_it_scrubbed(no_aws, tmp_path, capsys):
    edits = copy_edits(tmp_path)
    session = StubSession()
    stub = session.stub("context")
    stub_fixture_reads(stub)
    groups = stub_change_sets(stub, expected_operations(), "PUBLISHED")
    curate.main(args("apply", edits=edits, yes=True), session)
    session.assert_no_pending_responses()
    out = capsys.readouterr().out
    assert len(groups) > 1  # one table's entities per change set
    assert all(f"change set cs-{n}: PUBLISHED ({len(g)} operations)" in out for n, g in enumerate(groups, 1))
    assert ACCOUNT not in out
    text = (edits.parent / "applied.jsonl").read_text()
    assert ACCOUNT not in text and "glueTable" not in text  # names, not node IDs
    records = [json.loads(ln) for ln in text.splitlines()]
    assert [r["op"] for r in records] == ["update", "update", "update", "put", "delete"]
    assert records[1] == {"op": "update", "entity": {"column": "orders.status"},
                          "set": {"description": "shipped, pending or cancelled. Only shipped orders count toward "
                                                 "spend."},
                          "source": "catalog:orders.status", "change_set_id": records[1]["change_set_id"],
                          "status": "PUBLISHED",
                          "applied_at": records[1]["applied_at"]}

    # Re-applied before search catches up: every entry is skipped by its record, nothing is sent.
    session = StubSession()
    stub_fixture_reads(session.stub("context"))
    curate.main(args("apply", edits=edits, yes=True), session)
    session.assert_no_pending_responses()
    out = capsys.readouterr().out
    assert len(re.findall(r"already applied in change set cs-\d+ \(PUBLISHED\); skipped", out)) == 4
    assert "already removed in change set cs-" in out and "nothing to apply" in out


def test_apply_skips_a_value_already_in_effect(no_aws, tmp_path, capsys):
    edits = copy_edits(tmp_path)
    session = StubSession()
    stub_fixture_reads(session.stub("context"),
                       status_desc="shipped, pending or cancelled. Only shipped orders count toward spend.",
                       refs_edge=True)
    stub = session.stub("context")
    ops = [op for i, op in enumerate(expected_operations()) if i not in (1, 3)]
    groups = stub_change_sets(stub, ops, "PENDING")
    curate.main(args("apply", edits=edits, yes=True), session)
    out = capsys.readouterr().out
    assert "description: already" in out and "the edge exists (REFERENCES); skipped" in out
    assert sum(len(g) for g in groups) == 3
    assert "change set cs-1: PENDING" in out and "Curation -> Changes to review" in out


def test_a_pending_record_is_checked_and_a_rejected_one_is_sent_again(no_aws, tmp_path, capsys):
    edits = tmp_path / "edits.yaml"
    edits.write_text('- op: update\n  entity: {name: customers, type: "AWS::CONTEXT::TABLE"}\n'
                     '  set: {description: "x"}\n  source: finance-definitions.md\n')
    record = {"op": "update", "entity": {"name": "customers", "type": TABLE_TYPE}, "set": {"description": "x"},
              "source": "finance-definitions.md", "change_set_id": "cs-1", "status": "PENDING"}
    (tmp_path / "applied.jsonl").write_text(json.dumps(record) + "\n")
    for live, skipped in [("PENDING", True), ("SUPPRESSED", False)]:
        session = StubSession()
        stub = session.stub("context")
        stub_search(stub, "customers", [search_item(table_id("customers"), "customers")])
        stub.add_response("get_change_set", {"agentContextId": AC, "id": "cs-1", "status": live,
                                             "createdAt": "2026-12-13T00:00:00Z",
                                             "updatedAt": "2026-12-13T00:00:00Z", "changeSetVersion": 1},
                          {"agentContextId": AC, "changeSetId": "cs-1"})
        curate.main(args("plan", edits=edits), session)
        session.assert_no_pending_responses()
        out = capsys.readouterr().out
        assert ("already applied in change set cs-1 (PENDING)" in out) is skipped
        assert ("1 operations to send" in out) is not skipped


def test_apply_asks_first_and_does_nothing_when_declined(no_aws, tmp_path):
    edits = copy_edits(tmp_path)
    session = StubSession()
    stub_fixture_reads(session.stub("context"))
    with pytest.raises(SystemExit, match="not applied"):
        curate.main(args("apply", edits=edits), session, confirm=lambda prompt: "n")
    session.assert_no_pending_responses()  # no CreateChangeSet was queued, and none was called
    assert not (edits.parent / "applied.jsonl").exists()


def test_apply_splits_over_1000_operations(no_aws, tmp_path, capsys):
    session = StubSession()
    stub = session.stub("context")
    planned = []
    for i in range(1001):
        e = curate.Edit(index=i + 1, op="update", source="finance-definitions.md",
                        entity=curate.Ref(f"t{i}", TABLE_TYPE), set={"description": "d"})
        op = {"update": {"entity": {"nodeId": "glueTable:arn:aws:glue:us-west-2:1:table/db/t"},  # one source
                         "properties": {"nodeType": s(TABLE_TYPE), "description": s("d")}}}
        planned.append(curate.Planned(e, op, [], sent_set={"description": "d"}))
    for n, batch in [(1, planned[:1000]), (2, planned[1000:])]:
        ops = [p.operation for p in batch]
        stub.add_response("create_change_set", {"id": f"cs-{n}", "status": "PUBLISHED"},
                          {"agentContextId": AC, "operations": ops, "clientToken": curate_apply.client_token(AC, ops)})
    records = curate_apply.apply(planned, session.client("context"), AC, tmp_path / "applied.jsonl", yes=True)
    session.assert_no_pending_responses()
    assert [r["change_set_id"] for r in records].count("cs-2") == 1 and len(records) == 1001


# ---------------------------------------------------------------- which operations each part can call

def _named_operations(module):
    from botocore import xform_name

    model = StubSession().client("context").meta.service_model
    methods = {xform_name(op): op for op in model.operation_names}
    source = inspect.getsource(module)
    return {methods[m] for m in methods if re.search(rf"\.{m}\(", source)}


READS = ("Get", "List", "Search", "Traverse")


def test_plan_and_propose_call_only_reads_and_apply_only_adds_create_change_set():
    assert _named_operations(curate) == {"SearchAgentContext", "TraverseAgentContext", "GetChangeSet"}
    assert all(op.startswith(READS) for op in _named_operations(curate_agent))
    assert _named_operations(curate_apply) == {"CreateChangeSet"}


# ---------------------------------------------------------------- the curator agent

def benchmark(tmp_path):
    """A benchmark-shaped directory: documents/, catalog.json, and the generator's hidden/ beside them."""
    root = tmp_path / "bench"
    shutil.copytree(DOCS, root / "documents")
    shutil.copy(CATALOG, root / "catalog.json")
    (root / "hidden").mkdir()
    (root / "hidden" / "knowledge_map.json").write_text('{"answer": "key"}')
    return root


def curator(tmp_path, session=None):
    from context_evals.agent_context import AgentContext

    root = benchmark(tmp_path)
    ctx = AgentContext((session or StubSession()).client("context"), None, None, AC)
    return curate_agent.Curator(root / "documents", root / "catalog.json", ctx, tmp_path / "out" / "edits.yaml")


def test_the_curator_has_only_its_tools_and_the_arms_isolation(no_aws, tmp_path):
    c = curator(tmp_path)
    assert [t.name for t in c.tools()] == list(curate_agent.TOOLS) == [
        "list_documents", "read_document", "read_catalog", "search_context", "explore_context", "propose_edit",
        "finish"]
    opts = curate_agent.options(c, model="opus", max_turns=150, budget_usd=15.0)
    assert (opts.setting_sources, opts.tools, opts.strict_mcp_config) == ([], [], True)
    assert list(opts.mcp_servers) == ["warehouse"]
    assert opts.allowed_tools == [f"mcp__warehouse__{t}" for t in curate_agent.TOOLS]
    assert (opts.max_turns, opts.max_budget_usd, opts.model) == (150, 15.0, "claude-opus-5-5")  # pinned (#28)
    assert list(Path(opts.cwd).iterdir()) == []
    prompt = curate_agent.SYSTEM_PROMPT.lower()
    for word in ("eval", "arm", "benchmark", "gold", "probe", "r1", "hidden"):
        assert not re.search(rf"\b{word}", prompt), word
    assert "don't write sql" in prompt and "cite" in prompt


def test_read_document_refuses_anything_outside_the_documents(no_aws, tmp_path):
    c = curator(tmp_path)
    read = {t.name: t.handler for t in c.tools()}["read_document"]
    assert "Customer spend" in read({"path": "finance-definitions.md"})["text"]
    (c.documents / "escape.md").symlink_to(c.documents.parent / "hidden" / "knowledge_map.json")
    from context_evals.llm import ToolError

    for bad in ["../hidden/knowledge_map.json", "../catalog.json", str(c.documents.parent / "hidden" /
                "knowledge_map.json"), "escape.md", "tickets/../../hidden/knowledge_map.json", "../../README.md"]:
        with pytest.raises(ToolError):
            read({"path": bad})
    assert "escape.md" not in {t.name: t.handler for t in c.tools()}["list_documents"]({})["documents"]
    assert c.read == {"finance-definitions.md"}


def test_the_curator_refuses_documents_that_hold_the_hidden_directory(no_aws, tmp_path):
    from context_evals.agent_context import AgentContext

    root = benchmark(tmp_path)
    with pytest.raises(SystemExit, match="hidden"):
        curate_agent.Curator(root, root / "catalog.json", AgentContext(StubSession().client("context"), None, None,
                                                                       AC), tmp_path / "e.yaml")


def test_the_curator_sees_node_handles_not_node_ids(no_aws, tmp_path):
    session = StubSession()
    stub = session.stub("context")
    stub.add_response("search_agent_context", {"items": [{**search_item(table_id("orders"), "orders"),
                                                          "summary": f"table in account {ACCOUNT}"}]},
                      {"agentContextId": AC, "query": "orders", "searchType": "AUTO", "maxResults": 8})
    stub.add_response("traverse_agent_context", {"items": [neighbor(table_id("orders"), column_id("orders", "status"),
                                                                     "status")]},
                      {"agentContextId": AC, "nodeId": table_id("orders"), "maxResults": 40,
                       "traversalStrategy": {"direction": "BOTH", "maxDepth": 1}})
    c = curator(tmp_path, session)
    tools = {t.name: t.handler for t in c.tools()}
    found = tools["search_context"]({"query": "orders"})
    assert found[0]["nodeId"] == "n1" and ACCOUNT not in json.dumps(found)
    near = tools["explore_context"]({"node": "n1"})
    assert near[0]["nodeId"] == "n2" and near[0]["edge"] == "HAS_COLUMN"
    assert c.api_calls == {"SearchAgentContext": 1, "TraverseAgentContext": 1}
    log = (tmp_path / "out" / curate_agent.LOG_FILE).read_text()
    assert ACCOUNT not in log and len(log.splitlines()) == 2


def test_propose_edit_checks_the_entry_its_source_and_its_entity(no_aws, tmp_path):
    from context_evals.llm import ToolError

    session = StubSession()
    stub_search(session.stub("context"), "orders", [search_item(table_id("orders"), "orders")])
    c = curator(tmp_path, session)
    tools = {t.name: t.handler for t in c.tools()}
    entry = {"op": "update", "entity": {"name": "orders", "type": TABLE_TYPE},
             "set": {"description": "Only shipped orders count toward spend."}, "source": "finance-definitions.md"}
    with pytest.raises(ToolError, match="cite only a document you have read"):
        tools["propose_edit"](entry)
    with pytest.raises(ToolError, match="source is required"):
        tools["propose_edit"]({**entry, "source": ""})
    tools["read_document"]({"path": "finance-definitions.md"})
    assert tools["propose_edit"](entry) == {"proposed": 1, "total": 1}
    with pytest.raises(ToolError, match="already proposed"):
        tools["propose_edit"]({**entry, "set": {"description": "x"}, "source": "catalog:orders"})
    assert tools["propose_edit"]({**entry, "set": {"shortDescription": "x"}, "source": "catalog:orders"})["total"] == 2
    session.assert_no_pending_responses()
    written = c.out.read_text()
    assert written.startswith("# Proposed by an isolated agent")
    edits = curate.load_edits(c.out, c.documents, c.catalog)  # what it writes is a valid edits file
    assert [e.source for e in edits] == ["finance-definitions.md", "catalog:orders"]


def test_propose_runs_the_agent_and_records_its_cost_and_calls(no_aws, tmp_path, monkeypatch):
    from claude_agent_sdk import ResultMessage

    root = benchmark(tmp_path)
    session = StubSession()
    stub_search(session.stub("context"), "orders", [search_item(table_id("orders"), "orders")])
    seen = {}

    async def fake_query(*, prompt, options):
        seen["options"] = options
        tools = {t.name: t for t in curator_ref["c"].tools()}  # the same handlers the MCP server wraps
        tools["read_document"].handler({"path": "finance-definitions.md"})
        tools["propose_edit"].handler({"op": "update", "entity": {"name": "orders", "type": TABLE_TYPE},
                                       "set": {"description": "d"}, "source": "finance-definitions.md"})
        tools["finish"].handler({"summary": "one edit"})
        yield ResultMessage(subtype="error_max_budget_usd", duration_ms=10, duration_api_ms=9, is_error=True,
                            num_turns=7, session_id="s", total_cost_usd=1.25,
                            usage={"input_tokens": 100, "output_tokens": 20})

    curator_ref = {}
    real = curate_agent.Curator

    def capture(*a, **kw):
        curator_ref["c"] = real(*a, **kw)
        return curator_ref["c"]

    out = tmp_path / "curation" / "edits.yaml"
    ns = argparse.Namespace(out=out, documents=root / "documents", catalog=None, profile="p", region=REGION,
                            agent_context_id=AC, model="opus", max_turns=150, budget_usd=15.0, overwrite=False)
    monkeypatch.setattr(curate_agent, "Curator", capture)
    summary = curate_agent.main(ns, session, query_fn=fake_query)
    assert summary["curated_by"] == "agent" and summary["stop"] == "max_budget_usd"
    # Pinned (#28): the curator ran on the alias's ID, and the summary records both.
    assert (summary["model"], summary["model_requested"]) == ("claude-opus-5-5", "opus")
    assert seen["options"].model == "claude-opus-5-5"
    assert seen["options"].env["ANTHROPIC_DEFAULT_OPUS_MODEL"] == "claude-opus-5-5"
    assert (summary["num_turns"], summary["model_cost_usd"], summary["proposals"]) == (7, 1.25, 1)
    assert summary["aws_context_calls"] == {"SearchAgentContext": 1}
    assert summary["isolation"]["tools"] == list(curate_agent.TOOLS)
    assert json.loads((out.parent / curate_agent.SUMMARY_FILE).read_text()) == json.loads(json.dumps(summary))
    assert len((out.parent / curate_agent.LOG_FILE).read_text().splitlines()) == 3
    assert out.exists() and seen["options"].max_budget_usd == 15.0
    with pytest.raises(SystemExit, match="exists"):
        curate_agent.main(ns, session, query_fn=fake_query)


def test_the_cli_parses_curate():
    a = cli._parser().parse_args(["curate", "plan", "--edits", "e.yaml", "--documents", "d", "--profile", "p",
                                  "--region", REGION])
    assert (a.step, a.catalog, curate.catalog_path(a)) == ("plan", None, Path("catalog.json"))
    a = cli._parser().parse_args(["curate", "propose", "--out", "e.yaml", "--documents", "d", "--catalog", "c.json"])
    assert (a.model, a.max_turns, a.budget_usd) == ("opus", 150, 15.0)


def test_curate_needs_an_explicit_profile_and_region(no_aws):
    with pytest.raises(SystemExit, match="--profile and --region"):
        curate.main(args("plan", profile=None))


def test_run_returns_cleanly_on_a_raised_error_result(no_aws, tmp_path):
    from claude_agent_sdk import ResultError

    async def raising(*, prompt, options):
        raise ResultError("max turns", {"subtype": "error_max_turns", "num_turns": 150, "total_cost_usd": 3.0})
        yield  # pragma: no cover

    result = curate_agent.run(curator(tmp_path), None, query_fn=raising)
    assert (result["stop"], result["num_turns"], result["cost_usd"]) == ("max_turns", 150, 3.0)


def test_propose_stops_at_the_turn_cap_keeps_its_proposals_and_records_max_turns(no_aws, tmp_path, monkeypatch):
    # #28: the first curation reported 221 turns against a 150 cap. The cap counts model turns; num_turns counts
    # the prompt and every tool result, so parallel tool calls push it past the cap. A capped session stops at
    # the cap, in the cap's unit, keeps what it proposed and says why it stopped.
    from claude_agent_sdk import AssistantMessage, ResultError, ResultMessage, ToolUseBlock, UserMessage

    root = benchmark(tmp_path)
    session = StubSession()
    stub_search(session.stub("context"), "orders", [search_item(table_id("orders"), "orders")])
    cap, ref = 4, {}

    async def capped(*, prompt, options):
        assert options.max_turns == cap
        tools = {t.name: t for t in ref["c"].tools()}
        calls = 0
        for t in range(cap):
            for i in range(3):  # three parallel tool calls a response
                yield AssistantMessage(content=[ToolUseBlock(f"{t}-{i}", "mcp__warehouse__x", {})], model="m",
                                       message_id=f"msg-{t}")
            if t == 0:
                tools["read_document"].handler({"path": "finance-definitions.md"})
                tools["propose_edit"].handler({"op": "update", "entity": {"name": "orders", "type": TABLE_TYPE},
                                               "set": {"description": "d"}, "source": "finance-definitions.md"})
                tools["list_documents"].handler({})
            for i in range(3):
                calls += 1
                yield UserMessage(content=[{"type": "tool_result", "tool_use_id": f"{t}-{i}", "content": "ok"}])
        data = {"subtype": "error_max_turns", "is_error": True, "num_turns": 1 + calls, "total_cost_usd": 0.5,
                "usage": {"input_tokens": 10}, "duration_ms": 99}
        yield ResultMessage(subtype="error_max_turns", duration_ms=99, duration_api_ms=90, is_error=True,
                            num_turns=1 + calls, session_id="s", total_cost_usd=0.5, usage={"input_tokens": 10})
        raise ResultError("Reached maximum number of turns", data)

    real = curate_agent.Curator

    def capture(*a, **kw):
        ref["c"] = real(*a, **kw)
        return ref["c"]

    out = tmp_path / "curation" / "edits.yaml"
    ns = argparse.Namespace(out=out, documents=root / "documents", catalog=None, profile="p", region=REGION,
                            agent_context_id=AC, model="opus", max_turns=cap, budget_usd=15.0, overwrite=False)
    monkeypatch.setattr(curate_agent, "Curator", capture)
    summary = curate_agent.main(ns, session, query_fn=capped)
    assert summary["stop"] == "max_turns" and summary["finished"] is False
    assert (summary["model_turns"], summary["num_turns"]) == (cap, 1 + 3 * cap)
    assert (summary["model_cost_usd"], summary["proposals"]) == (0.5, 1)
    assert len(curate.load_edits(out, root / "documents", ref["c"].catalog)) == 1  # the proposal so far is kept


def test_apply_groups_operations_by_source_one_table_per_change_set():
    """Live: "A change can touch entities of at most one source". A Glue table and its columns are one source;
    an edge between two tables' columns touches two and goes alone."""
    from types import SimpleNamespace

    from context_evals.curate_apply import batches_of, source_of

    t = "glueTable:arn%3Aaws%3Aglue%3Aus-west-2%3A123456789012%3Atable%2Ftallgrass%2F"
    upd = lambda node: SimpleNamespace(operation={"update": {"entity": {"nodeId": node}, "properties": {}}})
    edge = lambda a, b: SimpleNamespace(operation={"put": {"entity": {"edgeId": {"from": a, "to": b}}}})
    ops = [upd(t + "ord_hdr"), upd(f"glueColumn:{t}ord_ln:ord_id"), upd(f"glueColumn:{t}ord_hdr:c_stat_cd"),
           edge(f"glueColumn:{t}ord_ln:ord_id", f"glueColumn:{t}ord_hdr:ord_id"), upd(t + "ord_ln")]
    assert source_of(f"glueColumn:{t}ord_ln:ord_id") == "arn:aws:glue:us-west-2:123456789012:table/tallgrass/ord_ln"
    batches = batches_of(ops)
    assert [len(b) for b in batches] == [2, 2, 1]
    assert batches[0] == [ops[0], ops[2]] and batches[1] == [ops[1], ops[4]] and batches[2] == [ops[3]]
