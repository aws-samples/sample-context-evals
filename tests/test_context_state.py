# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The Agent Context's curated state (#28, Q148): `context-state record` writes it, `context-state check` finds any
change by section, and `run --context-state` refuses a changed Agent Context. Every client is a botocore Stubber;
no test makes an AWS call."""

import dataclasses
import datetime as dt
import json

import pytest

from context_evals import context_state
from context_evals.agent_context import AgentContext

from aws_stubs import ACCOUNT, REGION, StubSession, context_arn, stub_agent_context, stub_kb_documents

AC = "ac-test"
KB = "KBFIXTURE1"
MANAGED = ("business-process", "data", "enterprise")  # what stub_agent_context maps, sorted
T0, T1 = "2026-12-01T00:00:00Z", "2026-12-05T00:00:00Z"


def put(node, name, **props):
    return {"put": {"entity": {"nodeId": node},
                    "properties": {"name": {"stringValue": name}, **{k: {"stringValue": v} for k, v in props.items()}}}}


def spec():
    """A curated Agent Context: ingestion's change set (operations on two pages), the curator's edit, an approved
    and a pending proposal, the three mapped managed ontologies, one unmapped customer ontology, a policy and
    an import task."""
    glue_arn = f"arn:aws:glue:{REGION}:{ACCOUNT}:table/tallgrass/orders"
    return {
        "change_sets": [
            {"id": "cs-ingest", "status": "PUBLISHED", "generatedBy": "DATA_SOURCE_INGESTION",
             "pages": [[put("t-orders", "orders", source=glue_arn), put("t-items", "order_items")],
                       [{"update": {"entity": {"edgeId": {"from": "t-orders", "to": "t-items"}},
                                    "properties": {"edgeType": {"stringValue": "data::JOINS"}}}}]]},
            {"id": "cs-edit", "status": "PUBLISHED", "generatedBy": "DIRECT_MODIFICATION",
             "pages": [[put("term-net", "net revenue", description="Excludes cancelled orders."),
                        {"delete": {"entity": {"nodeId": "term-dup"}}}]]},
        ],
        "proposals": [
            {"id": "cp-1", "changeSetId": "cs-edit", "status": "APPROVED", "revisionId": "r1", "title": "net revenue"},
            {"id": "cp-2", "changeSetId": "cs-p2", "status": "PENDING_REVIEW", "revisionId": "r1",
             "title": "glossary"},
        ],
        "ontologies": {o: {"version": "1", "source": f"@prefix {o}: <urn:{o}> ."} for o in MANAGED},
        "listed": ["tallgrass-scratch"],
        "policies": [{"id": "pol-1", "name": "auto-review", "status": "ACTIVE", "revisionId": "r3",
                      "lastPublishedVersion": "2"}],
        "tasks": [{"id": "task-1", "type": "IMPORT_DATA_DICTIONARY", "status": "COMPLETED"}],
    }


def stub_state(session, s, ac=AC):
    """Queue every call `context_state.read` makes, in order."""
    stub_agent_context(session, ac)
    stub_kb_documents(session, KB, s.get("kb_documents", ["finance-definitions.md"]))
    stub = session.stub("context")
    base = {"agentContextId": ac}
    model = session.client("context").meta.service_model
    for status in model.shape_for("ChangeSetStatus").enum:
        mine = [c for c in s["change_sets"] if c["status"] == status]
        stub.add_response("list_change_sets", {"items": [
            {"id": c["id"], "agentContextId": ac, "status": status, "generatedBy": c["generatedBy"],
             "createdAt": T0, "updatedAt": c.get("updatedAt", T1)} for c in mine]}, {**base, "status": status})
        for c in mine:
            if c["generatedBy"] in context_state.SYSTEM_GENERATED and status in context_state.TERMINAL:
                continue  # settled system-generated change sets: operations aren't read
            for i, page in enumerate(c["pages"]):
                resp = {"items": page, **({"nextToken": f"{c['id']}-{i + 1}"} if i + 1 < len(c["pages"]) else {})}
                params = {**base, "changeSetId": c["id"], **({"nextToken": f"{c['id']}-{i}"} if i else {})}
                stub.add_response("list_change_set_operations", resp, params)
    for status in model.shape_for("CurationProposalStatus").enum:
        stub.add_response("list_curation_proposals", {"items": [
            {**p, "agentContextId": ac, "createdAt": T0, "updatedAt": T1}
            for p in s["proposals"] if p["status"] == status]}, {**base, "status": status})
    stub.add_response("list_ontologies", {"items": [
        {"id": o, "arn": context_arn("ontology", o), "status": "PUBLISHED", "updatedAt": T0}
        for o in s["listed"]]}, {})
    for o in sorted(s["ontologies"]):
        d = s["ontologies"][o]
        if o in s.get("ontology_errors", ()):
            stub.add_client_error("get_ontology", "ValidationException", "not supported",
                                  expected_params={"ontologyId": o, "sourceFormat": "TURTLE"})
            continue
        stub.add_response("get_ontology", {"id": o, "arn": f"arn:aws:context:{REGION}::ontology/{o}",
                                           "version": d["version"], "status": "PUBLISHED", "updatedAt": T0,
                                           "source": d["source"], "sourceFormat": "TURTLE"},
                          {"ontologyId": o, "sourceFormat": "TURTLE"})
    stub.add_response("list_curation_policies", {"items": [
        {**p, "arn": context_arn("curation-policy", p["id"]), "createdAt": T0, "updatedAt": T1}
        for p in s["policies"]]}, base)
    stub.add_response("list_tasks", {"items": [
        {**t, "arn": context_arn("task", t["id"]), "agentContextId": ac, "createdAt": T0, "updatedAt": T1}
        for t in s["tasks"]]}, base)


def reader(session):
    return context_state.reader(session, AC)


def read(s, clock=None):
    session = StubSession()
    stub_state(session, s)
    state = context_state.read(reader(session), clock=clock)
    session.assert_no_pending_responses()
    return state


def at(day):
    return lambda: dt.datetime(2026, 12, day, tzinfo=dt.timezone.utc)


def test_the_state_records_curation_and_no_account_id(no_aws):
    state = read(spec())
    assert state["format"] == context_state.FORMAT and state["agent_context_id"] == AC
    assert state["agent_context"]["mappings_sha256"] and "tools" not in state["agent_context"]
    assert state["agent_context"]["updated_at"] == "2026-12-01T00:00:00Z"
    ingest, edit = (next(c for c in state["change_sets"] if c["id"] == i) for i in ("cs-ingest", "cs-edit"))
    assert ingest["operations"] == "not read (system-generated, settled)"
    assert edit["operations"]["count"] == 2
    assert edit["operations"]["by_type"] == {"delete": 1, "put": 1}
    assert len(edit["operations"]["sha256"]) == 64
    assert [p["status"] for p in state["curation_proposals"]] == ["APPROVED", "PENDING_REVIEW"]
    assert [o["id"] for o in state["ontologies"]] == list(MANAGED)
    assert all(len(o["source_sha256"]) == 64 for o in state["ontologies"])
    assert state["unhashed"] == {"unmapped_ontologies": ["tallgrass-scratch"]}
    assert state["curation_policies"][0]["last_published_version"] == "2"
    assert state["calls"]["ListChangeSets"] == 6 and state["calls"]["ListCurationProposals"] == 7
    assert state["calls"]["ListChangeSetOperations"] == 1
    assert ACCOUNT not in json.dumps(state) and "arn:" not in json.dumps(state)
    assert context_state.state_sha256(state) == state["state_sha256"]


def test_the_hash_leaves_out_volatile_fields_and_the_order_operations_are_listed_in(no_aws):
    first = read(spec(), clock=at(6))
    s = spec()
    a, b = s["change_sets"][1]["pages"][0]
    s["change_sets"][1]["pages"] = [[b], [a]]  # reordered and split over two pages: more calls, same state
    s["listed"] = ["tallgrass-scratch", "another-unmapped"]  # other ontologies in the account aren't hashed
    again = read(s, clock=at(9))
    assert first["recorded_at"] != again["recorded_at"] and first["calls"] != again["calls"]
    assert first["state_sha256"] == again["state_sha256"]
    assert context_state.differences(first, again) == {}


@pytest.mark.parametrize("change, section, expect", [
    (lambda s: s["proposals"][1].update(status="APPROVED", revisionId="r2"), "curation_proposals", "cp-2 status"),
    (lambda s: s["change_sets"].append({"id": "cs-new", "status": "PUBLISHED", "generatedBy": "DIRECT_MODIFICATION",
                                        "pages": [[put("term-x", "x")]]}), "change_sets", "added cs-new"),
    (lambda s: s["change_sets"][1]["pages"][0].append(put("term-y", "y")), "change_sets",
     "cs-edit operations.by_type.put"),
    (lambda s: s["ontologies"]["enterprise"].update(source="@prefix e: <urn:e2> ."), "ontologies",
     "enterprise source_sha256"),
    (lambda s: s["policies"][0].update(revisionId="r4"), "curation_policies", "pol-1 revision_id"),
    (lambda s: s["tasks"].append({"id": "task-2", "type": "IMPORT_ONTOLOGY", "status": "IN_PROGRESS"}), "tasks",
     "added task-2"),
])
def test_a_curation_change_is_found_in_its_section(no_aws, change, section, expect):
    recorded = read(spec())
    s = spec()
    change(s)
    live = read(s)
    assert live["state_sha256"] != recorded["state_sha256"]
    diffs = context_state.differences(recorded, live)
    assert list(diffs) == [section]
    assert any(line.startswith(expect) for line in diffs[section]), diffs


def test_a_resynced_knowledge_base_is_found_in_agent_context(no_aws):
    recorded = read(spec())
    s = spec()
    s["kb_documents"] = ["finance-definitions.md", "tickets/TKT-9.md"]
    diffs = context_state.differences(recorded, read(s))
    assert list(diffs) == ["agent_context"]
    assert any(line.startswith(f"knowledge_bases.{KB}.sha256") for line in diffs["agent_context"])


def test_an_ontology_get_ontology_refuses_is_recorded_not_fatal(no_aws):
    s = spec()
    s["ontology_errors"] = {"business-process"}
    state = read(s)
    assert state["ontologies"][0] == {"id": "business-process", "error": "ValidationException"}
    assert state["state_sha256"] == read(s)["state_sha256"]  # an error code is as stable as a definition


def test_warnings_name_what_could_change_the_state_by_itself(no_aws):
    state = read(spec())
    out = context_state.warnings(state)
    assert any("1 curation proposals are pending review" in w for w in out)


# ---- the CLI -----------------------------------------------------------------------------------------------

def cli(monkeypatch, session, *argv):
    from context_evals import aws
    from context_evals.cli import main

    monkeypatch.setattr(aws, "session", lambda profile, region, needed_by: session)
    main(["context-state", *argv, "--profile", "p", "--region", REGION])


def test_record_then_check_unchanged_and_changed(no_aws, monkeypatch, tmp_path, capsys):
    run_dir = tmp_path / "curation"
    session = StubSession()
    session.stub("context").add_response("list_agent_contexts", {"items": [
        {"id": AC, "name": "tallgrass", "updatedAt": T0}]}, {})
    stub_state(session, spec())
    cli(monkeypatch, session, "record", "--run-dir", str(run_dir))
    session.assert_no_pending_responses()
    recorded = json.loads((run_dir / context_state.FILE).read_text())
    assert ACCOUNT not in (run_dir / context_state.FILE).read_text()
    out = capsys.readouterr()
    assert "wrote" in out.out and "pending review" in out.err

    with pytest.raises(SystemExit, match="exists"):  # a re-record would hide a change
        cli(monkeypatch, StubSession(), "record", "--run-dir", str(run_dir))

    session = StubSession()
    stub_state(session, spec())  # the ID comes from the recorded file: no ListAgentContexts
    cli(monkeypatch, session, "check", "--run-dir", str(run_dir))
    assert f"unchanged: Agent Context {AC}" in capsys.readouterr().out

    s = spec()
    s["proposals"][1]["status"] = "REJECTED"
    session = StubSession()
    stub_state(session, s)
    with pytest.raises(SystemExit) as e:
        cli(monkeypatch, session, "check", "--run-dir", str(run_dir))
    assert e.value.code == 1
    out = capsys.readouterr().out
    assert out.startswith("CHANGED") and "curation_proposals: 1 changed" in out
    assert "cp-2 status: 'PENDING_REVIEW' -> 'REJECTED'" in out
    assert json.loads((run_dir / context_state.FILE).read_text()) == recorded  # check never writes the record


def test_an_edited_record_is_refused(tmp_path, no_aws):
    path = tmp_path / context_state.FILE
    state = read(spec())
    state["curation_proposals"] = []
    path.write_text(json.dumps(state))
    with pytest.raises(SystemExit, match="was edited"):
        context_state.load(path)
    path.write_text(json.dumps({"x": 1}))
    with pytest.raises(SystemExit, match="isn't a recorded Agent Context state"):
        context_state.load(path)


def test_another_agent_contexts_record_is_refused(no_aws):
    state = read(spec())
    session = StubSession()
    with pytest.raises(SystemExit, match="not ac-other's"):
        context_state.check(AgentContext(session.client("context"), None, None, "ac-other"), state)


# ---- run --context-state -------------------------------------------------------------------------------------

class Answers:
    def run_agent(self, request, tools):
        from context_evals.llm import AgentResult

        return AgentResult(output={"answer_status": "cannot_answer", "answer": "", "sql": ""}, cost_usd=0.0)


def context_run(tmp_path, monkeypatch, fixture_backends, states, **kw):
    """Build the fixture set, then run arm F once with a recorded state; `states` are the live states the run's
    start and end checks read."""
    from context_evals.backends import make_backends
    from context_evals.cli import main
    from context_evals.runner import run

    from conftest import FIXTURE

    monkeypatch.chdir(tmp_path)
    eval_set = tmp_path / "evalset"
    if not eval_set.exists():
        main(["build-set", "--log", str(FIXTURE / "query_log.jsonl"), "--out", str(eval_set), *fixture_backends])
    session = StubSession()
    stub_agent_context(session, AC)  # the arm's run config
    stub_kb_documents(session, KB, ["finance-definitions.md"])
    for s in states:
        stub_state(session, s)
    backends = dataclasses.replace(make_backends(f"duckdb:{FIXTURE / 'seed.sql'}", None, agent_context=AC,
                                                 aws_session=session), llm=Answers())
    out = tmp_path / "results" / kw.pop("run_id", "f")
    recs = run(eval_set, out, backends, ["context"], ["opus"], trials=1, split_trials=1, **kw)
    session.assert_no_pending_responses()
    return out, recs


def test_run_records_the_state_hash_and_checks_it_at_start_and_end(no_aws, monkeypatch, tmp_path, fixture_backends):
    recorded = read(spec())
    out, recs = context_run(tmp_path, monkeypatch, fixture_backends, [spec(), spec()], context_state=recorded)
    assert recs
    config = json.loads((out / "run_config.json").read_text())
    assert config["context_state"] == {"agent_context_id": AC, "state_sha256": recorded["state_sha256"],
                                       "recorded_at": recorded["recorded_at"]}
    checks = context_state.read_checks(out)
    assert [(c["phase"], c["same"]) for c in checks] == [("start", True), ("end", True)]

    from context_evals.report import _aws_context

    line = _aws_context(config, out)
    assert f"curated state sha256 {recorded['state_sha256'][:12]}" in line and "unchanged" in line


def test_run_refuses_to_start_against_a_changed_agent_context(no_aws, monkeypatch, tmp_path, fixture_backends):
    recorded = read(spec())
    s = spec()
    s["policies"][0]["revisionId"] = "r9"
    with pytest.raises(SystemExit, match="changed since its state was recorded") as e:
        context_run(tmp_path, monkeypatch, fixture_backends, [s], context_state=recorded)
    assert "curation_policies: 1 changed" in str(e.value)
    out = tmp_path / "results" / "f"
    assert not (out / "runs.jsonl").exists() and not (out / "run_config.json").exists()


def test_a_change_during_the_run_is_a_warning_and_disclosed(no_aws, monkeypatch, tmp_path, fixture_backends, capsys):
    recorded = read(spec())
    s = spec()
    s["tasks"].append({"id": "task-2", "type": "IMPORT_ONTOLOGY", "status": "IN_PROGRESS"})
    out, _ = context_run(tmp_path, monkeypatch, fixture_backends, [spec(), s], context_state=recorded)
    assert "warning (end)" in capsys.readouterr().err
    from context_evals.report import _aws_context

    line = _aws_context(json.loads((out / "run_config.json").read_text()), out)
    assert "CHANGED at 1 of 2 checks (end; sections tasks)" in line


def test_a_resume_needs_the_same_recorded_state(no_aws, monkeypatch, tmp_path, fixture_backends):
    recorded = read(spec())
    context_run(tmp_path, monkeypatch, fixture_backends, [spec(), spec()], context_state=recorded)
    # Without --context-state, or with another record, the run config differs: refused before any check.
    with pytest.raises(SystemExit, match="different configuration"):
        context_run(tmp_path, monkeypatch, fixture_backends, [])
    other = read(spec(), clock=at(20))
    other["state_sha256"] = "f" * 64
    with pytest.raises(SystemExit, match="different configuration"):
        context_run(tmp_path, monkeypatch, fixture_backends, [], context_state=other)


def test_context_state_needs_arm_f_or_g(no_aws, monkeypatch, tmp_path, fixture_backends):
    from context_evals.backends import make_backends
    from context_evals.cli import main
    from context_evals.runner import run

    from conftest import FIXTURE

    monkeypatch.chdir(tmp_path)
    main(["build-set", "--log", str(FIXTURE / "query_log.jsonl"), "--out", str(tmp_path / "s"), *fixture_backends])
    backends = dataclasses.replace(make_backends(f"duckdb:{FIXTURE / 'seed.sql'}", None), llm=Answers())
    with pytest.raises(SystemExit, match="--context-state checks arms F and G"):
        run(tmp_path / "s", tmp_path / "r", backends, ["floor"], ["opus"], trials=1, split_trials=1,
            context_state=read(spec()))


def test_the_report_says_when_arms_f_and_g_ran_without_a_recorded_state(tmp_path):
    from context_evals.report import _aws_context

    source = {"name": "tallgrass", "agent_context_id": AC, "mappings_sha256": "a" * 64}
    assert "curated state not recorded" in _aws_context({"arms": {"context": {"source": source}}}, tmp_path)
    assert _aws_context({"arms": {"floor": {}}}, tmp_path) is None
