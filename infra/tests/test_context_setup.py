# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""AWS Context requests, validated offline against the SDK's service model."""

import boto3
import pytest
from botocore.validate import ParamValidator

from conftest import EXAMPLE_ACCOUNT
from tallgrass_infra import context_setup, names
from tallgrass_infra.names import Outputs

REGION = "us-east-1"  # any Region; only used to build request ARNs here
OUTPUTS = {
    Outputs.GLUE_INGESTION_ROLE: f"arn:aws:iam::{EXAMPLE_ACCOUNT}:role/TallgrassContextRoles-GlueIngestionRole-x",
    Outputs.GLUE_DATA_ACCESS_ROLE: f"arn:aws:iam::{EXAMPLE_ACCOUNT}:role/TallgrassContextRoles-GlueDataAccess-x",
    Outputs.KB_INGESTION_ROLE: f"arn:aws:iam::{EXAMPLE_ACCOUNT}:role/TallgrassContextRoles-KbIngestion-x",
    Outputs.KB_DATA_ACCESS_ROLE: f"arn:aws:iam::{EXAMPLE_ACCOUNT}:role/TallgrassContextRoles-KbDataAccess-x",
    Outputs.KNOWLEDGE_BASE_ARN: f"arn:aws:bedrock:{REGION}:{EXAMPLE_ACCOUNT}:knowledge-base/ABCDEFGHIJ",
    Outputs.METRICS_KB_INGESTION_ROLE: f"arn:aws:iam::{EXAMPLE_ACCOUNT}:role/TallgrassContextRoles-MetricsKbIngestion-x",
    Outputs.METRICS_KB_DATA_ACCESS_ROLE: f"arn:aws:iam::{EXAMPLE_ACCOUNT}:role/TallgrassContextRoles-MetricsKbAccess-x",
    Outputs.METRICS_KNOWLEDGE_BASE_ARN: f"arn:aws:bedrock:{REGION}:{EXAMPLE_ACCOUNT}:knowledge-base/METRICSKB1",
}
IDS = {"glue": "conn-aaa", "documents": "conn-bbb", "metrics": "conn-ccc"}


def _validate(op, params):
    model = boto3.session.Session(region_name=REGION)._session.get_service_model("context")
    report = ParamValidator().validate(params, model.operation_model(op).input_shape)
    assert not report.has_errors(), report.generate_report()


def test_glue_connection_is_scoped_to_the_benchmark_database():
    req = context_setup.glue_connection_request(OUTPUTS, REGION, "tallgrass")
    _validate("CreateConnection", req)
    assert req["dataSource"] == {
        "type": "GLUE_DATA_CATALOG",
        "location": {"arn": f"arn:aws:glue:{REGION}:{EXAMPLE_ACCOUNT}:catalog"},
    }
    (selector,) = req["scope"]["selectors"]
    assert selector["path"] == [{"level": "glueService", "id": "GLUE"}, {"level": "glueDatabase", "id": names.DATABASE}]
    assert req["accessConfig"]["iamRole"]["roleArn"] == OUTPUTS[Outputs.GLUE_DATA_ACCESS_ROLE]
    assert req["ingestionConfig"]["roleArn"] == OUTPUTS[Outputs.GLUE_INGESTION_ROLE]


def test_kb_connection_uses_the_shared_knowledge_base_without_cmk_acknowledgement():
    req = context_setup.kb_connection_request(OUTPUTS, "tallgrass")
    _validate("CreateConnection", req)
    assert req["dataSource"]["location"]["arn"] == OUTPUTS[Outputs.KNOWLEDGE_BASE_ARN]
    assert "acknowledgements" not in req


def test_metrics_connection_uses_the_metrics_knowledge_base_and_its_own_roles():
    req = context_setup.metrics_kb_connection_request(OUTPUTS, "tallgrass")
    _validate("CreateConnection", req)
    assert req["name"] == "tallgrass-metrics"
    assert req["dataSource"] == {
        "type": "BEDROCK_KNOWLEDGE_BASE", "location": {"arn": OUTPUTS[Outputs.METRICS_KNOWLEDGE_BASE_ARN]},
    }
    assert req["accessConfig"]["iamRole"]["roleArn"] == OUTPUTS[Outputs.METRICS_KB_DATA_ACCESS_ROLE]
    assert req["ingestionConfig"]["roleArn"] == OUTPUTS[Outputs.METRICS_KB_INGESTION_ROLE]
    assert "acknowledgements" not in req
    # Arm D's connection is unchanged: the documents knowledge base, its roles, its v1 token.
    docs = context_setup.kb_connection_request(OUTPUTS, "tallgrass")
    assert docs == {
        "clientToken": "tallgrass-documents-v1",
        "name": "tallgrass-documents",
        "dataSource": {"type": "BEDROCK_KNOWLEDGE_BASE", "location": {"arn": OUTPUTS[Outputs.KNOWLEDGE_BASE_ARN]}},
        "accessConfig": {"iamRole": {"roleArn": OUTPUTS[Outputs.KB_DATA_ACCESS_ROLE]}},
        "ingestionConfig": {"roleArn": OUTPUTS[Outputs.KB_INGESTION_ROLE]},
    }


def test_agent_context_maps_all_three_connections_with_built_in_ontologies():
    req = context_setup.agent_context_request(IDS, "tallgrass", REGION)
    _validate("CreateAgentContext", req)
    glue, kb, metrics = req["connectionMappings"]
    # Full managed ARNs (empty account): a bare ID on a write counts as a customer-owned ontology, which a
    # GLUE_DATA_CATALOG mapping rejects.
    managed = f"arn:aws:context:{REGION}::ontology/"
    assert glue == {"connectionId": "conn-aaa", "ontologyMappings": [{"ontologyId": managed + "data"}]}
    assert kb == {"connectionId": "conn-bbb", "ontologyMappings": [{"ontologyId": managed + "enterprise"},
                                                                   {"ontologyId": managed + "business-process"}]}
    assert metrics == {"connectionId": "conn-ccc", "ontologyMappings": [{"ontologyId": managed + "enterprise"},
                                                                        {"ontologyId": managed + "business-process"}]}
    # A new token: earlier requests with other mappings may have used v1 and v2.
    assert req["clientToken"] == "tallgrass-v3"


def test_update_brings_an_existing_agent_context_onto_all_three_connections():
    req = context_setup.agent_context_update_request("ac-123", IDS, REGION)
    _validate("UpdateAgentContext", req)
    want = context_setup.agent_context_request(IDS, "tallgrass", REGION)["connectionMappings"]
    assert req["connectionMappings"] == want


def _ac(mappings, status="ACTIVE"):
    return {"id": "ac-123", "status": status, "connectionMappings": mappings}


def test_verify_accepts_the_three_mappings():
    ac = _ac(context_setup.connection_mappings(IDS, REGION))
    assert context_setup.check_agent_context(ac, IDS) == []
    # The service may echo bare IDs instead of ARNs.
    bare = [{**m, "ontologyMappings": [{"ontologyId": o["ontologyId"].rsplit("/", 1)[-1]}
                                       for o in m["ontologyMappings"]]} for m in ac["connectionMappings"]]
    assert context_setup.check_agent_context(_ac(bare), IDS) == []


def test_verify_flags_a_missing_metrics_mapping():
    ac = _ac(context_setup.connection_mappings(IDS, REGION)[:2])
    assert context_setup.check_agent_context(ac, IDS) == ["agent context doesn't map the metrics connection"]


def test_verify_flags_wrong_ontologies_and_extra_connections():
    mappings = context_setup.connection_mappings(IDS, REGION)
    mappings[2] = {"connectionId": "arn:aws:context:x:y:connection/conn-ccc", "ontologyMappings": [{"ontologyId": "data"}]}
    mappings.append({"connectionId": "conn-zzz", "ontologyMappings": [{"ontologyId": "data"}]})
    problems = context_setup.check_agent_context(_ac(mappings, status="UPDATING"), IDS)
    assert problems == [
        "agent context is UPDATING",
        "agent context maps the metrics connection with ontologies ['data']",
        "agent context maps connections that aren't the benchmark's: ['conn-zzz']",
    ]


class _FakeContext:
    """Just enough of the context client for create: records calls, answers ACTIVE."""

    def __init__(self, existing_mappings=None):
        self.calls = []
        self.existing = existing_mappings

    def create_connection(self, **req):
        self.calls.append(("create_connection", req["name"]))
        return {"id": IDS[req["name"].rsplit("-", 1)[-1]]}

    def get_connection(self, connectionId):
        return {"id": connectionId, "status": "ACTIVE"}

    def list_agent_contexts(self, **_):
        return {"items": [{"id": "ac-123", "name": "tallgrass"}] if self.existing is not None else []}

    def get_agent_context(self, agentContextId):
        mappings = self.existing if self.existing is not None else context_setup.connection_mappings(IDS, REGION)
        return _ac(mappings)

    def create_agent_context(self, **req):
        self.calls.append(("create_agent_context", req["clientToken"]))
        return {"id": "ac-123"}

    def update_agent_context(self, **req):
        self.calls.append(("update_agent_context", [m["connectionId"] for m in req["connectionMappings"]]))
        self.existing = req["connectionMappings"]


class _FakeGlue:
    def get_catalog_discovery(self):
        return {"Mode": "OPTED_IN"}


def _run_create(monkeypatch, ctx):
    class Session:
        def client(self, name):
            return {"context": ctx, "glue": _FakeGlue()}[name]

    monkeypatch.setattr(context_setup.aws, "session", lambda args: Session())
    monkeypatch.setattr(context_setup.aws, "stack_outputs", lambda sess: OUTPUTS)
    assert context_setup.main(["create", "--profile", "p", "--region", REGION, "--apply"]) == 0
    return ctx.calls


def test_create_makes_three_connections_and_a_new_agent_context(monkeypatch):
    calls = _run_create(monkeypatch, _FakeContext())
    assert calls == [
        ("create_connection", "tallgrass-glue"),
        ("create_connection", "tallgrass-documents"),
        ("create_connection", "tallgrass-metrics"),
        ("create_agent_context", "tallgrass-v3"),
    ]


def test_create_updates_an_agent_context_that_predates_the_metrics_knowledge_base(monkeypatch):
    two = context_setup.connection_mappings(IDS, REGION)[:2]
    calls = _run_create(monkeypatch, _FakeContext(existing_mappings=two))
    assert calls[-1] == ("update_agent_context", ["conn-aaa", "conn-bbb", "conn-ccc"])
    assert not any(c[0] == "create_agent_context" for c in calls)


def test_create_leaves_an_up_to_date_agent_context_alone(monkeypatch):
    calls = _run_create(monkeypatch, _FakeContext(existing_mappings=context_setup.connection_mappings(IDS, REGION)))
    assert [c[0] for c in calls] == ["create_connection"] * 3


def test_client_tokens_are_fixed_so_reruns_do_not_duplicate():
    a = context_setup.glue_connection_request(OUTPUTS, REGION, "tallgrass")
    b = context_setup.glue_connection_request(OUTPUTS, REGION, "tallgrass")
    assert a["clientToken"] == b["clientToken"]


def test_create_without_apply_only_plans(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(context_setup, "cmd_plan", lambda args: calls.append(args) or 0)
    assert context_setup.main(["create", "--profile", "p", "--region", REGION]) == 0
    assert len(calls) == 1


@pytest.mark.parametrize("cmd", ["plan", "create", "verify"])
def test_profile_and_region_are_required(cmd):
    with pytest.raises(SystemExit):
        context_setup.main([cmd])
