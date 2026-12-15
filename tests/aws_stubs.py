# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Stubbed AWS clients for the real-backend tests. No test makes an AWS call.

Every client is a real botocore client with fake credentials and a botocore `Stubber` attached, so each request's
parameters and each canned response are validated against the botocore service model.
"""

from __future__ import annotations

import boto3
from botocore.stub import Stubber

REGION = "us-west-2"


class StubSession:
    """Stands in for a boto3 Session: `client(name)` returns one stubbed client per service."""

    def __init__(self) -> None:
        self._session = boto3.Session(aws_access_key_id="testing", aws_secret_access_key="testing",
                                      region_name=REGION)
        self.clients: dict = {}
        self.stubbers: dict[str, Stubber] = {}
        self.region_name = REGION
        self.profile_name = "stub"

    def client(self, name: str, **kwargs):
        if name not in self.clients:
            self.clients[name] = self._session.client(name, **kwargs)
            stubber = Stubber(self.clients[name])
            stubber.activate()
            self.stubbers[name] = stubber
        return self.clients[name]

    def stub(self, name: str) -> Stubber:
        self.client(name)
        return self.stubbers[name]

    def assert_no_pending_responses(self) -> None:
        for s in self.stubbers.values():
            s.assert_no_pending_responses()


DOCUMENTS_URI = "s3://tallgrassdata-documentsbucket-example/documents"


def stub_kb_documents(session: StubSession, kb: str, paths, status: str = "INDEXED", ds: str = "DSTEST0001"):
    """Queue what a knowledge base's describe() and same-documents check read: its one data source, the
    documents in it (under the documents/ prefix) and its last sync."""
    stub = session.stub("bedrock-agent")
    stub.add_response("list_data_sources", {"dataSourceSummaries": [
        {"knowledgeBaseId": kb, "dataSourceId": ds, "name": "documents", "status": "AVAILABLE",
         "updatedAt": "2026-12-01T00:00:00Z"}]}, {"knowledgeBaseId": kb})
    stub.add_response("list_knowledge_base_documents", {"documentDetails": [
        {"knowledgeBaseId": kb, "dataSourceId": ds, "status": status,
         "identifier": {"dataSourceType": "S3", "s3": {"uri": f"{DOCUMENTS_URI}/{p}"}}} for p in paths]},
        {"knowledgeBaseId": kb, "dataSourceId": ds})
    stub.add_response("list_ingestion_jobs", {"ingestionJobSummaries": [
        {"knowledgeBaseId": kb, "dataSourceId": ds, "ingestionJobId": "JOB0000001", "status": "COMPLETE",
         "startedAt": "2026-12-01T00:00:00Z", "updatedAt": "2026-12-01T00:05:00Z",
         "statistics": {"numberOfDocumentsScanned": len(paths), "numberOfDocumentsFailed": 0}}]},
        {"knowledgeBaseId": kb, "dataSourceId": ds, "sortBy": {"attribute": "STARTED_AT", "order": "DESCENDING"},
         "maxResults": 1})


ACCOUNT = "123456789012"  # placeholder; never a real account


def context_arn(kind: str, ident: str) -> str:
    return f"arn:aws:context:{REGION}:{ACCOUNT}:{kind}/{ident}"


def stub_agent_context(session: StubSession, agent_context_id: str, *, glue: str = "conn-glue",
                       kbs: dict[str, str] | None = None, status: str = "ACTIVE"):
    """Queue GetAgentContext and one GetConnection per mapping: a Glue catalog connection on the tallgrass
    database, and one knowledge base connection per {connection id: knowledge base id} in `kbs`."""
    kbs = {"conn-docs": "KBFIXTURE1"} if kbs is None else kbs
    stub = session.stub("context")
    mappings = [{"connectionId": context_arn("connection", glue), "ontologyMappings": [{"ontologyId": "data"}]}]
    mappings += [{"connectionId": context_arn("connection", c),
                  "ontologyMappings": [{"ontologyId": "enterprise"}, {"ontologyId": "business-process"}]}
                 for c in kbs]
    stub.add_response("get_agent_context", {
        "id": agent_context_id, "arn": context_arn("agent-context", agent_context_id), "name": "tallgrass",
        "status": status, "createdAt": "2026-12-01T00:00:00Z", "updatedAt": "2026-12-01T00:00:00Z",
        "connectionMappings": mappings, "encryptionConfig": {"encryptionMode": "AWS_OWNED"}},
        {"agentContextId": agent_context_id})
    if status != "ACTIVE":
        return
    connections = [(glue, "GLUE_DATA_CATALOG", f"arn:aws:glue:{REGION}:{ACCOUNT}:catalog",
                    {"selectors": [{"path": [{"level": "glueService", "id": "GLUE"},
                                             {"level": "glueDatabase", "id": "tallgrass"}]}]})]
    connections += [(c, "BEDROCK_KNOWLEDGE_BASE", f"arn:aws:bedrock:{REGION}:{ACCOUNT}:knowledge-base/{kb}", None)
                    for c, kb in kbs.items()]
    for cid, type_, arn, scope in connections:
        resp = {"id": cid, "arn": context_arn("connection", cid), "name": f"tallgrass-{cid}",
                "dataSource": {"type": type_, "location": {"arn": arn}}, "status": "ACTIVE",
                "createdAt": "2026-12-01T00:00:00Z", "updatedAt": "2026-12-01T00:00:00Z"}
        if scope:
            resp["scope"] = scope
        stub.add_response("get_connection", resp, {"connectionId": context_arn("connection", cid)})
