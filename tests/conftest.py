# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

import socket
from pathlib import Path

import pytest

FIXTURE = Path(__file__).resolve().parent.parent / "fixtures" / "placeholder"
# Fixture knowledge sources for the placeholder tables: a catalog (arm B), documents (arm C) and a metrics
# YAML (arm E).
KNOWLEDGE = FIXTURE.parent / "knowledge"
FIXTURE_METRICS = KNOWLEDGE / "metrics" / "metrics.yaml"
KNOWLEDGE_SOURCES = {"catalog": KNOWLEDGE / "catalog.json", "documents": KNOWLEDGE / "documents",
                     "metrics": FIXTURE_METRICS}


def every_arm_backends():
    """The placeholder SQL engine and every fixture knowledge source, so any arm can be built. No LLM.
    Arm D's knowledge base is behind stubbed clients that hold the fixture documents, so it passes the
    same-documents check and records a run config; a retrieve would fail (no response is queued)."""
    from aws_stubs import StubSession, stub_kb_documents
    from context_evals.backends import make_backends

    session = StubSession()
    stub_kb_documents(session, FIXTURE_KB, FIXTURE_KB_DOCUMENTS)
    return make_backends(f"duckdb:{FIXTURE / 'seed.sql'}", None, **KNOWLEDGE_SOURCES,
                         knowledge_base=FIXTURE_KB, aws_session=session,
                         agent_context=FIXTURE_AGENT_CONTEXT)


FIXTURE_KB = "KBFIXTURE1"
FIXTURE_KB_DOCUMENTS = ["finance-definitions.md", "tickets/TKT-1.md"]
# Arms F and G's Agent Context. Building their prompts and tools makes no AWS call, so nothing is queued.
FIXTURE_AGENT_CONTEXT = "ac-fixture"


@pytest.fixture
def no_aws(monkeypatch):
    """Make any AWS (or other network) access fail loudly."""
    for var in ("AWS_PROFILE", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", "/nonexistent")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "/nonexistent")

    def refuse(*args, **kwargs):
        raise AssertionError("network access attempted during a test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture
def fixture_backends():
    """CLI flags that select the test backends: local DuckDB and the replay LLM."""
    return [
        "--sql", f"duckdb:{FIXTURE / 'seed.sql'}",
        "--llm", f"replay:{FIXTURE / 'cassette.jsonl'}",
    ]
