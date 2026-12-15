# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Choosing the real backends from CLI specs: Athena, Glue and the Bedrock knowledge base. No AWS calls."""

import pytest

from context_evals.athena import AthenaEngine
from context_evals.backends import make_backends

from aws_stubs import StubSession


@pytest.mark.parametrize("missing", [{"region": "us-west-2"}, {"profile": "evals"}, {}])
def test_athena_needs_both_an_explicit_profile_and_region(no_aws, missing):
    with pytest.raises(SystemExit, match="--profile and --region"):
        make_backends("athena:tallgrass/tallgrass", None, **missing)


def test_athena_spec_names_the_workgroup_and_database(no_aws):
    session = StubSession()
    backends = make_backends("athena:tallgrass/tallgrass", None, aws_session=session)
    engine = backends.sql
    assert isinstance(engine, AthenaEngine)
    assert (engine.workgroup, engine.database) == ("tallgrass", "tallgrass")
    assert engine.client is session.client("athena")


@pytest.mark.parametrize("spec", ["athena:", "athena:tallgrass", "athena:/tallgrass", "athena:tallgrass/"])
def test_a_malformed_athena_spec_is_refused(no_aws, spec):
    with pytest.raises(SystemExit, match="athena:<workgroup>/<database>"):
        make_backends(spec, None, aws_session=StubSession())


@pytest.mark.parametrize("flags", [
    ["--sql", "athena:tallgrass/tallgrass"],
    ["--sql", "athena:tallgrass/tallgrass", "--profile", "evals"],
    ["--catalog", "glue:tallgrass", "--region", "us-west-2"],
    ["--knowledge-base", "KBTEST0001"],
])
def test_every_command_refuses_an_aws_backend_without_profile_and_region(no_aws, tmp_path, flags):
    from context_evals.cli import main

    with pytest.raises(SystemExit, match="--profile and --region"):
        main(["run", "--set", str(tmp_path), *flags])


def test_the_cli_passes_the_aws_flags_to_the_backends(no_aws, monkeypatch, tmp_path):
    from context_evals import cli

    seen = {}

    def fake_make_backends(sql, llm, **kw):
        seen.update(sql=sql, **kw)
        raise SystemExit("stop")

    monkeypatch.setattr(cli, "make_backends", fake_make_backends)
    with pytest.raises(SystemExit, match="stop"):
        cli.main(["run", "--set", str(tmp_path), "--sql", "athena:tallgrass/tallgrass", "--catalog", "glue:tallgrass",
                  "--knowledge-base", "KBTEST0001", "--profile", "evals", "--region", "us-west-2"])
    assert seen == {"sql": "athena:tallgrass/tallgrass", "catalog": "glue:tallgrass",
                    "knowledge_base": "KBTEST0001", "profile": "evals", "region": "us-west-2"}


def test_the_benchmark_names_match_the_cdk_app():
    """The harness reads the deployed benchmark's stack outputs by the names the CDK app defines."""
    import importlib.util
    from pathlib import Path

    from context_evals import aws, kb

    path = Path(__file__).resolve().parent.parent / "infra" / "tallgrass_infra" / "names.py"
    spec = importlib.util.spec_from_file_location("infra_names", path)
    names = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(names)
    assert aws.BENCHMARK_STACKS == (names.DATA_STACK, names.KNOWLEDGE_STACK)
    assert aws.BENCHMARK_OUTPUTS == {
        "workgroup": names.Outputs.WORKGROUP, "database": names.Outputs.DATABASE,
        "knowledge_base_id": names.Outputs.KNOWLEDGE_BASE_ID}
    assert kb.DOCUMENTS_PREFIX == names.DOCUMENTS_PREFIX


def test_benchmark_outputs_reads_the_deployed_stacks_outputs(no_aws):
    from context_evals import aws

    session = StubSession()
    stub = session.stub("cloudformation")
    for stack, outputs in [("TallgrassData", {"AthenaWorkGroupName": "tallgrass", "GlueDatabaseName": "tallgrass",
                                              "DataLakeBucketName": "amzn-s3-demo-lake"}),
                           ("TallgrassKnowledge", {"KnowledgeBaseId": "KBTEST0001"})]:
        stub.add_response("describe_stacks", {"Stacks": [{
            "StackName": stack, "CreationTime": "2026-12-01T00:00:00Z", "StackStatus": "CREATE_COMPLETE",
            "Outputs": [{"OutputKey": k, "OutputValue": v} for k, v in outputs.items()]}]}, {"StackName": stack})
    assert aws.benchmark_outputs(session) == {
        "workgroup": "tallgrass", "database": "tallgrass", "knowledge_base_id": "KBTEST0001"}
    session.assert_no_pending_responses()


def test_the_session_uses_the_named_profile_and_region_never_the_default(no_aws, tmp_path, monkeypatch):
    config = tmp_path / "config"
    config.write_text("[profile evals]\naws_access_key_id = testing\naws_secret_access_key = testing\n"
                      "region = eu-west-1\n")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config))
    engine = make_backends("athena:tallgrass/tallgrass", None, profile="evals", region="us-west-2").sql
    assert engine.client.meta.region_name == "us-west-2"
