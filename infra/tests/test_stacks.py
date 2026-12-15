# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""CDK assertion tests over the synthesized templates."""

import json
import re

import pytest
from aws_cdk.assertions import Match

from tallgrass_infra import names


def _resources(template, cfn_type):
    return template.find_resources(cfn_type)


def _all_json(synthesized) -> str:
    return json.dumps({k: t.to_json() for k, t in synthesized["templates"].items()})


def test_one_app_holds_every_stack(synthesized):
    assert {s.stack_name for s in synthesized["stacks"].values()} == {
        names.DATA_STACK,
        names.KNOWLEDGE_STACK,
        names.CONTEXT_ROLES_STACK,
    }


def test_every_bucket_is_private_encrypted_versioned_and_retained(synthesized):
    data = synthesized["templates"]["data"]
    buckets = _resources(data, "AWS::S3::Bucket")
    assert len(buckets) == 4  # access logs, data lake, documents, Athena results
    for lid, b in buckets.items():
        props = b["Properties"]
        assert props["PublicAccessBlockConfiguration"] == {
            "BlockPublicAcls": True,
            "BlockPublicPolicy": True,
            "IgnorePublicAcls": True,
            "RestrictPublicBuckets": True,
        }, lid
        sse = props["BucketEncryption"]["ServerSideEncryptionConfiguration"][0]["ServerSideEncryptionByDefault"]
        assert sse["SSEAlgorithm"] == "AES256", lid
        assert props["VersioningConfiguration"] == {"Status": "Enabled"}, lid
        assert props["OwnershipControls"]["Rules"][0]["ObjectOwnership"] == "BucketOwnerEnforced", lid
        assert b["DeletionPolicy"] == "Retain", lid
        assert "AccessControl" not in props, lid


def test_every_bucket_denies_plain_http_and_old_tls(synthesized):
    data = synthesized["templates"]["data"]
    buckets = set(_resources(data, "AWS::S3::Bucket"))
    policies = _resources(data, "AWS::S3::BucketPolicy")
    covered = set()
    for p in policies.values():
        stmts = p["Properties"]["PolicyDocument"]["Statement"]
        conds = [s.get("Condition", {}) for s in stmts if s["Effect"] == "Deny"]
        assert {"Bool": {"aws:SecureTransport": "false"}} in conds
        assert {"NumericLessThan": {"s3:TlsVersion": 1.2}} in conds
        covered.add(p["Properties"]["Bucket"]["Ref"])
    assert covered == buckets


def test_no_bucket_policy_allows_anyone(synthesized):
    for t in synthesized["templates"].values():
        for p in _resources(t, "AWS::S3::BucketPolicy").values():
            for s in p["Properties"]["PolicyDocument"]["Statement"]:
                if s["Effect"] == "Allow":
                    assert s["Principal"] not in ("*", {"AWS": "*"}), s


def test_server_access_logging_on_every_data_bucket(synthesized):
    data = synthesized["templates"]["data"]
    logged = [b for b in _resources(data, "AWS::S3::Bucket").values() if "LoggingConfiguration" in b["Properties"]]
    assert len(logged) == 3


def test_no_account_ids_or_regions_hard_coded(synthesized):
    text = _all_json(synthesized)
    assert not re.search(r"(?<!\d)\d{12}(?!\d)", text), "a 12-digit account ID is in a template"
    assert not re.search(r"\b(us|eu|ap|ca|sa|me|af|il|mx)-[a-z]+-\d\b", text), "a Region is hard-coded"


def test_glue_databases(synthesized):
    data = synthesized["templates"]["data"]
    data.has_resource_properties(
        "AWS::Glue::Database",
        {"DatabaseInput": Match.object_like({"Name": names.DATABASE, "LocationUri": Match.any_value()})},
    )
    data.has_resource_properties(
        "AWS::Glue::Database", {"DatabaseInput": Match.object_like({"Name": names.STAGING_DATABASE})}
    )


def test_athena_workgroup_uses_latest_engine_and_encrypted_results(synthesized):
    data = synthesized["templates"]["data"]
    data.has_resource_properties(
        "AWS::Athena::WorkGroup",
        {
            "Name": names.WORKGROUP,
            "WorkGroupConfiguration": Match.object_like(
                {
                    "EnforceWorkGroupConfiguration": True,
                    "EngineVersion": {"SelectedEngineVersion": "Athena engine version 3"},
                    "ResultConfiguration": Match.object_like(
                        {"EncryptionConfiguration": {"EncryptionOption": "SSE_S3"}}
                    ),
                }
            ),
        },
    )


def _deployments_by_prefix(data):
    return {
        d["Properties"]["DestinationBucketKeyPrefix"]: d
        for d in _resources(data, "Custom::CDKBucketDeployment").values()
    }


def _logical_id(template, cfn_type, prefix):
    (lid,) = [lid for lid in _resources(template, cfn_type) if lid.startswith(prefix)]
    return lid


def test_uploads_go_to_the_raw_documents_and_metrics_prefixes_with_prune(synthesized):
    data = synthesized["templates"]["data"]
    deployments = _deployments_by_prefix(data)
    assert sorted(deployments) == [names.DOCUMENTS_PREFIX, names.METRICS_PREFIX, names.RAW_PREFIX]
    for d in deployments.values():
        assert d["Properties"]["Prune"] is True
    # The metrics YAML goes to the documents bucket, beside documents/ but not under it.
    documents_bucket = {"Ref": _logical_id(data, "AWS::S3::Bucket", "Documents")}
    assert deployments[names.DOCUMENTS_PREFIX]["Properties"]["DestinationBucketName"] == documents_bucket
    assert deployments[names.METRICS_PREFIX]["Properties"]["DestinationBucketName"] == documents_bucket
    assert not names.METRICS_PREFIX.startswith(names.DOCUMENTS_PREFIX)
    assert not names.DOCUMENTS_PREFIX.startswith(names.METRICS_PREFIX)


def _handler(data, deployment):
    """The Lambda function behind one BucketDeployment custom resource."""
    fn_lid = deployment["Properties"]["ServiceToken"]["Fn::GetAtt"][0]
    return _resources(data, "AWS::Lambda::Function")[fn_lid]["Properties"]


def test_the_tables_upload_has_room_for_the_full_scale_output(synthesized):
    from tallgrass_infra import stacks

    data = synthesized["templates"]["data"]
    deployments = _deployments_by_prefix(data)
    raw = _handler(data, deployments[names.RAW_PREFIX])
    assert raw["MemorySize"] == stacks.RAW_UPLOAD_MEMORY_MIB == 2048
    assert raw["EphemeralStorage"] == {"Size": stacks.RAW_UPLOAD_STORAGE_MIB} == {"Size": 10240}
    # /tmp holds the zip and the extracted files at once; the scale 1.0 output
    # is about 325 MB, so the budget must cover 400 MB with room to grow.
    assert stacks.RAW_UPLOAD_STORAGE_MIB * 1024 * 1024 // stacks.UPLOAD_HEADROOM >= 400e6 * 2
    # The documents and the metrics YAML are small and keep the defaults.
    for prefix in (names.DOCUMENTS_PREFIX, names.METRICS_PREFIX):
        props = _handler(data, deployments[prefix])
        assert props.get("EphemeralStorage", {"Size": 512}) == {"Size": stacks.DEFAULT_UPLOAD_STORAGE_MIB}, prefix


def test_synth_refuses_an_upload_too_big_for_its_handler(monkeypatch):
    import aws_cdk as cdk

    from conftest import FIXTURE, cdk_context
    from tallgrass_infra import generator_output, stacks
    from tallgrass_infra.app import build

    monkeypatch.setattr(stacks, "RAW_UPLOAD_STORAGE_MIB", 0)
    with pytest.raises(generator_output.GeneratorOutputError, match="tables/ is .* MB, over"):
        build(cdk.App(context=cdk_context()), FIXTURE)


def test_the_metrics_asset_is_only_the_yaml(synthesized):
    data = synthesized["templates"]["data"]
    (key,) = _deployments_by_prefix(data)[names.METRICS_PREFIX]["Properties"]["SourceObjectKeys"]
    staged = synthesized["outdir"] / f"asset.{key.removesuffix('.zip')}"
    assert sorted(p.name for p in staged.rglob("*") if p.is_file()) == [names.METRICS_OBJECT]


def _data_sources(kb):
    """{knowledge base logical ID: data source properties}."""
    out = {}
    for ds in _resources(kb, "AWS::Bedrock::DataSource").values():
        props = ds["Properties"]
        kb_ref = props["KnowledgeBaseId"]["Fn::GetAtt"][0]
        out[kb_ref] = props
    return out


def test_two_managed_knowledge_bases_each_over_its_own_prefix(synthesized):
    kb = synthesized["templates"]["knowledge"]
    kb.resource_count_is("AWS::Bedrock::KnowledgeBase", 2)
    kb.resource_count_is("AWS::Bedrock::DataSource", 2)
    kbs = _resources(kb, "AWS::Bedrock::KnowledgeBase")
    assert set(kbs) == {_logical_id(kb, "AWS::Bedrock::KnowledgeBase", p) for p in ("KnowledgeBase", "Metrics")}
    by_name = {r["Properties"]["Name"]: lid for lid, r in kbs.items()}
    assert set(by_name) == {names.KNOWLEDGE_BASE_NAME, names.METRICS_KNOWLEDGE_BASE_NAME}
    for props in (r["Properties"] for r in kbs.values()):
        assert props["KnowledgeBaseConfiguration"] == {
            "Type": "MANAGED",
            "ManagedKnowledgeBaseConfiguration": {"EmbeddingModelType": "MANAGED"},
        }
        # No customer managed key: AWS Context would need the CUSTOMER_MANAGED_KEY acknowledgement.
        assert "ServerSideEncryptionConfiguration" not in props["KnowledgeBaseConfiguration"]["ManagedKnowledgeBaseConfiguration"]

    sources = _data_sources(kb)
    want = {names.KNOWLEDGE_BASE_NAME: names.DOCUMENTS_PREFIX, names.METRICS_KNOWLEDGE_BASE_NAME: names.METRICS_PREFIX}
    for kb_name, prefix in want.items():
        conf = sources[by_name[kb_name]]["DataSourceConfiguration"]
        assert conf["Type"] == "MANAGED_KNOWLEDGE_BASE_CONNECTOR"
        params = conf["ManagedKnowledgeBaseConnectorConfiguration"]["ConnectorParameters"]
        assert params["type"] == "S3" and params["version"] == "1"
        # Arm D's knowledge base sees documents/ only; the metrics one sees metrics/ only.
        assert params["filterConfiguration"] == {"inclusionPrefixes": [prefix]}, kb_name
        # The managed S3 connector fails at creation without the bucket owner; it's the stack's own account.
        assert params["connectionConfiguration"]["bucketOwnerAccountId"] == {"Ref": "AWS::AccountId"}, kb_name
        assert "bucketName" in params["connectionConfiguration"]


def test_the_documents_knowledge_base_and_its_roles_keep_their_logical_ids(synthesized):
    # The IDs #19 deployed. Changing one would make a redeploy replace arm D's
    # knowledge base or the documents connection's roles.
    kb = set(synthesized["templates"]["knowledge"].to_json()["Resources"])
    assert {"KnowledgeBase", "DocumentsDataSource", "KnowledgeBaseRoleA2B317B9"} <= kb
    roles = set(synthesized["templates"]["roles"].to_json()["Resources"])
    assert {"KnowledgeBaseIngestionRoleFA7980CA", "KnowledgeBaseDataAccessRole457B7BBD"} <= roles


def test_each_knowledge_base_connection_role_names_only_its_own_knowledge_base(synthesized):
    # Each role's policy and trust reference a knowledge base ARN only through the
    # cross-stack export of that knowledge base's logical ID.
    roles = synthesized["templates"]["roles"]
    for kb_lid in ("KnowledgeBase", "MetricsKnowledgeBase"):
        for kind in ("IngestionRole", "DataAccessRole"):
            role = kb_lid + kind
            text = json.dumps(_role_statements(roles, role))
            if kind == "IngestionRole":
                text += json.dumps(_trust(roles, role))
            refs = set(re.findall(r"ExportsOutputFnGetAtt(\w+?)KnowledgeBaseArn", text))
            assert refs == {kb_lid}, (role, refs)


def _role_statements(template, role_logical_prefix):
    stmts = []
    for lid, p in _resources(template, "AWS::IAM::Policy").items():
        roles = [r["Ref"] for r in p["Properties"]["Roles"]]
        if any(r.startswith(role_logical_prefix) for r in roles):
            stmts += p["Properties"]["PolicyDocument"]["Statement"]
    return stmts


def _actions(stmt):
    a = stmt["Action"]
    return [a] if isinstance(a, str) else a


@pytest.mark.parametrize(
    "role,prefix,other",
    [("KnowledgeBaseRole", names.DOCUMENTS_PREFIX, names.METRICS_PREFIX),
     ("MetricsKnowledgeBaseRole", names.METRICS_PREFIX, names.DOCUMENTS_PREFIX)],
)
def test_each_knowledge_base_role_reads_only_its_own_prefix(synthesized, role, prefix, other):
    kb = synthesized["templates"]["knowledge"]
    stmts = _role_statements(kb, role)
    actions = sorted(a for s in stmts for a in _actions(s))
    assert actions == ["s3:GetObject", "s3:ListBucket"]
    (get,) = [s for s in stmts if "s3:GetObject" in _actions(s)]
    resource = json.dumps(get["Resource"])
    assert resource.endswith(f'/{prefix}*"]]}}'), resource
    assert other not in resource
    # The role is the knowledge base's own.
    kbs = _resources(kb, "AWS::Bedrock::KnowledgeBase").values()
    users = [r["Properties"]["Name"] for r in kbs if r["Properties"]["RoleArn"]["Fn::GetAtt"][0].startswith(role)]
    want = names.KNOWLEDGE_BASE_NAME if role == "KnowledgeBaseRole" else names.METRICS_KNOWLEDGE_BASE_NAME
    assert users == [want]


def test_knowledge_base_roles_trust_only_bedrock_in_this_account(synthesized):
    kb = synthesized["templates"]["knowledge"]
    for prefix in ("KnowledgeBaseRole", "MetricsKnowledgeBaseRole"):
        stmt = _trust(kb, prefix)
        assert stmt["Principal"] == {"Service": "bedrock.amazonaws.com"}, prefix
        assert "aws:SourceAccount" in stmt["Condition"]["StringEquals"], prefix
        assert "aws:SourceArn" in stmt["Condition"]["ArnLike"], prefix


def test_no_wildcard_actions_and_no_managed_admin_policies(synthesized):
    for name, t in synthesized["templates"].items():
        for p in _resources(t, "AWS::IAM::Policy").values():
            for s in p["Properties"]["PolicyDocument"]["Statement"]:
                for a in _actions(s):
                    assert a != "*" and not a.endswith(":*"), (name, a)
        for r in _resources(t, "AWS::IAM::Role").values():
            for arn in r["Properties"].get("ManagedPolicyArns", []):
                assert "AdministratorAccess" not in json.dumps(arn) and "FullAccess" not in json.dumps(arn)


def _trust(template, logical_prefix):
    (role,) = [r for lid, r in _resources(template, "AWS::IAM::Role").items() if lid.startswith(logical_prefix)]
    (stmt,) = role["Properties"]["AssumeRolePolicyDocument"]["Statement"]
    return stmt


def test_context_roles_trust_only_their_service_in_this_account(synthesized):
    roles = synthesized["templates"]["roles"]
    expected = {
        "GlueIngestionRole": "glue.amazonaws.com",
        "GlueDataAccessRole": "context.amazonaws.com",
        "KnowledgeBaseIngestionRole": "bedrock.amazonaws.com",
        "KnowledgeBaseDataAccessRole": "context.amazonaws.com",
        "MetricsKnowledgeBaseIngestionRole": "bedrock.amazonaws.com",
        "MetricsKnowledgeBaseDataAccessRole": "context.amazonaws.com",
    }
    assert len(_resources(roles, "AWS::IAM::Role")) == len(expected)
    for prefix, service in expected.items():
        stmt = _trust(roles, prefix)
        assert stmt["Principal"] == {"Service": service}, prefix
        assert stmt["Action"] == "sts:AssumeRole", prefix
        assert "aws:SourceAccount" in stmt["Condition"]["StringEquals"], prefix
        assert "aws:SourceArn" in stmt["Condition"]["ArnLike"], prefix


def test_context_role_permissions(synthesized):
    roles = synthesized["templates"]["roles"]
    by_role = {
        "GlueIngestionRole": ["context:IngestAgentContext", "glue:SendMetadata"],
        "GlueDataAccessRole": [
            "glue:GetPartitions", "glue:GetTable", "lakeformation:GetDataAccess", "s3:GetObject", "s3:ListBucket",
        ],
        "KnowledgeBaseIngestionRole": ["bedrock:SendKnowledgeBaseEntities", "context:IngestAgentContext"],
        "KnowledgeBaseDataAccessRole": ["bedrock:GetDocumentContent", "bedrock:GetKnowledgeBase", "bedrock:Retrieve"],
        "MetricsKnowledgeBaseIngestionRole": ["bedrock:SendKnowledgeBaseEntities", "context:IngestAgentContext"],
        "MetricsKnowledgeBaseDataAccessRole": [
            "bedrock:GetDocumentContent", "bedrock:GetKnowledgeBase", "bedrock:Retrieve",
        ],
    }
    for prefix, want in by_role.items():
        stmts = _role_statements(roles, prefix)
        assert sorted(a for s in stmts for a in _actions(s)) == want, prefix
    # The Glue data access role reads the Iceberg warehouse only, not raw/ or staging.
    (get,) = [s for s in _role_statements(roles, "GlueDataAccessRole") if "s3:GetObject" in _actions(s)]
    assert f'/{names.ICEBERG_PREFIX}*' in json.dumps(get["Resource"])
    (glue_read,) = [s for s in _role_statements(roles, "GlueDataAccessRole") if "glue:GetTable" in _actions(s)]
    assert names.STAGING_DATABASE not in json.dumps(glue_read["Resource"])


def test_outputs_the_scripts_need(synthesized):
    from tallgrass_infra.names import Outputs

    keys = set()
    for t in synthesized["templates"].values():
        keys |= set(t.to_json().get("Outputs", {}))
    want = {v for k, v in vars(Outputs).items() if not k.startswith("_")}
    assert want <= keys
