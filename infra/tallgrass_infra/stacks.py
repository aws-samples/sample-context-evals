# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The synthetic benchmark's stacks: data, knowledge bases and AWS Context roles.

AWS Context itself (connections and the Agent Context) has no CloudFormation
resource types, so `tallgrass-context` creates it after deploy, using the roles
defined here.
"""

from __future__ import annotations

from aws_cdk import (
    Aws,
    CfnOutput,
    Duration,
    RemovalPolicy,
    Size,
    Stack,
    SymlinkFollowMode,
)
from aws_cdk import aws_athena as athena
from aws_cdk import aws_bedrock as bedrock
from aws_cdk import aws_glue as glue
from aws_cdk import aws_iam as iam
from aws_cdk import aws_s3 as s3
from aws_cdk import aws_s3_deployment as s3deploy
from constructs import Construct

from tallgrass_infra import generator_output, names
from tallgrass_infra.names import Outputs


# BucketDeployment's handler Lambda downloads the asset zip to /tmp and extracts
# it there before `aws s3 sync`, so /tmp holds the zip and the files at once
# (Parquet doesn't compress further, so the zip is about the files' size). An
# upload must fit in /tmp / UPLOAD_HEADROOM. The tables (about 325 MB of Parquet
# across 211 tables at scale 1.0) get 10 GiB, which fits about 3.4 GB; the
# documents and the metrics YAML (well under 1 MB) keep CDK's defaults.
RAW_UPLOAD_MEMORY_MIB = 2048
RAW_UPLOAD_STORAGE_MIB = 10 * 1024
DEFAULT_UPLOAD_STORAGE_MIB = 512  # BucketDeployment's default ephemeral storage
UPLOAD_HEADROOM = 3


def check_upload_fits(path, storage_mib: int, what: str) -> int:
    """The bytes under `path` (following symlinks); refuses an upload too big for the handler's /tmp."""
    size = generator_output.tree_bytes(path)
    budget = storage_mib * 1024 * 1024 // UPLOAD_HEADROOM
    if size > budget:
        raise generator_output.GeneratorOutputError(
            f"{what} is {size / 1e6:,.0f} MB, over the {budget / 1e6:,.0f} MB its BucketDeployment can stage "
            f"in {storage_mib} MiB of /tmp; raise its ephemeral storage in stacks.py"
        )
    return size


def _private_bucket(
    scope: Construct,
    cid: str,
    *,
    access_logs: s3.IBucket | None,
    lifecycle_rules: list[s3.LifecycleRule] = (),
) -> s3.Bucket:
    """A bucket that is private, TLS-only, SSE-S3 encrypted, versioned and retained."""
    return s3.Bucket(
        scope,
        cid,
        block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
        encryption=s3.BucketEncryption.S3_MANAGED,
        enforce_ssl=True,
        minimum_tls_version=1.2,
        versioned=True,
        object_ownership=s3.ObjectOwnership.BUCKET_OWNER_ENFORCED,
        removal_policy=RemovalPolicy.RETAIN,
        server_access_logs_bucket=access_logs,
        server_access_logs_prefix=f"{cid}/" if access_logs else None,
        lifecycle_rules=[
            s3.LifecycleRule(
                id="ExpireNoncurrentVersions",
                noncurrent_version_expiration=Duration.days(30),
                abort_incomplete_multipart_upload_after=Duration.days(7),
            ),
            *lifecycle_rules,
        ],
    )


class DataStack(Stack):
    """S3 data lake, documents bucket, Glue databases, Athena workgroup, and the uploads.

    Uploads: tables/*.parquet to raw/<table>/ in the data lake bucket,
    documents/ to documents/ in the documents bucket, and metrics/metrics.yaml
    alone to metrics/ in the documents bucket. Nothing else from the generator
    output is uploaded; hidden/ never is.
    """

    def __init__(self, scope: Construct, cid: str, *, out: generator_output.GeneratorOutput, **kwargs) -> None:
        super().__init__(scope, cid, **kwargs)

        self.access_logs = _private_bucket(
            self,
            "AccessLogs",
            access_logs=None,
            lifecycle_rules=[s3.LifecycleRule(id="ExpireLogs", expiration=Duration.days(365))],
        )
        self.data_lake = _private_bucket(self, "DataLake", access_logs=self.access_logs)
        self.documents = _private_bucket(self, "Documents", access_logs=self.access_logs)
        self.athena_results = _private_bucket(
            self,
            "AthenaResults",
            access_logs=self.access_logs,
            lifecycle_rules=[s3.LifecycleRule(id="ExpireResults", expiration=Duration.days(30))],
        )

        self.database = glue.CfnDatabase(
            self,
            "Database",
            catalog_id=Aws.ACCOUNT_ID,
            database_input=glue.CfnDatabase.DatabaseInputProperty(
                name=names.DATABASE,
                description="Tallgrass Equipment Rental (synthetic benchmark): Iceberg tables.",
                location_uri=self.data_lake.s3_url_for_object(names.ICEBERG_PREFIX),
            ),
        )
        self.staging_database = glue.CfnDatabase(
            self,
            "StagingDatabase",
            catalog_id=Aws.ACCOUNT_ID,
            database_input=glue.CfnDatabase.DatabaseInputProperty(
                name=names.STAGING_DATABASE,
                description="Transient Parquet tables for loading the Tallgrass Iceberg tables. "
                "tallgrass-load drops them after the load; not part of the benchmark.",
            ),
        )

        self.workgroup = athena.CfnWorkGroup(
            self,
            "WorkGroup",
            name=names.WORKGROUP,
            description="Tallgrass synthetic benchmark queries",
            recursive_delete_option=True,
            state="ENABLED",
            work_group_configuration=athena.CfnWorkGroup.WorkGroupConfigurationProperty(
                enforce_work_group_configuration=True,
                publish_cloud_watch_metrics_enabled=True,
                engine_version=athena.CfnWorkGroup.EngineVersionProperty(
                    selected_engine_version=names.ATHENA_ENGINE_VERSION,
                ),
                result_configuration=athena.CfnWorkGroup.ResultConfigurationProperty(
                    output_location=self.athena_results.s3_url_for_object(names.ATHENA_RESULTS_PREFIX),
                    encryption_configuration=athena.CfnWorkGroup.EncryptionConfigurationProperty(
                        encryption_option="SSE_S3",
                    ),
                    expected_bucket_owner=Aws.ACCOUNT_ID,
                ),
            ),
        )

        # The generator's Parquet, one folder per table, the documents and the
        # metrics YAML. These three sources are the only local paths uploaded;
        # generator_output refuses hidden/.
        tables_dir = generator_output.staged_tables_dir(out)
        check_upload_fits(tables_dir, RAW_UPLOAD_STORAGE_MIB, "tables/")
        check_upload_fits(out.documents_dir, DEFAULT_UPLOAD_STORAGE_MIB, "documents/")
        metrics_dir = generator_output.staged_metrics_dir(out)
        check_upload_fits(metrics_dir, DEFAULT_UPLOAD_STORAGE_MIB, "metrics/metrics.yaml")
        s3deploy.BucketDeployment(
            self,
            "RawTables",
            sources=[s3deploy.Source.asset(str(tables_dir), follow_symlinks=SymlinkFollowMode.ALWAYS)],
            destination_bucket=self.data_lake,
            destination_key_prefix=names.RAW_PREFIX,
            prune=True,
            memory_limit=RAW_UPLOAD_MEMORY_MIB,
            ephemeral_storage_size=Size.mebibytes(RAW_UPLOAD_STORAGE_MIB),
        )
        self.documents_deployment = s3deploy.BucketDeployment(
            self,
            "DocumentsUpload",
            sources=[s3deploy.Source.asset(str(out.documents_dir))],
            destination_bucket=self.documents,
            destination_key_prefix=names.DOCUMENTS_PREFIX,
            prune=True,
        )
        # Its own prefix, so the shared knowledge base (inclusion prefix documents/)
        # never indexes it: arm D must not see the governed metric definitions.
        # Prune only touches the destination prefix, so the two uploads to this
        # bucket leave each other's objects alone.
        self.metrics_deployment = s3deploy.BucketDeployment(
            self,
            "MetricsUpload",
            sources=[s3deploy.Source.asset(str(metrics_dir), follow_symlinks=SymlinkFollowMode.ALWAYS)],
            destination_bucket=self.documents,
            destination_key_prefix=names.METRICS_PREFIX,
            prune=True,
        )

        CfnOutput(self, Outputs.DATA_LAKE_BUCKET, value=self.data_lake.bucket_name)
        CfnOutput(self, Outputs.DOCUMENTS_BUCKET, value=self.documents.bucket_name)
        CfnOutput(self, Outputs.ATHENA_RESULTS_BUCKET, value=self.athena_results.bucket_name)
        CfnOutput(self, Outputs.WORKGROUP, value=self.workgroup.ref)
        CfnOutput(self, Outputs.DATABASE, value=self.database.ref)
        CfnOutput(self, Outputs.STAGING_DATABASE, value=self.staging_database.ref)


def _prefix_knowledge_base(
    stack: Stack,
    *,
    bucket: s3.IBucket,
    prefix: str,
    sid: str,
    role_id: str,
    role_description: str,
    kb_id: str,
    kb_name: str,
    kb_description: str,
    data_source_id: str,
    data_source_name: str,
) -> tuple[bedrock.CfnKnowledgeBase, bedrock.CfnDataSource]:
    """A managed knowledge base whose service role and data source cover one S3 prefix only."""
    role = iam.Role(
        stack,
        role_id,
        description=role_description,
        assumed_by=iam.ServicePrincipal(
            "bedrock.amazonaws.com",
            conditions={
                "StringEquals": {"aws:SourceAccount": stack.account},
                "ArnLike": {
                    "aws:SourceArn": f"arn:{stack.partition}:bedrock:{stack.region}:{stack.account}:knowledge-base/*"
                },
            },
        ),
    )
    role.add_to_policy(
        iam.PolicyStatement(
            sid=f"List{sid}Bucket",
            actions=["s3:ListBucket"],
            resources=[bucket.bucket_arn],
            conditions={"StringEquals": {"aws:ResourceAccount": stack.account}},
        )
    )
    role.add_to_policy(
        iam.PolicyStatement(
            sid=f"Read{sid}Prefix",
            actions=["s3:GetObject"],
            resources=[bucket.arn_for_objects(f"{prefix}*")],
            conditions={"StringEquals": {"aws:ResourceAccount": stack.account}},
        )
    )

    # Managed knowledge base with the service-managed embedding model and AWS
    # owned encryption keys. A customer managed key would make the AWS Context
    # connection require the CUSTOMER_MANAGED_KEY acknowledgement.
    kb = bedrock.CfnKnowledgeBase(
        stack,
        kb_id,
        name=kb_name,
        description=kb_description,
        role_arn=role.role_arn,
        knowledge_base_configuration=bedrock.CfnKnowledgeBase.KnowledgeBaseConfigurationProperty(
            type="MANAGED",
            managed_knowledge_base_configuration=bedrock.CfnKnowledgeBase.ManagedKnowledgeBaseConfigurationProperty(
                embedding_model_type="MANAGED",
            ),
        ),
    )
    kb.node.add_dependency(role)

    data_source = bedrock.CfnDataSource(
        stack,
        data_source_id,
        knowledge_base_id=kb.attr_knowledge_base_id,
        name=data_source_name,
        description=f"The {prefix} prefix of the Tallgrass documents bucket.",
        data_deletion_policy="DELETE",
        data_source_configuration=bedrock.CfnDataSource.DataSourceConfigurationProperty(
            type="MANAGED_KNOWLEDGE_BASE_CONNECTOR",
            managed_knowledge_base_connector_configuration=bedrock.CfnDataSource.ManagedKnowledgeBaseConnectorConfigurationProperty(
                connector_parameters={
                    "type": "S3",
                    "version": "1",
                    # The managed S3 connector requires the bucket owner; it's this
                    # stack's own account (a token, so no account ID is committed).
                    "connectionConfiguration": {"bucketName": bucket.bucket_name,
                                                "bucketOwnerAccountId": Aws.ACCOUNT_ID},
                    "filterConfiguration": {"inclusionPrefixes": [prefix]},
                },
                # The corpus is regenerated from a seed, and a sync must remove
                # documents that were removed (a stale copy left behind would be
                # an unplanned stale document). Deletion protection would skip
                # those deletes when more than 15% of the corpus changes.
                deletion_protection_configuration=bedrock.CfnDataSource.DeletionProtectionConfigurationProperty(
                    deletion_protection_status="DISABLED",
                ),
            ),
        ),
    )
    return kb, data_source


class KnowledgeStack(Stack):
    """Two Bedrock managed knowledge bases, each over its own prefix of the documents bucket.

    - tallgrass-documents reads documents/ and is shared by arm D and AWS Context.
    - tallgrass-metrics reads metrics/ (the governed metrics YAML) and is mapped
      only into the Agent Context, so arm D never sees the metric definitions.
    """

    def __init__(self, scope: Construct, cid: str, *, data: DataStack, **kwargs) -> None:
        super().__init__(scope, cid, **kwargs)

        # The documents knowledge base keeps the logical IDs and properties it had
        # before the metrics one was added, so a redeploy leaves it in place.
        self.knowledge_base, self.data_source = _prefix_knowledge_base(
            self,
            bucket=data.documents,
            prefix=names.DOCUMENTS_PREFIX,
            sid="Documents",
            role_id="KnowledgeBaseRole",
            role_description="Bedrock reads the Tallgrass documents prefix for the knowledge base.",
            kb_id="KnowledgeBase",
            kb_name=names.KNOWLEDGE_BASE_NAME,
            kb_description="Tallgrass documents (synthetic benchmark). Shared by arm D and AWS Context.",
            data_source_id="DocumentsDataSource",
            data_source_name="documents",
        )
        self.metrics_knowledge_base, self.metrics_data_source = _prefix_knowledge_base(
            self,
            bucket=data.documents,
            prefix=names.METRICS_PREFIX,
            sid="Metrics",
            role_id="MetricsKnowledgeBaseRole",
            role_description="Bedrock reads the Tallgrass metrics prefix for the metrics knowledge base.",
            kb_id="MetricsKnowledgeBase",
            kb_name=names.METRICS_KNOWLEDGE_BASE_NAME,
            kb_description="Tallgrass governed metric definitions (synthetic benchmark). AWS Context only, not arm D.",
            data_source_id="MetricsDataSource",
            data_source_name="metrics",
        )

        CfnOutput(self, Outputs.KNOWLEDGE_BASE_ID, value=self.knowledge_base.attr_knowledge_base_id)
        CfnOutput(self, Outputs.KNOWLEDGE_BASE_ARN, value=self.knowledge_base.attr_knowledge_base_arn)
        CfnOutput(self, Outputs.DATA_SOURCE_ID, value=self.data_source.attr_data_source_id)
        CfnOutput(self, Outputs.METRICS_KNOWLEDGE_BASE_ID, value=self.metrics_knowledge_base.attr_knowledge_base_id)
        CfnOutput(self, Outputs.METRICS_KNOWLEDGE_BASE_ARN, value=self.metrics_knowledge_base.attr_knowledge_base_arn)
        CfnOutput(self, Outputs.METRICS_DATA_SOURCE_ID, value=self.metrics_data_source.attr_data_source_id)


class ContextRolesStack(Stack):
    """IAM roles that `tallgrass-context` passes to AWS Context's CreateConnection.

    Policies follow the AWS Context User Guide ("AWS Glue tables and S3 tables",
    "Connect a managed knowledge base to AWS Context"), narrowed to this
    benchmark's database, prefix and knowledge bases. Each role is read-only on
    the data; the ingestion roles can only push metadata into AWS Context.
    """

    def __init__(self, scope: Construct, cid: str, *, data: DataStack, knowledge: KnowledgeStack, **kwargs) -> None:
        super().__init__(scope, cid, **kwargs)
        catalog_arn = f"arn:{self.partition}:glue:{self.region}:{self.account}:catalog"
        context_source_arn = f"arn:{self.partition}:context:{self.region}:{self.account}:*"
        kb_arn = knowledge.knowledge_base.attr_knowledge_base_arn
        database = names.DATABASE

        glue_ingestion = iam.Role(
            self,
            "GlueIngestionRole",
            description="AWS Glue sends Data Catalog metadata to AWS Context.",
            assumed_by=iam.ServicePrincipal(
                "glue.amazonaws.com",
                conditions={
                    "StringEquals": {"aws:SourceAccount": self.account},
                    "ArnLike": {"aws:SourceArn": [catalog_arn, f"{catalog_arn}/*"]},
                },
            ),
        )
        glue_ingestion.add_to_policy(
            iam.PolicyStatement(
                sid="IngestFromGlueDataCatalog",
                actions=["context:IngestAgentContext"],
                resources=["*"],
                conditions={
                    "ArnLike": {"context:SourceArn": [catalog_arn, f"{catalog_arn}/*"]},
                    "StringEquals": {"aws:ResourceAccount": "${aws:PrincipalAccount}"},
                },
            )
        )
        glue_ingestion.add_to_policy(
            iam.PolicyStatement(sid="SendGlueMetadata", actions=["glue:SendMetadata"], resources=[catalog_arn])
        )

        glue_access = iam.Role(
            self,
            "GlueDataAccessRole",
            description="AWS Context reads the Tallgrass Iceberg tables (read-only).",
            assumed_by=iam.ServicePrincipal(
                "context.amazonaws.com",
                conditions={
                    "StringEquals": {"aws:SourceAccount": self.account},
                    "ArnLike": {"aws:SourceArn": context_source_arn},
                },
            ),
        )
        glue_access.add_to_policy(
            iam.PolicyStatement(
                sid="ReadGlueTable",
                actions=["glue:GetTable", "glue:GetPartitions"],
                resources=[
                    catalog_arn,
                    f"arn:{self.partition}:glue:{self.region}:{self.account}:database/{database}",
                    f"arn:{self.partition}:glue:{self.region}:{self.account}:table/{database}/*",
                ],
            )
        )
        glue_access.add_to_policy(
            iam.PolicyStatement(
                sid="ListDataLake",
                actions=["s3:ListBucket"],
                resources=[data.data_lake.bucket_arn],
                conditions={"StringEquals": {"aws:ResourceAccount": self.account}},
            )
        )
        glue_access.add_to_policy(
            iam.PolicyStatement(
                sid="ReadIcebergWarehouse",
                actions=["s3:GetObject"],
                resources=[data.data_lake.arn_for_objects(f"{names.ICEBERG_PREFIX}*")],
                conditions={"StringEquals": {"aws:ResourceAccount": self.account}},
            )
        )
        glue_access.add_to_policy(
            iam.PolicyStatement(
                sid="GetLakeFormationDataAccess",
                actions=["lakeformation:GetDataAccess"],
                resources=["*"],  # no resource-level permissions for this action
            )
        )

        # One ingestion role and one data access role per knowledge base
        # connection, each limited to its own knowledge base. The documents roles
        # keep their logical IDs and descriptions, so a redeploy leaves them alone.
        kb_ingestion, kb_access = _kb_connection_roles(
            self,
            kb_arn,
            ingestion_id="KnowledgeBaseIngestionRole",
            ingestion_description="Amazon Bedrock sends the Tallgrass knowledge base's content to AWS Context.",
            access_id="KnowledgeBaseDataAccessRole",
            access_description="AWS Context reads the Tallgrass knowledge base (read-only).",
            context_source_arn=context_source_arn,
        )
        metrics_ingestion, metrics_access = _kb_connection_roles(
            self,
            knowledge.metrics_knowledge_base.attr_knowledge_base_arn,
            ingestion_id="MetricsKnowledgeBaseIngestionRole",
            ingestion_description="Amazon Bedrock sends the Tallgrass metrics knowledge base's content to AWS Context.",
            access_id="MetricsKnowledgeBaseDataAccessRole",
            access_description="AWS Context reads the Tallgrass metrics knowledge base (read-only).",
            context_source_arn=context_source_arn,
        )

        CfnOutput(self, Outputs.GLUE_INGESTION_ROLE, value=glue_ingestion.role_arn)
        CfnOutput(self, Outputs.GLUE_DATA_ACCESS_ROLE, value=glue_access.role_arn)
        CfnOutput(self, Outputs.KB_INGESTION_ROLE, value=kb_ingestion.role_arn)
        CfnOutput(self, Outputs.KB_DATA_ACCESS_ROLE, value=kb_access.role_arn)
        CfnOutput(self, Outputs.METRICS_KB_INGESTION_ROLE, value=metrics_ingestion.role_arn)
        CfnOutput(self, Outputs.METRICS_KB_DATA_ACCESS_ROLE, value=metrics_access.role_arn)


def _kb_connection_roles(
    stack: Stack,
    kb_arn: str,
    *,
    ingestion_id: str,
    ingestion_description: str,
    access_id: str,
    access_description: str,
    context_source_arn: str,
) -> tuple[iam.Role, iam.Role]:
    """For one knowledge base: the ingestion role (Bedrock pushes to AWS Context) and the data access role."""
    ingestion = iam.Role(
        stack,
        ingestion_id,
        description=ingestion_description,
        assumed_by=iam.ServicePrincipal(
            "bedrock.amazonaws.com",
            conditions={
                "StringEquals": {"aws:SourceAccount": stack.account},
                "ArnLike": {"aws:SourceArn": kb_arn},
            },
        ),
    )
    ingestion.add_to_policy(
        iam.PolicyStatement(
            sid="IngestFromKnowledgeBase",
            actions=["context:IngestAgentContext"],
            resources=["*"],
            conditions={"ArnEquals": {"context:SourceArn": kb_arn}},
        )
    )
    ingestion.add_to_policy(
        iam.PolicyStatement(
            sid="SendKnowledgeBaseEntities", actions=["bedrock:SendKnowledgeBaseEntities"], resources=[kb_arn]
        )
    )

    access = iam.Role(
        stack,
        access_id,
        description=access_description,
        assumed_by=iam.ServicePrincipal(
            "context.amazonaws.com",
            conditions={
                "StringEquals": {"aws:SourceAccount": stack.account},
                "ArnLike": {"aws:SourceArn": context_source_arn},
            },
        ),
    )
    access.add_to_policy(
        iam.PolicyStatement(
            sid="RetrieveFromKnowledgeBase",
            actions=["bedrock:Retrieve", "bedrock:GetDocumentContent", "bedrock:GetKnowledgeBase"],
            resources=[kb_arn],
        )
    )
    return ingestion, access
