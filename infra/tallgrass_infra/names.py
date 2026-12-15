# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Names shared by the CDK stacks and the post-deploy scripts."""

DATA_STACK = "TallgrassData"
KNOWLEDGE_STACK = "TallgrassKnowledge"
CONTEXT_ROLES_STACK = "TallgrassContextRoles"

DATABASE = "tallgrass"  # the Iceberg tables every arm and AWS Context read
STAGING_DATABASE = "tallgrass_staging"  # transient Parquet tables used only by the load

RAW_PREFIX = "raw/"  # data lake bucket: generator Parquet, one folder per table
ICEBERG_PREFIX = "iceberg/"  # data lake bucket: Iceberg warehouse
DOCUMENTS_PREFIX = "documents/"  # documents bucket: the one prefix the shared knowledge base reads
METRICS_PREFIX = "metrics/"  # documents bucket: the metrics YAML, read only by the metrics knowledge base
# Bedrock knowledge bases don't list .yaml as a supported file type, so the YAML is
# uploaded byte for byte under a .txt name.
METRICS_OBJECT = "metrics.yaml.txt"
ATHENA_RESULTS_PREFIX = "athena/"

WORKGROUP = "tallgrass"
ATHENA_ENGINE_VERSION = "Athena engine version 3"
KNOWLEDGE_BASE_NAME = "tallgrass-documents"  # shared by arm D and AWS Context
METRICS_KNOWLEDGE_BASE_NAME = "tallgrass-metrics"  # AWS Context only; arm D never sees it


class Outputs:
    """CloudFormation output keys the scripts look up."""

    DATA_LAKE_BUCKET = "DataLakeBucketName"
    DOCUMENTS_BUCKET = "DocumentsBucketName"
    ATHENA_RESULTS_BUCKET = "AthenaResultsBucketName"
    WORKGROUP = "AthenaWorkGroupName"
    DATABASE = "GlueDatabaseName"
    STAGING_DATABASE = "GlueStagingDatabaseName"
    KNOWLEDGE_BASE_ID = "KnowledgeBaseId"
    KNOWLEDGE_BASE_ARN = "KnowledgeBaseArn"
    DATA_SOURCE_ID = "DocumentsDataSourceId"
    METRICS_KNOWLEDGE_BASE_ID = "MetricsKnowledgeBaseId"
    METRICS_KNOWLEDGE_BASE_ARN = "MetricsKnowledgeBaseArn"
    METRICS_DATA_SOURCE_ID = "MetricsDataSourceId"
    GLUE_INGESTION_ROLE = "GlueIngestionRoleArn"
    GLUE_DATA_ACCESS_ROLE = "GlueDataAccessRoleArn"
    KB_INGESTION_ROLE = "KnowledgeBaseIngestionRoleArn"
    KB_DATA_ACCESS_ROLE = "KnowledgeBaseDataAccessRoleArn"
    METRICS_KB_INGESTION_ROLE = "MetricsKnowledgeBaseIngestionRoleArn"
    METRICS_KB_DATA_ACCESS_ROLE = "MetricsKnowledgeBaseDataAccessRoleArn"
