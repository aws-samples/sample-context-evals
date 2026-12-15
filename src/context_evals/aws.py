# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The AWS session the real backends share. The harness never picks a profile or Region for you."""

from __future__ import annotations

# A boto3 client keeps 10 HTTP connections by default. `run --concurrency` (Q173) shares each client between the
# cells in flight, so the backends' clients keep more, rather than open and drop a connection per call over 10.
MAX_POOL_CONNECTIONS = 64


def pool_config():
    """The client config every backend's client gets (merged with its own, if any)."""
    from botocore.config import Config

    return Config(max_pool_connections=MAX_POOL_CONNECTIONS)


def session(profile: str | None, region: str | None, *, needed_by: str):
    """A boto3 session for the named profile and Region. Both must be given explicitly: no default profile,
    no Region from the environment, so a run can't land in an account or Region nobody chose."""
    if not profile or not region:
        raise SystemExit(f"{needed_by} calls AWS: pass --profile and --region (no default profile is used)")
    import boto3

    return boto3.Session(profile_name=profile, region_name=region)


# The synthetic benchmark's stacks and the outputs the harness needs, as named in the CDK app
# (infra/tallgrass_infra/names.py; a test keeps the two in step).
BENCHMARK_STACKS = ("TallgrassData", "TallgrassKnowledge")
BENCHMARK_OUTPUTS = {"workgroup": "AthenaWorkGroupName", "database": "GlueDatabaseName",
                     "knowledge_base_id": "KnowledgeBaseId"}


def benchmark_outputs(sess) -> dict[str, str]:
    """The deployed benchmark's Athena workgroup, Glue database and knowledge base ID, from its CloudFormation
    outputs (read-only DescribeStacks)."""
    cfn = sess.client("cloudformation")
    outputs: dict[str, str] = {}
    for name in BENCHMARK_STACKS:
        for o in cfn.describe_stacks(StackName=name)["Stacks"][0].get("Outputs", []):
            outputs[o["OutputKey"]] = o["OutputValue"]
    missing = [k for k in BENCHMARK_OUTPUTS.values() if k not in outputs]
    if missing:
        raise SystemExit(f"stack outputs {missing} not found in {', '.join(BENCHMARK_STACKS)}; is the benchmark deployed?")
    return {ours: outputs[key] for ours, key in BENCHMARK_OUTPUTS.items()}


# The benchmark's Agent Context, as `tallgrass-context create` names it with its default prefix
# (infra/tallgrass_infra/context_setup.py; a test keeps the two in step). AWS Context has no stack outputs.
BENCHMARK_AGENT_CONTEXT = "tallgrass"


def agent_context_id(sess, name: str = BENCHMARK_AGENT_CONTEXT) -> str:
    """The ID of the Agent Context with this name (read-only ListAgentContexts)."""
    client = sess.client("context")
    kwargs: dict = {}
    while True:
        page = client.list_agent_contexts(**kwargs)
        for item in page.get("items", []):
            if item.get("name") == name:
                return item["id"]
        if not page.get("nextToken"):
            raise SystemExit(f"no Agent Context named {name!r}; has `tallgrass-context create` run?")
        kwargs["nextToken"] = page["nextToken"]
