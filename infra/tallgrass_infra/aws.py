# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""AWS session and stack-output helpers for the post-deploy scripts.

The scripts never pick a profile or Region for you: both are required flags.
"""

from __future__ import annotations

import argparse

from tallgrass_infra import names


def add_session_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--profile", required=True, help="AWS named profile (the account you deployed to)")
    p.add_argument("--region", required=True, help="AWS Region you deployed to")


def session(args):
    import boto3

    return boto3.Session(profile_name=args.profile, region_name=args.region)


def stack_outputs(sess, stacks=(names.DATA_STACK, names.KNOWLEDGE_STACK, names.CONTEXT_ROLES_STACK)) -> dict[str, str]:
    """Merge the CloudFormation outputs of the deployed stacks (read-only)."""
    cfn = sess.client("cloudformation")
    outputs: dict[str, str] = {}
    for name in stacks:
        stack = cfn.describe_stacks(StackName=name)["Stacks"][0]
        for o in stack.get("Outputs", []):
            outputs[o["OutputKey"]] = o["OutputValue"]
    return outputs


def account_from_arn(arn: str) -> str:
    return arn.split(":")[4]
