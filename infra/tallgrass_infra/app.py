# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Build the one CDK app that holds every synthetic-benchmark stack.

  cdk synth -c outDir=../results/synthetic/tallgrass-seed0-scale1

`outDir` is a tallgrass-generate output directory (relative paths resolve
against infra/). The account and Region come from the CDK CLI's environment
(your --profile), never from this code; without credentials the stacks
synthesize environment-agnostic.
"""

from __future__ import annotations

import os
from pathlib import Path

import aws_cdk as cdk

from tallgrass_infra import generator_output, names
from tallgrass_infra.stacks import ContextRolesStack, DataStack, KnowledgeStack

INFRA_DIR = Path(__file__).resolve().parent.parent


def build(app: cdk.App, out_dir: str | Path | None = None) -> dict[str, cdk.Stack]:
    out_dir = out_dir or app.node.try_get_context("outDir")
    if not out_dir:
        raise generator_output.GeneratorOutputError(
            "set the generator output directory: cdk synth -c outDir=../results/synthetic/tallgrass-seed<N>-scale<S>"
        )
    path = Path(out_dir)
    if not path.is_absolute():
        path = INFRA_DIR / path
    out = generator_output.read(path)

    env = cdk.Environment(
        account=os.environ.get("CDK_DEFAULT_ACCOUNT"),
        region=os.environ.get("CDK_DEFAULT_REGION"),
    )
    description = f"Tallgrass synthetic benchmark ({out.label})"
    data = DataStack(app, names.DATA_STACK, out=out, env=env, description=f"{description}: data")
    knowledge = KnowledgeStack(
        app, names.KNOWLEDGE_STACK, data=data, env=env, description=f"{description}: knowledge bases"
    )
    roles = ContextRolesStack(
        app,
        names.CONTEXT_ROLES_STACK,
        data=data,
        knowledge=knowledge,
        env=env,
        description=f"{description}: AWS Context roles",
    )
    cdk.Tags.of(app).add("project", "context-evals")
    cdk.Tags.of(app).add("benchmark", f"tallgrass-{out.label}")
    return {"data": data, "knowledge": knowledge, "roles": roles}


def main() -> None:
    app = cdk.App()
    build(app)
    app.synth()


if __name__ == "__main__":
    main()
