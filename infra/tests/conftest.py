# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

import json
from pathlib import Path

import aws_cdk as cdk
import pytest
from aws_cdk.assertions import Template

INFRA = Path(__file__).resolve().parent.parent
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "tallgrass-mini"

# AWS's documentation placeholder account, never a real one.
EXAMPLE_ACCOUNT = "123456789012"


def cdk_context() -> dict:
    return json.loads((INFRA / "cdk.json").read_text())["context"]


@pytest.fixture(scope="session")
def synthesized(tmp_path_factory):
    """The whole app synthesized from the fixture output, environment-agnostic (no credentials)."""
    from tallgrass_infra.app import build

    outdir = tmp_path_factory.mktemp("cdk.out")
    app = cdk.App(outdir=str(outdir), context=cdk_context())
    stacks = build(app, FIXTURE)
    app.synth()
    templates = {k: Template.from_stack(s) for k, s in stacks.items()}
    return {"outdir": outdir, "stacks": stacks, "templates": templates}
