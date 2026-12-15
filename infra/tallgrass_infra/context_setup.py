# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""tallgrass-context: create and check the benchmark's AWS Context resources.

  tallgrass-context plan   --profile P --region R
  tallgrass-context create --profile P --region R --apply [--enable-catalog-discovery]
  tallgrass-context verify --profile P --region R

AWS Context has no CloudFormation resource types, so the CDK app can't create
these. Run this after `cdk deploy` and `tallgrass-load tables` / `sync-kb`.

- plan prints the requests that create would send. It only reads the stack
  outputs.
- create (needs --apply; without it, it behaves like plan) creates three
  connections and one Agent Context:
    <prefix>-glue       GLUE_DATA_CATALOG, scoped to the tallgrass database only
                        (not tallgrass_staging), read through a data access role
    <prefix>-documents  BEDROCK_KNOWLEDGE_BASE, the knowledge base arm D uses
    <prefix>-metrics    BEDROCK_KNOWLEDGE_BASE, the metrics knowledge base (the
                        governed metrics YAML), which arm D never sees
    <prefix>            the Agent Context over all three, with the built-in Data
                        ontology on the catalog and Enterprise + Business
                        Process on both knowledge bases
  It first checks that AWS Glue catalog discovery (which sends catalog metadata
  to AWS Context) is on; --enable-catalog-discovery turns it on for the account.
  Connection requests carry fixed client tokens, so rerunning create returns
  the existing connections instead of making duplicates. If the Agent Context
  already exists (made before the metrics knowledge base was added), create
  updates its connection mappings to the three connections instead.
- verify (read-only) checks catalog discovery, the three connections and the
  Agent Context's mappings, and prints the IDs the harness needs.

The Agent Context spends agent-units once it ingests; see
docs/prototype-notes.md for pricing.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from tallgrass_infra import aws, names
from tallgrass_infra.names import Outputs

GLUE_ONTOLOGIES = ("data",)
KB_ONTOLOGIES = ("enterprise", "business-process")

# Connection labels in the order the Agent Context maps them.
CONNECTIONS = ("glue", "documents", "metrics")
ONTOLOGIES = {"glue": GLUE_ONTOLOGIES, "documents": KB_ONTOLOGIES, "metrics": KB_ONTOLOGIES}
DESCRIPTION = (
    "Tallgrass synthetic benchmark (context-evals): the catalog, the shared knowledge base "
    "and the metrics knowledge base."
)


def resource_names(prefix: str) -> dict[str, str]:
    return {
        "glue": f"{prefix}-glue",
        "documents": f"{prefix}-documents",
        "metrics": f"{prefix}-metrics",
        "context": prefix,
    }


def glue_connection_request(outputs: dict, region: str, prefix: str) -> dict:
    account = aws.account_from_arn(outputs[Outputs.GLUE_INGESTION_ROLE])
    partition = outputs[Outputs.GLUE_INGESTION_ROLE].split(":")[1]
    name = resource_names(prefix)["glue"]
    return {
        "clientToken": f"{name}-v1",
        "name": name,
        "dataSource": {
            "type": "GLUE_DATA_CATALOG",
            "location": {"arn": f"arn:{partition}:glue:{region}:{account}:catalog"},
        },
        "scope": {
            "selectors": [
                {"path": [{"level": "glueService", "id": "GLUE"}, {"level": "glueDatabase", "id": names.DATABASE}]}
            ]
        },
        "accessConfig": {"iamRole": {"roleArn": outputs[Outputs.GLUE_DATA_ACCESS_ROLE]}},
        "ingestionConfig": {"roleArn": outputs[Outputs.GLUE_INGESTION_ROLE]},
    }


def _kb_request(name: str, kb_arn: str, access_role: str, ingestion_role: str) -> dict:
    return {
        "clientToken": f"{name}-v1",
        "name": name,
        "dataSource": {"type": "BEDROCK_KNOWLEDGE_BASE", "location": {"arn": kb_arn}},
        "accessConfig": {"iamRole": {"roleArn": access_role}},
        "ingestionConfig": {"roleArn": ingestion_role},
    }


def kb_connection_request(outputs: dict, prefix: str) -> dict:
    """The shared documents knowledge base, the one arm D also uses."""
    return _kb_request(
        resource_names(prefix)["documents"],
        outputs[Outputs.KNOWLEDGE_BASE_ARN],
        outputs[Outputs.KB_DATA_ACCESS_ROLE],
        outputs[Outputs.KB_INGESTION_ROLE],
    )


def metrics_kb_connection_request(outputs: dict, prefix: str) -> dict:
    """The metrics knowledge base, mapped only into the Agent Context."""
    return _kb_request(
        resource_names(prefix)["metrics"],
        outputs[Outputs.METRICS_KNOWLEDGE_BASE_ARN],
        outputs[Outputs.METRICS_KB_DATA_ACCESS_ROLE],
        outputs[Outputs.METRICS_KB_INGESTION_ROLE],
    )


def connection_requests(outputs: dict, region: str, prefix: str) -> dict[str, dict]:
    return {
        "glue": glue_connection_request(outputs, region, prefix),
        "documents": kb_connection_request(outputs, prefix),
        "metrics": metrics_kb_connection_request(outputs, prefix),
    }


def managed_ontology_arn(ontology_id: str, region: str) -> str:
    """The AWS managed ontology's ARN, whose account segment is empty. CreateAgentContext needs it: a bare ID
    resolves to the managed ontology only on reads, and on a write counts as a customer-owned ontology, which
    a GLUE_DATA_CATALOG mapping rejects."""
    return f"arn:aws:context:{region}::ontology/{ontology_id}"


def connection_mappings(connection_ids: dict[str, str], region: str) -> list[dict]:
    return [
        {"connectionId": connection_ids[label],
         "ontologyMappings": [{"ontologyId": managed_ontology_arn(o, region)} for o in ONTOLOGIES[label]]}
        for label in CONNECTIONS
    ]


def agent_context_request(connection_ids: dict[str, str], prefix: str, region: str) -> dict:
    name = resource_names(prefix)["context"]
    return {
        # v3: v1 mapped two connections and v2 named the ontologies by bare ID.
        # Reusing a token with a different request is a ValidationException.
        "clientToken": f"{name}-v3",
        "name": name,
        "description": DESCRIPTION,
        "connectionMappings": connection_mappings(connection_ids, region),
    }


def agent_context_update_request(agent_context_id: str, connection_ids: dict[str, str], region: str) -> dict:
    """Bring an Agent Context made before the metrics knowledge base onto all three connections.

    The list replaces the stored mappings, so it carries every connection.
    """
    return {
        "agentContextId": agent_context_id,
        "description": DESCRIPTION,
        "connectionMappings": connection_mappings(connection_ids, region),
    }


def _mapped_ids(ac: dict) -> set[str]:
    return {m["connectionId"].rsplit("/", 1)[-1] for m in ac.get("connectionMappings", [])}


def _wait(get, what: str, timeout_s: int = 1800) -> dict:
    deadline = time.monotonic() + timeout_s
    while True:
        r = get()
        if r["status"] == "ACTIVE":
            return r
        if r["status"] == "FAILED":
            raise RuntimeError(f"{what} FAILED: {r.get('failure')}")
        if time.monotonic() > deadline:
            raise TimeoutError(f"{what} still {r['status']} after {timeout_s}s")
        time.sleep(10)


def _find(pages, key: str, name: str) -> dict | None:
    for page in pages:
        for item in page.get(key, []):
            if item.get("name") == name:
                return item
    return None


def _paginate(client, op: str, key: str):
    token = None
    while True:
        page = getattr(client, op)(**({"nextToken": token} if token else {}))
        yield page
        token = page.get("nextToken")
        if not token:
            return


def cmd_plan(args) -> int:
    sess = aws.session(args)
    outputs = aws.stack_outputs(sess)
    for label, req in connection_requests(outputs, args.region, args.prefix).items():
        print(f"CreateConnection ({label}):")
        print(json.dumps(req, indent=2))
    placeholders = {label: f"<{label} connection id>" for label in CONNECTIONS}
    print("CreateAgentContext (or, if it already exists, UpdateAgentContext with these connectionMappings):")
    print(json.dumps(agent_context_request(placeholders, args.prefix, args.region), indent=2))
    return 0


def cmd_create(args) -> int:
    if not args.apply:
        print("create without --apply only prints the plan.\n", file=sys.stderr)
        return cmd_plan(args)
    sess = aws.session(args)
    outputs = aws.stack_outputs(sess)
    glue, ctx = sess.client("glue"), sess.client("context")

    mode = glue.get_catalog_discovery()["Mode"]
    if mode != "OPTED_IN":
        if not args.enable_catalog_discovery:
            print("AWS Glue catalog discovery is off, so the catalog would send no metadata to AWS Context. "
                  "Rerun with --enable-catalog-discovery to turn it on for the account.", file=sys.stderr)
            return 1
        errors = glue.put_catalog_discovery(Mode="OPTED_IN").get("Errors", [])
        if errors:
            print(f"catalog discovery set up with problems: {errors}", file=sys.stderr)
            return 1

    ids = {}
    for label, req in connection_requests(outputs, args.region, args.prefix).items():
        conn = ctx.create_connection(**req)
        _wait(lambda: ctx.get_connection(connectionId=conn["id"]), f"connection {req['name']}")
        ids[label] = conn["id"]
        print(f"connection {req['name']}: {conn['id']} ACTIVE")

    name = resource_names(args.prefix)["context"]
    existing = _find(_paginate(ctx, "list_agent_contexts", "items"), "items", name)
    if existing:
        ac = ctx.get_agent_context(agentContextId=existing["id"])
        if _mapped_ids(ac) == set(ids.values()):
            print(f"agent context {name}: {ac['id']} already maps all {len(ids)} connections")
        else:
            ctx.update_agent_context(**agent_context_update_request(ac["id"], ids, args.region))
            print(f"agent context {name}: {ac['id']} updated to map {', '.join(CONNECTIONS)}")
        ac_id = ac["id"]
    else:
        ac_id = ctx.create_agent_context(**agent_context_request(ids, args.prefix, args.region))["id"]
    ac = _wait(lambda: ctx.get_agent_context(agentContextId=ac_id), f"agent context {name}")
    print(f"agent context {name}: {ac['id']} ACTIVE")
    return 0


def check_agent_context(ac: dict, conn_ids: dict[str, str]) -> list[str]:
    """Problems with the Agent Context's mappings: every connection mapped once, with its ontologies, nothing else."""
    problems = []
    if ac["status"] != "ACTIVE":
        problems.append(f"agent context is {ac['status']}")
    mapped = {m["connectionId"].rsplit("/", 1)[-1]: m for m in ac.get("connectionMappings", [])}
    for label, cid in conn_ids.items():
        if cid not in mapped:
            problems.append(f"agent context doesn't map the {label} connection")
            continue
        # The service may return an ID or an ARN; compare the ontology's own ID.
        got = sorted(o["ontologyId"].rsplit("/", 1)[-1] for o in mapped[cid].get("ontologyMappings", []))
        if got != sorted(ONTOLOGIES[label]):
            problems.append(f"agent context maps the {label} connection with ontologies {got}")
    extra = set(mapped) - set(conn_ids.values())
    if extra:
        problems.append(f"agent context maps connections that aren't the benchmark's: {sorted(extra)}")
    return problems


def cmd_verify(args) -> int:
    sess = aws.session(args)
    outputs = aws.stack_outputs(sess)
    glue, ctx = sess.client("glue"), sess.client("context")
    want = resource_names(args.prefix)
    problems = []

    mode = glue.get_catalog_discovery()["Mode"]
    print(f"Glue catalog discovery: {mode}")
    if mode != "OPTED_IN":
        problems.append("Glue catalog discovery is off")

    conn_ids = {}
    for label, req in connection_requests(outputs, args.region, args.prefix).items():
        name = req["name"]
        found = _find(_paginate(ctx, "list_connections", "items"), "items", name)
        if not found:
            problems.append(f"connection {name} not found")
            continue
        conn = ctx.get_connection(connectionId=found["id"])
        conn_ids[label] = conn["id"]
        print(f"connection {name}: {conn['id']} {conn['status']}")
        if conn["status"] != "ACTIVE":
            problems.append(f"connection {name} is {conn['status']}")
        for field in ("dataSource", "accessConfig", "ingestionConfig", "scope"):
            if field in req and conn.get(field) != req[field]:
                problems.append(f"connection {name}: {field} differs from the stack outputs")

    found = _find(_paginate(ctx, "list_agent_contexts", "items"), "items", want["context"])
    if not found:
        problems.append(f"agent context {want['context']} not found")
    else:
        ac = ctx.get_agent_context(agentContextId=found["id"])
        print(f"agent context {want['context']}: {ac['id']} {ac['status']}")
        problems += check_agent_context(ac, conn_ids)

    for p in problems:
        print(f"PROBLEM: {p}", file=sys.stderr)
    print("verify: OK" if not problems else f"verify: {len(problems)} problem(s)")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="tallgrass-context", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, help_ in (("plan", "print the requests; reads stack outputs only"),
                        ("create", "create the connections and the Agent Context (needs --apply)"),
                        ("verify", "read-only checks")):
        s = sub.add_parser(name, help=help_)
        aws.add_session_args(s)
        s.add_argument("--prefix", default="tallgrass", help="name prefix for the AWS Context resources")
        if name == "create":
            s.add_argument("--apply", action="store_true", help="actually create the resources")
            s.add_argument("--enable-catalog-discovery", action="store_true",
                           help="turn on AWS Glue catalog discovery for the account if it's off")
    args = p.parse_args(argv)
    return {"plan": cmd_plan, "create": cmd_create, "verify": cmd_verify}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
