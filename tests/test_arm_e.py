# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Arm E: the floor arm plus the existing semantic layer, the metrics YAML, through list_metrics and get_metric."""

import hashlib
import json

import pytest
import yaml

from context_evals.agent_sdk import isolated_options
from context_evals.arms import ARMS, Usage, available_arms
from context_evals.backends import DuckDbEngine, make_backends
from context_evals.cli import main
from context_evals.llm import ToolError
from context_evals.pricing import aws_cost

from conftest import FIXTURE, FIXTURE_METRICS, KNOWLEDGE

SEED = f"duckdb:{FIXTURE / 'seed.sql'}"


def tools(backends, usage=None):
    return {t.name: t for t in ARMS["metrics"].tools(backends, usage or Usage())}


def arm_e_backends():
    return make_backends(SEED, None, metrics=FIXTURE_METRICS)


def test_arm_e_is_the_floor_arm_plus_two_metrics_tools():
    backends = arm_e_backends()
    arm = ARMS["metrics"]
    assert arm.knowledge_source == "metrics"
    assert [t.name for t in arm.tools(backends, Usage())] == ["run_sql", "list_metrics", "get_metric"]
    # Its prompt is the floor prompt plus one line naming the tools; the definitions aren't in it.
    floor = ARMS["floor"].system_prompt(backends)
    prompt = arm.system_prompt(backends)
    assert "list_metrics" in prompt and "shipped orders" not in prompt
    without_pointer = "\n".join(ln for ln in prompt.split("\n") if "list_metrics" not in ln)
    assert without_pointer.replace("\n\n\n", "\n\n") == floor.replace("\n\n\n", "\n\n")
    request = arm.request("q", backends)
    opts = isolated_options(model=request.model, system_prompt=request.system_prompt,
                            max_turns=request.max_turns, output_schema=request.output_schema,
                            tools=arm.tools(backends, Usage()))
    assert (opts.setting_sources, opts.tools, opts.strict_mcp_config) == ([], [], True)
    assert opts.allowed_tools == ["mcp__warehouse__run_sql", "mcp__warehouse__list_metrics",
                                  "mcp__warehouse__get_metric"]


def test_list_metrics_lists_every_metric_with_its_label_type_and_description():
    listed = tools(arm_e_backends())["list_metrics"].handler({})
    assert listed == {"metrics": [
        {"name": "customer_spend", "label": "Customer spend", "type": "simple",
         "description": "The sum of order totals over a customer's shipped orders. Pending and cancelled orders "
                        "don't count."},
        {"name": "regional_spend", "label": "Regional spend", "type": "derived",
         "description": "Customer spend summed over one sales region."}]}


def test_get_metric_returns_the_definition_its_semantic_models_and_compiled_sql():
    backends = arm_e_backends()
    raw = yaml.safe_load(FIXTURE_METRICS.read_text())
    got = tools(backends)["get_metric"].handler({"metric": "regional_spend"})
    assert got["definition"] == raw["metrics"][1]
    # regional_spend derives from customer_spend, whose measure is in the orders semantic model.
    assert got["semantic_models"] == raw["semantic_models"]
    assert got["compiled_sql"].endswith("c.region = 'north'")
    assert (got["parameters_used"], got["unresolved_parameters"]) == ({"region": "north"}, [])
    # The compiled SQL runs as it is on the warehouse.
    assert backends.sql.execute(got["compiled_sql"]).rows == [[35.0]]
    south = tools(backends)["get_metric"].handler({"metric": "regional_spend", "parameters": {"region": "south"}})
    assert backends.sql.execute(south["compiled_sql"]).rows == [[40.0]]


def test_metrics_calls_are_counted_and_priced_at_zero_and_errors_are_tool_errors():
    backends = arm_e_backends()
    usage = Usage()
    t = tools(backends, usage)
    t["list_metrics"].handler({})
    t["get_metric"].handler({"metric": "customer_spend"})
    with pytest.raises(ToolError, match="no metric 'nope'.*list_metrics"):
        t["get_metric"].handler({"metric": "nope"})
    with pytest.raises(ToolError, match="no parameters \\['as_of'\\]"):
        t["get_metric"].handler({"metric": "regional_spend", "parameters": {"as_of": "2025-01-01"}})
    assert dict(usage.api_calls) == {"semantic-layer:ListMetrics": 1, "semantic-layer:GetMetric": 3}
    assert aws_cost(usage.api_calls) == 0.0


def test_the_run_config_records_the_yamls_hash():
    config = ARMS["metrics"].config(arm_e_backends())
    assert config == {"knowledge_source": "metrics", "truncated": False, "source": {
        "metrics": 2, "semantic_models": 1, "sha256": hashlib.sha256(FIXTURE_METRICS.read_bytes()).hexdigest()}}


def test_arm_e_without_its_yaml_is_refused_and_runs_by_default_with_it():
    with pytest.raises(SystemExit, match="pass --metrics"):
        ARMS["metrics"].request("q", make_backends(SEED, None))
    assert available_arms(arm_e_backends()) == ["floor", "metrics"]


@pytest.mark.parametrize("text, message", [
    ("metrics: [", "not valid YAML"),
    ("semantic_models: []\n", "expected a 'metrics' list"),
    ("metrics:\n- name: a\n- name: a\n", "defined twice"),
])
def test_a_file_that_is_not_a_metrics_yaml_is_refused(tmp_path, text, message):
    path = tmp_path / "metrics.yaml"
    path.write_text(text)
    with pytest.raises(SystemExit, match=message):
        make_backends(SEED, None, metrics=path)


# ---- The generator's YAML: arm E holds exactly the governed definitions AWS Context ingests (#29 uploads the
# same file unchanged as metrics.yaml.txt), with SQL in the warehouse's physical names.


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    from context_evals.synthetic import generate

    out = tmp_path_factory.mktemp("tallgrass")
    generate(out, seed=7, scale=0.01)
    return out


@pytest.fixture(scope="module")
def generated_backends(generated):
    return make_backends(f"duckdb:{generated / 'tallgrass.duckdb'}", None,
                         metrics=generated / "metrics" / "metrics.yaml")


def test_arm_es_governed_definitions_match_the_generators(generated, generated_backends):
    from context_evals.synthetic.metrics import METRICS, metrics_yaml

    path = generated / "metrics" / "metrics.yaml"
    assert path.read_text() == metrics_yaml()  # the file AWS Context gets, byte for byte
    expected = yaml.safe_load(metrics_yaml())
    t = tools(generated_backends)

    listed = t["list_metrics"].handler({})["metrics"]
    assert [m["name"] for m in listed] == [m["name"] for m in METRICS["metrics"]]
    assert listed == [{k: m[k] for k in ("name", "label", "type", "description")} for m in expected["metrics"]]
    served_models = []
    for m in expected["metrics"]:
        got = t["get_metric"].handler({"metric": m["name"]})
        assert got["definition"] == m  # every field, the governed meta and its SQL included, unchanged
        assert got["definition"]["meta"]["governed"] is True
        served_models += [sm for sm in got["semantic_models"] if sm not in served_models]
        json.dumps(got)  # a tool result must be JSON
    # Nothing is dropped: every semantic model is reachable through some metric.
    assert sorted(sm["name"] for sm in served_models) == sorted(sm["name"] for sm in expected["semantic_models"])
    assert generated_backends.knowledge.metrics.describe()["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_compiled_sql_is_in_physical_names_and_runs_on_the_warehouse(generated, generated_backends):
    from context_evals.synthetic import naming
    from context_evals.synthetic.profile import PLAN_RATES_USD_PER_CAD

    rates = ", ".join(f"({fy}, {r})" for fy, r in sorted(PLAN_RATES_USD_PER_CAD.items()))
    warehouse = DuckDbEngine(generated / "tallgrass.duckdb")  # physical names only
    t = tools(generated_backends)
    for m in t["list_metrics"].handler({})["metrics"]:
        got = t["get_metric"].handler({"metric": m["name"]})
        sql = got["compiled_sql"]
        assert naming.physical_sql(sql) == sql  # no clean core name is left to translate
        assert naming.table("invoice") in sql or naming.table("asset") in sql
        # The plan rates are only in the finance wiki (R7), so revenue SQL leaves them unresolved.
        uses_rates = m["name"] in ("rental_revenue", "dollar_utilization")
        assert got["unresolved_parameters"] == (["plan_rates"] if uses_rates else [])
        if uses_rates:
            sql = t["get_metric"].handler({"metric": m["name"], "parameters": {"plan_rates": rates}})["compiled_sql"]
        assert "{{" not in sql
        rows = warehouse.execute(sql).rows
        assert len(rows) == 1 and rows[0][0] > 0


def test_date_parameters_must_be_iso_dates(generated_backends):
    t = tools(generated_backends)
    got = t["get_metric"].handler({"metric": "active_customers", "parameters": {"as_of": "2025-06-30"}})
    assert "DATE '2025-06-30'" in got["compiled_sql"]
    with pytest.raises(ToolError, match="ISO date"):
        t["get_metric"].handler({"metric": "active_customers", "parameters": {"as_of": "June 30"}})


# ---- `run --metrics`


ONE_TRIAL = ["--models", "opus", "--trials", "1", "--split-trials", "1"]
ARM_E = ["--sql", SEED, "--llm", f"replay:{KNOWLEDGE / 'cassette.jsonl'}", "--arms", "metrics", *ONE_TRIAL]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@pytest.fixture
def eval_set(tmp_path, monkeypatch, no_aws, fixture_backends):
    monkeypatch.chdir(tmp_path)
    main(["build-set", "--log", str(FIXTURE / "query_log.jsonl"), "--out", "set", *fixture_backends])


def test_run_counts_arm_es_calls_and_a_resume_after_the_yaml_changes_is_refused(tmp_path, eval_set):
    metrics = tmp_path / "metrics.yaml"
    metrics.write_text(FIXTURE_METRICS.read_text())
    args = ["run", "--set", "set", "--run-id", "r", "--metrics", str(metrics), *ARM_E]
    main(args)
    runs = read_jsonl(tmp_path / "results" / "r" / "runs.jsonl")
    assert {r["arm"] for r in runs} == {"metrics"}
    biggest = next(r for r in runs if r["answer"].startswith("Customer"))
    assert biggest["api_calls"] == {"semantic-layer:ListMetrics": 1, "semantic-layer:GetMetric": 1, "duckdb": 1}
    assert biggest["aws_cost_usd"] == 0.0
    config = json.loads((tmp_path / "results" / "r" / "run_config.json").read_text())
    assert config["arms"]["metrics"]["source"]["sha256"] == hashlib.sha256(metrics.read_bytes()).hexdigest()

    main(args)  # an unchanged YAML resumes
    metrics.write_text(FIXTURE_METRICS.read_text().replace("Sales region.", "Sales region (north or south)."))
    with pytest.raises(SystemExit, match="different configuration"):
        main(args)
