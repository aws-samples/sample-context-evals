# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Nothing under hidden/ (the knowledge map) is ever uploaded."""

import os
import shutil

import pytest

from conftest import FIXTURE
from tallgrass_infra import generator_output
from tallgrass_infra.names import METRICS_OBJECT

HIDDEN_MARKER = b"HIDDEN-KNOWLEDGE-MAP-MARKER-7f3a"
DOCUMENT_MARKER = b"DOCUMENT-MARKER-c41d"
TABLE_MARKER = b"TABLE-MARKER-asset"
METRICS_MARKER = b"METRICS-MARKER-9b2e"
PHYSICAL_NAMES_MARKER = b"HIDDEN-PHYSICAL-NAMES-MARKER-5d1c"


def _scan(outdir):
    names, contents = [], b""
    for dirpath, _, files in os.walk(outdir):
        for f in files:
            names.append(f)
            contents += open(os.path.join(dirpath, f), "rb").read()
    return names, contents


def test_the_fixture_has_a_hidden_knowledge_map_and_physical_names():
    assert HIDDEN_MARKER in (FIXTURE / "hidden" / "knowledge_map.json").read_bytes()
    assert PHYSICAL_NAMES_MARKER in (FIXTURE / "hidden" / "physical_names.json").read_bytes()


def test_refuses_documents_that_link_to_the_physical_names(tmp_path):
    root = _copy_fixture(tmp_path)
    (root / "documents" / "names.json").symlink_to(root / "hidden" / "physical_names.json")
    with pytest.raises(generator_output.GeneratorOutputError, match="hidden"):
        generator_output.read(root)

def test_synthesized_assets_hold_documents_tables_and_metrics_but_nothing_hidden(synthesized):
    names, contents = _scan(synthesized["outdir"])
    # The scan sees the staged assets (so a miss below means something).
    assert DOCUMENT_MARKER in contents
    assert TABLE_MARKER in contents
    assert METRICS_MARKER in contents
    assert HIDDEN_MARKER not in contents and PHYSICAL_NAMES_MARKER not in contents
    assert "knowledge_map.json" not in names and "physical_names.json" not in names
    assert "catalog.json" not in names
    # The metrics YAML goes up once, under its .txt name, never as metrics.yaml.
    assert names.count(METRICS_OBJECT) == 1 and "metrics.yaml" not in names


def test_staged_metrics_dir_holds_only_the_yaml_byte_for_byte(tmp_path):
    root = _copy_fixture(tmp_path)
    (root / "metrics" / "other.yaml").write_text("not uploaded\n")
    out = generator_output.read(root)
    staged = generator_output.staged_metrics_dir(out)
    assert [p.name for p in staged.iterdir()] == [METRICS_OBJECT]
    assert (staged / METRICS_OBJECT).read_bytes() == (root / "metrics" / "metrics.yaml").read_bytes()


def test_refuses_a_metrics_yaml_that_links_into_hidden(tmp_path):
    root = _copy_fixture(tmp_path)
    (root / "metrics" / "metrics.yaml").unlink()
    (root / "metrics" / "metrics.yaml").symlink_to(root / "hidden" / "knowledge_map.json")
    with pytest.raises(generator_output.GeneratorOutputError, match="hidden"):
        generator_output.read(root)


def test_refuses_a_metrics_dir_that_is_hidden(tmp_path):
    root = _copy_fixture(tmp_path)
    shutil.rmtree(root / "metrics")
    shutil.copy(root / "hidden" / "knowledge_map.json", root / "hidden" / "metrics.yaml")
    (root / "metrics").symlink_to(root / "hidden", target_is_directory=True)
    with pytest.raises(generator_output.GeneratorOutputError, match="hidden"):
        generator_output.read(root)


def test_requires_the_metrics_yaml(tmp_path):
    root = _copy_fixture(tmp_path)
    (root / "metrics" / "metrics.yaml").unlink()
    with pytest.raises(generator_output.GeneratorOutputError, match="metrics.yaml"):
        generator_output.read(root)


def test_staged_tables_are_one_folder_per_table():
    out = generator_output.read(FIXTURE)
    staged = generator_output.staged_tables_dir(out)
    assert sorted(p.relative_to(staged).as_posix() for p in staged.rglob("*.parquet")) == [
        "asset/asset.parquet",
        "rental_event/rental_event.parquet",
    ]


def _copy_fixture(tmp_path):
    root = tmp_path / "out"
    shutil.copytree(FIXTURE, root)
    return root


def test_refuses_documents_that_link_into_hidden(tmp_path):
    root = _copy_fixture(tmp_path)
    (root / "documents" / "map.json").symlink_to(root / "hidden" / "knowledge_map.json")
    with pytest.raises(generator_output.GeneratorOutputError, match="hidden"):
        generator_output.read(root)


def test_refuses_a_documents_dir_that_is_hidden(tmp_path):
    root = _copy_fixture(tmp_path)
    shutil.rmtree(root / "documents")
    (root / "documents").symlink_to(root / "hidden", target_is_directory=True)
    with pytest.raises(generator_output.GeneratorOutputError, match="hidden"):
        generator_output.read(root)


def test_refuses_tables_that_disagree_with_the_catalog(tmp_path):
    root = _copy_fixture(tmp_path)
    (root / "tables" / "asset.parquet").unlink()
    with pytest.raises(generator_output.GeneratorOutputError, match="missing parquet"):
        generator_output.read(root)


def test_requires_an_out_dir():
    import aws_cdk as cdk

    from tallgrass_infra.app import build

    with pytest.raises(generator_output.GeneratorOutputError, match="outDir"):
        build(cdk.App())
