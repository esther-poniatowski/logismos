"""Temporary repositories for tests of the public record readers."""

from collections.abc import Callable
from importlib.resources import files
from pathlib import Path
from shutil import copyfile

import pytest
import yaml
from anagraphe_read import ADDRESSING_ID, addressing_schema


@pytest.fixture
def record_workspace(tmp_path: Path) -> Path:
    """Materialize the schemas of the candidate under test in an isolated repository."""
    # The wheel packages schemas under logismos. The source checkout keeps them at its root.
    source = files("logismos").joinpath("schemas")
    if not source.is_dir():
        source = Path(__file__).resolve().parents[1] / "schemas"

    schemas = tmp_path / "schemas"
    schemas.mkdir()
    contracts = {
        "logismos:argument@1": "schemas/argument.v1.schema.yml",
        "logismos:argument-graph@1": "schemas/argument-graph.v1.schema.yml",
        "logismos:argument-graph@2": "schemas/argument-graph.v2.schema.yml",
        "logismos:argument-graph@4": "schemas/argument-graph.v4.schema.yml",
        "logismos:argument-graph@3": "schemas/argument-graph.v3.schema.yml",
        "logismos:claims@1": "schemas/claims.v1.schema.yml",
        "logismos:case-definitions@1": "schemas/case-definitions.v1.schema.yml",
        "logismos:derivation@1": "schemas/derivation.v1.schema.yml",
        "logismos:derivation-detail@1": "schemas/derivation-detail.v1.schema.yml",
    }
    for path in (*contracts.values(), "schemas/observation.v1.schema.yml"):
        (tmp_path / path).write_bytes(source.joinpath(Path(path).name).read_bytes())

    (schemas / "addressing.schema.yml").write_text(yaml.safe_dump(addressing_schema()), encoding="utf-8")
    resources = {ADDRESSING_ID: "schemas/addressing.schema.yml"}
    for path in (contracts["logismos:derivation@1"], "schemas/observation.v1.schema.yml"):
        schema = yaml.safe_load((tmp_path / path).read_text(encoding="utf-8"))
        resources[schema["$id"]] = path
    registry = {
        "_schema": "kleisis:schema-registry@2",
        "schemas": contracts,
        "exports": [],
        "resources": resources,
    }
    (tmp_path / "registry.yml").write_text(yaml.safe_dump(registry), encoding="utf-8")
    return tmp_path


@pytest.fixture
def reconstruction(record_workspace: Path) -> Callable[[str], Path]:
    """Copy one reviewed proof and its graph without exposing expectations to the reader."""

    def prepare(name: str) -> Path:
        """Prepare a fresh workspace for the selected proof."""
        source = Path(__file__).parent / "fixtures" / "reconstructions" / name
        for filename in ("argument.yml", "derivation.yml"):
            copyfile(source / filename, record_workspace / filename)
        config = {
            "_schema": "anagraphe:configuration@4",
            "repository": {"id": "audit"},
            "targets": {"records": {"registry": "registry.yml"}},
        }
        (record_workspace / "anagraphe.yml").write_text(yaml.safe_dump(config), encoding="utf-8")
        return record_workspace

    return prepare
