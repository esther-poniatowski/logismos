"""Conformance cases for addressable brief arguments."""

from copy import deepcopy
from pathlib import Path
import subprocess
import sys

import pytest
import yaml
from anagraphe_read import ADDRESSING_ID, addressing_schema
from logismos.cli import main
from jsonschema import Draft202012Validator
from referencing import Registry, Resource


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = "logismos:argument@1"
BASE = {"_schema": CONTRACT, "id": "argument.result"}
MEASUREMENT = {"id": "argument.measurement", "unit": "measured-effect"}
SIMULATION = {"id": "argument.result", "unit": "support-simulation"}


def test_argument_shape() -> None:
    """Check reference shape and preserve evidence-only authoring."""
    schema = yaml.safe_load((ROOT / "schemas/argument.v1.schema.yml").read_text())
    Draft202012Validator.check_schema(schema)
    registry = Registry().with_resource(ADDRESSING_ID, Resource.from_contents(addressing_schema()))
    validator = Draft202012Validator(schema, registry=registry)

    for premise in (
        {"id": "argument.measurement"},
        {"unit": "measured-effect"},
        SIMULATION,
    ):
        record = {**BASE, "claims": [{"statement": "C", "supports": [{"premises": [premise]}]}]}
        assert not validator.is_valid(record), premise

    assert not validator.is_valid({"_schema": CONTRACT, "claims": []})
    assert not validator.is_valid({
        **BASE, "claims": [{"statement": "C", "supports": [{"evidence": "Figure 3"}]}],
    })
    validator.validate({**BASE, "claims": [{"statement": "The data support C."}]})
    validator.validate({
        **BASE,
        "claims": [{
            "statement": "The data support C.",
            "supports": [{"type": "empirical", "evidence": "Figure 2"}],
        }],
    })
    validator.validate({
        **BASE,
        "claims": [{"statement": "P supports C.", "supports": [{"premises": [MEASUREMENT]}]}],
    })


@pytest.fixture
def argument_workspace(tmp_path: Path) -> Path:
    """Provide a repository with a schema registry and a review that cites a support."""
    schema_path = tmp_path / "schemas"
    schema_path.mkdir()
    schema = ROOT / "schemas/argument.v1.schema.yml"
    (schema_path / schema.name).write_bytes(schema.read_bytes())
    derivation = ROOT / "schemas/derivation.v1.schema.yml"
    (schema_path / derivation.name).write_bytes(derivation.read_bytes())

    def write(path: str, data: object) -> None:
        (tmp_path / path).write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    write("schemas/addressing.schema.yml", addressing_schema())
    write("schemas/review.schema.yml", {
        "type": "object",
        "properties": {
            "_schema": {"const": "test:review@1"},
            "target": {
                "$ref": f"{ADDRESSING_ID}#/$defs/target",
                "x-target-contract": [CONTRACT],
            },
        },
    })
    write("registry.yml", {
        "_schema": "kleisis:schema-registry@2",
        "schemas": {
            CONTRACT: f"schemas/{schema.name}",
            "logismos:derivation@1": f"schemas/{derivation.name}",
            "test:review@1": "schemas/review.schema.yml",
        },
        "exports": [],
        "resources": {ADDRESSING_ID: "schemas/addressing.schema.yml"},
    })
    write("anagraphe.yml", {
        "_schema": "anagraphe:configuration@4",
        "repository": {"id": "review-fixture"},
        "targets": {"records": {"registry": "registry.yml"}},
    })
    write("measurement.yml", {
        "_schema": CONTRACT,
        "id": MEASUREMENT["id"],
        "claims": [{"id": MEASUREMENT["unit"], "statement": "A measurement shows effect P."}],
    })
    write("review.yml", {"_schema": "test:review@1", "target": SIMULATION})
    return tmp_path


def test_premise_and_support_targets(argument_workspace: Path) -> None:
    """Check a premise in another file and the same support before and after a reorder."""
    result = {
        **BASE,
        "claims": [{
            "id": "conclusion",
            "statement": "Effect C follows.",
            "supports": [
                {"premises": [MEASUREMENT]},
                {"id": SIMULATION["unit"], "type": "numerical", "evidence": "Figure 3"},
            ],
        }],
    }
    path = argument_workspace / "result.yml"

    def check(record: dict) -> subprocess.CompletedProcess[str]:
        path.write_text(yaml.safe_dump(record, sort_keys=False), encoding="utf-8")
        return subprocess.run(
            [sys.executable, "-B", "-m", "anagraphe", "targets", "check",
             "--root", str(argument_workspace)],
            capture_output=True, text=True, check=False,
        )

    broken = deepcopy(result)
    broken["claims"][0]["supports"][0]["premises"] = [
        {"id": MEASUREMENT["id"], "unit": "missing-claim"}
    ]
    failed = check(broken)
    assert failed.returncode != 0 and "missing-claim" in failed.stdout + failed.stderr, failed

    reordered = deepcopy(result)
    reordered["claims"][0]["supports"].reverse()
    for record in (result, reordered):
        passed = check(record)
        assert passed.returncode == 0, passed.stdout + passed.stderr



def test_support_impact_command(
    argument_workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Trace a failed premise from the CLI through the schema-bound workspace."""
    result = {
        **BASE,
        "claims": [{
            "id": "conclusion",
            "statement": "Effect C follows.",
            "supports": [
                {"id": "support-measurement", "premises": [MEASUREMENT]},
                {"id": "support-simulation", "type": "numerical", "evidence": "Figure 3"},
            ],
        }],
    }
    (argument_workspace / "result.yml").write_text(yaml.safe_dump(result), encoding="utf-8")
    command = ["support-impact", BASE["id"], "argument.measurement#measured-effect"]
    main([*command, "--root", str(argument_workspace)])
    output = capsys.readouterr().out
    assert "conclusion · Effect C follows." in output
    assert "blocked: support-measurement" in output
    assert "still available: support-simulation" in output
    with pytest.raises(SystemExit) as invalid:
        main(["support-impact", BASE["id"], "argument.measurement"])
    assert invalid.value.code == 2
    assert "must be written as RECORD#UNIT" in capsys.readouterr().err
