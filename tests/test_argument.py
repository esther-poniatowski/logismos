"""Conformance cases for addressable brief arguments."""

from copy import deepcopy
from pathlib import Path
import subprocess
import sys

import pytest
import yaml
from anagraphe_read import ADDRESSING_ID, Target, addressing_schema
from logismos.cli import main
from logismos.workspace import load_argument_workspace, open_argument_unit_resolver
from logismos import ArgumentUnitKind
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
    validator.validate({**BASE, "claims": [{
        "statement": "The data support C.",
        "conditions": [{"statement": "For samples drawn from P.", "reference": MEASUREMENT}],
        "supports": [{"type": "empirical", "evidence": "Figure 2",
                      "rationale": "The effect persists after the control."}],
    }]})
    validator.validate({**BASE, "claims": [{"statement": "C", "conditions": "For large samples."}]})
    validator.validate({**BASE, "claims": [{
        "id": "support-conclusion", "statement": "C.",
        "supports": [{"id": "simulation", "type": "numerical", "evidence": "Figure 3"}],
    }]})
    assert not validator.is_valid({**BASE, "claims": [{
        "statement": "C", "supports": [{"rationale": "An explanation without a cited basis."}],
    }]})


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


@pytest.mark.parametrize("role", ["premise", "condition source"])
def test_argument_reference_resolves_its_claim_kind(
    argument_workspace: Path, capsys: pytest.CaptureFixture[str], role: str
) -> None:
    """A support name and a claim name can have either spelling."""
    measurement = {**MEASUREMENT, "unit": "support-measured-effect"}
    misplaced = {"id": MEASUREMENT["id"], "unit": "table-data"}
    (argument_workspace / "measurement.yml").write_text(yaml.safe_dump({
        "_schema": CONTRACT, "id": measurement["id"],
        "claims": [{"id": measurement["unit"], "statement": "P.",
                    "supports": [{"id": misplaced["unit"], "type": "empirical", "evidence": "Table 1"}]}],
    }), encoding="utf-8")
    claim = {"statement": "C.", "supports": [
        {"id": "simulation", "type": "numerical", "evidence": "Figure 3"},
    ]}
    result = {**BASE, "claims": [claim]}
    path = argument_workspace / "result.yml"
    command = ["support-impact", BASE["id"], "argument.result#simulation",
               "--root", str(argument_workspace)]

    def write_reference(target: dict[str, str]) -> None:
        if role == "premise":
            claim["supports"][0]["premises"] = [target]
        else:
            claim["conditions"] = [{"statement": "When P holds.", "reference": target}]
        path.write_text(yaml.safe_dump(result), encoding="utf-8")

    write_reference(measurement)
    main(command)
    assert "blocked: simulation" in capsys.readouterr().out

    if role == "condition source":
        main(["support-impact", BASE["id"], "argument.measurement#support-measured-effect",
              "--root", str(argument_workspace)])
        assert "No recorded support" in capsys.readouterr().out

    write_reference(misplaced)
    with pytest.raises(SystemExit) as invalid:
        main(command)
    assert invalid.value.code == 2
    expected = "Premise" if role == "premise" else "Condition source"
    assert f"{expected} must cite a claim" in capsys.readouterr().err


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


def test_brief_workspace_ignores_unused_schema_and_unrelated_duplicates(
    argument_workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (argument_workspace / "schemas/derivation.v1.schema.yml").unlink()
    records = {
        "result": {**BASE, "claims": [{"statement": "C.", "supports": [
            {"id": SIMULATION["unit"], "type": "numerical", "evidence": "Figure 1"},
        ]}]},
        "duplicate-a": {**BASE, "id": "argument.unrelated", "claims": []},
        "duplicate-b": {**BASE, "id": "argument.unrelated", "claims": []},
    }
    for name, record in records.items():
        (argument_workspace / f"{name}.yml").write_text(yaml.safe_dump(record), encoding="utf-8")
    main(["support-impact", BASE["id"], "argument.result#support-simulation",
          "--root", str(argument_workspace)])
    assert "blocked: support-simulation" in capsys.readouterr().out
    with pytest.raises(SystemExit) as ambiguous:
        main(["support-impact", "argument.unrelated", "argument.unrelated#support-x",
              "--root", str(argument_workspace)])
    assert ambiguous.value.code == 2
    assert "Duplicate record identifier argument.unrelated" in capsys.readouterr().err


def test_cli_reads_a_premise_from_a_selected_repository(
    argument_workspace: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from anagraphe_read import Blob, MemoryProvider, Outcome, Target, open_repository
    from logismos import workspace

    commit = "1" * 40
    remote = "source-lab"
    path = argument_workspace / "anagraphe.yml"
    config = yaml.safe_load(path.read_text())
    config["resolution"] = {"repositories": {remote: {
        "commit": commit, "remote": "https://example.org/source.git",
    }}}
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    foreign_config = {
        "_schema": "anagraphe:configuration@4",
        "repository": {"id": remote},
        "targets": {"records": {"registry": "registry.yml"}},
        "records": {},
    }
    manifest = {
        "_schema": "anagraphe:record-registry@1",
        "repository": remote,
        "records": {MEASUREMENT["id"]: {"path": "measurement.yml", "format": "yaml"}},
        "retired": {},
    }
    blobs = {name: Blob(yaml.safe_dump(data).encode()) for name, data in {
        "anagraphe.yml": foreign_config, ".record-registry.yml": manifest,
    }.items()}
    for name in ("registry.yml", "measurement.yml", "schemas/argument.v1.schema.yml",
                 "schemas/addressing.schema.yml"):
        blobs[name] = Blob((argument_workspace / name).read_bytes())
    provider = MemoryProvider({commit: blobs})
    repository = open_repository(argument_workspace, provider=provider)
    resolution = repository.resolve(Target(remote, MEASUREMENT["id"]))
    assert resolution.outcome is Outcome.RECORD, resolution.findings
    loaded = repository.read(resolution)
    assert loaded.verified, loaded.findings
    monkeypatch.setattr(workspace, "open_repository", lambda root, *, config:
                        open_repository(root, config=config, provider=provider))
    (argument_workspace / "result.yml").write_text(yaml.safe_dump({
        **BASE, "claims": [{"statement": "C.", "supports": [
            {"id": "support-foreign", "premises": [{**MEASUREMENT, "repository": remote}]},
            {"id": SIMULATION["unit"], "type": "numerical", "evidence": "Figure 1"},
        ]}],
    }), encoding="utf-8")
    main(["support-impact", BASE["id"], "argument.measurement#measured-effect",
          "--failed-repository", remote, "--root", str(argument_workspace)])
    output = capsys.readouterr().out
    assert "blocked: support-foreign" in output
    assert "still available: support-simulation" in output


def test_argument_v2_reuses_evidence_and_derivation_results(argument_workspace: Path) -> None:
    root = argument_workspace

    def write(path: str, data: object) -> None:
        (root / path).write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    registry_path = root / "registry.yml"
    registry = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    for contract, filename in (
        ("logismos:argument@2", "argument.v2.schema.yml"),
        ("logismos:evidence@1", "evidence.v1.schema.yml"),
        (None, "observation.v1.schema.yml"),
    ):
        source = ROOT / "schemas" / filename
        (root / "schemas" / filename).write_bytes(source.read_bytes())
        uri = yaml.safe_load(source.read_text(encoding="utf-8"))["$id"]
        registry["resources"][uri] = f"schemas/{filename}"
        if contract is not None:
            registry["schemas"][contract] = f"schemas/{filename}"
    write("registry.yml", registry)
    observation = {"id": "evidence.batch", "unit": "sample"}
    consequence = {"id": "derivation.batch", "unit": "result"}
    argument_id = "argument.routes"
    premise_a = {"id": argument_id, "unit": "A"}
    premise_b = {"id": argument_id, "unit": "B"}
    write("evidence.yml", {
        "_schema": "logismos:evidence@1", "id": observation["id"],
        "observations": [{"id": observation["unit"], "citation": {
            "source": "Figure 3", "observation": "The sensor logged a sample.",
        }}],
    })
    write("proof.yml", {
        "_schema": "logismos:derivation@1", "id": consequence["id"], "type": "derivation",
        "objects": [{"id": "outcome", "reading": "Sampling follows."}],
        "moves": [{"id": "step", "kind": "deduction", "inputs": [], "outputs": ["outcome"],
                   "warrant": {"source": "protocol", "error": "exact"}}],
        "consequences": [{"id": "result", "from": "outcome"}],
    })
    argument = {
        "_schema": "logismos:argument@2", "id": argument_id,
        "claims": [
            {"id": "C", "statement": "Sampling occurred.", "supports": [
                {"id": "joint", "applies_when": "R", "inputs": [
                    {"premise": premise_a}, {"premise": premise_b}, {"result": consequence},
                ]},
                {"id": "measurement", "inputs": [
                    {"evidence": observation},
                    {"citation": {"source": "Table 2", "observation": "Calibration passed."}},
                ]},
            ]},
            {"id": "D", "statement": "A timestamp was logged.", "supports": [
                {"id": "timestamp", "inputs": [{"evidence": observation}]},
            ]},
            *[
                {"id": label, "statement": f"Premise {label}.", "supports": [
                    {"inputs": [{"citation": {"source": "Log"}}]},
                ]}
                for label in ("A", "B")
            ],
        ],
    }
    write("argument-v2.yml", argument)

    workspace = load_argument_workspace(root, Target(id=argument_id))
    kind = open_argument_unit_resolver(root)
    assert kind(Target(id=argument_id, unit="C")) is ArgumentUnitKind.CLAIM
    assert kind(Target(id=argument_id, unit="joint")) is ArgumentUnitKind.SUPPORT
    for rejected in (premise_b, {**consequence, "unit": "step"}):
        (impact,) = workspace.support_impact(Target.parse(rejected))
        assert impact.claim.unit == "C"
        assert [(route.target.unit, route.applies_when) for route in impact.lost] == [
            ("joint", "R"),
        ]
        assert [route.target.unit for route in impact.available] == ["measurement"]
        assert impact.available[0].applies_when is None

    measured, timestamp = workspace.support_impact(Target.parse(observation))
    assert [route.target.unit for route in measured.lost] == ["measurement"]
    assert [route.target.unit for route in measured.available] == ["joint"]
    assert [route.target.unit for route in timestamp.lost] == ["timestamp"]

    argument["claims"][0]["supports"][0]["inputs"][2]["result"] = {
        **consequence, "unit": "step",
    }
    write("argument-v2.yml", argument)
    with pytest.raises(ValueError, match="must cite a consequence"):
        load_argument_workspace(root, Target(id=argument_id)).support_impact(Target.parse(premise_b))
