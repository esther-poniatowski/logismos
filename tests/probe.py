"""Check the prototype against two Gnomon records without importing Gnomon."""

from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml
from jsonschema import Draft202012Validator
from referencing import Registry, Resource


CONTRACT = "logismos:derivation@1"
Record = dict[str, Any]


def read_yaml(path: Path) -> Record:
    """Load one YAML mapping."""
    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def project(record: Record) -> Record:
    """Project the two baseline fixtures to the fields covered by this prototype."""
    result = {"_schema": CONTRACT, **{key: record[key] for key in ("id", "type", "title", "sought")}}
    fields = {
        "subordinate": ("id", "statement", "type", "condition"),
        "slots": ("symbol", "reading", "introduced_by"),
        "objects": ("id", "form", "expression", "reading"),
        "posits": ("id", "kind", "statement", "origin"),
        "moves": ("id", "kind", "inputs", "outputs", "binds", "warrant"),
        "interpretations": ("id", "of", "kind", "reading", "grounds"),
        "segments": ("id", "moves", "inputs", "outputs", "within"),
        "consequences": ("id", "from", "answers", "principle"),
    }
    for collection, keys in fields.items():
        result[collection] = []
        for original in record.get(collection) or []:
            item = {key: original[key] for key in keys if original.get(key) is not None}
            if collection == "consequences" and isinstance(item.get("answers"), dict):
                del item["answers"]
            result[collection].append(item)
    return result


def demonstrate_rejections(validator: Draft202012Validator, record: Record) -> None:
    """Verify that the schema rejects each planted defect at its expected field."""
    no_regime = deepcopy(record)
    warrant = next(
        move["warrant"] for move in no_regime["moves"] if move["id"] == "slowest-dominates"
    )
    del warrant["regime"]
    mistaken_target = deepcopy(record)
    mistaken_target["moves"][0]["inputs"][0] = {"id": "mod.grokking.effective-representation"}
    workflow_field = {**record, "kernel": "slowest-dominates"}

    stale_binding = {**record, "_schema": "gnomon:derivation@2"}

    for name, fixture, keyword, path_tail in (
        ("old Gnomon binding", stale_binding, "const", ("_schema",)),
        ("controlled error without regime", no_regime, "required", ("warrant",)),
        ("external input without unit", mistaken_target, "oneOf", ("inputs", 0)),
        ("inquiry kernel on shared record", workflow_field, "additionalProperties", ()),
    ):
        errors = list(validator.iter_errors(fixture))
        if not any(
            error.validator == keyword
            and (not path_tail or tuple(error.path)[-len(path_tail):] == path_tail)
            for error in errors
        ):
            raise AssertionError(f"Expected schema rejection for {name}: {errors}")
        print(f"Rejected: {name}")


def main() -> None:
    """Run the negative controls followed by the baseline fixtures."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("gnomon", type=Path, help="Checkout containing the baseline examples")
    parser.add_argument("addressing", type=Path, help="Anagraphe addressing.v1.schema.yml")
    args = parser.parse_args()
    schema = read_yaml(Path(__file__).resolve().parents[1] / "schemas" / "derivation.v1.schema.yml")
    Draft202012Validator.check_schema(schema)
    addressing = read_yaml(args.addressing)
    registry = Registry().with_resource(addressing["$id"], Resource.from_contents(addressing))
    validator = Draft202012Validator(schema, registry=registry)

    examples = args.gnomon / "examples"
    grokking = read_yaml(examples / "grokking-delayed-generalization" / "derivation.yml")
    microbial = read_yaml(examples / "microbial-stable-coexistence" / "derivation.yml")
    projected_grokking = project(grokking)
    demonstrate_rejections(validator, projected_grokking)
    for record in (projected_grokking, project(microbial), {
        "_schema": CONTRACT,
        "id": "derivation.open.example",
        "type": "derivation",
        "sought": {"id": "claim", "statement": "Does claim C follow?"},
    }):
        validator.validate(record)
        print(f"Validated: {record['id']}")

    # Preserve the structural inputs to inquiry exposure. The inquiry computes exposure.
    slow_move = next(move for move in projected_grokking["moves"] if move["id"] == "slowest-dominates")
    crossing = next(move for move in projected_grokking["moves"] if move["id"] == "crossing")
    assert slow_move["warrant"]["error"] == "controlled"
    assert slow_move["warrant"]["regime"]
    assert "quality-tracks-slow-mode" in crossing["inputs"]
    assert projected_grokking["posits"][0]["id"] == "quality-tracks-slow-mode"
    assert not grokking["posits"][0]["tests"]
    microbial_result = next(
        result for result in microbial["consequences"] if result["id"] == "bound-law"
    )
    assert microbial_result["answers"] == microbial["serves"]
    assert microbial["serves"]["unit"] == "abundance_nonneg"
    assert project(microbial)["consequences"][0] == {"id": "bound-law", "from": "bound"}
    print("Confirmed the approximation and premise fields and the law-link boundary.")


if __name__ == "__main__":
    main()
