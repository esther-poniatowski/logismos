"""Check premises required by the two reviewed mathematical arguments."""

from collections.abc import Callable, Mapping
from pathlib import Path

import pytest
import yaml
from anagraphe_read import Target
from logismos.workspace import load_derivation


REQUIRED_PREMISES = {
    "ntk": {
        "apply-hypothesis": {"hypothesis", "stopped-flow"},
        "smaller": {"stopped-limit", "stopped-flow", "integral-bound"},
        "kernel": {"kernel-variation", "initial"},
        "induct": {"linear", "successor"},
    },
    "tensor": {
        "extend-core": {"previous-core", "exact-relation", "conditional-law", "gaussian-law"},
        "extend-moments": {
            "previous-moments", "exact-relation", "three-errors", "a-limit", "b-limit", "c-limit",
        },
        "induct": {"input-moments", "input-core", "successor"},
    },
}


def check_completeness(name: str, inputs: Mapping[str, set[str]]) -> None:
    """Identify a missing premise by proof, inference and local unit."""
    for step, required in REQUIRED_PREMISES[name].items():
        missing = required - inputs[step]
        if missing:
            raise ValueError(f"{name}#{step} missing {', '.join(sorted(missing))}")


def proof_inputs(root: Path) -> dict[str, set[str]]:
    """Read the premises after Logismos has reconstructed and validated the proof."""
    detail = yaml.safe_load((root / "derivation.yml").read_text(encoding="utf-8"))
    proof = load_derivation(root, Target(id=detail["id"]))
    return {move["id"]: set(move["inputs"]) for move in proof["moves"]}


@pytest.mark.parametrize("name", REQUIRED_PREMISES)
def test_complete_proof(reconstruction: Callable[[str], Path], name: str) -> None:
    """Accept each reviewed proof with all its required premises."""
    check_completeness(name, proof_inputs(reconstruction(name)))


@pytest.mark.parametrize(
    ("name", "step", "omitted"),
    [
        ("ntk", "apply-hypothesis", "stopped-flow"),
        ("ntk", "smaller", "integral-bound"),
        ("ntk", "kernel", "initial"),
        ("ntk", "kernel", "kernel-variation"),
        ("ntk", "induct", "linear"),
        ("tensor", "extend-core", "exact-relation"),
        ("tensor", "extend-core", "gaussian-law"),
        ("tensor", "extend-moments", "three-errors"),
        ("tensor", "extend-moments", "exact-relation"),
        ("tensor", "extend-moments", "a-limit"),
        ("tensor", "extend-moments", "b-limit"),
        ("tensor", "extend-moments", "c-limit"),
        ("tensor", "induct", "input-core"),
        ("tensor", "induct", "input-moments"),
    ],
)
def test_omitted_premise(
    reconstruction: Callable[[str], Path], name: str, step: str, omitted: str,
) -> None:
    """Remove one premise and require the proof-specific diagnostic for that omission."""
    root = reconstruction(name)
    path = root / "argument.yml"
    graph = yaml.safe_load(path.read_text(encoding="utf-8"))
    edge = next(row for row in graph["reasonings"] if row["id"] == step)
    premise, = [item for item in edge["premises"] if item["premise"]["unit"] == omitted]
    edge["premises"].remove(premise)
    path.write_text(yaml.safe_dump(graph, sort_keys=False), encoding="utf-8")

    inputs = proof_inputs(root)
    assert omitted not in inputs[step]
    with pytest.raises(ValueError, match=f"^{name}#{step} missing {omitted}$"):
        check_completeness(name, inputs)
