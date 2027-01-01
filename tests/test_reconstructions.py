"""Check the reviewed NTK and Tensor Program proofs through the public readers."""

from collections.abc import Callable
from pathlib import Path

import pytest
import yaml
from anagraphe_read import Target, open_repository
from logismos import derivation_routes
from logismos.workspace import (
    load_argument_workspace, load_derivation, read_argument_workspace, read_derivation,
)


FIXTURES = Path(__file__).parent / "fixtures" / "reconstructions"
LOSSES = {
    name: yaml.safe_load((FIXTURES / name / "expected-losses.yml").read_text(encoding="utf-8"))
    for name in ("ntk", "tensor")
}


@pytest.mark.parametrize("name", LOSSES)
def test_reconstruction(reconstruction: Callable[[str], Path], name: str) -> None:
    """Check that the two readers agree and every reviewed step reaches the result."""
    root = reconstruction(name)
    detail = yaml.safe_load((root / "derivation.yml").read_text(encoding="utf-8"))
    graph = yaml.safe_load((root / "argument.yml").read_text(encoding="utf-8"))
    proof = load_derivation(root, Target(id=detail["id"]))
    workspace = load_argument_workspace(root, Target(id=graph["id"]))
    assert not workspace.validate_references()
    repository = workspace.argument.repository
    assert workspace.derivations == {repository: [proof]}

    reader = open_repository(root)
    assert read_derivation(reader=reader, derivation=Target(id=detail["id"])) == proof
    shared = read_argument_workspace(reader=reader, argument=Target(id=graph["id"]))
    assert shared.argument == workspace.argument
    assert shared.derivations == workspace.derivations
    assert shared.validate_references() == workspace.validate_references()

    moves = {move["id"]: move for move in proof["moves"]}
    assert moves.keys() == {move["id"] for move in detail["moves"]}
    assert moves.keys() == LOSSES[name].keys()
    for edge in graph["reasonings"]:
        if edge["id"] == "result":
            continue
        move = moves[edge["id"]]
        assert move["inputs"] == [item["premise"]["unit"] for item in edge["premises"]]
        assert move["outputs"] == [edge["conclusion"]["unit"]]
        assert move["warrant"]["cites"] == edge["justification"]
        assert move["warrant"]["regime"] == edge["applies_when"]

    result = Target(repository, detail["id"], "result")
    upstream = derivation_routes(workspace.derivations).upstream([result])
    assert {Target(repository, detail["id"], step) for step in moves} <= upstream
    scoped = {item["id"] for item in detail["posits"] if "within" in item}
    assert set(moves["discharge"]["discharges"]) == scoped


@pytest.mark.parametrize(
    ("name", "step", "expected"),
    [
        pytest.param(name, step, losses, id=f"{name}-{step}")
        for name, steps in LOSSES.items()
        for step, losses in steps.items()
    ],
)
def test_failed_step(
    reconstruction: Callable[[str], Path], name: str, step: str, expected: list[str],
) -> None:
    """Compare every lost conclusion with the independent record for this step."""
    root = reconstruction(name)
    graph = yaml.safe_load((root / "argument.yml").read_text(encoding="utf-8"))
    detail = yaml.safe_load((root / "derivation.yml").read_text(encoding="utf-8"))
    workspace = load_argument_workspace(root, Target(id=graph["id"]))
    impacts = workspace.support_impact(Target(id=detail["id"], unit=step))
    lost = {impact.claim.unit for impact in impacts if impact.lost and impact.claim is not None}
    assert len(lost) == len(impacts)
    assert "result" in expected
    reviewed = set(expected)
    assert lost == reviewed, (
        f"{detail['id']}#{step}: missing {sorted(reviewed - lost)}, "
        f"unexpected {sorted(lost - reviewed)}"
    )
