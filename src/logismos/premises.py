"""Read the endpoint of a premise independently of its use in a reasoning."""

from collections.abc import Callable, Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict

import yaml

from anagraphe_read import Target

from .derivation_impact import Dependency


class PremiseUse(TypedDict):
    """Annotations specific to one reasoning, with a reference to the original unit."""

    premise: Dependency
    role: NotRequired[str]
    origin: NotRequired[Literal["stated", "supplied"]]
    case: NotRequired[list[str]]


Premise = Dependency | PremiseUse


RoleChoices = Mapping[str, frozenset[str]]
RolePolicy = RoleChoices | Callable[[str], RoleChoices]
GRAPH_SCHEMAS = {
    "logismos:argument-graph@4": "argument-graph.v4.schema.yml",
    "logismos:argument-graph@3": "argument-graph.v3.schema.yml",
    "logismos:argument-graph@1": "argument-graph.v1.schema.yml",
    "logismos:argument-graph@2": "argument-graph.v2.schema.yml",
}


def role_choices(schema: Mapping[str, Any]) -> RoleChoices:
    """Read the permissible roles by resolved unit kind from the graph contract."""
    role = schema["$defs"]["premise-role"]
    options = {option["const"] for option in role["oneOf"]}
    choices = role["x-unit-choices"]["by_kind"]
    if any(not isinstance(values, list) or not set(values) <= options for values in choices.values()):
        raise ValueError("Invalid unit choices in the premise role schema.")
    return {kind: frozenset(values) for kind, values in choices.items()}


@cache
def packaged_role_choices(contract: str = "logismos:argument-graph@1") -> RoleChoices:
    """Use the bundled schema when checking records outside a workspace."""
    package = Path(__file__).resolve().parent
    schemas = package / "schemas"
    if not schemas.is_dir():
        schemas = package.parents[1] / "schemas"
    return role_choices(yaml.safe_load((schemas / GRAPH_SCHEMAS[contract]).read_text()))


def premise_reference(value: Premise) -> Dependency:
    """Return the local label or qualified address, preserving its original spelling."""
    if isinstance(value, dict) and "premise" in value:
        return value["premise"]
    return value


def endpoint_target(graph: Target, reference: Dependency) -> Target:
    """Resolve a local label or an address relative to the graph repository."""
    if isinstance(reference, str):
        return Target(graph.repository, graph.id, reference)
    return Target.parse(reference).normalized(graph.repository)


def premise_targets(
    graph: Target, reasoning: str, premises: Sequence[Premise],
    kinds: Mapping[Target, str], choices: RoleChoices | None = None,
) -> tuple[Target, ...]:
    """Resolve premise identities and check roles wherever the unit kind is known.

    A shorthand label and an address naming the same unit count as one premise.
    Checks without a workspace use the packaged graph contract.
    """
    targets: list[Target] = []
    for value in premises:
        target = endpoint_target(graph, premise_reference(value))
        if target in targets:
            raise ValueError(f"{graph}#{reasoning}: duplicate premise {target}.")
        targets.append(target)
        if isinstance(value, dict) and "role" in value:
            kind = kinds.get(target)
            allowed = packaged_role_choices() if choices is None else choices
            if kind is not None and value["role"] not in allowed.get(kind, ()):
                raise ValueError(f"{graph}#{reasoning}: role {value['role']} is not admitted for {target} ({kind}).")
    return tuple(targets)
