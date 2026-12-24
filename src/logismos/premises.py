"""Read the endpoint of a premise independently of its use in a reasoning."""

from collections.abc import Mapping, Sequence
from typing import Literal, NotRequired, TypedDict

from anagraphe_read import Target

from .derivation_impact import Dependency


class PremiseUse(TypedDict):
    """Annotations specific to one reasoning, with a reference to the original unit."""

    premise: Dependency
    role: NotRequired[Literal["definition", "assumption"]]
    origin: NotRequired[Literal["stated", "supplied"]]


Premise = Dependency | PremiseUse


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
    kinds: Mapping[Target, str],
) -> tuple[Target, ...]:
    """Resolve premise identities and check roles wherever the unit kind is known.

    A shorthand label and an address naming the same unit count as one premise.
    A proof posit already declares an assumption. Its use cannot redefine it.
    """
    targets: list[Target] = []
    for value in premises:
        target = endpoint_target(graph, premise_reference(value))
        if target in targets:
            raise ValueError(f"{graph}#{reasoning}: duplicate premise {target}.")
        targets.append(target)
        if isinstance(value, dict) and "role" in value:
            kind = kinds.get(target)
            if kind is not None and kind != "proposition" and not (
                kind == "posit" and value["role"] == "assumption"
            ):
                raise ValueError(f"{graph}#{reasoning}: {target} is a {kind}, not a proposition.")
    return tuple(targets)
