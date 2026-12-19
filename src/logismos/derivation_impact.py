"""Translate recorded derivation dependencies into support routes."""

from collections.abc import Mapping, Sequence
from typing import NotRequired, TypedDict

from anagraphe_read import Target


class Identified(TypedDict):
    """A unit addressable by its identifier."""

    id: str


Dependency = str | dict[str, str]


class Warrant(TypedDict, total=False):
    """The recorded conditions that license a move."""

    applies_because: str | None


class Interpretation(Identified):
    """The unit interpreted and the grounds the interpretation uses."""

    of: Dependency
    grounds: NotRequired[list[Dependency]]


class Producer(Identified):
    """A move or segment that takes inputs and yields objects."""

    inputs: list[Dependency]
    outputs: list[str]
    moves: NotRequired[list[str]]
    within: NotRequired[str]
    warrant: NotRequired[Warrant]


Consequence = TypedDict("Consequence", {"id": str, "from": str})


class DerivationRecord(Identified):
    """Fields used to follow derivation dependencies."""

    moves: NotRequired[list[Producer]]
    segments: NotRequired[list[Producer]]
    consequences: NotRequired[list[Consequence]]
    objects: NotRequired[list[Identified]]
    posits: NotRequired[list[Identified]]
    interpretations: NotRequired[list[Interpretation]]


Routes = dict[Target, tuple[tuple[Target, ...], ...]]


def derivation_routes(
    derivations: Mapping[str, Sequence[DerivationRecord]],
) -> tuple[Routes, set[Target], set[Target], set[Target]]:
    """Return producer, object and consequence routes and the typed target sets.

    A producer depends on its inputs and any interpretation named in its
    warrant. A segment also depends on its member moves and nested segments.
    An object follows from any recorded producer.
    A declared posit is available as an assumption. Objects with no producer
    and undeclared inputs stay unresolved.
    """
    routes: Routes = {}
    steps: set[Target] = set()
    consequences: set[Target] = set()
    records: set[Target] = set()
    for repository, supplied in derivations.items():
        for derivation in supplied:
            address = Target.parse({"repository": repository, "id": derivation["id"]})
            if address in records:
                raise ValueError(f"Duplicate derivation identifier: {address}")
            records.add(address)
            _add_derivation(address, derivation, routes, steps, consequences)
    return routes, steps, consequences, records


def _add_derivation(
    address: Target,
    derivation: DerivationRecord,
    routes: Routes,
    steps: set[Target],
    consequences: set[Target],
) -> None:
    def unit(name: str) -> Target:
        return Target(address.repository, address.id, name)

    def dependency(item: Dependency) -> Target:
        if isinstance(item, str):
            return unit(item)
        return Target.parse(item).normalized(address.repository)

    def put(target: Target, alternatives: tuple[tuple[Target, ...], ...]) -> None:
        if target in routes:
            raise ValueError(f"Duplicate derivation unit: {target}")
        routes[target] = alternatives

    sources: dict[str, list[tuple[Target, ...]]] = {
        obj["id"]: [] for obj in derivation.get("objects", [])
    }
    segments = derivation.get("segments", [])
    children: dict[str, list[str]] = {}
    for segment in segments:
        if parent := segment.get("within"):
            children.setdefault(parent, []).append(segment["id"])
    for producer in (*derivation.get("moves", []), *segments):
        target = unit(producer["id"])
        inputs = [dependency(item) for item in producer["inputs"]]
        if warrant := producer.get("warrant", {}).get("applies_because"):
            inputs.append(unit(warrant))
        inputs.extend(unit(name) for name in producer.get("moves", []))
        inputs.extend(unit(name) for name in children.get(producer["id"], []))
        put(target, (tuple(inputs),))
        steps.add(target)
        for name in producer["outputs"]:
            if name in sources:
                sources[name].append((target,))
    for obj in derivation.get("objects", []):
        put(unit(obj["id"]), tuple(sources[obj["id"]]))
    for posit in derivation.get("posits", []):
        put(unit(posit["id"]), ((),))
    for interpretation in derivation.get("interpretations", []):
        inputs = (interpretation["of"], *interpretation.get("grounds", []))
        put(unit(interpretation["id"]), (tuple(map(dependency, inputs)),))
    for consequence in derivation.get("consequences", []):
        target = unit(consequence["id"])
        put(target, ((unit(consequence["from"]),),))
        consequences.add(target)
