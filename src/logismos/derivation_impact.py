"""Translate recorded derivation dependencies into support routes."""

from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import NamedTuple, NotRequired, TypedDict

from anagraphe_read import Target

from .proof_references import check_local_references


class ProofError(ValueError):
    """Identify the proof that failed without requiring callers to parse the diagnostic."""

    def __init__(self, address: Target, error: ValueError) -> None:
        super().__init__(str(error))
        self.address = address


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
    discharges: NotRequired[list[str]]


class Slot(TypedDict):
    """A symbol whose availability follows its introduction."""

    symbol: str
    introduced_by: str


class Posit(Identified):
    """An assumption available in its declared segment and its descendants."""

    within: NotRequired[str]


Consequence = TypedDict("Consequence", {"id": str, "from": str})


class DerivationRecord(Identified):
    """Fields used to follow derivation dependencies."""

    moves: NotRequired[list[Producer]]
    segments: NotRequired[list[Producer]]
    consequences: NotRequired[list[Consequence]]
    objects: NotRequired[list[Identified]]
    posits: NotRequired[list[Posit]]
    slots: NotRequired[list[Slot]]
    interpretations: NotRequired[list[Interpretation]]


Routes = dict[Target, tuple[tuple[Target, ...], ...]]


class DependencyGraph(NamedTuple):
    """Dependencies of reconstructed proofs, indexed by logical target.

    Each entry in routes lists alternative ways to establish its target. Each
    alternative requires all its members together. An empty list of alternatives
    means unresolved. A single empty alternative means a declared starting point.
    """

    routes: Routes
    steps: set[Target]
    consequences: set[Target]
    records: set[Target]

    def upstream(self, targets: Iterable[Target]) -> set[Target]:
        """Trace all recorded alternatives, including the starting targets.

        Return each reachable unit once, even in a cycle. External references
        with no supplied definition are leaves. This is a dependency inventory,
        so membership alone does not imply that a unit is indispensable.
        """
        pending = list(targets)
        seen: set[Target] = set()
        while pending:
            target = pending.pop()
            if target in seen:
                continue
            seen.add(target)
            for alternative in self.routes.get(target, ()):
                pending.extend(alternative)
        return seen


def derivation_routes(
    derivations: Mapping[str, Sequence[DerivationRecord]] | Mapping[None, Sequence[DerivationRecord]],
) -> DependencyGraph:
    """Build the dependency graph of reconstructed proofs grouped by repository.

    Use a None key for a local workspace with unqualified targets.

    Discharge closes a scoped assumption for subsequent uses while preserving
    the dependency of the discharge step on that assumption.
    A producer depends on its inputs and any interpretation named in its
    warrant. A segment also depends on its member moves and nested segments.
    An object follows from any recorded producer.
    A slot follows its introducing move or posit. A posit is available as an
    assumption in its scope. Objects with no producer and undeclared inputs
    stay unresolved.
    """
    graph, _ = _checked_routes(derivations)
    return graph


def _checked_routes(
    derivations: Mapping[str, Sequence[DerivationRecord]] | Mapping[None, Sequence[DerivationRecord]],
) -> tuple[DependencyGraph, dict[Target, str]]:
    """Return proof history and the scope that restricts each local target."""
    routes: Routes = {}
    local: dict[Target, str] = {}
    steps: set[Target] = set()
    consequences: set[Target] = set()
    records: set[Target] = set()
    for repository, supplied in derivations.items():
        for derivation in supplied:
            fields = {"id": derivation["id"]}
            if repository is not None:
                fields["repository"] = repository
            address = Target.parse(fields)
            if address in records:
                raise ValueError(f"Duplicate derivation identifier: {address}")
            records.add(address)
            try:
                _add_derivation(address, derivation, routes, steps, consequences, local)
            except ValueError as error:
                raise ProofError(address, error) from error
    if local:
        for consumer, alternatives in routes.items():
            for inputs in alternatives:
                for source in inputs:
                    if source in local and (source.repository, source.id) != (consumer.repository, consumer.id):
                        raise ValueError(f"{consumer}: {source} is used outside segment {local[source]}.")
    return DependencyGraph(routes, steps, consequences, records), local


def _add_derivation(
    address: Target,
    derivation: DerivationRecord,
    routes: Routes,
    steps: set[Target],
    consequences: set[Target],
    local: dict[Target, str],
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

    check_local_references(address, derivation)
    sources: dict[str, list[tuple[Target, ...]]] = {
        obj["id"]: [] for obj in derivation.get("objects", [])
    }
    segments = derivation.get("segments", [])
    interpretations = {entry["id"]: entry for entry in derivation.get("interpretations", [])}
    slots = {entry["symbol"]: entry["introduced_by"] for entry in derivation.get("slots", [])}
    children: dict[str, list[str]] = {}
    for segment in segments:
        if parent := segment.get("within"):
            children.setdefault(parent, []).append(segment["id"])
    for producer in (*derivation.get("moves", []), *segments):
        target = unit(producer["id"])
        inputs = [dependency(item) for item in producer["inputs"]]
        if warrant := producer.get("warrant", {}).get("applies_because"):
            if dependency(interpretations[warrant]["of"]) == target:
                raise ValueError(f"{target}: a move's warrant cannot depend on the move itself.")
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
    for slot in derivation.get("slots", []):
        put(unit(slot["symbol"]), ((unit(slot["introduced_by"]),),))
    for interpretation in derivation.get("interpretations", []):
        inputs = (interpretation["of"], *interpretation.get("grounds", []))
        put(unit(interpretation["id"]), (tuple(map(dependency, inputs)),))
    for consequence in derivation.get("consequences", []):
        target = unit(consequence["id"])
        put(target, ((unit(consequence["from"]),),))
        consequences.add(target)
    local.update(_check_posit_scopes(derivation, address, routes, dependency))


def _check_posit_scopes(
    derivation: DerivationRecord,
    address: Target,
    routes: Routes,
    dependency: Callable[[Dependency], Target],
) -> dict[Target, str]:
    """Track open assumptions separately from the history used for support impact."""
    scopes = {posit["id"]: posit["within"] for posit in derivation.get("posits", []) if "within" in posit}
    moves = derivation.get("moves", [])
    if not scopes and not any("discharges" in move for move in moves):
        return {}
    segments = {segment["id"]: segment for segment in derivation.get("segments", [])}

    def ancestry(segment: str) -> set[str]:
        parents = set()
        while segment in segments:
            if segment in parents:
                raise ValueError(f"{address}: segment nesting is cyclic at {segment}.")
            parents.add(segment)
            parent = segments[segment].get("within")
            if parent is None:
                break
            segment = parent
        return parents

    ancestors = {segment: ancestry(segment) for segment in segments}
    memberships: dict[str, set[str]] = defaultdict(set)
    for segment in segments.values():
        for move in segment.get("moves", []):
            memberships[move].add(segment["id"])

    def unit(name: str) -> Target:
        return Target(address.repository, address.id, name)

    closed: dict[Target, set[str]] = {}
    for move in moves:
        if "discharges" not in move:
            continue
        names = move["discharges"]
        if not names or len(set(names)) != len(names):
            raise ValueError(f"{address}#{move['id']}: discharges must name distinct assumptions.")
        step = unit(move["id"])
        closed[step] = set(names)
        for name in names:
            if name not in scopes:
                raise ValueError(f"{step}: {name} must be a scoped assumption to discharge it.")
            if unit(name) not in routes[step][0]:
                raise ValueError(f"{step}: discharged assumption {name} must be a premise.")

    # A segment summarizes its members. Only the actual producer determines
    # the open assumptions of an output also produced by a member.
    summaries = {
        (unit(segment), unit(output))
        for move in moves for segment in memberships[move["id"]]
        for output in move["outputs"]
    }
    consumers: dict[Target, set[Target]] = defaultdict(set)
    for target, alternatives in routes.items():
        if (target.repository, target.id) != (address.repository, address.id):
            continue
        if target.unit in segments:
            # Membership records proof history. A parent does not cite a
            # child's local assumptions merely by enclosing that child.
            alternatives = (tuple(map(dependency, segments[target.unit]["inputs"])),)
        for inputs in alternatives:
            for source in inputs:
                if (source, target) not in summaries:
                    consumers[source].add(target)

    # Each assumption travels at most once along each edge, even in cycles.
    opened: dict[Target, set[str]] = defaultdict(set)
    pending = deque((unit(name), name) for name in scopes)
    while pending:
        source, name = pending.popleft()
        for target in consumers[source]:
            if name in opened[target]:
                continue
            opened[target].add(name)
            if name not in closed.get(target, ()):
                pending.append((target, name))

    for producer in (*moves, *segments.values(), *derivation.get("consequences", [])):
        ident = producer["id"]
        enclosing = {ident} if ident in segments else memberships[ident]
        innermost = enclosing - {
            parent for child in enclosing for parent in ancestors[child] if parent != child
        }
        for name in sorted(opened[unit(ident)]):
            scope = scopes[name]
            if not innermost or any(scope not in ancestors[segment] for segment in innermost):
                raise ValueError(f"{address}#{ident}: posit {name} is used outside segment {scope}.")
    local = {unit(name): scope for name, scope in scopes.items()}
    for target, names in opened.items():
        remaining = names - closed.get(target, set())
        if remaining:
            local[target] = scopes[min(remaining)]
    return local
