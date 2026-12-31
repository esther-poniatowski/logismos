"""Trace failures through brief arguments and argument graphs."""

from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Literal, NotRequired, TypedDict

from anagraphe_read import Target

from .cases import validate_cases
from .derivation_impact import DependencyGraph, DerivationRecord, Routes, _checked_routes
from .premises import Premise, RoleChoices, RolePolicy, endpoint_target, packaged_role_choices, premise_targets


class SupportInput(TypedDict, total=False):
    """One citation or typed dependency in an argument route."""

    citation: dict[str, str | None]
    premise: dict[str, str]
    evidence: dict[str, str]
    result: dict[str, str]


class Observation(TypedDict):
    id: str
    citation: dict[str, str]


class EvidenceRecord(TypedDict):
    """A record of observations that several routes can cite."""

    id: str
    observations: list[Observation]


class SupportRecord(TypedDict, total=False):
    """Fields used by the report in a schema-valid support entry."""

    id: str
    premises: list[dict[str, str]]
    type: str
    evidence: str
    derivation: dict[str, str]
    inputs: list[SupportInput]
    applies_when: str


class ClaimCondition(TypedDict):
    """A condition and its optional reference to the claim that states it."""

    statement: str
    reference: NotRequired[dict[str, str]]


class ClaimRecord(TypedDict):
    """Fields used by the report in a schema-valid claim entry."""

    id: NotRequired[str]
    kind: NotRequired[str]
    statement: str
    conditions: NotRequired[str | list[ClaimCondition]]
    supports: NotRequired[list[SupportRecord]]


class Reasoning(TypedDict):
    """A graph-local reasoning with local labels or qualified endpoints."""

    id: str
    relation: Literal["supports", "tests", "refutes"]
    premises: list[Premise]
    presentation: NotRequired[Literal["formal", "prose", "asserted"]]
    conclusion: str | dict[str, str]
    applies_when: NotRequired[str]
    use: NotRequired[Literal["apply", "combine"]]
    result_case: NotRequired[list[str]]


class ArgumentRecord(TypedDict):
    """Fields used by the report in a schema-valid argument record."""

    _schema: NotRequired[str]
    id: str
    claims: list[ClaimRecord]
    claim_set: NotRequired[dict[str, str]]
    reasonings: NotRequired[list[Reasoning]]


def condition_references(claim: ClaimRecord) -> tuple[dict[str, str], ...]:
    """Return cited condition sources without treating them as support premises."""
    conditions = claim.get("conditions")
    if not isinstance(conditions, list):
        return ()
    return tuple(condition["reference"] for condition in conditions if "reference" in condition)


ReferenceRole = Literal["premise", "evidence", "result", "endpoint"]


def support_references(support: SupportRecord) -> Iterator[tuple[ReferenceRole, dict[str, str]]]:
    """Read the typed dependencies of a support."""
    for premise in support.get("premises", []):
        yield "premise", premise
    if "derivation" in support:
        yield "result", support["derivation"]
    for item in support.get("inputs", []):
        if "premise" in item:
            yield "premise", item["premise"]
        if "evidence" in item:
            yield "evidence", item["evidence"]
        if "result" in item:
            yield "result", item["result"]


@dataclass(frozen=True)
class SupportLocation:
    """Locate a support by its unit target when named, or by its current position."""

    target: Target | None
    index: int
    applies_when: str | None = None
    relation: str = "supports"


@dataclass(frozen=True)
class ClaimImpact:
    """Support lost, still available, or unresolved for one claim."""

    record: Target
    claim: Target | None
    claim_index: int
    statement: str
    lost: tuple[SupportLocation, ...]
    available: tuple[SupportLocation, ...]
    unresolved: tuple[SupportLocation, ...]
    affected: bool = True


@dataclass(frozen=True)
class _Support:
    location: SupportLocation
    references: tuple[tuple[ReferenceRole, Target], ...]
    incomplete: bool

    @property
    def inputs(self) -> tuple[Target, ...]:
        return tuple(target for _, target in self.references)


@dataclass(frozen=True)
class _Claim:
    record: Target
    target: Target | None
    index: int
    statement: str
    condition_sources: tuple[Target, ...]
    supports: tuple[_Support, ...]
    given: bool = False


class ArgumentUnitKind(Enum):
    """Kinds of target declared by an argument record."""

    RECORD = "argument"
    CLAIM = "claim"
    SUPPORT = "support"
    REASONING = "reasoning"


class _State(Enum):
    AVAILABLE = "available"
    BLOCKED = "blocked"
    UNRESOLVED = "unresolved"


# A graph's reasoning about a cited unit must not replace its source record
# or another argument's reasoning about the same unit.
_Node = Target | tuple[Target, Target]
_Routes = dict[_Node, tuple[tuple[_Node, ...], ...]]


def report_support_impact(
    arguments: Mapping[str, Sequence[ArgumentRecord]],
    failed: Target,
    *,
    derivations: Mapping[str, Sequence[DerivationRecord]] | None = None,
    evidence: Mapping[str, Sequence[EvidenceRecord]] | None = None,
    roles: RolePolicy | None = None,
    include_unchanged: bool = False,
) -> tuple[ClaimImpact, ...]:
    """Report which recorded routes a rejected claim, reasoning, support, assumption, or step affects.

    Parameters
    ----------
    arguments
        Schema-valid argument records grouped by their Anagraphe repository IDs.
        The caller selects the revisions of the records.
    failed
        The qualified target of a claim, support, reasoning, observation, proof assumption, or step judged to fail.
    derivations
        Schema-valid derivations grouped by repository.
    evidence
        Schema-valid reusable evidence records grouped by repository.

    roles
        Permitted roles by unit kind, or a reader selecting them by graph contract.
    include_unchanged
        Include claims with recorded supports even when no support was lost or
        became unresolved. These rows have affected=False.

    Returns
    -------
    tuple of ClaimImpact
        Selected claims in input order. Each support takes all its premises
        jointly. Tests and refutations are tracked separately from positive support.
        A bare evidence citation makes a recorded route available.
        A graph claim used only as a premise is a recorded input. Missing
        claims and circular support without a grounded route stay
        unresolved. The report includes claims whose routes become unresolved
        after the failure. It evaluates dependencies and leaves the adequacy
        of the evidence to the evaluator.

    Raises
    ------
    ValueError
        If identifiers are ambiguous, a resolved reference names the wrong
        kind of unit, or the failed target names no supplied unit.
    """
    claims, dependencies, _ = validated_dependencies(
        arguments, derivations or {}, evidence or {}, roles, failed=failed,
    )
    baseline = _settle(dependencies)
    states = _settle(dependencies, failed)
    impacts = []
    for claim in claims:
        support_states: dict[_State, list[SupportLocation]] = {state: [] for state in _State}
        newly_unresolved = False
        for support in claim.supports:
            state = _support_state(support, states)
            support_states[state].append(support.location)
            if state is _State.UNRESOLVED and _support_state(support, baseline) is _State.AVAILABLE:
                newly_unresolved = True
        affected = bool(support_states[_State.BLOCKED]) or newly_unresolved
        if affected or (include_unchanged and claim.supports):
            impacts.append(ClaimImpact(
                claim.record, claim.target, claim.index, claim.statement,
                tuple(support_states[_State.BLOCKED]),
                tuple(support_states[_State.AVAILABLE]),
                tuple(support_states[_State.UNRESOLVED]),
                affected=affected,
            ))
    return tuple(impacts)


def validated_dependencies(
    arguments: Mapping[str, Sequence[ArgumentRecord]],
    derivations: Mapping[str, Sequence[DerivationRecord]],
    evidence: Mapping[str, Sequence[EvidenceRecord]],
    roles: RolePolicy | None,
    *,
    failed: Target | None = None,
) -> tuple[list[_Claim], _Routes, tuple[Target, ...]]:
    """Check internal references and return targets that require another reader."""
    posits = {
        Target(repository, proof["id"], posit["id"])
        for repository, records in (derivations).items()
        for proof in records
        for posit in proof.get("posits", [])
    }
    claims, argument_targets = _collect(arguments, posits=posits, roles=roles)
    graph, local = _checked_routes(derivations)
    routes, steps, consequences, derivation_records = graph
    evidence_records, observations = _evidence_targets(evidence)
    record_targets = {target for target in argument_targets if target.unit is None}
    if record_targets & (derivation_records | evidence_records) or derivation_records & evidence_records:
        raise ValueError("Argument, derivation and evidence records must have distinct addresses")
    if failed is not None and (
        argument_targets.get(failed) not in (
            ArgumentUnitKind.CLAIM, ArgumentUnitKind.SUPPORT, ArgumentUnitKind.REASONING,
        )
        and failed not in steps and failed not in observations and failed not in posits
    ):
        raise ValueError(
            f"Failed target does not identify a supplied claim, support, reasoning, observation, assumption, or step: {failed}"
        )
    _validate_argument_references(
        claims, argument_targets, derivation_records, set(routes), steps, consequences,
        evidence_records, observations,
    )
    if local:
        _check_graph_scopes(claims, graph, local)
    routes.update(dict.fromkeys(observations, ((),)))
    for step in steps:
        for inputs in routes[step]:
            for target in inputs:
                kind = argument_targets.get(target)
                if kind in (ArgumentUnitKind.SUPPORT, ArgumentUnitKind.REASONING):
                    raise ValueError(f"{step}: derivation input {target} names a {kind.value}. Cite its claim.")
    supplied = record_targets | derivation_records | evidence_records
    external = dict.fromkeys(
        target
        for claim in claims
        for target in (
            claim.target, *claim.condition_sources,
            *(t for support in claim.supports for _, t in support.references),
        )
        if target is not None and Target(target.repository, target.id) not in supplied
    )
    return claims, _argument_routes(claims, routes, steps), tuple(external)


def _check_graph_scopes(
    claims: Sequence[_Claim], graph: DependencyGraph, local: Mapping[Target, str],
) -> None:
    """Allow a local endpoint only in the reasoning that records its own proof step."""
    for claim in claims:
        for support in claim.supports:
            endpoints = (*support.inputs, claim.target)
            restricted = next((target for target in endpoints if target in local), None)
            if restricted is None:
                continue
            label = support.location.target
            step = Target(restricted.repository, restricted.id, label.unit) if label else None
            if (claim.target is not None and step in graph.steps
                    and (step,) in graph.routes.get(claim.target, ())
                    and set(support.inputs) <= set(graph.routes[step][0])):
                continue
            raise ValueError(f"{label}: {restricted} is used outside segment {local[restricted]}.")


def _argument_routes(claims: Sequence[_Claim], proof: Routes, steps: set[Target]) -> _Routes:
    """Keep distinct arguments about a shared result local to their own graphs."""
    routes: _Routes = dict(proof)
    scoped = {
        (claim.record, claim.target) for claim in claims
        if claim.target is not None
        and Target(claim.target.repository, claim.target.id) != claim.record
        and any(s.location.relation == "supports" for s in claim.supports)
    }

    def node(record: Target, target: Target) -> _Node:
        return (record, target) if (record, target) in scoped else target

    for claim in claims:
        for support in claim.supports:
            location = support.location
            if location.target is None:
                continue
            inputs = tuple(node(claim.record, t) for t in support.inputs)
            if claim.target in proof and location.relation == "supports":
                inputs += _proof_dependencies(claim.target, support, proof, steps)
            routes[location.target] = () if support.incomplete else (inputs,)
        if claim.target is None:
            continue
        conclusion = node(claim.record, claim.target)
        if claim.given:
            routes[conclusion] = ((),)
        elif Target(claim.target.repository, claim.target.id) == claim.record or conclusion in scoped:
            routes[conclusion] = tuple(
                (support.location.target,) if support.location.target else support.inputs
                for support in claim.supports
                if support.location.relation == "supports"
                and (not support.incomplete or support.location.target)
            )
    return routes


def _proof_dependencies(
    output: Target, support: _Support, routes: Routes, steps: set[Target],
) -> tuple[Target, ...]:
    """Keep the proof's warrant and producer dependencies on a reused output."""
    producers = [route[0] for route in routes[output] if len(route) == 1 and route[0] in steps]
    # Match the declared inputs as well as the output. A step may also require
    # a warrant or the moves of a segment, which are absent from the graph.
    matching = [step for step in producers if set(support.inputs) <= set(routes[step][0])]
    return (matching[0],) if len(matching) == 1 else (output,)


def _validate_argument_references(
    claims: Sequence[_Claim],
    argument_targets: Mapping[Target, ArgumentUnitKind],
    derivation_records: set[Target],
    derivation_units: set[Target],
    steps: set[Target],
    consequences: set[Target],
    evidence_records: set[Target],
    observations: set[Target],
) -> None:
    def require_claim(target: Target, role: str) -> None:
        kind = argument_targets.get(target)
        if Target(target.repository, target.id) in derivation_records | evidence_records or (
            kind is not None and kind is not ArgumentUnitKind.CLAIM
        ):
            raise ValueError(f"{role} must cite a claim: {target}")

    def check_endpoint(target: Target) -> None:
        record = Target(target.repository, target.id)
        if record in argument_targets:
            require_claim(target, "Graph endpoint")
            if target not in argument_targets:
                raise ValueError(f"Unknown claim: {target}")
        elif record in evidence_records and target not in observations:
            raise ValueError(f"Graph endpoint must cite an observation: {target}")
        elif record in derivation_records and (target not in derivation_units or target in steps):
            raise ValueError(f"Graph endpoint must cite a proof object or result: {target}")

    for claim in claims:
        if claim.target is not None and claim.record != Target(claim.target.repository, claim.target.id):
            check_endpoint(claim.target)
        for source in claim.condition_sources:
            require_claim(source, "Condition source")
        for support in claim.supports:
            for role, target in support.references:
                record = Target(target.repository, target.id)
                if role == "premise":
                    require_claim(target, "Premise")
                elif role == "evidence":
                    if record in argument_targets or record in derivation_records or (
                        record in evidence_records and target not in observations
                    ):
                        raise ValueError(f"Evidence input must cite an observation: {target}")
                elif role == "endpoint":
                    check_endpoint(target)
                elif record in argument_targets or record in evidence_records or (
                    (target in derivation_units or target in derivation_records)
                    and target not in consequences
                ):
                    raise ValueError(f"Derivation support must cite a consequence: {target}")


def _evidence_targets(
    evidence: Mapping[str, Sequence[EvidenceRecord]],
) -> tuple[set[Target], set[Target]]:
    records: set[Target] = set()
    observations: set[Target] = set()
    for repository, supplied in evidence.items():
        for record in supplied:
            address = Target.parse({"repository": repository, "id": record["id"]})
            if address in records:
                raise ValueError(f"Duplicate evidence identifier: {address}")
            records.add(address)
            for observation in record["observations"]:
                target = Target.parse({**address.as_mapping(), "unit": observation["id"]})
                if target in observations:
                    raise ValueError(f"Duplicate observation identifier: {target}")
                observations.add(target)
    return records, observations


def _collect(
    arguments: Mapping[str, Sequence[ArgumentRecord]], *, posits: set[Target] | None = None,
    roles: RolePolicy | None = None,
) -> tuple[list[_Claim], dict[Target, ArgumentUnitKind]]:
    kinds = {target: "posit" for target in posits or ()}
    kinds.update({
        Target(repository, record["id"], claim["id"]): claim["kind"]
        for repository, records in arguments.items()
        for record in records
        for claim in record["claims"]
        if "id" in claim and "kind" in claim
    })
    claims = []
    units: dict[Target, ArgumentUnitKind] = {}
    for repository, records in arguments.items():
        for record in records:
            record_id = record["id"]
            address = Target.parse({"repository": repository, "id": record_id})
            _register(units, address, ArgumentUnitKind.RECORD)
            if "reasonings" in record:
                contract = record.get("_schema", "logismos:argument-graph@1")
                choices = packaged_role_choices if roles is None else roles
                allowed = choices(contract) if callable(choices) else choices
                claims.extend(_graph_conclusions(address, record, units, kinds, allowed))
                continue
            for index, claim in enumerate(record["claims"]):
                target = _unit(address, claim.get("id"), units, ArgumentUnitKind.CLAIM)
                sources = tuple(
                    Target.parse(reference).normalized(repository)
                    for reference in condition_references(claim)
                )
                supports = []
                for position, support in enumerate(claim.get("supports", [])):
                    support_target = _unit(address, support.get("id"), units, ArgumentUnitKind.SUPPORT)
                    references = tuple(
                        (role, Target.parse(value).normalized(repository))
                        for role, value in support_references(support)
                    )
                    location = SupportLocation(support_target, position, support.get("applies_when"))
                    supports.append(_Support(location, references, support.get("inputs") == []))
                claims.append(
                    _Claim(address, target, index, claim["statement"], sources, tuple(supports))
                )
    return claims, units


def _graph_conclusions(
    address: Target, record: ArgumentRecord, units: dict[Target, ArgumentUnitKind],
    kinds: Mapping[Target, str], roles: RoleChoices | None,
) -> list[_Claim]:
    """Group independent reasonings by conclusion, retaining each joint premise list."""
    validate_cases(record, repository=address.repository)
    statements = {}
    for claim in record["claims"]:
        target = _unit(address, claim["id"], units, ArgumentUnitKind.CLAIM)
        statements[target] = claim["statement"]

    def endpoint(target: Target) -> Target:
        if target.id == address.id and target.repository == address.repository and target not in statements:
            raise ValueError(f"Unknown local claim: {target}")
        return target

    by_conclusion: dict[Target, list[_Support]] = defaultdict(list)
    for position, reasoning in enumerate(record["reasonings"]):
        target = _unit(address, reasoning["id"], units, ArgumentUnitKind.REASONING)
        location = SupportLocation(
            target, position, reasoning.get("applies_when"), reasoning["relation"],
        )
        targets = premise_targets(address, reasoning["id"], reasoning["premises"], kinds, roles)
        premises = tuple(("endpoint", endpoint(premise)) for premise in targets)
        conclusion = endpoint(endpoint_target(address, reasoning["conclusion"]))
        by_conclusion[conclusion].append(_Support(location, premises, False))
    inputs = {
        target for supports in by_conclusion.values()
        for support in supports for target in support.inputs
    }
    for target in by_conclusion:
        if target not in statements:
            prefix = "" if target.repository == address.repository else f"{target.repository}/"
            statements[target] = f"{prefix}{target.id}#{target.unit}"
    return [
        _Claim(address, target, index, statement, (), tuple(by_conclusion.get(target, ())),
               given=target in inputs and target not in by_conclusion)
        for index, (target, statement) in enumerate(statements.items())
    ]


def _register(units: dict[Target, ArgumentUnitKind], target: Target, kind: ArgumentUnitKind) -> None:
    if target in units:
        raise ValueError(f"Duplicate argument or unit identifier: {target}")
    units[target] = kind


def _unit(
    address: Target, label: str | None, units: dict[Target, ArgumentUnitKind], kind: ArgumentUnitKind
) -> Target | None:
    if label is None:
        return None
    target = Target.parse({**address.as_mapping(), "unit": label})
    _register(units, target, kind)
    return target


def _support_state(support: _Support, states: Mapping[_Node, _State]) -> _State:
    if support.location.target is not None:
        return states.get(support.location.target, _State.UNRESOLVED)
    if support.incomplete:
        return _State.UNRESOLVED
    return _route_state(support.inputs, states)


def _route_state(inputs: tuple[_Node, ...], states: Mapping[_Node, _State]) -> _State:
    premises = {states.get(target, _State.UNRESOLVED) for target in inputs}
    if _State.BLOCKED in premises:
        return _State.BLOCKED
    if _State.UNRESOLVED in premises:
        return _State.UNRESOLVED
    return _State.AVAILABLE


def _settle(routes: _Routes, failed: Target | None = None) -> dict[_Node, _State]:
    # Start unresolved so an ungrounded cycle cannot establish its own premises.
    states: dict[_Node, _State] = {} if failed is None else {failed: _State.BLOCKED}
    while True:
        settled = {}
        for target, alternatives in routes.items():
            if target in states:
                continue
            outcomes = {_route_state(inputs, states) for inputs in alternatives}
            if _State.AVAILABLE in outcomes:
                settled[target] = _State.AVAILABLE
            elif outcomes == {_State.BLOCKED}:
                settled[target] = _State.BLOCKED
        if not settled:
            return states
        states.update(settled)
