"""Trace the effect of a rejected claim or support in a brief argument."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Literal, NotRequired, TypedDict

from anagraphe_read import Target

from .derivation_impact import DerivationRecord, Routes, derivation_routes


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
    statement: str
    conditions: NotRequired[str | list[ClaimCondition]]
    supports: NotRequired[list[SupportRecord]]


class ArgumentRecord(TypedDict):
    """Fields used by the report in a schema-valid argument record."""

    id: str
    claims: list[ClaimRecord]


def condition_references(claim: ClaimRecord) -> tuple[dict[str, str], ...]:
    """Return cited condition sources without treating them as support premises."""
    conditions = claim.get("conditions")
    if not isinstance(conditions, list):
        return ()
    return tuple(condition["reference"] for condition in conditions if "reference" in condition)


ReferenceRole = Literal["premise", "evidence", "result"]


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


@dataclass(frozen=True)
class ClaimImpact:
    """Support lost, still available, or unresolved for one affected claim."""

    record: Target
    claim: Target | None
    claim_index: int
    statement: str
    lost: tuple[SupportLocation, ...]
    available: tuple[SupportLocation, ...]
    unresolved: tuple[SupportLocation, ...]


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


class ArgumentUnitKind(Enum):
    """Kinds of target declared by an argument record."""

    RECORD = "argument"
    CLAIM = "claim"
    SUPPORT = "support"


class _State(Enum):
    AVAILABLE = "available"
    BLOCKED = "blocked"
    UNRESOLVED = "unresolved"


def report_support_impact(
    arguments: Mapping[str, Sequence[ArgumentRecord]],
    failed: Target,
    *,
    derivations: Mapping[str, Sequence[DerivationRecord]] | None = None,
    evidence: Mapping[str, Sequence[EvidenceRecord]] | None = None,
) -> tuple[ClaimImpact, ...]:
    """Report which recorded routes a rejected claim, support, or step affects.

    Parameters
    ----------
    arguments
        Schema-valid argument records grouped by their Anagraphe repository IDs.
        The caller selects the revisions of the records.
    failed
        The qualified target of a claim, support, observation, or derivation step judged to fail.
    derivations
        Schema-valid derivations grouped by repository.
    evidence
        Schema-valid reusable evidence records grouped by repository.

    Returns
    -------
    tuple of ClaimImpact
        Affected claims in input order. Each support takes all its premises
        jointly. A bare evidence citation makes a recorded route available.
        Missing claims and circular support without a grounded route stay
        unresolved. The report includes claims whose routes become unresolved
        after the failure. It evaluates dependencies and leaves the adequacy
        of the evidence to the evaluator.

    Raises
    ------
    ValueError
        If identifiers are ambiguous, a resolved reference names the wrong
        kind of unit, or the failed target names no supplied unit.
    """
    claims, argument_targets = _collect(arguments)
    routes, steps, consequences, derivation_records = derivation_routes(derivations or {})
    evidence_records, observations = _evidence_targets(evidence or {})
    record_targets = {target for target in argument_targets if target.unit is None}
    if record_targets & (derivation_records | evidence_records) or derivation_records & evidence_records:
        raise ValueError("Argument, derivation and evidence records must have distinct addresses")
    failed_kind = argument_targets.get(failed)
    if (failed_kind not in (ArgumentUnitKind.CLAIM, ArgumentUnitKind.SUPPORT)
            and failed not in steps and failed not in observations):
        raise ValueError(
            f"Failed target does not identify a supplied claim, support, observation, or step: {failed}"
        )
    _validate_argument_references(
        claims, argument_targets, derivation_records, set(routes), consequences,
        evidence_records, observations,
    )
    routes.update(dict.fromkeys(observations, ((),)))
    for step, alternatives in routes.items():
        if step in steps:
            for inputs in alternatives:
                for target in inputs:
                    if argument_targets.get(target) is ArgumentUnitKind.SUPPORT:
                        raise ValueError(f"{step}: derivation input {target} names a support. Cite its claim.")
    for claim in claims:
        for support in claim.supports:
            if support.location.target is not None:
                routes[support.location.target] = () if support.incomplete else (support.inputs,)
        if claim.target is not None:
            routes[claim.target] = tuple(
                (support.location.target,) if support.location.target else support.inputs
                for support in claim.supports if not support.incomplete or support.location.target
            )
    baseline = _settle(routes)
    states = _settle(routes, failed)
    impacts = []
    for claim in claims:
        support_states: dict[_State, list[SupportLocation]] = {state: [] for state in _State}
        newly_unresolved = False
        for support in claim.supports:
            state = _support_state(support, states)
            support_states[state].append(support.location)
            if state is _State.UNRESOLVED and _support_state(support, baseline) is _State.AVAILABLE:
                newly_unresolved = True
        if support_states[_State.BLOCKED] or newly_unresolved:
            impacts.append(ClaimImpact(
                claim.record, claim.target, claim.index, claim.statement,
                tuple(support_states[_State.BLOCKED]),
                tuple(support_states[_State.AVAILABLE]),
                tuple(support_states[_State.UNRESOLVED]),
            ))
    return tuple(impacts)


def _validate_argument_references(
    claims: Sequence[_Claim],
    argument_targets: Mapping[Target, ArgumentUnitKind],
    derivation_records: set[Target],
    derivation_units: set[Target],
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

    for claim in claims:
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
    arguments: Mapping[str, Sequence[ArgumentRecord]],
) -> tuple[list[_Claim], dict[Target, ArgumentUnitKind]]:
    claims = []
    units: dict[Target, ArgumentUnitKind] = {}
    for repository, records in arguments.items():
        for record in records:
            record_id = record["id"]
            address = Target.parse({"repository": repository, "id": record_id})
            _register(units, address, ArgumentUnitKind.RECORD)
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


def _support_state(support: _Support, states: Mapping[Target, _State]) -> _State:
    if support.location.target is not None:
        return states.get(support.location.target, _State.UNRESOLVED)
    if support.incomplete:
        return _State.UNRESOLVED
    return _route_state(support.inputs, states)


def _route_state(inputs: tuple[Target, ...], states: Mapping[Target, _State]) -> _State:
    premises = {states.get(target, _State.UNRESOLVED) for target in inputs}
    if _State.BLOCKED in premises:
        return _State.BLOCKED
    if _State.UNRESOLVED in premises:
        return _State.UNRESOLVED
    return _State.AVAILABLE


def _settle(routes: Routes, failed: Target | None = None) -> dict[Target, _State]:
    # Start unresolved so an ungrounded cycle cannot establish its own premises.
    states: dict[Target, _State] = {} if failed is None else {failed: _State.BLOCKED}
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
