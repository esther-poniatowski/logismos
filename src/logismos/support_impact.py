"""Trace the effect of a rejected claim or support in a brief argument."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import NotRequired, TypedDict

from anagraphe_read import Target

from .derivation_impact import DerivationRecord, Routes, derivation_routes


class SupportRecord(TypedDict, total=False):
    """Fields used by the report in a schema-valid support entry."""

    id: str
    premises: list[dict[str, str]]
    type: str
    evidence: str
    derivation: dict[str, str]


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


@dataclass(frozen=True)
class SupportLocation:
    """Locate a support by its unit target when named, or by its current position."""

    target: Target | None
    index: int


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
    premises: tuple[Target, ...]
    derivation: Target | None

    @property
    def inputs(self) -> tuple[Target, ...]:
        return self.premises if self.derivation is None else (*self.premises, self.derivation)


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
) -> tuple[ClaimImpact, ...]:
    """Report which recorded routes a rejected claim, support, or step affects.

    Parameters
    ----------
    arguments
        Schema-valid argument records grouped by their Anagraphe repository IDs.
        The caller selects the revisions of the records.
    failed
        The qualified target of a claim, support, or derivation step judged to fail.
    derivations
        Schema-valid derivations grouped by repository.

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
    if argument_targets.keys() & (routes.keys() | derivation_records):
        raise ValueError("Argument and derivation identifiers must have distinct addresses")
    failed_kind = argument_targets.get(failed)
    if failed_kind not in (ArgumentUnitKind.CLAIM, ArgumentUnitKind.SUPPORT) and failed not in steps:
        raise ValueError(f"Failed target does not identify a supplied claim, support, or step: {failed}")
    _validate_argument_references(
        claims, argument_targets, routes.keys() | derivation_records, consequences
    )
    for step, alternatives in routes.items():
        if step in steps:
            for inputs in alternatives:
                for target in inputs:
                    if argument_targets.get(target) is ArgumentUnitKind.SUPPORT:
                        raise ValueError(f"{step}: derivation input {target} names a support. Cite its claim.")
    for claim in claims:
        for support in claim.supports:
            if support.location.target is not None:
                routes[support.location.target] = (support.inputs,)
        if claim.target is not None:
            routes[claim.target] = tuple(
                (support.location.target,) if support.location.target else support.inputs
                for support in claim.supports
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
    derivation_targets: set[Target],
    consequences: set[Target],
) -> None:
    derivation_records = {target for target in derivation_targets if target.unit is None}

    def require_claim(target: Target, role: str) -> None:
        kind = argument_targets.get(target)
        if Target(target.repository, target.id) in derivation_records or (
            kind is not None and kind is not ArgumentUnitKind.CLAIM
        ):
            raise ValueError(f"{role} must cite a claim: {target}")

    for claim in claims:
        for source in claim.condition_sources:
            require_claim(source, "Condition source")
        for support in claim.supports:
            for premise in support.premises:
                require_claim(premise, "Premise")
            proof = support.derivation
            if proof is not None:
                record = Target(proof.repository, proof.id)
                if argument_targets.get(record) is ArgumentUnitKind.RECORD or (
                    proof in derivation_targets and proof not in consequences
                ):
                    raise ValueError(f"Derivation support must cite a consequence: {proof}")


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
                    premises = tuple(
                        Target.parse(premise).normalized(repository)
                        for premise in support.get("premises", [])
                    )
                    proof = support.get("derivation")
                    derivation = Target.parse(proof).normalized(repository) if proof else None
                    supports.append(_Support(SupportLocation(support_target, position), premises, derivation))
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
