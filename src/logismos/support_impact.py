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


class ClaimRecord(TypedDict):
    """Fields used by the report in a schema-valid claim entry."""

    id: NotRequired[str]
    statement: str
    supports: NotRequired[list[SupportRecord]]


class ArgumentRecord(TypedDict):
    """Fields used by the report in a schema-valid argument record."""

    id: str
    claims: list[ClaimRecord]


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
    supports: tuple[_Support, ...]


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
    """Report which recorded routes a rejected claim or support blocks.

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
        unresolved. The report evaluates dependencies and leaves the adequacy
        of the evidence to the evaluator.

    Raises
    ------
    ValueError
        If identifiers are ambiguous or the failed target names no supplied unit.
    """
    claims, units = _collect(arguments)
    routes, steps, consequences = derivation_routes(derivations or {})
    if units & routes.keys():
        raise ValueError("Argument and derivation units must have distinct addresses")
    if failed not in units and failed not in steps:
        raise ValueError(f"Failed target does not identify a supplied claim, support, or step: {failed}")
    for claim in claims:
        for support in claim.supports:
            if support.derivation in routes and support.derivation not in consequences:
                raise ValueError(f"Derivation support must cite a consequence: {support.derivation}")
        if claim.target is not None:
            routes[claim.target] = tuple(
                (failed,) if support.location.target == failed else support.inputs
                for support in claim.supports
            )
    states = _settle(routes, failed)
    impacts = []
    for claim in claims:
        support_states = {state: [] for state in _State}
        for support in claim.supports:
            state = _support_state(support, states, failed)
            support_states[state].append(support.location)
        if support_states[_State.BLOCKED]:
            impacts.append(ClaimImpact(
                claim.record, claim.target, claim.index, claim.statement,
                tuple(support_states[_State.BLOCKED]),
                tuple(support_states[_State.AVAILABLE]),
                tuple(support_states[_State.UNRESOLVED]),
            ))
    return tuple(impacts)


def _collect(
    arguments: Mapping[str, Sequence[ArgumentRecord]],
) -> tuple[list[_Claim], set[Target]]:
    claims = []
    units: set[Target] = set()
    for repository, records in arguments.items():
        for record in records:
            record_id = record["id"]
            address = Target.parse({"repository": repository, "id": record_id})
            _register(units, address)
            for index, claim in enumerate(record["claims"]):
                target = _unit(address, claim.get("id"), units)
                supports = []
                for position, support in enumerate(claim.get("supports", [])):
                    support_target = _unit(address, support.get("id"), units)
                    premises = tuple(
                        Target.parse(premise).normalized(repository)
                        for premise in support.get("premises", [])
                    )
                    proof = support.get("derivation")
                    derivation = Target.parse(proof).normalized(repository) if proof else None
                    supports.append(_Support(SupportLocation(support_target, position), premises, derivation))
                claims.append(_Claim(address, target, index, claim["statement"], tuple(supports)))
    return claims, {target for target in units if target.unit is not None}


def _register(units: set[Target], target: Target) -> None:
    if target in units:
        raise ValueError(f"Duplicate argument or unit identifier: {target}")
    units.add(target)


def _unit(address: Target, label: str | None, units: set[Target]) -> Target | None:
    if label is None:
        return None
    target = Target.parse({**address.as_mapping(), "unit": label})
    _register(units, target)
    return target


def _support_state(support: _Support, states: Mapping[Target, _State], failed: Target) -> _State:
    inputs = (failed,) if support.location.target == failed else support.inputs
    return _route_state(inputs, states)


def _route_state(inputs: tuple[Target, ...], states: Mapping[Target, _State]) -> _State:
    premises = {states.get(target, _State.UNRESOLVED) for target in inputs}
    if _State.BLOCKED in premises:
        return _State.BLOCKED
    if _State.UNRESOLVED in premises:
        return _State.UNRESOLVED
    return _State.AVAILABLE


def _settle(routes: Routes, failed: Target) -> dict[Target, _State]:
    # Start unresolved so an ungrounded cycle cannot establish its own premises.
    states = {failed: _State.BLOCKED}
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
