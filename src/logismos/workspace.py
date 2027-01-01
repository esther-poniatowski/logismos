"""Read the selected argument and its dependencies from an Anagraphe workspace."""

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any, cast

import yaml
from anagraphe_read import ADDRESSING_ID, Outcome, Repository, Target, addressing_schema, open_repository
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from .derivation_impact import DerivationRecord, ProofError, derivation_routes
from .premises import GRAPH_SCHEMAS, RoleChoices, RolePolicy, premise_reference, role_choices
from .proof_references import check_local_references
from .reconstruction import DERIVATION, DETAIL, GRAPH, reconstruct_derivation
from .split import CLAIMS, CASES, SPLIT_GRAPHS, Record, assemble
from .support_impact import (
    ArgumentRecord, ArgumentUnitKind, ClaimImpact, EvidenceRecord, _collect,
    condition_references, report_support_impact, support_references, validated_dependencies,
)


_ARGUMENT = "logismos:argument@1"
_EVIDENCE = "logismos:evidence@1"
_ARGUMENTS = (_ARGUMENT, *GRAPH_SCHEMAS)
_CONTRACTS = (*_ARGUMENTS, DERIVATION, DETAIL, _EVIDENCE, CLAIMS, CASES)
_OBSERVATION_SCHEMA = "https://github.com/esther-poniatowski/logismos/schemas/observation.v1.schema.yml"


@dataclass(frozen=True)
class ArgumentWorkspace:
    """The selected argument and its dependencies in selected repository states."""

    argument: Target
    arguments: Mapping[str, Sequence[ArgumentRecord]]
    derivations: Mapping[str, Sequence[DerivationRecord]]
    evidence: Mapping[str, Sequence[EvidenceRecord]] = field(default_factory=dict)
    roles: RolePolicy | None = None

    def validate_references(self) -> tuple[Target, ...]:
        """Check internal references and return targets for the consuming repository to resolve."""
        _, _, external = validated_dependencies(self.arguments, self.derivations, self.evidence, self.roles)
        return external

    def support_impact(
        self, failed: Target, *, include_unchanged: bool = False,
    ) -> tuple[ClaimImpact, ...]:
        """Trace a failure in the selected argument, optionally including unchanged supports."""
        repository = self.argument.repository
        assert repository is not None
        target = failed.normalized(repository)
        for record in self.arguments[repository]:
            if record["id"] != self.argument.id or "claim_set" not in record:
                continue
            collection = Target.parse(record["claim_set"]).normalized(repository)
            if Target(target.repository, target.id) == collection:
                if not any(claim.get("id") == target.unit for claim in record["claims"]):
                    raise ValueError(f"Unknown claim: {target}")
                target = Target(repository, self.argument.id, target.unit)
        impacts = report_support_impact(
            self.arguments,
            target,
            derivations=self.derivations,
            evidence=self.evidence,
            roles=self.roles,
            include_unchanged=include_unchanged,
        )
        return tuple(impact for impact in impacts if impact.record == self.argument)


def load_argument_workspace(
    root: Path, argument: Target, *, config: Path | None = None
) -> ArgumentWorkspace:
    """Load a local argument and the records that it cites through the schema registry."""
    return read_argument_workspace(open_repository(root, config=config), argument)


def read_argument_workspace(repository: Repository, argument: Target) -> ArgumentWorkspace:
    """Read an argument through the caller's repository, sharing its record and schema caches."""
    repository_id = repository.identity.id
    argument = argument.normalized(repository_id)
    if argument.repository != repository_id or argument.id is None or argument.unit is not None:
        raise ValueError("Select an argument record in the current repository.")

    read = cache(_record_reader(repository))
    selected = read(argument)
    if selected is None or selected[0] not in _ARGUMENTS:
        raise ValueError(f"Argument {argument.id} is unavailable.")
    validator = _validators(repository.root, repository.schema_registry)
    return _argument_workspace(argument, read, validator)


def _argument_workspace(
    argument: Target,
    read: Callable[[Target], tuple[str, Record] | None],
    validator: Callable[[str], Draft202012Validator],
    *,
    draft: Record | None = None,
) -> ArgumentWorkspace:
    """Follow the same dependencies for a saved argument or an assembled form draft."""
    arguments, derivations, evidence = _linked_records(argument, read, validator, draft=draft)

    @cache
    def roles(contract: str) -> RoleChoices:
        return role_choices(validator(contract).schema)

    return ArgumentWorkspace(argument, arguments, derivations, evidence, roles)


def load_derivation(root: Path, derivation: Target, *, config: Path | None = None) -> Mapping[str, Any]:
    """Load a proof by its record address, reconstructing graph-backed details in memory."""
    return read_derivation(open_repository(root, config=config), derivation)


def read_derivation(repository: Repository, derivation: Target) -> Mapping[str, Any]:
    """Read a proof and its graph through the caller's open Anagraphe repository."""
    address = derivation.normalized(repository.identity.id)
    if address.id is None or address.unit is not None:
        raise ValueError("Select a derivation record.")
    read = _record_reader(repository)
    loaded = read(address)
    if loaded is None or loaded[0] not in (DERIVATION, DETAIL):
        raise ValueError(f"Derivation {address} is unavailable.")
    validator = _validators(repository.root, repository.schema_registry)
    contract, record = loaded
    _validate_record(address, record, validator(contract))
    if contract == DETAIL:
        return _reconstruct(address, record, read, validator)
    assert address.repository is not None
    derivation_routes({address.repository: [cast(DerivationRecord, record)]})
    return record


def _reconstruct(
    address: Target, record: Mapping[str, Any],
    read: Callable[[Target], tuple[str, Mapping[str, Any]] | None],
    validator: Callable[[str], Draft202012Validator],
) -> Mapping[str, Any]:
    assert address.repository is not None
    graph_address = Target.parse(record["argument"]).normalized(address.repository)
    graph = read(graph_address)
    if graph is None or graph[0] != GRAPH:
        raise ValueError(f"{address}: argument graph {graph_address} is unavailable.")
    graph_schema = validator(GRAPH)
    _validate_record(graph_address, graph[1], graph_schema)
    proof = reconstruct_derivation(record, graph[1], address.repository, roles=role_choices(graph_schema.schema))
    _validate_record(address, proof, validator(DERIVATION))
    return proof


def open_argument_unit_resolver(
    root: Path, *, config: Path | None = None
) -> Callable[[Target], ArgumentUnitKind | None]:
    """Resolve argument unit kinds without following proof or support dependencies.

    The resolver returns None for a missing unit or a non-argument record.
    Record and unit ambiguities, and invalid argument records, raise ValueError.
    """
    repository = open_repository(root, config=config)
    read = _record_reader(repository)
    validator = _validators(repository.root, repository.schema_registry)

    @cache
    def units(address: Target) -> dict[Target, ArgumentUnitKind]:
        loaded = read(address)
        if loaded is None or loaded[0] not in (*_ARGUMENTS, CLAIMS):
            return {}
        record = loaded[1]
        _validate_record(address, record, validator(loaded[0]))
        assert address.repository is not None
        if loaded[0] == CLAIMS:
            return {Target(address.repository, address.id, row["id"]): ArgumentUnitKind.CLAIM
                    for row in record["claims"]}
        if loaded[0] in SPLIT_GRAPHS:
            record = _assemble(record, address.repository, read, validator)
        roles = role_choices(validator(loaded[0]).schema) if loaded[0] in GRAPH_SCHEMAS else None
        _, kinds = _collect({address.repository: [cast(ArgumentRecord, record)]}, roles=roles)
        return kinds

    def resolve(target: Target) -> ArgumentUnitKind | None:
        target = target.normalized(repository.identity.id)
        return units(Target(target.repository, target.id)).get(target)

    return resolve


def _record_reader(
    repository: Repository,
) -> Callable[[Target], tuple[str, Mapping[str, Any]] | None]:
    repository_id = repository.identity.id
    available: dict[str, list[tuple[str, Mapping[str, Any]]]] = defaultdict(list)
    for record in repository.records():
        if record.contract in _CONTRACTS and record.identifier and not record.problem:
            available[record.identifier].append((record.contract, record.data))
    def read(address: Target) -> tuple[str, Mapping[str, Any]] | None:
        if address.repository == repository_id:
            matches = available.get(address.id, [])
            if len(matches) > 1:
                raise ValueError(f"Duplicate record identifier {address.id}.")
            return matches[0] if matches else None
        resolution = repository.resolve(address)
        if resolution.outcome is Outcome.RECORD:
            loaded = repository.read(resolution)
            record = loaded.record
            if (loaded.verified and record is not None
                    and record.identifier == address.id
                    and record.contract in _CONTRACTS):
                return record.contract, record.data
        return None

    return read


def _assemble(
    record: Record, repository: str,
    read: Callable[[Target], tuple[str, Record] | None],
    validator: Callable[[str], Draft202012Validator],
) -> Record:
    def linked(target: Target, contracts: str | tuple[str, ...]) -> Record:
        """Check the selected record against its own admitted contract."""
        allowed = (contracts,) if isinstance(contracts, str) else contracts
        found = read(target)
        if found is None or found[0] not in allowed:
            raise ValueError(f"{target}: expected {' or '.join(allowed)}.")
        _validate_record(target, found[1], validator(found[0]))
        return found[1]
    return assemble(record, repository, linked)


def _linked_records(
    argument: Target,
    read: Callable[[Target], tuple[str, Mapping[str, Any]] | None],
    validator: Callable[[str], Draft202012Validator],
    *,
    draft: Record | None = None,
) -> tuple[
    dict[str, list[ArgumentRecord]], dict[str, list[DerivationRecord]], dict[str, list[EvidenceRecord]]
]:
    """Collect the arguments and derivations the assessment uses."""
    arguments: dict[str, list[ArgumentRecord]] = defaultdict(list)
    derivations: dict[str, list[DerivationRecord]] = defaultdict(list)
    evidence: dict[str, list[EvidenceRecord]] = defaultdict(list)
    pending = [argument]
    seen = set()
    while pending:
        address = pending.pop()
        if address in seen:
            continue
        seen.add(address)
        assert address.repository is not None
        if address == argument and draft is not None:
            # Ekphrasis validates the draft shape and supplies its current fields in memory.
            contract, record = draft["_schema"], draft
        else:
            loaded = read(address)
            if loaded is None:
                continue
            contract, record = loaded
            _validate_record(address, record, validator(contract))
            if contract in SPLIT_GRAPHS:
                record = _assemble(record, address.repository, read, validator)
        if contract in (DETAIL, DERIVATION):
            try:
                if contract == DETAIL:
                    pending.append(Target(address.repository, record["argument"]["id"]))
                    record = _reconstruct(address, record, read, validator)
                else:
                    check_local_references(address, record)
            except ValueError as error:
                raise ProofError(address, error) from error
        if contract in GRAPH_SCHEMAS:
            arguments[address.repository].append(cast(ArgumentRecord, record))
            references = [
                endpoint for reasoning in record["reasonings"]
                for endpoint in (
                    *(premise_reference(item) for item in reasoning["premises"]),
                    reasoning["conclusion"],
                )
                if isinstance(endpoint, dict)
            ]
        elif contract == _ARGUMENT:
            argument_record = cast(ArgumentRecord, record)
            arguments[address.repository].append(argument_record)
            references = [
                reference
                for claim in argument_record["claims"] for support in claim.get("supports", [])
                for _, reference in support_references(support)
            ]
            references.extend(
                reference for claim in argument_record["claims"]
                for reference in condition_references(claim)
            )
        elif contract in (DERIVATION, DETAIL):
            derivations[address.repository].append(cast(DerivationRecord, record))
            references = [
                value for section in ("moves", "segments") for step in record.get(section, [])
                for value in step["inputs"] if isinstance(value, dict)
            ]
            references.extend(
                value for interpretation in record.get("interpretations", [])
                for value in (interpretation["of"], *interpretation.get("grounds", []))
                if isinstance(value, dict)
            )
        else:
            evidence[address.repository].append(cast(EvidenceRecord, record))
            continue
        pending.extend(
            Target(target.repository or address.repository, target.id)
            for reference in references
            if (target := Target.parse(reference)).id is not None
        )
    return arguments, derivations, evidence


def _validate_record(
    address: Target, record: Mapping[str, Any], validator: Draft202012Validator
) -> None:
    error = next(validator.iter_errors(record), None)
    if error is not None:
        location = ".".join(map(str, error.absolute_path)) or "record"
        raise ValueError(f"{address} at {location}: {error.message}")


def _validators(
    root: Path, registry_path: Path | None
) -> Callable[[str], Draft202012Validator]:
    if registry_path is None:
        raise ValueError("The workspace has no schema registry for Logismos records.")
    try:
        registry = yaml.safe_load((root / registry_path).read_text(encoding="utf-8"))
        index = registry["schemas"]
        resources = Registry().with_resource(ADDRESSING_ID, Resource.from_contents(addressing_schema()))
    except (OSError, KeyError, TypeError, yaml.YAMLError) as error:
        raise ValueError(f"The Logismos schema registry is unavailable: {registry_path}.") from error

    @cache
    def validator(contract: str) -> Draft202012Validator:
        try:
            schema = yaml.safe_load((root / index[contract]).read_text(encoding="utf-8"))
            registry_resources = resources
            if contract == DETAIL:
                proof = yaml.safe_load((root / index[DERIVATION]).read_text(encoding="utf-8"))
                registry_resources = resources.with_resource(proof["$id"], Resource.from_contents(proof))
            if contract in (_ARGUMENT, _EVIDENCE):
                observation = root / registry["resources"][_OBSERVATION_SCHEMA]
                registry_resources = resources.with_resource(
                    _OBSERVATION_SCHEMA, Resource.from_contents(yaml.safe_load(observation.read_text()))
                )
        except (OSError, KeyError, TypeError, yaml.YAMLError) as error:
            raise ValueError(f"The schema for {contract} is unavailable in {registry_path}.") from error
        return Draft202012Validator(schema, registry=registry_resources)

    return validator
