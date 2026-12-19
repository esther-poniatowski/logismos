"""Read the selected argument and its dependencies from an Anagraphe workspace."""

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, cast

import yaml
from anagraphe_read import ADDRESSING_ID, Outcome, Repository, Target, addressing_schema, open_repository
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from .derivation_impact import DerivationRecord
from .support_impact import (
    ArgumentRecord, ArgumentUnitKind, ClaimImpact, _collect, condition_references,
    report_support_impact,
)


_ARGUMENT = "logismos:argument@1"
_DERIVATION = "logismos:derivation@1"


@dataclass(frozen=True)
class ArgumentWorkspace:
    """The selected argument and its dependencies in selected repository states."""

    argument: Target
    arguments: Mapping[str, Sequence[ArgumentRecord]]
    derivations: Mapping[str, Sequence[DerivationRecord]]

    def support_impact(self, failed: Target) -> tuple[ClaimImpact, ...]:
        """Trace a failed target and return effects on the selected argument."""
        repository = self.argument.repository
        assert repository is not None
        impacts = report_support_impact(
            self.arguments,
            failed.normalized(repository),
            derivations=self.derivations,
        )
        return tuple(impact for impact in impacts if impact.record == self.argument)


def load_argument_workspace(
    root: Path, argument: Target, *, config: Path | None = None
) -> ArgumentWorkspace:
    """Load a local argument and the records that it cites through the schema registry."""
    repository = open_repository(root, config=config)
    repository_id = repository.identity.id
    argument = argument.normalized(repository_id)
    if argument.repository != repository_id or argument.id is None or argument.unit is not None:
        raise ValueError("Select an argument record in the current repository.")

    read = _record_reader(repository)
    selected = read(argument)
    if selected is None or selected[0] != _ARGUMENT:
        raise ValueError(f"Argument {argument.id} is unavailable.")
    arguments, derivations = _linked_records(
        argument, read, _validators(repository.root, repository.schema_registry)
    )
    return ArgumentWorkspace(argument, arguments, derivations)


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
        if loaded is None or loaded[0] != _ARGUMENT:
            return {}
        record = loaded[1]
        _validate_record(address, record, validator(_ARGUMENT))
        assert address.repository is not None
        _, kinds = _collect({address.repository: [cast(ArgumentRecord, record)]})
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
        if record.contract in (_ARGUMENT, _DERIVATION) and record.identifier and not record.problem:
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
                    and record.contract in (_ARGUMENT, _DERIVATION)):
                return record.contract, record.data
        return None

    return read


def _linked_records(
    argument: Target,
    read: Callable[[Target], tuple[str, Mapping[str, Any]] | None],
    validator: Callable[[str], Draft202012Validator],
) -> tuple[dict[str, list[ArgumentRecord]], dict[str, list[DerivationRecord]]]:
    """Collect the arguments and derivations the assessment uses."""
    arguments: dict[str, list[ArgumentRecord]] = defaultdict(list)
    derivations: dict[str, list[DerivationRecord]] = defaultdict(list)
    pending = [argument]
    seen = set()
    while pending:
        address = pending.pop()
        if address in seen:
            continue
        seen.add(address)
        loaded = read(address)
        if loaded is None:
            continue
        contract, record = loaded
        assert address.repository is not None
        _validate_record(address, record, validator(contract))
        if contract == _ARGUMENT:
            argument_record = cast(ArgumentRecord, record)
            arguments[address.repository].append(argument_record)
            references = [
                reference
                for claim in argument_record["claims"] for support in claim.get("supports", [])
                for reference in (*support.get("premises", []), support.get("derivation"))
                if reference is not None
            ]
            references.extend(
                reference for claim in argument_record["claims"]
                for reference in condition_references(claim)
            )
        else:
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
        pending.extend(
            Target(target.repository or address.repository, target.id)
            for reference in references
            if (target := Target.parse(reference)).id is not None
        )
    return arguments, derivations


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
        index = yaml.safe_load((root / registry_path).read_text(encoding="utf-8"))["schemas"]
        resources = Registry().with_resource(ADDRESSING_ID, Resource.from_contents(addressing_schema()))
    except (OSError, KeyError, TypeError, yaml.YAMLError) as error:
        raise ValueError(f"The Logismos schema registry is unavailable: {registry_path}.") from error

    @cache
    def validator(contract: str) -> Draft202012Validator:
        try:
            schema = yaml.safe_load((root / index[contract]).read_text(encoding="utf-8"))
        except (OSError, KeyError, TypeError, yaml.YAMLError) as error:
            raise ValueError(f"The schema for {contract} is unavailable in {registry_path}.") from error
        return Draft202012Validator(schema, registry=resources)

    return validator
