"""Read the selected argument and its dependencies from an Anagraphe workspace."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml
from anagraphe_read import ADDRESSING_ID, Target, addressing_schema, open_repository
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from .derivation_impact import DerivationRecord
from .support_impact import ArgumentRecord, ClaimImpact, report_support_impact


_ARGUMENT = "logismos:argument@1"
_DERIVATION = "logismos:derivation@1"


@dataclass(frozen=True)
class ArgumentWorkspace:
    """The selected argument and its local dependencies."""

    argument: Target
    arguments: Sequence[ArgumentRecord]
    derivations: Sequence[DerivationRecord]

    def support_impact(self, failed: Target) -> tuple[ClaimImpact, ...]:
        """Trace a failed target and return effects on the selected argument."""
        repository = self.argument.repository
        assert repository is not None
        impacts = report_support_impact(
            {repository: self.arguments},
            failed.normalized(repository),
            derivations={repository: self.derivations},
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

    available: dict[str, tuple[str, Mapping[str, Any]]] = {}
    for record in repository.records():
        if record.contract in (_ARGUMENT, _DERIVATION) and record.identifier and not record.problem:
            if record.identifier in available:
                raise ValueError(f"Duplicate record identifier {record.identifier}.")
            available[record.identifier] = (record.contract, record.data)
    if available.get(argument.id, (None,))[0] != _ARGUMENT:
        raise ValueError(f"Argument {argument.id} is unavailable.")

    arguments, derivations = _linked_records(
        argument, available, _validators(repository.root, repository.schema_registry)
    )
    return ArgumentWorkspace(argument, arguments, derivations)


def _linked_records(
    argument: Target,
    available: Mapping[str, tuple[str, Mapping[str, Any]]],
    validators: Mapping[str, Draft202012Validator],
) -> tuple[list[ArgumentRecord], list[DerivationRecord]]:
    """Collect the local arguments and derivations the assessment uses."""
    arguments, derivations = [], []
    pending = [argument.id]
    seen = set()
    while pending:
        identifier = pending.pop()
        if identifier in seen or identifier not in available:
            continue
        seen.add(identifier)
        contract, record = available[identifier]
        error = next(validators[contract].iter_errors(record), None)
        if error is not None:
            location = ".".join(map(str, error.absolute_path)) or "record"
            raise ValueError(f"{identifier} at {location}: {error.message}")
        if contract == _ARGUMENT:
            arguments.append(cast(ArgumentRecord, record))
            references = [
                reference
                for claim in record["claims"] for support in claim.get("supports", [])
                for reference in (*support.get("premises", []), support.get("derivation"))
                if reference is not None
            ]
        else:
            derivations.append(cast(DerivationRecord, record))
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
            target.id for reference in references
            if (target := Target.parse(reference).normalized(argument.repository)).repository
            == argument.repository
        )
    return arguments, derivations


def _validators(root: Path, registry_path: Path | None) -> dict[str, Draft202012Validator]:
    if registry_path is None:
        raise ValueError("The workspace has no schema registry for Logismos records.")
    try:
        index = yaml.safe_load((root / registry_path).read_text(encoding="utf-8"))["schemas"]
        resources = Registry().with_resource(ADDRESSING_ID, Resource.from_contents(addressing_schema()))
        # Registry paths are relative to the workspace root, not to the registry file.
        return {
            contract: Draft202012Validator(
                yaml.safe_load((root / index[contract]).read_text(encoding="utf-8")), registry=resources
            )
            for contract in (_ARGUMENT, _DERIVATION)
        }
    except (OSError, KeyError, TypeError, yaml.YAMLError) as error:
        raise ValueError("The shared argument and derivation schemas are unavailable.") from error
