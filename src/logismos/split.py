"""Resolve one argument, its claim collection and the declarations used by its scopes."""

from collections.abc import Callable, Mapping
from functools import cache
from pathlib import Path
from typing import Any

from anagraphe_read import ConfigurationError, Target, open_repository

from .cases import CaseIssue, case_issues
from .derivation_impact import ProofError
from .reconstruction import DERIVATION, DETAIL

GRAPH = "logismos:argument-graph@3"
RESULT_GRAPH = "logismos:argument-graph@4"
SPLIT_GRAPHS = (GRAPH, RESULT_GRAPH)
CLAIMS = "logismos:claims@1"
CASES = "logismos:case-definitions@1"
Record = Mapping[str, Any]
Reader = Callable[[Target, str | tuple[str, ...]], Record]


class _PremiseErrors(ValueError):
    """Preserve every failed field for the form and report the same failures to the CLI."""

    def __init__(self, issues: list[CaseIssue]) -> None:
        self.issues = issues
        super().__init__("\n".join(f"{issue['path']}: {issue['message']}" for issue in issues))


def assemble(graph: Record, repository: str, read: Reader) -> dict[str, Any]:
    """Resolve references before applying the existing graph and case rules."""
    def linked(record: Record, key: str, contract: str) -> Record:
        target = Target.parse(record[key]).normalized(repository)
        if target.repository != repository or target.unit is not None:
            raise ValueError(f"{key}: expected a record in the current repository.")
        return read(target, contract)

    claims = linked(graph, "claim_set", CLAIMS)
    cases = linked(claims, "cases", CASES)
    index = {row["id"]: row for row in claims["claims"]}
    if len(index) != len(claims["claims"]):
        raise ValueError("Duplicate claim label.")
    declared = set()
    for group in ("variables", "objects", "conditions"):
        for row in cases[group]:
            if row["id"] in declared:
                raise ValueError(f"Duplicate case label: {row['id']}.")
            declared.add(row["id"])
    variables = {row["id"] for row in cases["variables"]}

    def check_variables(names: list[str], path: str) -> None:
        for name in names:
            if name not in variables:
                raise ValueError(f"{path}: unknown variable {name}.")

    def claim(reference: Record, path: str) -> str:
        target = Target.parse(reference).normalized(repository)
        if target.repository != repository or target.id != claims["id"] or target.unit not in index:
            raise ValueError(f"{path}: {target} is outside the selected claims or missing.")
        return target.unit

    def premise(entry: Record, path: str) -> str | Record:
        """Keep a result address intact so the proof reader can follow its producers."""
        reference = entry["premise"]
        target = Target.parse(reference).normalized(repository)
        if graph["_schema"] != RESULT_GRAPH or (target.repository, target.id) == (repository, claims["id"]):
            return claim(reference, path)
        proof = read(Target(target.repository, target.id), (DERIVATION, DETAIL))
        if not any(row["id"] == target.unit for row in proof.get("consequences", [])):
            raise ValueError(f"{path}: {target} must name a derivation consequence.")
        if "role" in entry or "case" in entry:
            raise ValueError(f"{path}: a derivation result takes no claim role or case binding.")
        return reference

    objects = []
    for row in cases["objects"]:
        check_variables([row["variable"]], row["id"])
        if "source" in row:
            source = claim(row["source"], row["id"])
            if index[source]["kind"] != "construction":
                raise ValueError(f"{row['id']}: {source} is not a construction.")
            row = {**row, "source": source}
        objects.append(row)
    conditions = []
    for row in cases["conditions"]:
        check_variables(row["parameters"], row["id"])
        conditions.append({**row, "claim": claim(row["claim"], row["id"])})
    for row in claims["claims"]:
        check_variables(row.get("parameters", []), row["id"])
        for group in row.get("scope", []):
            check_variables(group.get("variables", []), row["id"])
    edges = []
    issues: list[CaseIssue] = []
    for edge_index, edge in enumerate(graph["reasonings"]):
        premises = []
        for position, entry in enumerate(edge["premises"]):
            try:
                reference = premise(entry, edge["id"])
            except ValueError as error:
                if graph["_schema"] != RESULT_GRAPH:
                    raise
                path = f"reasonings[{edge_index}].premises[{position}].premise"
                issues.append({"path": path, "severity": "error", "message": str(error)})
            else:
                premises.append({**entry, "premise": reference})
        edges.append({**edge, "premises": premises, "conclusion": claim(edge["conclusion"], edge["id"])})
    if issues:
        raise _PremiseErrors(issues)
    return {"_schema": graph["_schema"], "id": graph["id"], "claim_set": graph["claim_set"], "claims": claims["claims"],
            "reasonings": edges, "objects": objects, "conditions": conditions,
            "variables": cases["variables"]}


def split_issues(
    value: Record, *, file: str, configuration: str = "anagraphe.yml", **context: object
) -> list[CaseIssue]:
    """Check the graph being edited against the saved declarations and claims."""
    from .workspace import _argument_workspace, _assemble, _record_reader, _validators

    try:
        root = next((parent for parent in Path(file).resolve().parents if (parent / configuration).is_file()), None)
        if root is None:
            raise ValueError(f"Cannot locate {configuration} for this argument.")
        repository = open_repository(root, config=root / configuration)
        validate = _validators(root, repository.schema_registry)
        read = cache(_record_reader(repository))
        graph = _assemble(value, repository.identity.id, read, validate)
        issues = case_issues(graph, repository=repository.identity.id)
        if issues:
            return [{**issue, "path": issue["path"] if issue["path"].startswith("reasonings[") else "claim_set"}
                    for issue in issues]
        address = Target(repository.identity.id, graph["id"])
        workspace = _argument_workspace(address, read, validate, draft=graph)
        workspace.validate_references()
        return []
    except _PremiseErrors as error:
        return error.issues
    except ProofError as error:
        return _proof_issues(graph, repository.identity.id, error.address, str(error))
    except (ValueError, KeyError, TypeError, OSError, ConfigurationError) as error:
        return [{"path": "", "severity": "error", "message": str(error)}]


def _proof_issues(graph: Record, repository: str, address: Target, message: str) -> list[CaseIssue]:
    """Mark each premise citing the rejected proof, or the graph for an indirect dependency."""
    issues: list[CaseIssue] = []
    for index, edge in enumerate(graph["reasonings"]):
        for position, entry in enumerate(edge["premises"]):
            reference = entry["premise"]
            if isinstance(reference, str):
                continue
            target = Target.parse(reference).normalized(repository)
            if Target(target.repository, target.id) == address:
                path = f"reasonings[{index}].premises[{position}].premise"
                issues.append({"path": path, "severity": "error", "message": message})
    return issues or [{"path": "", "severity": "error", "message": message}]
