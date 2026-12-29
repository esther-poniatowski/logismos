"""Resolve one argument, its claim collection and the declarations used by its scopes."""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from anagraphe_read import ConfigurationError, Target, open_repository

from .cases import CaseIssue, case_issues

GRAPH = "logismos:argument-graph@3"
CLAIMS = "logismos:claims@1"
CASES = "logismos:case-definitions@1"
Record = Mapping[str, Any]
Reader = Callable[[Target, str], Record]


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
    for edge in graph["reasonings"]:
        premises = [{**entry, "premise": claim(entry["premise"], edge["id"])}
                    for entry in edge["premises"]]
        edges.append({**edge, "premises": premises, "conclusion": claim(edge["conclusion"], edge["id"])})
    return {"_schema": GRAPH, "id": graph["id"], "claim_set": graph["claim_set"], "claims": claims["claims"],
            "reasonings": edges, "objects": objects, "conditions": conditions,
            "variables": cases["variables"]}


def split_issues(
    value: Record, *, file: str, configuration: str = "anagraphe.yml", **context: object
) -> list[CaseIssue]:
    """Check the graph being edited against the saved declarations and claims."""
    from .workspace import _record_reader, _validators, _assemble
    from .support_impact import _collect
    from .premises import role_choices

    try:
        root = next((parent for parent in Path(file).resolve().parents if (parent / configuration).is_file()), None)
        if root is None:
            raise ValueError(f"Cannot locate {configuration} for this argument.")
        repository = open_repository(root, config=root / configuration)
        validate = _validators(root, repository.schema_registry)
        graph = _assemble(value, repository.identity.id, _record_reader(repository), validate)
        issues = case_issues(graph, repository=repository.identity.id)
        if issues:
            return [{**issue, "path": issue["path"] if issue["path"].startswith("reasonings[") else "claim_set"}
                    for issue in issues]
        _collect({repository.identity.id: [graph]}, roles=role_choices(validate(GRAPH).schema))
        return []
    except (ValueError, KeyError, TypeError, OSError, ConfigurationError) as error:
        return [{"path": "", "severity": "error", "message": str(error)}]
