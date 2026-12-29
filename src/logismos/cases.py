"""Validate the objects bound in each application of a local argument graph."""

from collections.abc import Mapping
from typing import Any, NamedTuple, TypedDict


class CaseIssue(TypedDict):
    """A diagnostic at a field path, including an absent field."""

    path: str
    severity: str
    message: str


class _Scope(NamedTuple):
    """Track fixed identities and the condition that restricts each quantified variable."""

    variables: set[str]
    fixed: dict[str, str]
    existential: set[str]
    restrictions: dict[str, str]


def _endpoint(reference: Any, graph_id: str, repository: str | None) -> str | None:
    """Resolve local labels and fully qualified references to the same graph."""
    if isinstance(reference, str):
        return reference
    if isinstance(reference, Mapping) and reference.get("id") == graph_id:
        if reference.get("repository") in (None, repository):
            return reference.get("unit")
    return None


def _scope(
    claim: Mapping[str, Any], path: str, objects: Mapping[str, str],
    conditions: Mapping[str, Mapping[str, Any]], issues: list[CaseIssue],
) -> _Scope:
    """Accumulate the variables in order so a restriction can use only available parameters."""
    result = _Scope(set(claim.get("parameters") or []), {}, set(), {})
    groups = claim.get("scope")
    if not isinstance(groups, list):
        return result
    for index, group in enumerate(groups):
        if not isinstance(group, Mapping):
            continue
        location = f"{path}.scope[{index}]"
        variables = list(group.get("variables") or [])
        for label in group.get("objects") or []:
            if label not in objects:
                issues.append(_issue(location, f"Unknown object {label}."))
                continue
            variable = objects[label]
            result.fixed[variable] = label
            variables.append(variable)
        for variable in variables:
            if variable in result.variables:
                issues.append(_issue(location, f"Variable {variable} is declared twice."))
            result.variables.add(variable)
        if group.get("quantifier") == "some":
            result.existential.update(variables)
        condition = group.get("condition")
        if condition:
            restriction = conditions.get(condition)
            if restriction is None:
                issues.append(_issue(location, f"Unknown condition {condition}."))
            elif restriction.get("claim") == claim.get("id"):
                issues.append(_issue(location, f"Condition {condition} refers to the claim itself."))
            else:
                missing = set(restriction.get("parameters") or []) - result.variables
                if missing:
                    issues.append(_issue(
                        location, f"Condition {condition} requires {', '.join(sorted(missing))}."
                    ))
                elif group.get("extent") == "restricted" and restriction.get("claim"):
                    for variable in result.existential.intersection(variables, restriction.get("parameters") or []):
                        result.restrictions[variable] = restriction["claim"]
    return result


def _issue(path: str, message: str) -> CaseIssue:
    """Locate a case error in the original record."""
    return {"path": path, "severity": "error", "message": message}


def _bindings(
    selection: Any, scope: _Scope, objects: Mapping[str, str],
    path: str, name: str, issues: list[CaseIssue],
) -> dict[str, str]:
    """Bind each required variable once and check identities fixed by the claim."""
    bindings: dict[str, str] = {}
    for label in selection or []:
        variable = objects.get(label)
        if variable is None:
            issues.append(_issue(path, f"{name} uses unknown object {label}."))
        elif variable not in scope.variables:
            issues.append(_issue(path, f"{name} has no variable {variable} for {label}."))
        elif variable in bindings:
            issues.append(_issue(path, f"{name} assigns two objects to {variable}."))
        else:
            bindings[variable] = label
            fixed = scope.fixed.get(variable)
            if fixed and label != fixed:
                issues.append(_issue(path, f"{name} requires {fixed} for {variable}, found {label}."))
    missing = scope.variables - bindings.keys()
    if missing:
        issues.append(_issue(path, f"{name} needs an object for {', '.join(sorted(missing))}."))
    return bindings


def _check_application(
    row: Mapping[str, Any], location: str, graph_id: str, repository: str | None,
    scopes: Mapping[str, _Scope], objects: Mapping[str, str], constructed: set[str],
    issues: list[CaseIssue],
) -> None:
    """Compare variable uses with the conclusion while preserving fixed premise identities."""
    result_path = f"{location}.result_case"
    conclusion = _endpoint(row.get("conclusion"), graph_id, repository)
    if conclusion is None or conclusion not in scopes or not scopes[conclusion].variables:
        issues.append(_issue(result_path, "A case requires a local conclusion with a declared scope."))
        return
    scope = scopes[conclusion]
    result = _bindings(row.get("result_case"), scope, objects, result_path, conclusion, issues)
    witnesses: dict[str, set[str]] = {}
    assumed: set[str] = set()
    for position, premise in enumerate(row.get("premises") or []):
        annotated = premise if isinstance(premise, Mapping) else {}
        name = _endpoint(annotated.get("premise", premise), graph_id, repository)
        premise_path = f"{location}.premises[{position}].case"
        if name is None or name not in scopes:
            issues.append(_issue(premise_path, "A case requires a local premise."))
            continue
        required = scopes[name]
        used = _bindings(annotated.get("case"), required, objects, premise_path, name, issues)
        for variable, label in used.items():
            if annotated.get("role") == "witness":
                witnesses.setdefault(variable, set()).add(label)
            if (
                annotated.get("role") == "assumption"
                and scope.restrictions.get(variable) == name
                and result.get(variable) == label
                and label not in constructed
            ):
                assumed.add(variable)
            if variable in required.fixed or variable not in result:
                continue
            if result[variable] != label:
                issues.append(_issue(
                    premise_path, f"{name} must use {result[variable]} for {variable}, found {label}."
                ))
    for variable, label in result.items():
        supplied = witnesses.get(variable, set())
        if supplied and supplied != {label}:
            choices = ", ".join(sorted(supplied))
            issues.append(_issue(result_path, f"Witnesses for {variable} supply {choices}, not {label}."))
        elif variable in scope.existential and not supplied and variable not in assumed:
            issues.append(_issue(result_path, f"Select a witness for {variable} ({label})."))


def case_issues(
    value: Mapping[str, Any], *, repository: str | None = None,
    instance: Mapping[str, Any] | None = None, path: str = "", file: str = "",
) -> list[CaseIssue]:
    """Return all case diagnostics for a graph, also usable as an Ekphrasis instance checker.

    The editor passes the graph in memory, together with its instance, path and file.
    The repository identifies qualified local references. Unannotated whole results
    and claims with a textual scope have no case bindings to check.
    """
    issues: list[CaseIssue] = []
    declarations = [
        row for row in value.get("objects") or []
        if isinstance(row, Mapping) and row.get("id") and row.get("variable")
    ]
    objects = {row["id"]: row["variable"] for row in declarations}
    constructed = {row["id"] for row in declarations if row.get("source")}
    conditions = {
        row["id"]: row for row in value.get("conditions") or []
        if isinstance(row, Mapping) and row.get("id")
    }
    scopes = {
        row["id"]: _scope(row, f"claims[{index}]", objects, conditions, issues)
        for index, row in enumerate(value.get("claims") or [])
        if isinstance(row, Mapping) and row.get("id")
    }
    for condition in conditions.values():
        predicate = scopes.get(condition.get("claim"))
        if predicate is not None:
            predicate.variables.update(condition.get("parameters") or [])
    for index, row in enumerate(value.get("reasonings") or []):
        if not isinstance(row, Mapping):
            continue
        location = f"reasonings[{index}]"
        if row.get("use") == "apply":
            _check_application(
                row, location, value.get("id", ""), repository, scopes, objects, constructed, issues
            )
            continue
        if "result_case" in row:
            issues.append(_issue(f"{location}.result_case", "A conclusion case requires apply to a case."))
        for position, premise in enumerate(row.get("premises") or []):
            if isinstance(premise, Mapping) and ("case" in premise or premise.get("role") == "witness"):
                issues.append(_issue(
                    f"{location}.premises[{position}].case", "A premise case or witness requires apply to a case."
                ))
    return issues


def validate_cases(graph: Mapping[str, Any], *, repository: str | None = None) -> None:
    """Reject an incomplete or inconsistent application before following its dependencies."""
    issues = case_issues(graph, repository=repository)
    if issues:
        first = issues[0]
        raise ValueError(f"{graph['id']} at {first['path']}: {first['message']}")
