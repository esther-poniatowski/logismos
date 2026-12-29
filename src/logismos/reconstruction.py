"""Reconstruct a derivation from its proof details and the linked argument graph."""

from collections.abc import Mapping
from typing import Any, cast

from anagraphe_read import Target

from .cases import validate_cases
from .derivation_impact import Dependency, DerivationRecord, derivation_routes
from .premises import RoleChoices, premise_reference, premise_targets


Record = Mapping[str, Any]
DETAIL = "logismos:derivation-detail@1"
DERIVATION = "logismos:derivation@1"
GRAPH = "logismos:argument-graph@1"


def _segment(segment: Record, moves: Mapping[str, Record]) -> Record:
    """Derive a complete segment's boundary in order of first use."""
    missing = set(segment["moves"]) - moves.keys()
    if missing:
        raise ValueError(f"{segment['id']}: unknown member steps {sorted(missing)}.")
    members = [moves[key] for key in segment["moves"]]
    inputs = {}
    for move in members:
        for value in move["inputs"]:
            key = value if isinstance(value, str) else Target.parse(value)
            inputs.setdefault(key, value)
    outputs = dict.fromkeys(value for move in members for value in move["outputs"])
    return {
        **segment,
        "inputs": [value for key, value in inputs.items() if key not in outputs],
        "outputs": [key for key in outputs if key not in inputs],
    }


def reconstruct_derivation(
    detail: Record, graph: Record, repository: str, *, roles: RoleChoices | None = None,
) -> dict[str, Any]:
    """Build a transient proof from schema-validated records in the same repository.

    A move or consequence names its supporting reasoning by label. The graph supplies
    the joint inputs, output, justification and regime. The detail record supplies
    object declarations, warrants, bindings, discharges, interpretations and segment membership.
    """
    proof_id = detail["id"]
    graph_id = detail["argument"]["id"]
    if graph.get("_schema") != GRAPH or graph.get("id") != graph_id:
        raise ValueError(f"{proof_id}: expected argument graph {graph_id}.")
    validate_cases(graph, repository=repository)
    labels = [row["id"] for group in ("claims", "reasonings") for row in graph[group]]
    if len(set(labels)) != len(labels):
        raise ValueError(f"{graph_id}: duplicate claim or reasoning identifier.")
    edges = {row["id"]: row for row in graph["reasonings"]}
    units = [row["id"] for group in ("moves", "consequences") for row in detail[group]]
    required = set(units)
    if len(required) != len(units):
        raise ValueError(f"{proof_id}: duplicate step or consequence identifier.")
    if missing := required - edges.keys():
        raise ValueError(f"{graph_id}: missing reasonings for {proof_id}: {sorted(missing)}.")
    objects = {row["id"] for row in detail.get("objects", [])}
    posits = {row["id"] for row in detail.get("posits", [])}
    premises = objects | posits
    kinds = {Target(repository, proof_id, key): "posit" for key in posits}
    kinds.update({Target(repository, proof_id, key): "object" for key in objects})
    graph_target = Target(repository, graph_id)

    def endpoint(value: str | dict[str, str]) -> Dependency:
        if isinstance(value, str):
            raise ValueError(f"{graph_id}: expected a typed proof endpoint, found local claim {value}.")
        address = Target.parse(value).normalized(repository)
        if address.repository == repository and address.id == proof_id:
            assert address.unit is not None
            return address.unit
        return value

    def links(unit: str) -> tuple[list[Dependency], str]:
        row = edges[unit]
        if row["relation"] != "supports":
            raise ValueError(f"{graph_id}#{unit}: expected a supporting reasoning.")
        premise_targets(graph_target, unit, row["premises"], kinds, roles)
        inputs = [endpoint(premise_reference(value)) for value in row["premises"]]
        for value in inputs:
            if isinstance(value, str) and value not in premises:
                raise ValueError(f"{graph_id}#{unit}: unknown proof premise {value}.")
        output = endpoint(row["conclusion"])
        if not isinstance(output, str):
            raise ValueError(f"{graph_id}#{unit}: conclusion must name a unit of {proof_id}.")
        return inputs, output

    moves = {}
    for step in detail["moves"]:
        key = step["id"]
        inputs, output = links(key)
        if output not in objects:
            raise ValueError(f"{graph_id}#{key}: unknown output object {output}.")
        warrant = {
            **step["warrant"],
            "cites": edges[key].get("justification"),
            "regime": edges[key].get("applies_when"),
        }
        if warrant["error"] == "controlled" and not warrant["regime"]:
            raise ValueError(f"{graph_id}#{key}: a controlled approximation requires applies_when.")
        moves[key] = {**step, "inputs": inputs, "outputs": [output], "warrant": warrant}
    proof = {key: value for key, value in detail.items() if key != "argument"}
    proof["_schema"] = DERIVATION
    proof["moves"] = list(moves.values())
    if "segments" in detail:
        proof["segments"] = [_segment(segment, moves) for segment in detail["segments"]]
    results = []
    for result in detail["consequences"]:
        key = result["id"]
        inputs, output = links(key)
        if output != key or len(inputs) != 1 or not isinstance(inputs[0], str) or inputs[0] not in objects:
            raise ValueError(f"{graph_id}#{key}: expected one source object and the named consequence.")
        results.append({**result, "from": inputs[0]})
    proof["consequences"] = results
    derivation_routes({repository: [cast(DerivationRecord, proof)]})
    return proof
