"""Resolve references within a proof using its declared unit kinds."""

from collections.abc import Iterator, Mapping
from functools import cache
from pathlib import Path
from typing import Any

import yaml
from anagraphe_read import ANY_ITEM, PatternSegment, Target, match_nodes, print_field_path


ReferenceSite = tuple[tuple[PatternSegment, ...], tuple[str, ...]]


def _references(
    node: Mapping[str, Any], path: tuple[PatternSegment, ...] = (),
) -> Iterator[ReferenceSite]:
    """Collect reference sites from the full proof schema, including nested warrants."""
    if "x-units" in node:
        yield path, tuple(node["x-units"])
    for name, child in node.get("properties", {}).items():
        yield from _references(child, (*path, name))
    if "items" in node:
        yield from _references(node["items"], (*path, ANY_ITEM))


@cache
def _proof_rules() -> tuple[dict[str, str], tuple[ReferenceSite, ...]]:
    """Read the bundled contract once, both in a checkout and in an installed package."""
    package = Path(__file__).resolve().parent
    schemas = package / "schemas"
    if not schemas.is_dir():
        schemas = package.parents[1] / "schemas"
    schema = yaml.safe_load((schemas / "derivation.v1.schema.yml").read_text(encoding="utf-8"))
    references = tuple(_references(schema))
    keys = {}
    for _, kinds in references:
        for kind in kinds:
            field = schema["properties"][kind]
            # Subordinate goals refer to the same definition as the main goal.
            keys[kind] = field.get("items", field).get("x-identifier", "id")
    return keys, references


def check_local_references(address: Target, proof: Mapping[str, Any]) -> None:
    """Check bare labels and self-addresses, leaving other records to their readers."""
    keys, references = _proof_rules()
    units: dict[str, set[str]] = {}
    for name, key in keys.items():
        value = proof.get(name)
        entries = value if isinstance(value, list) else [value]
        units[name] = {entry[key] for entry in entries if isinstance(entry, Mapping) and key in entry}

    for pattern, kinds in references:
        admitted = set().union(*(units[kind] for kind in kinds))
        for path, value in match_nodes(pattern, proof):
            items = enumerate(value) if isinstance(value, list) else [(None, value)]
            for index, item in items:
                if item is None:
                    continue
                if isinstance(item, str):
                    label = item
                else:
                    target = Target.parse(item).normalized(address.repository)
                    if (target.repository, target.id) != (address.repository, address.id):
                        continue
                    label = target.unit
                if label in admitted:
                    continue
                location = print_field_path(path if index is None else (*path, index))
                owner = proof[path[0]][path[1]]
                name = owner.get("id", owner.get("symbol"))
                raise ValueError(
                    f"{address}#{name}: {location} names {label!r}, expected a unit of "
                    f"{', '.join(kinds)}."
                )
