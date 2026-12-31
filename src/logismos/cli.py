"""Commands for working with Logismos arguments."""

from argparse import ArgumentParser
from pathlib import Path
from typing import Sequence

from anagraphe_read import ConfigurationError, Target

from .support_impact import SupportLocation
from .workspace import load_argument_workspace


def main(argv: Sequence[str] | None = None) -> None:
    """Run a Logismos command."""
    parser = ArgumentParser(prog="logismos")
    commands = parser.add_subparsers(dest="command", required=True)
    impact = commands.add_parser(
        "support-impact", help="Trace failures in a brief argument or argument graph"
    )
    impact.add_argument("argument", metavar="ARGUMENT", help="ID of the argument record")
    impact.add_argument("failed", metavar="RECORD#UNIT", help="Record and unit IDs of the failed item")
    impact.add_argument("--failed-repository", help="Repository ID when the failed item is external")
    impact.add_argument(
        "--all-supports", action="store_true",
        help="Also list supports of claims unaffected by the failure",
    )
    impact.add_argument("--root", type=Path, default=Path.cwd(), help="Workspace root")
    impact.add_argument("--config", type=Path, help="Anagraphe configuration, relative to the root")
    args = parser.parse_args(argv)
    record, separator, unit = args.failed.partition("#")
    if not separator or not record or not unit:
        impact.error("the failed target must be written as RECORD#UNIT")
    try:
        argument = Target.parse({"id": args.argument})
        failed_address = {"id": record, "unit": unit}
        if args.failed_repository is not None:
            failed_address["repository"] = args.failed_repository
        failed = Target.parse(failed_address)
        config = args.root / args.config if args.config is not None else None
        workspace = load_argument_workspace(args.root, argument, config=config)
        affected = workspace.support_impact(failed, include_unchanged=args.all_supports)
    except (ConfigurationError, OSError, ValueError) as error:
        impact.error(str(error))

    if not affected:
        print("No recorded support in the selected argument is blocked.")
    for claim in affected:
        label = claim.claim.unit if claim.claim else f"claim {claim.claim_index + 1}"
        if claim.claim and (
            claim.claim.id != claim.record.id or claim.claim.repository != claim.record.repository
        ):
            print(claim.statement)
        else:
            print(f"{label} · {claim.statement}")
        print(f"  blocked: {_locations(claim.lost)}")
        print(f"  still available: {_locations(claim.available)}")
        print(f"  unresolved: {_locations(claim.unresolved)}")


def _locations(locations: tuple[SupportLocation, ...]) -> str:
    return ", ".join(
        (location.target.unit if location.target else f"support {location.index + 1}")
        + (f" ({location.relation})" if location.relation != "supports" else "")
        + (f" (applies when {location.applies_when})" if location.applies_when else "")
        for location in locations
    ) or "none recorded"
