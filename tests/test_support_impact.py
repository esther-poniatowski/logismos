"""Cases for the effect of a failure on recorded support."""

import pytest
from anagraphe_read import Target
from logismos import report_support_impact


def test_joint_support_and_independent_routes() -> None:
    failed = Target("study", "argument.premises", "a")
    arguments = {
        "study": [
            {"id": "argument.premises", "claims": [
                {"id": "a", "statement": "A", "supports": [{"id": "support-a", "type": "empirical", "evidence": "Figure 1"}]},
                {"id": "b", "statement": "B", "supports": [{"id": "support-b", "type": "empirical", "evidence": "Figure 2"}]},
            ]},
            {"id": "argument.results", "claims": [
                {"id": "joint", "statement": "Joint result", "supports": [
                    {"id": "support-joint", "premises": [
                        {"id": "argument.premises", "unit": "a"},
                        {"id": "argument.premises", "unit": "b"},
                    ]},
                ]},
                {"id": "alternative", "statement": "Alternative result", "supports": [
                    {"id": "support-dependent", "premises": [
                        {"id": "argument.results", "unit": "joint"},
                    ]},
                    {"id": "support-simulation", "type": "numerical", "evidence": "Figure 3"},
                    {"id": "support-incomplete", "premises": [
                        {"id": "argument.premises", "unit": "not-reconstructed"},
                    ]},
                ]},
                {"id": "still-grounded", "statement": "Downstream of the alternative", "supports": [
                    {"premises": [{"id": "argument.results", "unit": "alternative"}]},
                ]},
            ]},
        ],
        "review": [
            {"id": "argument.review", "claims": [
                {"statement": "A reviewer claim", "supports": [
                    {"premises": [
                        {"repository": "study", "id": "argument.results", "unit": "joint"},
                    ]},
                ]},
            ]},
        ],
    }
    joint, alternative, reviewer = report_support_impact(arguments, failed)
    assert joint.claim.unit == "joint"
    assert joint.lost[0].target.unit == "support-joint"
    assert joint.available == ()
    assert alternative.claim.unit == "alternative"
    assert alternative.lost[0].target.unit == "support-dependent"
    assert alternative.available[0].target.unit == "support-simulation"
    assert alternative.unresolved[0].target.unit == "support-incomplete"
    assert reviewer.claim is None
    assert reviewer.record == Target("review", "argument.review")
    assert reviewer.lost[0].index == 0


def test_failed_support_does_not_make_an_ungrounded_cycle_available() -> None:
    failed = Target("study", "argument.cycle", "support-measurement")
    arguments = {"study": [{"id": "argument.cycle", "claims": [
        {"id": "a", "statement": "A", "supports": [
            {"id": "support-measurement", "type": "empirical", "evidence": "Figure 1"},
            {"id": "support-via-b", "premises": [{"id": "argument.cycle", "unit": "b"}]},
        ]},
        {"id": "b", "statement": "B", "supports": [
            {"premises": [{"id": "argument.cycle", "unit": "a"}]},
        ]},
    ]}]}
    (impact,) = report_support_impact(arguments, failed)
    assert impact.lost[0].target == failed
    assert impact.available == ()
    assert impact.unresolved[0].target.unit == "support-via-b"


def test_rejects_unknown_failure_and_duplicate_targets() -> None:
    failed = Target("study", "argument.a", "missing")
    record = {"id": "argument.a", "claims": [{"statement": "A"}]}
    with pytest.raises(ValueError, match="does not identify"):
        report_support_impact({"study": [record]}, failed)
    with pytest.raises(ValueError, match="Duplicate"):
        report_support_impact({"study": [record, record]}, failed)



def test_failed_move_reaches_consequence_through_a_segment() -> None:
    failed = Target("study", "derivation.example", "first")
    derivation = {
        "id": "derivation.example",
        "objects": [{"id": name} for name in ("intermediate", "result")],
        "moves": [
            {"id": "first", "inputs": [], "outputs": ["intermediate"]},
            {"id": "second", "inputs": ["intermediate"], "outputs": ["result"]},
        ],
        "segments": [{"id": "bridge", "inputs": [], "outputs": ["result"], "moves": ["first", "second"]}],
        "consequences": [{"id": "theorem", "from": "result"}],
    }
    proof = {"id": "derivation.example", "unit": "theorem"}
    argument = {
        "id": "argument.example",
        "claims": [{"id": "main", "statement": "Claim C.", "supports": [
            {"id": "support-proof", "derivation": proof},
            {"id": "support-simulation", "type": "numerical", "evidence": "Figure 3"},
        ]}],
    }
    # The identifier exists, but a support must cite a consequence rather than a move.
    proof["unit"] = "second"
    with pytest.raises(ValueError, match="must cite a consequence"):
        report_support_impact({"study": [argument]}, failed, derivations={"study": [derivation]})

    proof["unit"] = "theorem"
    (impact,) = report_support_impact({"study": [argument]}, failed, derivations={"study": [derivation]})
    assert impact.lost[0].target.unit == "support-proof"
    assert impact.available[0].target.unit == "support-simulation"

    # A separate producer of the result keeps the consequence reachable.
    derivation["moves"].append({"id": "separate", "inputs": [], "outputs": ["result"]})
    assert report_support_impact({"study": [argument]}, failed, derivations={"study": [derivation]}) == ()
