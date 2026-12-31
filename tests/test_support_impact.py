"""Cases for the effect of a failure on recorded support."""

import pytest
from anagraphe_read import Target
from logismos import DependencyGraph, derivation_routes, report_support_impact


@pytest.mark.parametrize("path", [
    ("slots", 0, "introduced_by"),
    ("posits", 0, "within"),
    ("moves", 0, "inputs", 0),
    ("moves", 0, "outputs", 0),
    ("moves", 0, "discharges", 0),
    ("moves", 0, "binds", 0),
    ("moves", 0, "warrant", "applies_because"),
    ("interpretations", 0, "of"),
    ("interpretations", 0, "grounds", 0),
    ("segments", 0, "moves", 0),
    ("segments", 0, "inputs", 0),
    ("segments", 0, "outputs", 0),
    ("segments", 0, "within"),
    ("consequences", 0, "from"),
    ("consequences", 0, "answers"),
    ("consequences", 0, "principle"),
])
def test_local_proof_references_require_the_declared_kind(path: tuple[str | int, ...]) -> None:
    proof = {
        "id": "derivation.example",
        "sought": {"id": "goal"},
        "subordinate": [{"id": "subgoal"}],
        "objects": [{"id": "basis"}, {"id": "x"}],
        "posits": [{"id": "start", "within": "part"}],
        "slots": [{"symbol": "a", "introduced_by": "start"}],
        "moves": [{"id": "step", "inputs": ["start"], "outputs": ["x"], "binds": ["a"],
                   "discharges": ["start"],
                   "warrant": {"applies_because": "reading"}}],
        "interpretations": [{"id": "reading", "of": "basis", "grounds": ["a"]}],
        "segments": [
            {"id": "part", "moves": ["step"], "inputs": ["start"], "outputs": ["x"],
             "within": "parent"},
            {"id": "parent", "moves": [], "inputs": [], "outputs": []},
        ],
        "consequences": [{"id": "result", "from": "x", "answers": "subgoal", "principle": "reading"}],
    }
    derivation_routes({"study": [proof]})
    parent = proof
    for key in path[:-1]:
        parent = parent[key]
    # The interpretation itself is a declared unit of the wrong kind everywhere
    # except the two fields that cite interpretations.
    wrong_kind = "start" if path[-1] in ("applies_because", "principle") else "reading"
    for label in ("missing", wrong_kind):
        parent[path[-1]] = label
        with pytest.raises(ValueError, match=f"names '{label}', expected a unit of"):
            derivation_routes({"study": [proof]})


def test_qualified_proof_references_respect_record_and_repository_identity() -> None:
    proof = {
        "id": "derivation.example",
        "objects": [{"id": "x"}],
        "interpretations": [{
            "id": "reading",
            "of": {"id": "derivation.example", "unit": "x"},
            "grounds": [
                {"repository": "other", "id": "derivation.example", "unit": "remote"},
                {"id": "model.example", "unit": "law"},
            ],
        }],
    }
    graph = derivation_routes({"study": [proof]})
    assert graph.routes[Target("study", proof["id"], "reading")] == ((
        Target("study", proof["id"], "x"),
        Target("other", proof["id"], "remote"),
        Target("study", "model.example", "law"),
    ),)


def test_public_graph_preserves_joint_inputs_and_alternative_producers() -> None:
    proof = {
        "id": "derivation.example",
        "posits": [{"id": "p"}, {"id": "q"}, {"id": "r"}],
        "objects": [{"id": "x"}, {"id": "unused"}],
        "moves": [
            {"id": "joint", "inputs": ["p", "q"], "outputs": ["x"]},
            {"id": "independent", "inputs": ["r"], "outputs": ["x"]},
        ],
        "consequences": [{"id": "answer", "from": "x"}],
    }
    graph = derivation_routes({"study": [proof]})
    assert isinstance(graph, DependencyGraph)

    def unit(name: str) -> Target:
        return Target("study", "derivation.example", name)

    assert graph.routes[unit("x")] == ((unit("joint"),), (unit("independent"),))
    assert graph.routes[unit("joint")] == ((unit("p"), unit("q")),)
    assert graph.routes[unit("p")] == ((),)
    assert graph.routes[unit("unused")] == ()
    assert graph.upstream([unit("answer")]) == {
        unit(name) for name in ("answer", "x", "joint", "independent", "p", "q", "r")
    }


def test_public_graph_traces_warrants_and_stops_at_cycles_and_external_leaves() -> None:
    external = Target(id="model.example", unit="law")
    proof = {
        "id": "derivation.example",
        "objects": [{"id": "x"}, {"id": "y"}],
        "moves": [
            {"id": "a", "inputs": ["y"], "outputs": ["x"],
             "warrant": {"applies_because": "basis"}},
            {"id": "b", "inputs": ["x"], "outputs": ["y"]},
        ],
        "interpretations": [{"id": "basis", "of": external.as_mapping()}],
    }
    graph = derivation_routes({None: [proof]})
    local = {Target(id=proof["id"], unit=key) for key in ("x", "y", "a", "b", "basis")}
    assert graph.upstream([Target(id=proof["id"], unit="x")]) == local | {external}


@pytest.mark.parametrize("duplicate_kind", ["claim", "support"])
def test_labels_are_unique_across_claims_and_supports_in_an_argument(
    duplicate_kind: str,
) -> None:
    evidence = {"id": "result", "type": "empirical", "evidence": "Figure 1"}
    first = {"statement": "A", "supports": [evidence]}
    second = (
        {"id": "result", "statement": "B"}
        if duplicate_kind == "claim"
        else {"statement": "B", "supports": [evidence]}
    )
    one = {"id": "argument.first", "claims": [first]}
    two = {"id": "argument.second", "claims": [second]}
    failed = Target("study", "argument.first", "result")
    (impact,) = report_support_impact({"study": [one, two]}, failed)
    assert impact.lost[0].target == failed
    with pytest.raises(ValueError, match="Duplicate argument or unit identifier"):
        report_support_impact({"study": [{**one, "claims": [first, second]}]}, failed)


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
    impact, downstream = report_support_impact(arguments, failed)
    assert impact.lost[0].target == failed
    assert impact.available == ()
    assert impact.unresolved[0].target.unit == "support-via-b"
    assert downstream.claim == Target("study", "argument.cycle", "b")
    assert downstream.unresolved[0].index == 0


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



def test_downstream_support_becomes_unresolved_when_a_route_is_lost() -> None:
    arguments = {"study": [{"id": "argument.example", "claims": [
        {"id": "a", "statement": "A", "supports": [
            {"id": "support-known", "type": "empirical", "evidence": "Figure 1"},
            {"premises": [{"id": "argument.missing", "unit": "premise"}]},
        ]},
        {"id": "b", "statement": "B", "supports": [
            {"id": "support-b", "premises": [{"id": "argument.example", "unit": "a"}]},
        ]},
        {"id": "unrelated", "statement": "An already unresolved claim", "supports": [
            {"premises": [{"id": "argument.missing", "unit": "premise"}]},
        ]},
    ]}]}
    failed = Target("study", "argument.example", "support-known")
    first, downstream = report_support_impact(arguments, failed)
    assert first.lost[0].target == failed
    assert downstream.claim == Target("study", "argument.example", "b")
    assert downstream.lost == downstream.available == ()
    assert downstream.unresolved[0].target == Target("study", "argument.example", "support-b")
    all_rows = report_support_impact(arguments, failed, include_unchanged=True)
    assert all_rows[:2] == (first, downstream)
    unchanged = all_rows[2]
    assert unchanged.claim.unit == "unrelated"
    assert not unchanged.available and not unchanged.lost
    assert unchanged.unresolved[0].index == 0
    assert [row.affected for row in all_rows] == [True, True, False]


def test_failed_warrant_dependency_blocks_the_consequence() -> None:
    derivation = {
        "id": "derivation.example",
        "objects": [{"id": "basis"}, {"id": "result"}],
        "moves": [
            {"id": "establish", "inputs": [], "outputs": ["basis"]},
            {"id": "conclude", "inputs": [], "outputs": ["result"],
             "warrant": {"source": "argument", "error": "exact", "applies_because": "condition"}},
        ],
        "interpretations": [
            {"id": "condition", "of": "basis", "kind": "structural", "reading": "Prerequisite.",
             "grounds": ["establish"]},
        ],
        "consequences": [{"id": "theorem", "from": "result"}],
    }
    argument = {"id": "argument.example", "claims": [
        {"statement": "C", "supports": [
            {"id": "support-proof", "derivation": {"id": "derivation.example", "unit": "theorem"}},
            {"id": "support-data", "type": "empirical", "evidence": "Figure 1"},
        ]},
    ]}
    failed = Target("study", "derivation.example", "establish")
    (impact,) = report_support_impact(
        {"study": [argument]}, failed, derivations={"study": [derivation]},
    )
    assert impact.lost[0].target == Target("study", "argument.example", "support-proof")
    assert impact.available[0].target == Target("study", "argument.example", "support-data")


def test_premise_must_name_a_claim_rather_than_a_proof_move() -> None:
    derivation = {"id": "derivation.example", "moves": [
        {"id": "move", "inputs": [], "outputs": []},
    ]}
    argument = {"id": "argument.example", "claims": [
        {"statement": "C", "supports": [
            {"id": "support-failed", "type": "empirical", "evidence": "Figure 1"},
            {"premises": [{"id": "derivation.example", "unit": "move"}]},
        ]},
    ]}
    failed = Target("study", "argument.example", "support-failed")
    with pytest.raises(ValueError, match="Premise must cite a claim"):
        report_support_impact(
            {"study": [argument]}, failed, derivations={"study": [derivation]},
        )


@pytest.mark.parametrize("reverse", [False, True])
def test_derivation_reference_cannot_name_an_argument_claim(reverse: bool) -> None:
    claims = [
        {"id": "c", "statement": "C", "supports": [
            {"id": "support-failed", "type": "empirical", "evidence": "Figure 1"},
            {"derivation": {"id": "argument.example", "unit": "d"}},
        ]},
        {"id": "d", "statement": "D", "supports": [
            {"type": "numerical", "evidence": "Figure 2"},
        ]},
    ]
    if reverse:
        claims.reverse()
    failed = Target("study", "argument.example", "support-failed")
    with pytest.raises(ValueError, match="must cite a consequence"):
        report_support_impact({"study": [{"id": "argument.example", "claims": claims}]}, failed)


def test_slot_ground_follows_its_introducing_move() -> None:
    proof = {
        "id": "derivation.example",
        "objects": [{"id": "parameter"}, {"id": "outcome"}],
        "slots": [{"symbol": "x", "introduced_by": "setup"}],
        "moves": [
            {"id": "setup", "inputs": [], "outputs": ["parameter"]},
            {"id": "derive", "inputs": [], "outputs": ["outcome"],
             "warrant": {"applies_because": "basis"}},
        ],
        "interpretations": [{"id": "basis", "of": "parameter", "grounds": ["x"]}],
        "consequences": [{"id": "result", "from": "outcome"}],
    }
    argument = {"id": "argument.example", "claims": [{"statement": "C", "supports": [
        {"id": "support-proof", "derivation": {"id": "derivation.example", "unit": "result"}},
        {"id": "support-data", "type": "empirical", "evidence": "Table 1"},
    ]}]}
    (without_data,) = report_support_impact(
        {"repo": [argument]}, Target("repo", "argument.example", "support-data"),
        derivations={"repo": [proof]},
    )
    assert [entry.target.unit for entry in without_data.available] == ["support-proof"]
    (without_setup,) = report_support_impact(
        {"repo": [argument]}, Target("repo", "derivation.example", "setup"),
        derivations={"repo": [proof]},
    )
    assert [entry.target.unit for entry in without_setup.lost] == ["support-proof"]

    proof["moves"][1]["inputs"] = [{"id": "argument.example", "unit": "support-data"}]
    with pytest.raises(ValueError, match="names a support"):
        report_support_impact(
            {"repo": [argument]}, Target("repo", "argument.example", "support-data"),
            derivations={"repo": [proof]},
        )

    proof["moves"][1]["inputs"] = []
    del proof["moves"][1]["warrant"]
    proof["consequences"][0]["principle"] = "basis"
    assert report_support_impact(
        {"repo": [argument]}, Target("repo", "derivation.example", "setup"),
        derivations={"repo": [proof]},
    ) == ()


def test_indirect_scope_uses_only_the_actual_dependencies() -> None:
    proof = {
        "id": "derivation.scope",
        "posits": [{"id": "p", "within": "case"}, {"id": "q"}],
        "objects": [{"id": name} for name in ("local", "free", "end")],
        "moves": [
            {"id": "derive", "inputs": ["p"], "outputs": ["local"]},
            {"id": "independent", "inputs": ["q"], "outputs": ["free"]},
            {"id": "finish", "inputs": ["free"], "outputs": ["end"]},
        ],
        "segments": [{"id": "case", "moves": ["derive", "independent"],
                      "inputs": ["p", "q"], "outputs": ["local", "free"]}],
        "consequences": [{"id": "result", "from": "end"}],
    }
    derivation_routes({"study": [proof]})
    proof["moves"][-1]["inputs"] = [{"id": proof["id"], "unit": "local"}]
    with pytest.raises(ValueError, match="finish.*p.*outside segment case"):
        derivation_routes({"study": [proof]})
    proof["moves"][-1]["inputs"] = ["free"]
    proof["moves"][0]["discharges"] = ["q"]
    with pytest.raises(ValueError, match="q.*scoped"):
        derivation_routes({"study": [proof]})


def test_nested_discharge_preserves_the_outer_assumption() -> None:
    proof = {
        "id": "derivation.nested",
        "posits": [{"id": "p", "within": "outer"}, {"id": "q", "within": "inner"}],
        "objects": [{"id": name} for name in ("local", "partial", "final")],
        "moves": [
            {"id": "derive", "inputs": ["p", "q"], "outputs": ["local"]},
            {"id": "close-inner", "inputs": ["local", "q"], "outputs": ["partial"], "discharges": ["q"]},
            {"id": "close-outer", "inputs": ["partial", "p"], "outputs": ["final"], "discharges": ["p"]},
        ],
        "segments": [
            {"id": "inner", "within": "outer", "moves": ["derive", "close-inner"],
             "inputs": ["p", "q"], "outputs": ["partial"]},
            {"id": "outer", "moves": ["close-outer"], "inputs": ["p"], "outputs": ["final"]},
        ],
        "consequences": [{"id": "result", "from": "final"}],
    }
    graph = derivation_routes({"study": [proof]})
    history = graph.upstream([Target("study", proof["id"], "result")])
    assert {Target("study", proof["id"], name) for name in ("p", "q")} <= history
    proof["consequences"][0]["from"] = "partial"
    with pytest.raises(ValueError, match="result.*p.*outside segment outer"):
        derivation_routes({"study": [proof]})
    proof["consequences"][0]["from"] = "final"
    proof["moves"][1]["inputs"] = ["local"]
    with pytest.raises(ValueError, match="q.*must be a premise"):
        derivation_routes({"study": [proof]})


def test_local_result_cannot_escape_through_another_record() -> None:
    proof = {
        "id": "derivation.local",
        "posits": [{"id": "p", "within": "case"}],
        "objects": [{"id": "x"}],
        "moves": [{"id": "derive", "inputs": ["p"], "outputs": ["x"]}],
        "segments": [{"id": "case", "inputs": ["p"], "outputs": ["x"], "moves": ["derive"]}],
    }
    ref = {"id": proof["id"], "unit": "x"}
    other = {"id": "derivation.other", "moves": [{"id": "use", "inputs": [ref], "outputs": []}]}
    with pytest.raises(ValueError, match="outside segment case"):
        derivation_routes({"study": [other, proof]})
    graph = {
        "id": "argument.other", "claims": [{"id": "claim", "kind": "proposition", "statement": "C"}],
        "reasonings": [{"id": "use", "relation": "supports", "premises": [{"premise": ref}],
                        "conclusion": "claim"}],
    }
    with pytest.raises(ValueError, match="outside segment case"):
        report_support_impact(
            {"study": [graph]}, Target("study", proof["id"], "derive"), derivations={"study": [proof]}
        )


def test_sibling_segment_cannot_use_a_scoped_posit() -> None:
    proof = {
        "id": "derivation.example",
        "posits": [{"id": "assumption", "within": "first"}],
        "segments": [
            {"id": "first", "inputs": [], "outputs": [], "moves": []},
            {"id": "second", "inputs": [], "outputs": [], "moves": ["prove"]},
        ],
        "moves": [{"id": "prove", "inputs": ["assumption"], "outputs": []}],
    }
    with pytest.raises(ValueError, match="assumption.*outside.*first"):
        report_support_impact(
            {}, Target("repo", "derivation.example", "prove"), derivations={"repo": [proof]}
        )
    proof["segments"][1]["within"] = "first"
    assert report_support_impact(
        {}, Target("repo", "derivation.example", "prove"), derivations={"repo": [proof]}
    ) == ()


def test_move_cannot_depend_on_a_warrant_about_itself() -> None:
    proof = {
        "id": "derivation.example",
        "moves": [{"id": "prove", "inputs": [], "outputs": [],
                   "warrant": {"applies_because": "basis"}}],
        "interpretations": [{"id": "basis", "of": "prove"}],
    }
    with pytest.raises(ValueError, match="prove.*warrant.*itself"):
        report_support_impact(
            {}, Target("repo", "derivation.example", "prove"), derivations={"repo": [proof]}
        )
