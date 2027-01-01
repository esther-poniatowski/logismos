"""Case completeness for two independent constructions and their joint result."""

from pathlib import Path

import pytest
import yaml
from anagraphe_read import Target
from logismos import ArgumentUnitKind, report_support_impact
from logismos.cli import main
from logismos.split import CASES, CLAIMS, GRAPH, split_issues
from logismos.workspace import open_argument_unit_resolver
from logismos.workspace import load_argument_workspace


@pytest.fixture
def graph() -> dict:
    """Supply a fixed example, a restricted rule and a transformed example."""
    dimensions = ["device", "input", "test"]
    claims = [
        {"id": "base", "kind": "construction", "statement": "The original device takes x.",
         "scope": [{"quantifier": "fixed", "objects": ["original", "x"]}]},
        {"id": "trial", "kind": "construction", "statement": "Use the reference test.",
         "scope": [{"quantifier": "fixed", "objects": ["reference"]}]},
        {"id": "adjusted", "kind": "construction", "statement": "The revised device takes x.",
         "scope": [{"quantifier": "fixed", "objects": ["revised", "x", "reference"]}]},
        {"id": "limit", "kind": "proposition", "statement": "The test is defined for this input."},
        {"id": "rule", "kind": "proposition", "statement": "The bound applies on the test domain.",
         "scope": [{"quantifier": "each", "variables": dimensions,
                    "extent": "restricted", "condition": "domain"}]},
        {"id": "open", "kind": "proposition", "statement": "The bound may extend further.",
         "scope": [{"quantifier": "each", "variables": dimensions, "extent": "undecided"}]},
        {"id": "first", "kind": "proposition", "statement": "One device exceeds the bound.",
         "scope": [{"quantifier": "some", "variables": dimensions,
                    "extent": "restricted", "condition": "domain"}]},
        {"id": "second", "kind": "proposition", "statement": "One device attains the bound.",
         "scope": [{"quantifier": "fixed", "objects": ["reference"]},
                   {"quantifier": "some", "variables": ["device", "input"], "extent": "unrestricted"}]},
        {"id": "summary", "kind": "proposition", "statement": "Both outcomes occur."},
        {"id": "summary-two", "kind": "proposition", "statement": "The outcomes can differ."},
    ]
    return {
        "_schema": "logismos:argument-graph@2", "id": "argument.example", "claims": claims,
        "variables": [{"id": name, "meaning": name} for name in dimensions],
        "objects": [
            {"id": "original", "variable": "device", "source": "base"},
            {"id": "revised", "variable": "device", "source": "adjusted"},
            {"id": "x", "variable": "input", "source": "base"},
            {"id": "reference", "variable": "test", "source": "trial"},
            {"id": "d", "variable": "device"}, {"id": "i", "variable": "input"},
            {"id": "t", "variable": "test"},
        ],
        "conditions": [{"id": "domain", "claim": "limit", "parameters": ["input", "test"]}],
        "reasonings": [
            {"id": "exceed", "relation": "supports", "use": "apply", "conclusion": "first",
             "result_case": ["original", "x", "reference"],
             "premises": [
                 {"premise": "base", "role": "witness", "case": ["original", "x"]},
                 {"premise": "trial", "role": "witness", "case": ["reference"]},
                 {"premise": "limit", "case": ["reference", "x"]},
                 {"premise": "rule", "case": ["original", "x", "reference"]},
             ]},
            {"id": "attain", "relation": "supports", "use": "apply", "conclusion": "second",
             "result_case": ["revised", "x", "reference"],
             "premises": [
                 {"premise": "base", "case": ["original", "x"]},
                 {"premise": "adjusted", "role": "witness", "case": ["revised", "x", "reference"]},
                 {"premise": "rule", "case": ["revised", "x", "reference"]},
             ]},
            {"id": "extend", "relation": "supports", "use": "apply", "conclusion": "open",
             "result_case": ["d", "i", "t"], "premises": [{"premise": "rule", "case": ["d", "i", "t"]}]},
            {"id": "combine", "relation": "supports", "use": "combine",
             "premises": ["first", "second"], "conclusion": "summary"},
            {"id": "combine-two", "relation": "supports", "use": "combine",
             "premises": [{"premise": "first"}, {"premise": "second"}], "conclusion": "summary-two"},
        ],
    }


def _report(graph: dict) -> tuple:
    """Exercise the reader that also supplies the CLI with dependencies."""
    return report_support_impact(
        {"audit": [graph]}, Target("audit", graph["id"], "adjusted"),
    )


def _workspace(root: Path, graph: dict):
    """Resolve the selected graph through the same registry as the CLI."""
    config = {
        "_schema": "anagraphe:configuration@4", "repository": {"id": "audit"},
        "targets": {"records": {"registry": "registry.yml"}},
    }
    (root / "anagraphe.yml").write_text(yaml.safe_dump(config))
    (root / "argument.yml").write_text(yaml.safe_dump(graph, sort_keys=False))
    return load_argument_workspace(root, Target(id=graph["id"]))


@pytest.fixture
def split_records(record_workspace: Path, graph: dict) -> dict:
    """Keep the original graph as the independent baseline for the linked records."""
    collection = {"_schema": CLAIMS, "id": "example.claims", "cases": {"id": "example.cases"},
                  "claims": graph["claims"]}
    def target(unit: str) -> dict:
        return {"id": collection["id"], "unit": unit}

    objects = [{**row, "source": target(row["source"])} if "source" in row else row
               for row in graph["objects"]]
    definitions = {"_schema": CASES, "id": "example.cases", "variables": graph["variables"],
                   "objects": objects, "conditions": [
                       {**row, "claim": target(row["claim"])} for row in graph["conditions"]
                   ]}
    for name, record in (("claims", collection), ("cases", definitions)):
        (record_workspace / f"{name}.yml").write_text(yaml.safe_dump(record))
    edges = []
    for edge in graph["reasonings"]:
        premises = []
        for item in edge["premises"]:
            entry = {"premise": item} if isinstance(item, str) else item
            premises.append({**entry, "premise": target(entry["premise"])})
        edges.append({**edge, "premises": premises, "conclusion": target(edge["conclusion"])})
    return {"_schema": GRAPH, "id": graph["id"], "claim_set": {"id": collection["id"]},
            "reasonings": edges}


def test_split_preserves_dependencies(record_workspace: Path, graph: dict, split_records: dict) -> None:
    workspace = _workspace(record_workspace, split_records)
    assert workspace.validate_references() == ()
    resolve = open_argument_unit_resolver(record_workspace)
    for group in ("claims", "reasonings"):
        for row in graph[group]:
            unit = row["id"]
            original = Target("audit", graph["id"], unit)
            expected = report_support_impact({"audit": [graph]}, original)
            assert workspace.support_impact(original) == expected
            if group == "claims":
                linked = Target(id="example.claims", unit=unit)
                assert resolve(linked) == resolve(original)
                assert workspace.support_impact(linked) == expected
    assert not split_issues(split_records, file=str(record_workspace / "argument.yml"))
    assert workspace.arguments["audit"][0]["claims"][5]["scope"][0]["extent"] == "undecided"


def test_split_checks_draft_across_files(record_workspace: Path, split_records: dict) -> None:
    _workspace(record_workspace, split_records)
    edge = split_records["reasonings"][1]
    edge["premises"][1]["case"][0] = "original"
    issues = split_issues(split_records, file=str(record_workspace / "argument.yml"))
    assert any(issue["path"] == "reasonings[1].premises[1].case" and "requires revised" in issue["message"]
               for issue in issues)
    edge["premises"][1]["premise"]["id"] = "other.claims"
    with pytest.raises(ValueError, match="outside the selected claims"):
        _workspace(record_workspace, split_records)


def test_split_requires_case_definitions(record_workspace: Path, split_records: dict) -> None:
    (record_workspace / "cases.yml").unlink()
    with pytest.raises(ValueError, match=CASES):
        _workspace(record_workspace, split_records)


@pytest.fixture(params=["logismos:derivation@1", "logismos:derivation-detail@1"])
def result_graph(request: pytest.FixtureRequest, record_workspace: Path) -> dict:
    """Give the same count a proof and an independent tally under both proof formats."""
    proof_id = "derivation.count"
    proof = {
        "_schema": request.param, "id": proof_id, "type": "derivation",
        "posits": [{"id": "inventory", "statement": "Two red and three blue tokens."}],
        "objects": [
            {"id": "groups", "reading": "The colors partition the tray."},
            {"id": "sum", "reading": "The total is 2 + 3 = 5."},
        ],
        "moves": [
            {"id": "partition", "kind": "deduction", "warrant": {"source": "color", "error": "exact"}},
            {"id": "add", "kind": "deduction", "warrant": {"source": "addition", "error": "exact"}},
        ],
        "consequences": [{"id": "total"}],
    }
    if request.param == "logismos:derivation@1":
        proof["moves"][0].update(inputs=["inventory"], outputs=["groups"])
        proof["moves"][1].update(inputs=["groups"], outputs=["sum"])
        proof["consequences"][0]["from"] = "sum"
    else:
        proof["argument"] = {"id": "argument.count"}
        links = {
            "_schema": "logismos:argument-graph@1", "id": "argument.count", "claims": [],
            "reasonings": [
                {"id": step, "relation": "supports",
                 "premises": [{"premise": {"id": proof_id, "unit": source}}],
                 "conclusion": {"id": proof_id, "unit": output}}
                for step, source, output in (
                    ("partition", "inventory", "groups"), ("add", "groups", "sum"),
                    ("total", "sum", "total"),
                )
            ],
        }
        (record_workspace / "proof-graph.yml").write_text(yaml.safe_dump(links))
    (record_workspace / "proof.yml").write_text(yaml.safe_dump(proof))
    cases = {"_schema": CASES, "id": "cases.tray", "variables": [], "objects": [], "conditions": []}
    claims = {
        "_schema": CLAIMS, "id": "claims.tray", "cases": {"id": cases["id"]},
        "claims": [
            {"id": "five", "kind": "proposition", "statement": "The tray contains five tokens."},
            {"id": "tally", "kind": "observation", "statement": "A separate count gave five."},
        ],
    }
    for name, record in (("claims", claims), ("cases", cases)):
        (record_workspace / f"{name}.yml").write_text(yaml.safe_dump(record))
    return {
        "_schema": "logismos:argument-graph@4", "id": "argument.tray", "claim_set": {"id": claims["id"]},
        "reasonings": [
            {"id": "from-proof", "relation": "supports", "use": "combine",
             "premises": [{"premise": {"id": proof_id, "unit": "total"}}],
             "conclusion": {"id": claims["id"], "unit": "five"}},
            {"id": "from-count", "relation": "supports",
             "premises": [{"premise": {"id": claims["id"], "unit": "tally"}}],
             "conclusion": {"id": claims["id"], "unit": "five"}},
        ],
    }


@pytest.fixture
def repeated_graph(record_workspace: Path, result_graph: dict) -> dict:
    """Cite the same result twice, once with an explicit repository."""
    path = record_workspace / "claims.yml"
    claims = yaml.safe_load(path.read_text())
    claims["claims"].append({
        "id": "enough", "kind": "proposition", "statement": "The tray contains at least four tokens.",
    })
    path.write_text(yaml.safe_dump(claims))
    result_graph["reasonings"].append({
        "id": "from-total", "relation": "supports", "use": "combine",
        "premises": [{"premise": {"repository": "audit", "id": "derivation.count", "unit": "total"}}],
        "conclusion": {"id": "claims.tray", "unit": "enough"},
    })
    return result_graph


def _check_citation_errors(
    root: Path, graph: dict, capsys: pytest.CaptureFixture[str], expected: dict[str, str],
) -> None:
    """Compare the draft diagnostics with the CLI reading the same graph after saving."""
    file = root / "argument.yml"
    saved = file.read_bytes()
    issues = split_issues(graph, file=str(file))
    assert file.read_bytes() == saved
    file.write_text(yaml.safe_dump(graph))
    with pytest.raises(SystemExit) as failure:
        main(["support-impact", "argument.tray", "derivation.count#partition", "--root", str(root)])
    assert failure.value.code == 2
    output = capsys.readouterr()
    assert not output.out
    assert [issue["path"] for issue in issues] == list(expected)
    for issue in issues:
        assert issue["severity"] == "error"
        assert expected[issue["path"]] in issue["message"]
        assert issue["message"] in output.err


@pytest.mark.parametrize("defect", ["missing", "malformed", "dependency", "duplicate"])
def test_split_flags_every_citation_to_a_defective_proof(
    record_workspace: Path, repeated_graph: dict, capsys: pytest.CaptureFixture[str], defect: str,
) -> None:
    """A proof-wide defect affects both citations and leaves the tally alone."""
    draft = {**repeated_graph, "reasonings": repeated_graph["reasonings"][1:2]}
    _workspace(record_workspace, draft)
    path = record_workspace / "proof.yml"
    proof = yaml.safe_load(path.read_text())
    if defect == "missing":
        path.unlink()
        expected = "expected logismos:derivation@1 or logismos:derivation-detail@1"
    else:
        if defect == "malformed":
            proof["moves"][0]["warrant"]["error"] = "invalid"
            expected = "moves.0.warrant.error"
        elif defect == "duplicate":
            proof["moves"].append(proof["moves"][0].copy())
            expected = "duplicate step" if "argument" in proof else "Duplicate derivation unit"
        elif "argument" in proof:
            proof["argument"] = {"id": "argument.missing"}
            expected = "argument.missing"
        else:
            proof["moves"][0]["inputs"] = ["absent"]
            expected = "moves[0].inputs[0] names 'absent'"
        path.write_text(yaml.safe_dump(proof))
    assert not split_issues(draft, file=str(record_workspace / "argument.yml"))
    _check_citation_errors(record_workspace, repeated_graph, capsys, {
        "reasonings[0].premises[0].premise": expected,
        "reasonings[2].premises[0].premise": expected,
    })


@pytest.mark.parametrize("units", [
    ("absent", "absent"), ("groups", "groups"), ("total", "absent"),
    ("absent", "total"), ("groups", "absent"),
])
def test_split_flags_only_invalid_result_citations(
    record_workspace: Path, repeated_graph: dict, capsys: pytest.CaptureFixture[str], units: tuple[str, str],
) -> None:
    """The validity of one result reference does not depend on the other citation."""
    _workspace(record_workspace, repeated_graph)
    expected = {}
    for index, unit in zip((0, 2), units, strict=True):
        repeated_graph["reasonings"][index]["premises"][0]["premise"]["unit"] = unit
        if unit != "total":
            expected[f"reasonings[{index}].premises[0].premise"] = f"unit: {unit}"
    _check_citation_errors(record_workspace, repeated_graph, capsys, expected)


@pytest.mark.parametrize("step", ["partition", "add"])
def test_split_repeated_result_preserves_independent_support(
    record_workspace: Path, repeated_graph: dict, capsys: pytest.CaptureFixture[str], step: str,
) -> None:
    """Both uses of the total depend on the step, but the independent count survives."""
    workspace = _workspace(record_workspace, repeated_graph)
    assert not split_issues(repeated_graph, file=str(record_workspace / "argument.yml"))
    assert len(workspace.derivations["audit"]) == 1
    main(["support-impact", "argument.tray", f"derivation.count#{step}", "--root", str(record_workspace)])
    assert capsys.readouterr().out == (
        "five · The tray contains five tokens.\n"
        "  blocked: from-proof\n"
        "  still available: from-count\n"
        "  unresolved: none recorded\n"
        "enough · The tray contains at least four tokens.\n"
        "  blocked: from-total\n"
        "  still available: none recorded\n"
        "  unresolved: none recorded\n"
    )


def test_split_distinguishes_results_of_one_proof(
    record_workspace: Path, repeated_graph: dict, capsys: pytest.CaptureFixture[str],
) -> None:
    """The partition result precedes the addition and survives its rejection."""
    path = record_workspace / "proof.yml"
    proof = yaml.safe_load(path.read_text())
    result = {"id": "partitioned"}
    if "argument" in proof:
        links = record_workspace / "proof-graph.yml"
        graph = yaml.safe_load(links.read_text())
        graph["reasonings"].append({
            "id": "partitioned", "relation": "supports",
            "premises": [{"premise": {"id": proof["id"], "unit": "groups"}}],
            "conclusion": {"id": proof["id"], "unit": "partitioned"},
        })
        links.write_text(yaml.safe_dump(graph))
    else:
        result["from"] = "groups"
    proof["consequences"].append(result)
    path.write_text(yaml.safe_dump(proof))
    claims_path = record_workspace / "claims.yml"
    claims = yaml.safe_load(claims_path.read_text())
    claims["claims"][-1].update(id="colored", statement="The tray can be partitioned by color.")
    claims_path.write_text(yaml.safe_dump(claims))
    edge = repeated_graph["reasonings"][2]
    edge["id"] = "from-partition"
    edge["conclusion"]["unit"] = "colored"
    edge["premises"][0]["premise"]["unit"] = "partitioned"
    _workspace(record_workspace, repeated_graph)
    assert not split_issues(repeated_graph, file=str(record_workspace / "argument.yml"))
    for step in ("partition", "add"):
        main(["support-impact", "argument.tray", f"derivation.count#{step}", "--root", str(record_workspace)])
        output = capsys.readouterr().out
        assert "blocked: from-proof\n  still available: from-count" in output
        assert ("blocked: from-partition" in output) == (step == "partition")
    edge["premises"][0]["premise"]["unit"] = "absent"
    _check_citation_errors(record_workspace, repeated_graph, capsys, {
        "reasonings[2].premises[0].premise": "unit: absent",
    })


def test_split_premise_rejects_same_label_in_another_set(record_workspace: Path, result_graph: dict) -> None:
    """An identical unit label in a second claim set does not identify a premise of this graph."""
    other = yaml.safe_load((record_workspace / "claims.yml").read_text())
    other["id"] = "claims.other"
    (record_workspace / "other.yml").write_text(yaml.safe_dump(other))
    result_graph["reasonings"][1]["premises"][0]["premise"]["id"] = other["id"]
    with pytest.raises(ValueError, match=r"claims\.other.*expected logismos:derivation@1"):
        _workspace(record_workspace, result_graph)
    issues = split_issues(result_graph, file=str(record_workspace / "argument.yml"))
    assert any("claims.other" in issue["message"] and issue["severity"] == "error" for issue in issues)


def test_split_checks_cited_proof_in_draft(
    record_workspace: Path, result_graph: dict, capsys: pytest.CaptureFixture[str],
) -> None:
    """A declared result still needs a readable proof, including its graph when linked."""
    draft = {**result_graph, "reasonings": result_graph["reasonings"][1:]}
    _workspace(record_workspace, draft)
    path = record_workspace / "proof.yml"
    proof = yaml.safe_load(path.read_text())
    if proof["_schema"] == "logismos:derivation@1":
        proof["moves"][0]["inputs"] = ["absent"]
        expected = "moves[0].inputs[0] names 'absent'"
    else:
        proof["argument"] = {"id": "argument.missing"}
        expected = "argument.missing"
    path.write_text(yaml.safe_dump(proof))

    file = record_workspace / "argument.yml"
    assert not split_issues(draft, file=str(file))
    issues = split_issues(result_graph, file=str(file))
    assert yaml.safe_load(file.read_text()) == draft

    file.write_text(yaml.safe_dump(result_graph))
    with pytest.raises(SystemExit) as failure:
        main(["support-impact", "argument.tray", "derivation.count#partition", "--root", str(record_workspace)])
    assert failure.value.code == 2
    output = capsys.readouterr()
    assert not output.out
    assert expected in output.err
    assert len(issues) == 1
    assert issues[0]["severity"] == "error"
    assert issues[0]["path"] == "reasonings[0].premises[0].premise"
    assert issues[0]["message"] in output.err
    assert expected in issues[0]["message"]


def test_split_result_preserves_independent_support(
    record_workspace: Path, result_graph: dict, capsys: pytest.CaptureFixture[str],
) -> None:
    """Reject an upstream step, then the independent count, through the same reader."""
    workspace = _workspace(record_workspace, result_graph)
    assert workspace.validate_references() == ()
    assert not split_issues(result_graph, file=str(record_workspace / "argument.yml"))
    resolve = open_argument_unit_resolver(record_workspace)
    assert resolve(Target(id="argument.tray", unit="from-proof")) is ArgumentUnitKind.REASONING
    for target, lost, available in (
        (Target(id="derivation.count", unit="partition"), "from-proof", "from-count"),
        (Target(id="claims.tray", unit="tally"), "from-count", "from-proof"),
    ):
        (impact,) = workspace.support_impact(target)
        assert impact.claim == Target("audit", "argument.tray", "five")
        assert [route.target.unit for route in impact.lost] == [lost]
        assert [route.target.unit for route in impact.available] == [available]
        assert not impact.unresolved
    main(["support-impact", "argument.tray", "derivation.count#partition", "--root", str(record_workspace)])
    assert capsys.readouterr().out == (
        "five · The tray contains five tokens.\n"
        "  blocked: from-proof\n"
        "  still available: from-count\n"
        "  unresolved: none recorded\n"
    )


@pytest.mark.parametrize("unit", ["partition", "groups", "inventory", "absent"])
def test_split_result_must_name_a_consequence(record_workspace: Path, result_graph: dict, unit: str) -> None:
    """A step, intermediate object, assumption or missing unit cannot stand for a result."""
    result_graph["reasonings"][0]["premises"][0]["premise"]["unit"] = unit
    with pytest.raises(ValueError, match="consequence"):
        _workspace(record_workspace, result_graph)
    issues = split_issues(result_graph, file=str(record_workspace / "argument.yml"))
    assert any("consequence" in issue["message"] for issue in issues)


def test_split_result_cannot_be_a_conclusion(record_workspace: Path, result_graph: dict) -> None:
    """Only the selected claims can be conclusions, even when the proof exists."""
    edge = result_graph["reasonings"][0]
    edge["conclusion"] = edge["premises"][0]["premise"]
    with pytest.raises(ValueError, match="outside the selected claims"):
        _workspace(record_workspace, result_graph)


def test_older_split_contract_keeps_claim_only_premises(record_workspace: Path, result_graph: dict) -> None:
    """A result citation requires the contract that admits it."""
    result_graph["_schema"] = GRAPH
    with pytest.raises(ValueError, match="outside the selected claims"):
        _workspace(record_workspace, result_graph)


def test_structured_graph_in_workspace(record_workspace: Path, graph: dict) -> None:
    """Both readers follow the same witnesses and preserve the independent result."""
    workspace = _workspace(record_workspace, graph)
    assert workspace.validate_references() == ()
    assert workspace.support_impact(Target(id=graph["id"], unit="adjusted")) == _report(graph)
    graph["reasonings"][0]["premises"][0]["case"] = ["revised", "x"]
    with pytest.raises(ValueError, match="requires original"):
        _workspace(record_workspace, graph).validate_references()


@pytest.mark.parametrize("group", [
    {"quantifier": "fixed", "variables": ["device"]},
    {"quantifier": "some", "variables": ["device"]},
    {"quantifier": "each", "variables": ["device"], "extent": "restricted"},
    {"quantifier": "each", "variables": ["device"], "extent": "undecided", "condition": "domain"},
])
def test_scope_shape(record_workspace: Path, graph: dict, group: dict) -> None:
    """Reject missing or incompatible fields before tracing a case."""
    graph["claims"][0]["scope"] = [group]
    with pytest.raises(ValueError, match=r"claims\.0\.scope\.0"):
        _workspace(record_workspace, graph)


def test_role_choices_follow_each_graph(record_workspace: Path, graph: dict) -> None:
    """A linked graph retains its own role declarations across contract versions."""
    original = {
        "_schema": "logismos:argument-graph@1", "id": "argument.original",
        "claims": [{"id": "prior", "kind": "construction", "statement": "A device.", "scope": "A trial."}],
        "reasonings": [],
    }
    (record_workspace / "original.yml").write_text(yaml.safe_dump(original))
    graph["reasonings"][-1]["premises"].append({"premise": {"id": original["id"], "unit": "prior"}})
    assert _workspace(record_workspace, graph).validate_references() == ()
    graph["reasonings"][1]["premises"][0]["role"] = "assumption"
    with pytest.raises(ValueError, match="assumption.*construction"):
        _workspace(record_workspace, graph).validate_references()


def test_whole_results_keep_separate_witnesses(graph: dict) -> None:
    """The two independent devices may share an input without sharing an identity."""
    assert [item.claim.unit for item in _report(graph)] == ["second", "summary", "summary-two"]
    assert graph["claims"][5]["scope"][0]["extent"] == "undecided"


@pytest.mark.parametrize(("edge", "premise", "selection", "missing"), [
    (0, 2, ["reference"], "input"),
    (0, 3, None, "device"),
    (1, 0, ["x"], "device"),
    (1, None, None, "device"),
    (1, 2, ["revised"], "input"),
    (1, None, ["revised", "x"], "test"),
    (0, 1, None, "test"),
])
def test_omissions(graph: dict, edge: int, premise: int | None,
                   selection: list[str] | None, missing: str) -> None:
    """A missing field and a partial selection both leave a required variable unbound."""
    row = graph["reasonings"][edge]
    target, key = (row, "result_case") if premise is None else (row["premises"][premise], "case")
    if selection is None:
        del target[key]
    else:
        target[key] = selection
    with pytest.raises(ValueError, match=missing):
        _report(graph)


@pytest.mark.parametrize(("edge", "premise", "selection", "diagnostic"), [
    (0, 0, ["revised", "x"], "original"),
    (0, 3, ["revised", "x", "reference"], "original"),
    (1, 2, ["revised", "original", "x", "reference"], "device"),
    (1, None, ["original", "x", "reference"], "revised"),
    (1, None, ["revised", "x", "t"], "reference"),
    (1, 0, ["original", "i"], "x"),
    (3, None, ["original", "x", "reference"], "requires apply"),
    (4, 0, ["original", "x", "reference"], "requires apply"),
])
def test_case_conflicts(graph: dict, edge: int, premise: int | None,
                        selection: list[str], diagnostic: str) -> None:
    """Reject substitutions, competing identities and a case attached to a whole result."""
    row = graph["reasonings"][edge]
    target, key = (row, "result_case") if premise is None else (row["premises"][premise], "case")
    target[key] = selection
    with pytest.raises(ValueError, match=diagnostic):
        _report(graph)


def test_witness_must_supply_the_selected_device(graph: dict) -> None:
    """The presence of the original construction alone cannot supply its revision."""
    del graph["reasonings"][1]["premises"][1]["role"]
    with pytest.raises(ValueError, match="witness"):
        _report(graph)


@pytest.fixture
def assumed_case(graph: dict) -> dict:
    """Choose a device and input for a test assumed to satisfy the domain restriction."""
    row = graph["reasonings"][0]
    del row["premises"][1]
    row["premises"][1] = {"premise": "limit", "role": "assumption", "case": ["t", "x"]}
    row["premises"][2]["case"] = ["original", "x", "t"]
    row["result_case"] = ["original", "x", "t"]
    return graph


def test_restricted_parameter_from_assumption(record_workspace: Path, assumed_case: dict) -> None:
    """A general test can be assumed admissible without citing a particular test construction."""
    workspace = _workspace(record_workspace, assumed_case)
    assert workspace.validate_references() == ()
    assert workspace.support_impact(Target(id=assumed_case["id"], unit="trial")) == ()
    affected = workspace.support_impact(Target(id=assumed_case["id"], unit="limit"))
    assert [item.claim.unit for item in affected] == ["first", "summary", "summary-two"]


@pytest.mark.parametrize("change", ["absent", "unmarked", "unrelated", "unrestricted", "constructed"])
def test_assumption_cannot_replace_a_witness(assumed_case: dict, change: str) -> None:
    """Only the declared restriction can supply its own general parameters."""
    row = assumed_case["reasonings"][0]
    if change == "absent":
        del row["premises"][1]
    elif change == "unmarked":
        del row["premises"][1]["role"]
    elif change == "unrelated":
        row["premises"][2]["role"] = "assumption"
        del row["premises"][1]
    elif change == "unrestricted":
        scope = assumed_case["claims"][6]["scope"][0]
        del scope["condition"]
        scope["extent"] = "unrestricted"
    else:
        for case in [row["result_case"], *(p["case"] for p in row["premises"])]:
            if "t" in case:
                case[case.index("t")] = "reference"
    with pytest.raises(ValueError, match="witness for test"):
        _report(assumed_case)


def test_assumption_must_match_the_selected_case(assumed_case: dict) -> None:
    """The restriction must apply to the same test and input as the conclusion."""
    assumed_case["reasonings"][0]["premises"][1]["case"] = ["reference", "x"]
    with pytest.raises(ValueError, match="limit must use t for test"):
        _report(assumed_case)


def test_restriction_cannot_supply_an_unmentioned_variable(assumed_case: dict) -> None:
    """The admissible test does not supply a device."""
    del assumed_case["reasonings"][0]["premises"][0]["role"]
    with pytest.raises(ValueError, match="witness for device"):
        _report(assumed_case)


def test_condition_requires_available_parameters(graph: dict) -> None:
    """The restriction cannot depend on a variable introduced by a later group."""
    graph["claims"][4]["scope"] = [
        {"quantifier": "each", "variables": ["input"], "extent": "restricted", "condition": "domain"},
        {"quantifier": "each", "variables": ["test"], "extent": "unrestricted"},
    ]
    with pytest.raises(ValueError, match="test"):
        _report(graph)


def test_qualified_local_premise_requires_its_case(graph: dict) -> None:
    """Changing the spelling of a local reference preserves its requirements."""
    premise = graph["reasonings"][0]["premises"][2]
    premise["premise"] = {"id": graph["id"], "unit": "limit"}
    del premise["case"]
    with pytest.raises(ValueError, match="input"):
        _report(graph)


def test_diagnostics_name_the_omitted_fields(graph: dict) -> None:
    """The form receives all omissions, including fields absent from the source."""
    from logismos import case_issues

    del graph["reasonings"][0]["premises"][3]["case"]
    del graph["reasonings"][1]["result_case"]
    issues = case_issues(graph)
    assert {issue["path"] for issue in issues} == {
        "reasonings[0].premises[3].case", "reasonings[1].result_case",
    }
    assert all(issue["severity"] == "error" and "device" in issue["message"] for issue in issues)


def test_condition_cannot_restrict_itself(graph: dict) -> None:
    """The predicate cannot be the source of its own restriction."""
    graph["conditions"][0]["claim"] = "rule"
    with pytest.raises(ValueError, match="itself"):
        _report(graph)


def test_case_cannot_bypass_a_missing_scope(graph: dict) -> None:
    """An application requires a declaration even when the selection is also missing."""
    del graph["claims"][7]["scope"]
    del graph["reasonings"][1]["result_case"]
    with pytest.raises(ValueError, match="scope"):
        _report(graph)


def test_competing_witnesses_are_not_one_device(graph: dict) -> None:
    """Distinct fixed devices can be premises, but cannot both witness one variable."""
    graph["reasonings"][1]["premises"][0]["role"] = "witness"
    with pytest.raises(ValueError, match="original"):
        _report(graph)


def test_missing_case_on_shorthand_premise(graph: dict) -> None:
    """The shorthand spelling cannot bypass a required case."""
    graph["reasonings"][0]["premises"][3] = "rule"
    with pytest.raises(ValueError, match="device"):
        _report(graph)


def test_draft_with_missing_object_declaration(graph: dict) -> None:
    """Missing declarations must yield diagnostics while a record is being edited."""
    from logismos import case_issues

    graph["objects"][0]["variable"] = None
    issues = case_issues(graph, instance=graph, path="", file="argument.yml")
    assert any("original" in issue["message"] for issue in issues)
