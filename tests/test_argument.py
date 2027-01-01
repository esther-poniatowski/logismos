"""Conformance cases for addressable brief arguments."""

from copy import deepcopy
from pathlib import Path
import subprocess
import sys

import pytest
import yaml
from anagraphe_read import ADDRESSING_ID, Target, addressing_schema
from logismos.cli import main
from logismos.workspace import load_argument_workspace, load_derivation, open_argument_unit_resolver
from logismos import ArgumentUnitKind
from jsonschema import Draft202012Validator
from referencing import Registry, Resource


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = "logismos:argument@1"
GRAPH = "logismos:argument-graph@1"
BASE = {"_schema": CONTRACT, "id": "argument.result"}
MEASUREMENT = {"id": "argument.measurement", "unit": "measured-effect"}
SIMULATION = {"id": "argument.result", "unit": "support-simulation"}


def test_argument_graph_declares_navigation_for_both_premise_forms() -> None:
    """Keep the direction of a link independent of the presence of annotations."""
    schema = yaml.safe_load((ROOT / "schemas/argument-graph.v1.schema.yml").read_text())
    nodes = schema["properties"]["claims"]
    edges = schema["properties"]["reasonings"]
    assert nodes["x-graph-role"] == "nodes"
    assert edges["x-graph-role"] == "edges"
    assert nodes["items"]["properties"]["id"]["x-graph-role"] == "node-id"
    fields = edges["items"]["properties"]
    assert fields["conclusion"]["x-graph-role"] == "edge-target"
    assert fields["relation"]["x-graph-role"] == "edge-kind"
    assert fields["applies_when"]["x-graph-role"] == "edge-label"
    short, annotated = schema["$defs"]["premise"]["oneOf"]
    assert short["x-graph-role"] == "edge-source"
    assert annotated["properties"]["premise"]["x-graph-role"] == "edge-source"


def test_split_graph_declares_inline_premise_selector() -> None:
    """A standalone target needs an explicit control to select a record and unit together."""
    schema = yaml.safe_load((ROOT / "schemas/argument-graph.v4.schema.yml").read_text())
    premise = schema["$defs"]["premise"]["properties"]["premise"]
    assert premise["x-kind"] == "target-reference"
    assert premise["x-target-contract"] == [
        "logismos:claims@1", "logismos:derivation@1", "logismos:derivation-detail@1",
    ]
    assert premise["x-target-records"] == {"logismos:claims@1": "claim_set"}
    assert premise["x-target-collections"] == {
        "logismos:claims@1": ["claims"],
        "logismos:derivation@1": ["consequences"],
        "logismos:derivation-detail@1": ["consequences"],
    }


def test_argument_shape() -> None:
    """Check reference shape and preserve evidence-only authoring."""
    schema = yaml.safe_load((ROOT / "schemas/argument.v1.schema.yml").read_text())
    Draft202012Validator.check_schema(schema)
    registry = Registry().with_resource(ADDRESSING_ID, Resource.from_contents(addressing_schema()))
    observation = yaml.safe_load((ROOT / "schemas/observation.v1.schema.yml").read_text())
    registry = registry.with_resource(observation["$id"], Resource.from_contents(observation))
    validator = Draft202012Validator(schema, registry=registry)

    def accepts(support: dict) -> bool:
        return validator.is_valid({**BASE, "claims": [{"statement": "C", "supports": [support]}]})

    for premise in ({"id": "argument.measurement"}, {"unit": "measured-effect"}):
        assert not accepts({"inputs": [{"premise": premise}]})
    assert not accepts({"inputs": [{"citation": {}}]})
    assert not accepts({"inputs": [{"citation": {"source": " "}}]})
    assert not accepts({"inputs": []})
    assert accepts({"inputs": [], "justification": "A counterexample."})
    assert accepts({"inputs": [{"citation": {"source": "Figure 2"}}]})
    assert accepts({"inputs": [{"citation": {"observation": "The signal dissociates."}}]})
    assert accepts({"inputs": [{"premise": MEASUREMENT}]})


@pytest.fixture
def argument_workspace(record_workspace: Path) -> Path:
    """Add the review and the measurement it cites to a schema-bound repository."""
    def write(path: str, data: object) -> None:
        (record_workspace / path).write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    write("schemas/review.schema.yml", {
        "type": "object",
        "properties": {
            "_schema": {"const": "test:review@1"},
            "target": {
                "$ref": f"{ADDRESSING_ID}#/$defs/target",
                "x-target-contract": [CONTRACT],
            },
        },
    })
    registry = yaml.safe_load((record_workspace / "registry.yml").read_text(encoding="utf-8"))
    registry["schemas"]["test:review@1"] = "schemas/review.schema.yml"
    write("registry.yml", registry)
    write("anagraphe.yml", {
        "_schema": "anagraphe:configuration@4",
        "repository": {"id": "review-fixture"},
        "targets": {"records": {"registry": "registry.yml"}},
    })
    write("measurement.yml", {
        "_schema": CONTRACT,
        "id": MEASUREMENT["id"],
        "claims": [{"id": MEASUREMENT["unit"], "statement": "A measurement shows effect P.", "supports": []}],
    })
    write("review.yml", {"_schema": "test:review@1", "target": SIMULATION})
    return record_workspace


@pytest.mark.parametrize("kind,role,allowed", [
    ("proposition", "definition", True), ("proposition", "assumption", True),
    ("posit", "definition", False), ("posit", "assumption", True),
    ("observation", "definition", False), ("observation", "assumption", False),
    ("measurement", "assumption", False), ("construction", "definition", False),
])
def test_role_admission_follows_the_schema(kind: str, role: str, allowed: bool) -> None:
    from logismos.premises import premise_targets

    graph = Target("study", "argument.example")
    unit = Target("study", "argument.example", "input")
    premises = [{"premise": "input", "role": role}]
    if allowed:
        assert premise_targets(graph, "infer", premises, {unit: kind}) == (unit,)
    else:
        with pytest.raises(ValueError, match=kind):
            premise_targets(graph, "infer", premises, {unit: kind})


def test_changed_role_declaration_controls_validation(argument_workspace: Path) -> None:
    schema_path = argument_workspace / "schemas/argument-graph.v1.schema.yml"
    schema = yaml.safe_load(schema_path.read_text())
    role = schema["$defs"]["premise-role"]
    role["x-unit-choices"]["by_kind"]["proposition"] = ["definition"]
    schema_path.write_text(yaml.safe_dump(schema))
    graph = {
        "_schema": GRAPH, "id": "argument.test",
        "claims": [
            {"id": "a", "kind": "proposition", "statement": "A."},
            {"id": "b", "kind": "proposition", "statement": "B."},
        ],
        "reasonings": [{
            "id": "infer", "relation": "supports", "conclusion": "b",
            "premises": [{"premise": "a", "role": "assumption"}],
        }],
    }
    (argument_workspace / "graph.yml").write_text(yaml.safe_dump(graph))
    workspace = load_argument_workspace(argument_workspace, Target(id=graph["id"]))
    with pytest.raises(ValueError, match="assumption"):
        workspace.support_impact(Target(id=graph["id"], unit="a"))


@pytest.mark.parametrize("role", ["definition", "assumption"])
@pytest.mark.parametrize("origin", ["stated", "supplied"])
@pytest.mark.parametrize("presentation", ["formal", "prose", "asserted"])
def test_premise_use_and_presentation_are_independent(
    argument_workspace: Path, role: str, origin: str, presentation: str,
) -> None:
    """A premise can be used differently in another inference without copying the claim."""
    graph = {
        "_schema": GRAPH, "id": "argument.run",
        "claims": [
            {"id": "rule", "kind": "proposition", "statement": "Short runs last under ten seconds."},
            {"id": "duration", "kind": "observation", "statement": "The run lasted nine seconds."},
            {"id": "short", "kind": "proposition", "statement": "The run was short."},
        ],
        "reasonings": [{
            "id": "classify", "relation": "supports", "method": "analytical",
            "premises": [{"premise": "rule", "role": role, "origin": origin}, "duration"],
            "conclusion": "short", "presentation": presentation,
        }, {
            "id": "alternate", "relation": "supports",
            "premises": [{"premise": "duration", "origin": "stated"}], "conclusion": "short",
        }],
    }
    path = argument_workspace / "graph.yml"
    path.write_text(yaml.safe_dump(graph))
    workspace = load_argument_workspace(argument_workspace, Target(id=graph["id"]))
    assert workspace.arguments[workspace.argument.repository] == [graph]
    impact, = workspace.support_impact(Target(id=graph["id"], unit="rule"))
    assert [row.target.unit for row in impact.lost] == ["classify"]
    assert [row.target.unit for row in impact.available] == ["alternate"]
    graph["reasonings"][0]["premises"].append({"premise": {"id": graph["id"], "unit": "rule"}})
    path.write_text(yaml.safe_dump(graph))
    with pytest.raises(ValueError, match="duplicate premise"):
        workspace = load_argument_workspace(argument_workspace, Target(id=graph["id"]))
        workspace.support_impact(Target(id=graph["id"], unit="rule"))


@pytest.mark.parametrize("premise", [
    {"id": "argument.example", "unit": "A"}, {"premise": "A", "role": "witness"},
    {"premise": "A", "origin": "implicit"}, {"premise": "A", "origin": "stated", "verdict": "met"},
    {"role": "definition"}, {"premise": {"id": "argument.other"}, "origin": "stated"},
])
def test_invalid_annotations_do_not_pass_as_references(argument_workspace: Path, premise: dict) -> None:
    graph = {
        "_schema": GRAPH, "id": "argument.example",
        "claims": [{"id": name, "kind": "proposition", "statement": name} for name in "AB"],
        "reasonings": [{"id": "link", "relation": "supports", "premises": [premise], "conclusion": "B"}],
    }
    (argument_workspace / "graph.yml").write_text(yaml.safe_dump(graph))
    with pytest.raises(ValueError, match="premises"):
        load_argument_workspace(argument_workspace, Target(id=graph["id"]))


def test_annotated_reference_resolves_its_claim_kind(argument_workspace: Path) -> None:
    source = {
        "_schema": GRAPH, "id": "argument.source",
        "claims": [{"id": "seen", "kind": "observation", "statement": "The light flashed."}],
        "reasonings": [],
    }
    premise = {"premise": {"id": source["id"], "unit": "seen"}, "origin": "stated"}
    graph = {
        "_schema": GRAPH, "id": "argument.result-graph",
        "claims": [{"id": "signal", "kind": "proposition", "statement": "A signal was sent."}],
        "reasonings": [{"id": "infer", "relation": "supports", "premises": [premise], "conclusion": "signal"}],
    }
    (argument_workspace / "source.yml").write_text(yaml.safe_dump(source))
    path = argument_workspace / "graph.yml"
    path.write_text(yaml.safe_dump(graph))
    failed = Target(id=source["id"], unit="seen")
    workspace = load_argument_workspace(argument_workspace, Target(id=graph["id"]))
    assert [item.claim.unit for item in workspace.support_impact(failed)] == ["signal"]
    premise["role"] = "definition"
    path.write_text(yaml.safe_dump(graph))
    with pytest.raises(ValueError, match="definition.*observation"):
        workspace = load_argument_workspace(argument_workspace, Target(id=graph["id"]))
        workspace.support_impact(failed)


def test_the_same_premise_can_change_role_and_origin_between_reasonings(
    argument_workspace: Path,
) -> None:
    graph = {
        "_schema": GRAPH, "id": "argument.threshold",
        "claims": [{"id": name, "kind": "proposition", "statement": name} for name in "ABC"],
        "reasonings": [
            {"id": "first", "relation": "supports", "premises": [
                {"premise": "A", "role": "definition", "origin": "stated"}
            ], "conclusion": "B", "presentation": "formal"},
            {"id": "second", "relation": "supports", "premises": [
                {"premise": "A", "role": "assumption", "origin": "supplied"}
            ], "conclusion": "C", "presentation": "prose"},
        ],
    }
    (argument_workspace / "graph.yml").write_text(yaml.safe_dump(graph))
    workspace = load_argument_workspace(argument_workspace, Target(id=graph["id"]))
    assert workspace.arguments[workspace.argument.repository] == [graph]
    assert [row.claim.unit for row in workspace.support_impact(Target(id=graph["id"], unit="A"))] == ["B", "C"]
    assert [row.claim.unit for row in workspace.support_impact(Target(id=graph["id"], unit="first"))] == ["B"]


def test_graph_joint_premises_and_independent_support(
    argument_workspace: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    graph = {
        "_schema": GRAPH, "id": "argument.graph",
        "claims": [{"id": name, "kind": "proposition", "statement": name} for name in "ABCD"],
        "reasonings": [
            {"id": "joint", "relation": "supports", "premises": ["A", "B"],
             "conclusion": "C", "applies_when": "R"},
            {"id": "independent", "relation": "supports", "premises": ["A"], "conclusion": "C"},
            {"id": "next", "relation": "supports", "premises": ["C"], "conclusion": "D"},
        ],
    }
    path = argument_workspace / "graph.yml"
    path.write_text(yaml.safe_dump(graph))
    command = ["support-impact", graph["id"], "argument.graph#B", "--root", str(argument_workspace)]
    main(command)
    assert capsys.readouterr().out.splitlines() == [
        "C · C", "  blocked: joint (applies when R)", "  still available: independent",
        "  unresolved: none recorded",
    ]
    main([*command, "--all-supports"])
    output = capsys.readouterr().out
    assert "C · C\n  blocked: joint (applies when R)\n  still available: independent" in output
    assert "D · D\n  blocked: none recorded\n  still available: next" in output
    assert "A · A" not in output and "B · B" not in output
    kind = open_argument_unit_resolver(argument_workspace)
    assert kind(Target(id=graph["id"], unit="joint")) is ArgumentUnitKind.REASONING
    graph["reasonings"][1]["relation"] = "tests"
    path.write_text(yaml.safe_dump(graph))
    main(command)
    output = capsys.readouterr().out
    assert "D · D\n  blocked: next" in output
    assert "independent (tests)" in output
    graph["reasonings"][1]["premises"] = ["joint"]
    path.write_text(yaml.safe_dump(graph))
    with pytest.raises(SystemExit):
        main(command)
    assert "Unknown local claim" in capsys.readouterr().err


def test_graph_failure_stops_at_the_branch(
    argument_workspace: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    proof_id = "derivation.branch"
    proof = {
        "_schema": "logismos:derivation@1", "id": proof_id, "type": "derivation",
        "objects": [{"id": name, "reading": name} for name in ("basis", "end")],
        "moves": [
            {"id": "first", "kind": "deduction", "inputs": [], "outputs": ["basis"],
             "warrant": {"source": "theorem", "error": "exact"}},
            {"id": "last", "kind": "deduction", "inputs": ["basis"], "outputs": ["end"],
             "warrant": {"source": "theorem", "error": "exact"}},
        ],
        "consequences": [{"id": "lemma", "from": "basis"}, {"id": "result", "from": "end"}],
    }
    (argument_workspace / "proof.yml").write_text(yaml.safe_dump(proof))

    def endpoint(unit: str) -> dict:
        return {"id": proof_id, "unit": unit}

    graph = {
        "_schema": GRAPH, "id": "argument.branch", "claims": [],
        "reasonings": [
            {"id": name, "relation": "supports", "premises": [{"premise": endpoint(source)}],
             "conclusion": endpoint(output)}
            for name, source, output in (
                ("last", "basis", "end"), ("early", "basis", "lemma"), ("final", "end", "result"),
            )
        ],
    }
    (argument_workspace / "graph.yml").write_text(yaml.safe_dump(graph))
    for rejected, affected in (("first", ["end", "lemma", "result"]), ("last", ["end", "result"])):
        main(["support-impact", graph["id"], f"{proof_id}#{rejected}", "--root", str(argument_workspace)])
        headers = [line for line in capsys.readouterr().out.splitlines() if not line.startswith(" ")]
        assert headers == [f"{proof_id}#{unit}" for unit in affected]
    main(["support-impact", graph["id"], "argument.branch#last", "--root", str(argument_workspace)])
    output = capsys.readouterr().out
    assert f"{proof_id}#result" in output
    assert f"{proof_id}#lemma" not in output

    graph["reasonings"][0]["conclusion"] = endpoint("last")
    (argument_workspace / "graph.yml").write_text(yaml.safe_dump(graph))
    with pytest.raises(SystemExit):
        main(["support-impact", graph["id"], f"{proof_id}#first", "--root", str(argument_workspace)])
    assert "must cite a proof object or result" in capsys.readouterr().err


def test_workspace_checks_references_in_complete_proofs(argument_workspace: Path) -> None:
    proof = {
        "_schema": "logismos:derivation@1", "id": "derivation.proof", "type": "derivation",
        "objects": [{"id": "basis", "reading": "B."}],
        "moves": [{"id": "infer", "kind": "deduction", "inputs": [], "outputs": ["basis"],
                   "warrant": {"source": "theorem", "error": "exact"}}],
        "interpretations": [{
            "id": "reading", "of": "missing-object", "kind": "structural", "reading": "B is symmetric.",
        }],
        "consequences": [],
    }
    graph = {
        "_schema": GRAPH, "id": "argument.proof",
        "claims": [{"id": "A", "kind": "proposition", "statement": "A."}],
        "reasonings": [{"id": "infer", "relation": "supports", "premises": ["A"],
                        "conclusion": {"id": proof["id"], "unit": "basis"}}],
    }
    (argument_workspace / "proof.yml").write_text(yaml.safe_dump(proof))
    (argument_workspace / "graph.yml").write_text(yaml.safe_dump(graph))
    with pytest.raises(ValueError, match=r"interpretations\[0\]\.of.*missing-object"):
        load_argument_workspace(argument_workspace, Target(id=graph["id"]))


@pytest.mark.parametrize("hypotheses", [["p"], ["p", "q"]])
def test_discharge_boundary(argument_workspace: Path, hypotheses: list[str]) -> None:
    """Only a discharged conclusion can carry the local argument into the final step."""
    proof_id = "derivation.example"
    detail = {
        "_schema": "logismos:derivation-detail@1", "type": "derivation", "id": proof_id,
        "argument": {"id": "argument.example"},
        "objects": [{"id": name, "reading": name} for name in ("local", "implication", "final")],
        "posits": [{"id": name, "statement": name, "within": "case"} for name in hypotheses],
        "moves": [
            {"id": name, "kind": "deduction", "warrant": {"source": "rule", "error": "exact"}}
            for name in ("derive", "close", "finish")
        ],
        "segments": [{"id": "case", "moves": ["derive", "close"]}],
        "consequences": [{"id": "result"}],
    }
    detail["moves"][1].update(kind="hypothesis discharge", discharges=hypotheses)

    def reasoning(name: str, inputs: list[str], output: str) -> dict:
        return {
            "id": name, "relation": "supports",
            "premises": [{"premise": {"id": proof_id, "unit": unit}} for unit in inputs],
            "conclusion": {"id": proof_id, "unit": output},
        }

    graph = {
        "_schema": GRAPH, "id": "argument.example", "claims": [],
        "reasonings": [
            reasoning("derive", hypotheses, "local"),
            reasoning("close", [*hypotheses, "local"], "implication"),
            reasoning("finish", ["implication"], "final"),
            reasoning("result", ["final"], "result"),
        ],
    }

    def load(proof: dict, argument: dict) -> dict:
        (argument_workspace / "proof.yml").write_text(yaml.safe_dump(proof))
        (argument_workspace / "graph.yml").write_text(yaml.safe_dump(argument))
        return load_derivation(argument_workspace, Target(id=proof_id))

    for index in (2, 3):
        bypass = deepcopy(graph)
        bypass["reasonings"][index]["premises"] = reasoning("test", ["local"], "final")["premises"]
        with pytest.raises(ValueError, match="outside segment case"):
            load(detail, bypass)

    for name in hypotheses:
        incomplete = deepcopy(detail)
        incomplete["moves"][1]["discharges"].remove(name)
        with pytest.raises(ValueError, match="discharges|outside segment case"):
            load(incomplete, graph)
        missing = deepcopy(graph)
        missing["reasonings"][1]["premises"] = reasoning(
            "close", [p for p in hypotheses if p != name] + ["local"], "implication"
        )["premises"]
        with pytest.raises(ValueError, match=name):
            load(detail, missing)

    ordinary = deepcopy(detail)
    ordinary["moves"][1]["kind"] = "deduction"
    del ordinary["moves"][1]["discharges"]
    with pytest.raises(ValueError, match="outside segment case"):
        load(ordinary, graph)

    removed, bypass = deepcopy((detail, graph))
    removed["moves"].pop(1)
    removed["segments"][0]["moves"].remove("close")
    removed["objects"].pop(1)
    bypass["reasonings"].pop(1)
    bypass["reasonings"][1] = reasoning("finish", ["local"], "final")
    with pytest.raises(ValueError, match="outside segment case"):
        load(removed, bypass)

    full = load(detail, graph)
    assert full["moves"][1]["discharges"] == hypotheses
    assert full["segments"][0]["outputs"] == ["implication"]
    workspace = load_argument_workspace(argument_workspace, Target(id=graph["id"]))
    assert not workspace.validate_references()
    for name in [*hypotheses, "derive", "close"]:
        impacts = workspace.support_impact(Target(id=proof_id, unit=name))
        assert any(item.claim.unit == "result" and item.lost for item in impacts)
    (argument_workspace / "proof.yml").write_text(yaml.safe_dump(full))
    assert load_derivation(argument_workspace, Target(id=proof_id)) == full


def test_graph_supplies_proof_dependencies(
    argument_workspace: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    proof_id = "derivation.graph"
    graph_id = "argument.graph"
    detail = {
        "_schema": "logismos:derivation-detail@1", "type": "derivation", "id": proof_id,
        "argument": {"id": graph_id},
        "objects": [{"id": name, "reading": name} for name in ("basis", "end")],
        "posits": [{"id": "assumption", "statement": "A."}],
        "moves": [
            {"id": "first", "kind": "deduction", "warrant": {"source": "theorem", "error": "exact"}},
            {"id": "last", "kind": "limit", "warrant": {"source": "approximation", "error": "controlled"}},
        ],
        "segments": [{"id": "group", "moves": ["first", "last"]}],
        "consequences": [{"id": "lemma"}, {"id": "result"}],
    }

    def endpoint(unit: str) -> dict:
        return {"id": proof_id, "unit": unit}

    graph = {
        "_schema": GRAPH, "id": graph_id, "claims": [],
        "reasonings": [
            {"id": key, "relation": "supports", "premises": [{"premise": endpoint(before)}],
             "conclusion": endpoint(after)}
            for key, before, after in (
                ("first", "assumption", "basis"), ("last", "basis", "end"),
                ("lemma", "basis", "lemma"), ("result", "end", "result"),
            )
        ],
    }
    graph["reasonings"][0]["premises"] = [
        {"premise": endpoint("assumption"), "origin": "supplied", "role": "assumption"}
    ]
    graph["reasonings"][0]["presentation"] = "formal"
    graph["reasonings"][1].update(applies_when="R", justification="Limit rule.", presentation="prose")
    detail_path = argument_workspace / "proof.yml"
    graph_path = argument_workspace / "graph.yml"
    detail_path.write_text(yaml.safe_dump(detail))
    graph_path.write_text(yaml.safe_dump(graph))
    loaded = load_derivation(argument_workspace, Target(id=proof_id))
    assert loaded["segments"][0]["inputs"] == ["assumption"]
    assert loaded["segments"][0]["outputs"] == ["end"]
    assert loaded["moves"][1]["warrant"]["regime"] == "R"
    assert loaded["moves"][1]["warrant"]["cites"] == "Limit rule."
    assert loaded["consequences"][0]["from"] == "basis"
    assert yaml.safe_load(detail_path.read_text()) == detail
    main(["support-impact", graph_id, f"{proof_id}#last", "--root", str(argument_workspace)])
    output = capsys.readouterr().out
    assert f"{proof_id}#result" in output and f"{proof_id}#lemma" not in output
    assert "blocked: last (applies when R)" in output
    main(["support-impact", graph_id, f"{proof_id}#assumption", "--root", str(argument_workspace)])
    affected = capsys.readouterr().out
    assert f"{proof_id}#lemma" in affected and f"{proof_id}#result" in affected

    brief = {
        **BASE,
        "claims": [{
            "id": "conclusion", "statement": "The limit follows.",
            "supports": [{"id": "proof", "inputs": [{"result": endpoint("result")}]}],
        }],
    }
    brief_path = argument_workspace / "brief.yml"
    brief_path.write_text(yaml.safe_dump(brief))
    workspace = load_argument_workspace(argument_workspace, Target(id=brief["id"]))
    assert not workspace.validate_references()
    (impact,) = workspace.support_impact(Target(id=proof_id, unit="last"))
    assert impact.claim.unit == "conclusion"
    assert impact.lost[0].target.unit == "proof"
    checked = subprocess.run(
        [sys.executable, "-B", "-m", "anagraphe", "targets", "check",
         "--root", str(argument_workspace), str(brief_path)],
        capture_output=True, text=True, check=False,
    )
    assert checked.returncode == 0, checked.stdout + checked.stderr

    for field in ("inputs", "outputs"):
        duplicate = deepcopy(detail)
        duplicate["moves"][0][field] = ["basis"]
        detail_path.write_text(yaml.safe_dump(duplicate))
        with pytest.raises(ValueError, match=field):
            load_argument_workspace(argument_workspace, Target(id=graph_id))
    detail_path.write_text(yaml.safe_dump(detail))
    del graph["reasonings"][1]["applies_when"]
    graph_path.write_text(yaml.safe_dump(graph))
    with pytest.raises(ValueError, match="requires applies_when"):
        load_derivation(argument_workspace, Target(id=proof_id))
    graph_path.unlink()
    with pytest.raises(ValueError, match="argument graph .* unavailable"):
        load_derivation(argument_workspace, Target(id=proof_id))


@pytest.mark.parametrize("reference", [
    "missing-object",
    {"id": "derivation.proof", "unit": "missing-object"},
    {"repository": "review-fixture", "id": "derivation.proof", "unit": "missing-object"},
])
def test_interpretation_must_name_a_declared_local_unit(
    argument_workspace: Path, reference: str | dict[str, str],
) -> None:
    proof = {
        "_schema": "logismos:derivation-detail@1", "type": "derivation", "id": "derivation.proof",
        "argument": {"id": "argument.proof"},
        "posits": [{"id": "start", "statement": "A."}],
        "objects": [{"id": "basis", "reading": "B."}],
        "interpretations": [{
            "id": "hessian-symmetric", "of": reference, "kind": "structural", "reading": "B is symmetric.",
        }],
        "moves": [{"id": "infer", "kind": "deduction", "warrant": {
            "source": "theorem", "error": "exact", "applies_because": "hessian-symmetric",
        }}],
        "consequences": [],
    }
    graph = {
        "_schema": GRAPH, "id": "argument.proof", "claims": [],
        "reasonings": [{"id": "infer", "relation": "supports",
                        "premises": [{"premise": {"id": proof["id"], "unit": "start"}}],
                        "conclusion": {"id": proof["id"], "unit": "basis"}}],
    }
    (argument_workspace / "proof.yml").write_text(yaml.safe_dump(proof))
    (argument_workspace / "graph.yml").write_text(yaml.safe_dump(graph))
    for reader, record in ((load_derivation, proof), (load_argument_workspace, graph)):
        with pytest.raises(ValueError, match=r"interpretations\[0\]\.of.*missing-object"):
            reader(argument_workspace, Target(id=record["id"]))


@pytest.mark.parametrize("reference", ["missing-interpretation", "basis"])
def test_warrant_requires_a_declared_interpretation(argument_workspace: Path, reference: str) -> None:
    proof = {
        "_schema": "logismos:derivation-detail@1", "type": "derivation", "id": "derivation.proof",
        "argument": {"id": "argument.proof"},
        "posits": [{"id": "start", "statement": "A."}],
        "objects": [{"id": "basis", "reading": "B."}],
        "moves": [{"id": "infer", "kind": "deduction", "warrant": {
            "source": "theorem", "error": "exact", "applies_because": reference,
        }}],
        "consequences": [],
    }
    graph = {
        "_schema": GRAPH, "id": "argument.proof", "claims": [],
        "reasonings": [{"id": "infer", "relation": "supports",
                        "premises": [{"premise": {"id": proof["id"], "unit": "start"}}],
                        "conclusion": {"id": proof["id"], "unit": "basis"}}],
    }
    (argument_workspace / "proof.yml").write_text(yaml.safe_dump(proof))
    (argument_workspace / "graph.yml").write_text(yaml.safe_dump(graph))
    for reader, record in ((load_derivation, proof), (load_argument_workspace, graph)):
        with pytest.raises(ValueError, match=f"infer.*applies_because.*{reference}"):
            reader(argument_workspace, Target(id=record["id"]))


def test_premise_and_support_targets(argument_workspace: Path) -> None:
    """Check a premise in another file and the same support before and after a reorder."""
    result = {
        **BASE,
        "claims": [{
            "id": "conclusion",
            "statement": "Effect C follows.",
            "supports": [
                {"inputs": [{"premise": MEASUREMENT}]},
                {"id": SIMULATION["unit"], "type": "numerical", "inputs": [{"citation": {"source": "Figure 3"}}]},
            ],
        }],
    }
    path = argument_workspace / "result.yml"

    def check(record: dict) -> subprocess.CompletedProcess[str]:
        path.write_text(yaml.safe_dump(record, sort_keys=False), encoding="utf-8")
        return subprocess.run(
            [sys.executable, "-B", "-m", "anagraphe", "targets", "check",
             "--root", str(argument_workspace)],
            capture_output=True, text=True, check=False,
        )

    broken = deepcopy(result)
    broken["claims"][0]["supports"][0]["inputs"] = [
        {"premise": {"id": MEASUREMENT["id"], "unit": "missing-claim"}}
    ]
    failed = check(broken)
    assert failed.returncode != 0 and "missing-claim" in failed.stdout + failed.stderr, failed

    reordered = deepcopy(result)
    reordered["claims"][0]["supports"].reverse()
    for record in (result, reordered):
        passed = check(record)
        assert passed.returncode == 0, passed.stdout + passed.stderr


def test_argument_reference_resolves_its_claim_kind(
    argument_workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A support name and a claim name can have either spelling."""
    measurement = {**MEASUREMENT, "unit": "support-measured-effect"}
    misplaced = {"id": MEASUREMENT["id"], "unit": "table-data"}
    (argument_workspace / "measurement.yml").write_text(yaml.safe_dump({
        "_schema": CONTRACT, "id": measurement["id"],
        "claims": [{"id": measurement["unit"], "statement": "P.",
                    "supports": [{"id": misplaced["unit"], "type": "empirical", "inputs": [{"citation": {"source": "Table 1"}}]}]}],
    }), encoding="utf-8")
    claim = {"statement": "C.", "supports": [
        {"id": "simulation", "type": "numerical", "inputs": [{"citation": {"source": "Figure 3"}}]},
    ]}
    result = {**BASE, "claims": [claim]}
    path = argument_workspace / "result.yml"
    command = ["support-impact", BASE["id"], "argument.result#simulation",
               "--root", str(argument_workspace)]

    def write_reference(target: dict[str, str]) -> None:
        claim["supports"][0]["inputs"] = [{"premise": target}]
        path.write_text(yaml.safe_dump(result), encoding="utf-8")

    write_reference(measurement)
    main(command)
    assert "blocked: simulation" in capsys.readouterr().out

    write_reference(misplaced)
    with pytest.raises(SystemExit) as invalid:
        main(command)
    assert invalid.value.code == 2
    assert "Premise must cite a claim" in capsys.readouterr().err


def test_support_impact_command(
    argument_workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Trace a failed premise from the CLI through the schema-bound workspace."""
    result = {
        **BASE,
        "claims": [{
            "id": "conclusion",
            "statement": "Effect C follows.",
            "supports": [
                {"id": "support-measurement", "inputs": [{"premise": MEASUREMENT}]},
                {"id": "support-simulation", "type": "numerical", "inputs": [{"citation": {"source": "Figure 3"}}]},
            ],
        }],
    }
    (argument_workspace / "result.yml").write_text(yaml.safe_dump(result), encoding="utf-8")
    command = ["support-impact", BASE["id"], "argument.measurement#measured-effect"]
    main([*command, "--root", str(argument_workspace)])
    output = capsys.readouterr().out
    assert "conclusion · Effect C follows." in output
    assert "blocked: support-measurement" in output
    assert "still available: support-simulation" in output
    with pytest.raises(SystemExit) as invalid:
        main(["support-impact", BASE["id"], "argument.measurement"])
    assert invalid.value.code == 2
    assert "must be written as RECORD#UNIT" in capsys.readouterr().err


def test_brief_workspace_ignores_unused_schema_and_unrelated_duplicates(
    argument_workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (argument_workspace / "schemas/derivation.v1.schema.yml").unlink()
    records = {
        "result": {**BASE, "claims": [{"statement": "C.", "supports": [
            {"id": SIMULATION["unit"], "type": "numerical", "inputs": [{"citation": {"source": "Figure 1"}}]},
        ]}]},
        "duplicate-a": {**BASE, "id": "argument.unrelated", "claims": []},
        "duplicate-b": {**BASE, "id": "argument.unrelated", "claims": []},
    }
    for name, record in records.items():
        (argument_workspace / f"{name}.yml").write_text(yaml.safe_dump(record), encoding="utf-8")
    main(["support-impact", BASE["id"], "argument.result#support-simulation",
          "--root", str(argument_workspace)])
    assert "blocked: support-simulation" in capsys.readouterr().out
    with pytest.raises(SystemExit) as ambiguous:
        main(["support-impact", "argument.unrelated", "argument.unrelated#support-x",
              "--root", str(argument_workspace)])
    assert ambiguous.value.code == 2
    assert "Duplicate record identifier argument.unrelated" in capsys.readouterr().err


def test_cli_reads_a_premise_from_a_selected_repository(
    argument_workspace: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from anagraphe_read import Blob, MemoryProvider, Outcome, Target, open_repository
    from logismos import workspace

    commit = "1" * 40
    remote = "source-lab"
    path = argument_workspace / "anagraphe.yml"
    config = yaml.safe_load(path.read_text())
    config["resolution"] = {"repositories": {remote: {
        "commit": commit, "remote": "https://example.org/source.git",
    }}}
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    foreign_config = {
        "_schema": "anagraphe:configuration@4",
        "repository": {"id": remote},
        "targets": {"records": {"registry": "registry.yml"}},
        "records": {},
    }
    manifest = {
        "_schema": "anagraphe:record-registry@1",
        "repository": remote,
        "records": {MEASUREMENT["id"]: {"path": "measurement.yml", "format": "yaml"}},
        "retired": {},
    }
    blobs = {name: Blob(yaml.safe_dump(data).encode()) for name, data in {
        "anagraphe.yml": foreign_config, ".record-registry.yml": manifest,
    }.items()}
    for name in ("registry.yml", "measurement.yml", "schemas/argument.v1.schema.yml",
                 "schemas/addressing.schema.yml", "schemas/observation.v1.schema.yml"):
        blobs[name] = Blob((argument_workspace / name).read_bytes())
    provider = MemoryProvider({commit: blobs})
    repository = open_repository(argument_workspace, provider=provider)
    resolution = repository.resolve(Target(remote, MEASUREMENT["id"]))
    assert resolution.outcome is Outcome.RECORD, resolution.findings
    loaded = repository.read(resolution)
    assert loaded.verified, loaded.findings
    monkeypatch.setattr(workspace, "open_repository", lambda root, *, config:
                        open_repository(root, config=config, provider=provider))
    (argument_workspace / "result.yml").write_text(yaml.safe_dump({
        **BASE, "claims": [{"statement": "C.", "supports": [
            {"id": "support-foreign", "inputs": [{"premise": {**MEASUREMENT, "repository": remote}}]},
            {"id": SIMULATION["unit"], "type": "numerical", "inputs": [{"citation": {"source": "Figure 1"}}]},
        ]}],
    }), encoding="utf-8")
    main(["support-impact", BASE["id"], "argument.measurement#measured-effect",
          "--failed-repository", remote, "--root", str(argument_workspace)])
    output = capsys.readouterr().out
    assert "blocked: support-foreign" in output
    assert "still available: support-simulation" in output


def test_argument_reuses_evidence_and_derivation_results(argument_workspace: Path) -> None:
    root = argument_workspace

    def write(path: str, data: object) -> None:
        (root / path).write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    registry_path = root / "registry.yml"
    registry = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    for contract, filename in (
        ("logismos:evidence@1", "evidence.v1.schema.yml"),
        (None, "observation.v1.schema.yml"),
    ):
        source = ROOT / "schemas" / filename
        (root / "schemas" / filename).write_bytes(source.read_bytes())
        uri = yaml.safe_load(source.read_text(encoding="utf-8"))["$id"]
        registry["resources"][uri] = f"schemas/{filename}"
        if contract is not None:
            registry["schemas"][contract] = f"schemas/{filename}"
    write("registry.yml", registry)
    observation = {"id": "evidence.batch", "unit": "sample"}
    consequence = {"id": "derivation.batch", "unit": "result"}
    argument_id = "argument.routes"
    premise_a = {"id": argument_id, "unit": "A"}
    premise_b = {"id": argument_id, "unit": "B"}
    write("evidence.yml", {
        "_schema": "logismos:evidence@1", "id": observation["id"],
        "observations": [{"id": observation["unit"], "citation": {
            "source": "Figure 3", "observation": "The sensor logged a sample.",
        }}],
    })
    write("proof.yml", {
        "_schema": "logismos:derivation@1", "id": consequence["id"], "type": "derivation",
        "objects": [{"id": "outcome", "reading": "Sampling follows."}],
        "moves": [{"id": "step", "kind": "deduction", "inputs": [], "outputs": ["outcome"],
                   "warrant": {"source": "protocol", "error": "exact"}}],
        "consequences": [{"id": "result", "from": "outcome"}],
    })
    argument = {
        "_schema": "logismos:argument@1", "id": argument_id,
        "claims": [
            {"id": "C", "statement": "Sampling occurred.", "supports": [
                {"id": "joint", "applies_when": "R", "inputs": [
                    {"premise": premise_a}, {"premise": premise_b}, {"result": consequence},
                ]},
                {"id": "measurement", "inputs": [
                    {"evidence": observation},
                    {"citation": {"source": "Table 2", "observation": "Calibration passed."}},
                ]},
                {"id": "draft", "inputs": [], "justification": "An argument still to reconstruct."},
            ]},
            {"id": "D", "statement": "A timestamp was logged.", "supports": [
                {"id": "timestamp", "inputs": [{"evidence": observation}]},
            ]},
            *[
                {"id": label, "statement": f"Premise {label}.", "supports": [
                    {"inputs": [{"citation": {"source": "Log"}}]},
                ]}
                for label in ("A", "B")
            ],
        ],
    }
    write("argument.yml", argument)

    workspace = load_argument_workspace(root, Target(id=argument_id))
    kind = open_argument_unit_resolver(root)
    assert kind(Target(id=argument_id, unit="C")) is ArgumentUnitKind.CLAIM
    assert kind(Target(id=argument_id, unit="joint")) is ArgumentUnitKind.SUPPORT
    for rejected in (premise_b, {**consequence, "unit": "step"}):
        (impact,) = workspace.support_impact(Target.parse(rejected))
        assert impact.claim.unit == "C"
        assert [(route.target.unit, route.applies_when) for route in impact.lost] == [
            ("joint", "R"),
        ]
        assert [route.target.unit for route in impact.available] == ["measurement"]
        assert impact.available[0].applies_when is None
        assert [route.target.unit for route in impact.unresolved] == ["draft"]

    measured, timestamp = workspace.support_impact(Target.parse(observation))
    assert [route.target.unit for route in measured.lost] == ["measurement"]
    assert [route.target.unit for route in measured.available] == ["joint"]
    assert [route.target.unit for route in timestamp.lost] == ["timestamp"]

    argument["claims"][0]["supports"][0]["inputs"][2]["result"] = {
        **consequence, "unit": "step",
    }
    write("argument.yml", argument)
    with pytest.raises(ValueError, match="must cite a consequence"):
        load_argument_workspace(root, Target(id=argument_id)).support_impact(Target.parse(premise_b))
