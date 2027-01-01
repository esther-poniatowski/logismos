/**
 * Run after Kleisis materializes the registry, with Node 22 or later and the
 * dependencies installed in the pinned Ekphrasis checkout.
 * EKPHRASIS_ROOT=/path/to/ekphrasis node --test tests/forms/field-labels.test.mjs
 */
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync, readdirSync } from "node:fs";
import { createRequire } from "node:module";
import { join, resolve } from "node:path";
import { test } from "node:test";

const root = resolve(import.meta.dirname, "../..");
const revision = "9e9344ff0ae5f0c503aad262efd8e83ce8dd872a";

/** Use the renderer's own TypeScript sources and dependencies without a build on disk. */
async function loadRenderer() {
  assert.ok(process.env.EKPHRASIS_ROOT, `Set EKPHRASIS_ROOT to Ekphrasis at ${revision}`);
  const checkout = resolve(process.env.EKPHRASIS_ROOT);
  const git = (...args) => execFileSync("git", args, { cwd: checkout, encoding: "utf8" }).trim();
  assert.equal(git("rev-parse", "HEAD"), revision, "Unexpected Ekphrasis revision");
  assert.equal(
    git("status", "--porcelain", "--", "src", "package.json", "package-lock.json"),
    "",
    "The renderer checkout has local changes",
  );
  const packagePath = join(checkout, "package.json");
  const require = createRequire(packagePath);
  const { outputFiles } = require("esbuild").buildSync({
    stdin: {
      resolveDir: checkout,
      contents: `
        export { SchemaSet, SchemaView, buildFormModel, formSchemaIssues } from "./src/domain";
        export { propertyLabel } from "./src/domain/form/labels";
        export { mergeProperties } from "./src/domain/schema/field-walk";
        export { YamlDocumentParser } from "./src/infrastructure/yaml/yaml-parser";
        export { parse } from "yaml";
      `,
    },
    bundle: true,
    platform: "node",
    format: "esm",
    banner: {
      js: `import { createRequire } from "node:module";
           const require = createRequire(${JSON.stringify(packagePath)});`,
    },
    write: false,
  });
  const bundle = Buffer.from(outputFiles[0].contents).toString("base64");
  return import("data:text/javascript;base64," + bundle);
}

const {
  SchemaSet,
  SchemaView,
  buildFormModel,
  formSchemaIssues,
  propertyLabel,
  mergeProperties,
  YamlDocumentParser,
  parse,
} = await loadRenderer();

const read = (path) => parse(readFileSync(join(root, path), "utf8"));
const config = read("kleisis.yml");
const registry = read(config.paths.registry);
const resources = new Map(Object.entries(registry.resources));
const parser = new YamlDocumentParser();

/** Cross-check the exports against the bindings in the owned files, including unbound resources. */
function loadSchemas() {
  const documents = new Map();
  const contracts = new Map();
  const owned = config.paths.owned_schemas;
  for (const name of readdirSync(join(root, owned))) {
    if (!name.endsWith(".schema.yml")) continue;
    const path = join(owned, name);
    const schema = read(path);
    assert.equal(resources.get(schema.$id), path, name);
    documents.set(path, schema);
    const contract = schema.properties?._schema?.const;
    if (contract === undefined) continue;
    assert.ok(!contracts.has(contract), `Duplicate binding ${contract}`);
    contracts.set(contract, path);
  }
  const bindings = [...contracts.keys()].sort();
  assert.deepEqual([...config.exports].sort(), bindings, "Kleisis configuration exports");
  assert.deepEqual([...registry.exports].sort(), bindings, "Registry exports");
  assert.deepEqual(registry.schemas, Object.fromEntries(contracts), "Registry paths");
  for (const [id, path] of resources) {
    if (!documents.has(path)) documents.set(path, read(path));
    assert.equal(documents.get(path).$id, id, path);
  }
  return documents;
}

const published = loadSchemas();

// A declaration can supply multiple forms. Each protected title names its inherited
// replacement and every affected path. The suffix |n selects a zero-based alternative.
const overrides = new Map([
  [
    "argument-graph.v3#/properties/reasonings/items/properties/conclusion",
    ["claim", "argument-graph@3.reasonings[].conclusion"],
  ],
  [
    "argument-graph.v3#/$defs/premise/properties/premise",
    ["claim", "argument-graph@3.reasonings[].premises[].premise"],
  ],
  [
    "argument-graph.v4#/properties/reasonings/items/properties/conclusion",
    ["claim", "argument-graph@4.reasonings[].conclusion"],
  ],
  [
    "argument-graph.v4#/$defs/premise/properties/premise",
    ["Logical target", "argument-graph@4.reasonings[].premises[].premise"],
  ],
  [
    "argument.v1#/properties/claims/items/properties/supports/items/properties/inputs/items/oneOf/2/properties/premise",
    ["Logical target", "argument@1.claims[].supports[].inputs[]|2.premise"],
  ],
  [
    "argument.v1#/$defs/address/properties/repository",
    [
      "Repository identifier",
      "argument@1.claims[].supports[].inputs[]|1.evidence.repository",
      "argument@1.claims[].supports[].inputs[]|2.premise.repository",
      "argument@1.claims[].supports[].inputs[]|3.result.repository",
    ],
  ],
  [
    "case-definitions.v1#/properties/conditions/items/properties/claim",
    ["Logical target", "case-definitions@1.conditions[].claim"],
  ],
  [
    "claims.v1#/properties/claims/items/properties/scope/items/properties/condition",
    ["label", "claims@1.claims[].scope[].condition"],
  ],
  [
    "derivation.v1#/properties/slots/items/properties/symbol",
    ["label", "derivation@1.slots[].symbol", "derivation-detail@1.slots[].symbol"],
  ],
  [
    "derivation.v1#/properties/slots/items/properties/introduced_by",
    ["label", "derivation@1.slots[].introduced_by", "derivation-detail@1.slots[].introduced_by"],
  ],
  [
    "derivation.v1#/$defs/dependency/oneOf/0/properties/repository",
    [
      "Repository identifier",
      "derivation@1.moves[].inputs[]|0.repository",
      "derivation@1.segments[].inputs[]|0.repository",
      "derivation@1.interpretations[].of|0.repository",
      "derivation@1.interpretations[].grounds[]|0.repository",
      "derivation-detail@1.interpretations[].of|0.repository",
      "derivation-detail@1.interpretations[].grounds[]|0.repository",
    ],
  ],
]);

/** Discover local property titles once, without traversing example values or option labels. */
function candidatesIn(documents) {
  const candidates = new Map();
  function visit(schema, pointer) {
    if (!schema || typeof schema !== "object") return;
    for (const [key, field] of Object.entries(schema.properties ?? {})) {
      const path = `${pointer}/properties/${key}`;
      if (field.title === propertyLabel(key, null)) candidates.set(path, field);
      visit(field, path);
    }
    for (const keyword of ["$defs", "definitions", "dependentSchemas", "patternProperties"]) {
      for (const [key, child] of Object.entries(schema[keyword] ?? {})) {
        visit(child, `${pointer}/${keyword}/${key}`);
      }
    }
    for (const keyword of ["allOf", "anyOf", "oneOf", "prefixItems"]) {
      for (const [index, child] of (schema[keyword] ?? []).entries()) {
        visit(child, `${pointer}/${keyword}/${index}`);
      }
    }
    for (const keyword of [
      "items",
      "if",
      "then",
      "else",
      "not",
      "contains",
      "additionalProperties",
    ]) {
      visit(schema[keyword], `${pointer}/${keyword}`);
    }
  }
  for (const [path, schema] of documents) {
    if (!path.startsWith(config.paths.owned_schemas + "/")) continue;
    visit(
      schema,
      path
        .split("/")
        .at(-1)
        .replace(/\.schema\.yml$/, "") + "#",
    );
  }
  return candidates;
}

/** Collect each resolved property by path, retaining alternative and list boundaries. */
function resolvedFields(root, contract, fields, visited) {
  function walk(view, path, ancestors) {
    if (view.identity === null || ancestors.has(view.identity)) return;
    const parents = new Set(ancestors).add(view.identity);
    const properties = view.properties();
    const alternatives = view.oneOf();
    const groups = alternatives.length
      ? alternatives.map((branch) => mergeProperties(properties, branch.properties()))
      : [properties];
    for (const [index, group] of groups.entries()) {
      const prefix = alternatives.length ? `${path}|${index}` : path;
      for (const { key, schema } of group) {
        if ((path === contract && key === "_schema") || schema.rejectsAll) continue;
        const location = `${prefix}.${key}`;
        assert.ok(!fields.has(location), `Duplicate field path ${location}`);
        fields.set(location, [propertyLabel(key, schema.title), schema.description]);
        for (const part of schema.parts()) visited.add(part.identity);
        walk(schema, location, parents);
      }
    }
    const items = view.items();
    if (items) walk(items, path + "[]", parents);
    const entries = view.dynamicSchema();
    if (entries) walk(entries, path + "{}", parents);
  }
  walk(root, contract, new Set());
}

/** Include the fields offered for the next list entry and for unselected alternatives. */
function formFields(set, contract, fields) {
  const text = `_schema: ${contract}\n`;
  const model = buildFormModel(set, parser.parse(text), text);
  assert.deepEqual(model.schemaIssues, [], contract);
  function walk(field, path) {
    assert.ok(!fields.has(path), `Duplicate form path ${path}`);
    fields.set(path, [field.label, field.description]);
    for (const child of field.children ?? []) walk(child, `${path}.${child.key}`);
    for (const [index, children] of (field.alternativeChildren ?? []).entries()) {
      for (const child of children) walk(child, `${path}|${index}.${child.key}`);
    }
    for (const [index, child] of (field.items ?? []).entries()) walk(child, `${path}[${index}]`);
    if (field.next) walk(field.next, path + "[]");
  }
  walk(model.root, contract.slice("logismos:".length));
}

/** Resolve every contract afresh so that cached compositions cannot hide missing titles. */
function snapshot(documents) {
  const resolved = new Map();
  const forms = new Map();
  const visited = new Set();
  const issues = new Map();
  const files = Array.from(documents, ([path, root]) => ({ path, root }));
  for (const contract of config.exports) {
    const set = new SchemaSet(registry.schemas[contract], files, {
      registryPath: config.paths.registry,
      documents: resources,
    });
    const view = SchemaView.root(set);
    for (const { path, message } of formSchemaIssues(view)) {
      issues.set(`${contract}.${path}`, message);
    }
    resolvedFields(view, contract.slice("logismos:".length), resolved, visited);
    formFields(set, contract, forms);
  }
  return { resolved, forms, visited, issues };
}

const candidates = candidatesIn(published);
const baseline = snapshot(published);
const removable = [...candidates.keys()].filter((path) => !overrides.has(path));

/** Make a fresh copy for each trial, deleting only the selected local annotations. */
function withoutTitles(paths) {
  const copy = structuredClone(published);
  const fields = candidatesIn(copy);
  for (const path of paths) {
    assert.ok(fields.has(path), `Missing title at ${path}`);
    delete fields.get(path).title;
  }
  return snapshot(copy);
}

/** Require identical paths and guidance, then report every changed label by field path. */
function changedLabels(before, after, trial) {
  assert.deepEqual([...after.keys()], [...before.keys()], trial);
  const changed = new Map();
  for (const [path, [label, guidance]] of before) {
    const [newLabel, newGuidance] = after.get(path);
    assert.equal(newGuidance, guidance, `${trial}: guidance at ${path}`);
    if (label !== newLabel) changed.set(path, newLabel);
  }
  return changed;
}

/** A dependency's first branch is an inline target, so its form has no alternative selector. */
function formPaths(resolved) {
  return new Map(Array.from(resolved, ([path, label]) => [path.replace("|0.", "."), label]));
}

test("all candidates reach a resolved property in an exported contract", (t) => {
  assert.deepEqual(baseline.issues, new Map());
  for (const [path, field] of candidates) {
    assert.ok(baseline.visited.has(field), `Unvisited candidate ${path}`);
  }
  for (const path of overrides.keys()) assert.ok(candidates.has(path), `Missing override ${path}`);
  assert.ok(removable.length, "No removable titles found");
  t.diagnostic(
    `${config.exports.length} contracts, ${baseline.resolved.size} paths, ${baseline.forms.size} form entries`,
  );
  t.diagnostic(`${removable.length} removable titles and ${overrides.size} required overrides`);
});

test("each removable title preserves labels and guidance", () => {
  for (const path of removable) {
    const trial = withoutTitles([path]);
    assert.deepEqual(trial.resolved, baseline.resolved, path);
    assert.deepEqual(trial.forms, baseline.forms, path);
    assert.deepEqual(trial.issues, baseline.issues, path);
  }
});

test("all removable titles can be omitted together", () => {
  const trial = withoutTitles(removable);
  assert.deepEqual(trial.resolved, baseline.resolved);
  assert.deepEqual(trial.forms, baseline.forms);
  assert.deepEqual(trial.issues, baseline.issues);
});

test("each override protects its local label at every use", () => {
  for (const [path, [inherited, ...locations]] of overrides) {
    const trial = withoutTitles([path]);
    const expected = new Map(locations.map((location) => [location, inherited]));
    for (const location of locations) {
      assert.equal(baseline.resolved.get(location)?.[0], candidates.get(path).title, location);
    }
    assert.deepEqual(changedLabels(baseline.resolved, trial.resolved, path), expected, path);
    assert.deepEqual(changedLabels(baseline.forms, trial.forms, path), formPaths(expected), path);
    assert.deepEqual(trial.issues, baseline.issues, path);
  }
});

test("omitting every key-matching title exposes exactly the protected labels", (t) => {
  const trial = withoutTitles(candidates.keys());
  const expected = new Map();
  for (const [inherited, ...locations] of overrides.values()) {
    for (const location of locations) expected.set(location, inherited);
  }
  assert.deepEqual(changedLabels(baseline.resolved, trial.resolved, "all titles"), expected);
  assert.deepEqual(changedLabels(baseline.forms, trial.forms, "all titles"), formPaths(expected));
  assert.deepEqual([...trial.issues.keys()].sort(), [
    "logismos:derivation-detail@1.slots[*].introduced_by",
    "logismos:derivation@1.slots[*].introduced_by",
  ]);
  for (const message of trial.issues.values())
    assert.match(message, /label.*symbol.*introduced_by/);
  t.diagnostic(`${expected.size} changed labels with all ${candidates.size} titles omitted`);
});
