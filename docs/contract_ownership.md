# InferGrade Runner Contract Ownership

## Purpose

InferGrade Runner is the authoritative source of truth for the InferGrade execution contract.

That contract includes:

- the model ontology
- run-request and run-config schemas
- bundle and result schemas
- example payloads that demonstrate the intended wire format

The hosted Hub may consume, validate, and present these contracts, but it should not silently redefine them.

## Why Runner Owns The Contract

The Runner is the open execution surface.

That makes it the right long-term home for:

- the ontology that identifies benchmark subjects
- the bundle shape emitted by real runs
- the schema versions external users and future agents should trust

If the Hub owns those definitions independently, the system will drift.

## Ownership Rules

| Boundary | Rule |
| --- | --- |
| Runner owns | `schemas/json/*.json`, `schemas/examples/*`, `schemas/capability_catalog.json`, benchmark-scope metadata, metadata ordering, ontology identity rules, contract versioning, publication, and compatibility notes. |
| Hub may render | Imported schemas, imported capability suites/groups/checks, imported benchmark-scope summaries, Runner-declared contract/release versions, and result/bundle fields emitted by Runner. |
| Hub may derive locally | Presentation filters, UI grouping, recommendation sorting, user-specific slices, and operational diagnostics that do not redefine contract semantics. |
| Hub must not author | New ontology meaning, result or bundle shapes, benchmark scope semantics, effort/duration/token ordering, or release-truth labels without a coordinated Runner contract change. |

## Publication Model

Runner publishes contract bundles that include:

- a contract manifest
- JSON schemas
- examples
- selected contract docs

These bundles are the unit the Hub should pin to.

A bundle also carries the experimental settings rule, which the manifest names in
`settings_rule`: the rule's `version`, its test vectors (`vector_schema`,
`vector_files`), and one copy of the module that implements it, at the fixed place
`schemas/settings_rule/<version>/settings_rule.py` (`module`), copied byte for byte
from `module_source`. `sha256` gives the SHA-256 of the module's copy, of the vector
schema and of each vector file, and the export refuses to write a bundle in which one
of them is not the file's own.

The copy is data, like the vectors. Its digest says which bytes were reviewed. It
gives nobody leave to run them, and neither does a bundle or its manifest: a consumer
that uses the copy pins the rule's version, the Runner revision, the module's digest
and each vector file's digest for itself, in a reviewed place of its own, and checks
them before use. Runner never runs the bundle's copy. It uses its own module.

## Versioning Model

The contract and Runner package use independent version sequences. A schema
change increments `schemas/contract_manifest.json`; a feature PR does not bump
the Runner package version unless it is also the release PR. The exported
contract bundle remains the explicit compatibility unit Hub pins.

## Hub Consumption Recommendation

The Hub should eventually replace direct schema authorship with one of:

1. a pinned contract bundle imported from a Runner release
2. a generated package built from the Runner contract bundle
3. a CI sync step that vendors Runner-published schemas into the Hub

In all three cases, the Runner remains authoritative.

## Immediate Rule For This Repo

If a schema or ontology change is needed:

1. make it in `infergrade-runner`
2. publish or export a new contract bundle
3. update the Hub to consume that version

That is the contract boundary we should optimize around going forward.
