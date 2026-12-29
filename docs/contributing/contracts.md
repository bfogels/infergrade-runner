# The contract

Runner decides what a request, a result and the benchmark catalog look like. The Hub, and any other program, pins a released
copy. If both sides defined these, they would drift apart.

| | |
|---|---|
| Runner owns | `schemas/`: JSON schemas, examples, the benchmark catalog, the memory policy, model identity, and the contract version |
| The Hub may | Show what it imported. Filter, group and sort it for its users |
| The Hub must not | Give a field another meaning, or define a result, a score or an order of benchmarks of its own |

## What is published

`schemas/contract_manifest.json` lists the files of the contract and its version. `python3 scripts/export_contract_bundle.py`
copies them to `dist/contracts/<version>/`, and a release bundle holds the same files with their digests.

`supporting_docs` names the pages that are part of the contract because no schema can say what is in them:
[requests and result bundles](../reference/run-bundle.md) and [device authorization](../reference/device-authorization.md).
Every other page can be moved or rewritten without a new contract. Add a page there only for a rule that another program has
to follow. Such a page is read without this repository, so it may link only to files that are in the bundle too.

## Change it

The contract and the Runner package have separate versions.

1. Change the schema, its code, its examples and its tests together. Prefer a new optional field. A changed meaning needs a
   new name or version for the thing itself.
2. Raise `contract_version` in the manifest, also when only the list of files changes. A published version never changes.
3. Run `python3 scripts/generate_docs.py`.
4. **Teach the Hub the new version first, and deploy that.** It keeps a list of versions that it accepts, and a second list
   for `observed_runtime` and `observed_quick_suite` with their digests. A Runner that reports a version missing from the
   first list counts as incompatible and not ready. If the Hub imports such a version, all older Runners do.
5. Release Runner. After that, the Hub imports the new bundle.
6. Keep the Hub's support for the new number when you roll something back, or roll back both: first what it imported and the
   Runner, then the support.
