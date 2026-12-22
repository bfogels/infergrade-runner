# Runner and Hub

| Task | Where it happens |
| --- | --- |
| Choose a machine, plan a hosted run or review a recommendation | Hub |
| Find local models, check hardware, run a benchmark or recover a local job | Runner |
| Define schemas, benchmark protocols and result bundles | Runner |
| Manage accounts, accept uploads and control publication | Hub |

## Running locally

Use the [quickstart](first_user_quickstart.md) for a local run. Desktop also
supports [private benchmarks](desktop_private_benchmark.md) without pairing.
A local result does not imply an upload or public listing.

## Running through Hub

[Connect Desktop in a browser](desktop_browser_pairing.md) to authorize a
machine. The listener uses the saved pairing to [claim work](run_jobs.md).
Runner checks the execution environment, generates the result bundle and
waits for Hub to acknowledge the upload. See the [job walkthrough](../ARCHITECTURE.md#follow-a-queued-job)
for the handoff and failure behavior.

A [Hugging Face token saved in Desktop](desktop_hugging_face_credentials.md)
is separate from pairing. Runner uses it locally for model access and does
not send it to Hub.

## Implementing a client

Use the [published contract](contract_ownership.md) for the release you
support. Hub pins a Runner bundle. Its deployed version and the installed
Desktop version can differ from the contract version.
