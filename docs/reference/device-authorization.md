# Device authorization

How `infergrade pair` connects a machine without a code typed on it. This is version 1 of the exchange between Runner and a
Hub. [Its schema](../../schemas/json/runner_device_authorization.schema.json) has the bodies, and this page the order and the rules. It ships with the
contract bundle.

| Step | Request | Body | Reply |
|---|---|---|---|
| Runner asks for a code | `POST /api/runner/device-codes` | `issueRequest`: hostname, execution mode, environment | `issueResponse` |
| Runner waits | `POST /api/runner/device-codes/token` | `pollRequest` | `tokenResponse`, or `pollError` with status 400 |
| A signed-in person looks | `POST /api/runner/device-codes/inspect` | the user code | the reported machine, never the device code |
| The person decides | `POST /api/runner/device-codes/approve` | `approvalRequest` | |

## Runner

- It shows only `user_code` and `verification_uri`. The device code is a secret and is never printed.
- It waits `interval` seconds before each poll, adds five after `slow_down` or status 429, and stops at `expires_in`.
- `authorization_pending` means keep waiting. `access_denied`, `expired_token` and `invalid_grant` end the attempt.
- Only status 404 or 501 on the first request means that this Hub has no device authorization. Then a code from the Hub can
  be typed at a hidden prompt. After a refusal, an expiry or a network error, Runner never switches to another way by itself.
- A code given with `INFERGRADE_PAIR_CODE`, `--pair-code-stdin` or `--pair-code` comes first and skips this exchange.

## Hub

- Anyone can ask for a code, so requests are limited in rate and number, and a code ends after at most ten minutes.
- An approval binds the request to the account that approved it. A code works once. A denied, expired or used code gives no
  token, also when two API processes race.
- Wrong codes all get the same reply, are limited by account and address, and lock the account after repeated tries.
- Approvals and denials go into the account's security history.

The environment is what the machine says of itself. It is no proof of its hardware.
