# Desktop browser connection

Home Connect and Settings Connect in browser use the shipped Hub device-code
protocol. The device secret remains native-memory only; the renderer receives a
short code, HTTPS approval URL and expiry. Existing pasted-code and Hub-opening
paths remain available. Successful approval uses the existing OS credential
store/profile completion and normal listener startup/readiness handling.

Native cancellation, replacement pairing, token reset and legacy-code redemption
use generation fences under the pairing mutation lock. Late responses cannot
replace a newer pairing. Approval becomes terminal before asynchronous startup;
Stop waiting disappears and disconnect/repair are disabled until startup returns.
Network retries expire, denial is terminal, and polling respects slowdown.
Device requests have bounded timeouts, do not follow redirects and expire idle
connections before the Hub five-second keepalive boundary.
