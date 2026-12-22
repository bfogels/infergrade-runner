# Desktop machine Activity

Activity now reads the paired Runner’s recent Hub jobs, including queued,
running, paused, completed, failed and cancelled work. The native request uses
its saved profile API and OS token; the token is never passed to the renderer.
The Hub must explicitly identify a machine-scoped response. Native projection
keeps a bounded set of job IDs, model labels, timestamps, stages, actual progress,
visibility and error codes; it excludes raw payloads, credentials and model output.
Profile/API/token checks fence late responses after connection changes.

The interface separates Now, Up next, Needs attention and Finished. Zero progress
is preserved. Completion does not invent publication, scores or accepted results.
View job opens the paired Hub’s Runs page. Existing current-assignment controls,
logs and retry capabilities remain. History refreshes every 15 seconds only while
Activity is visible; refresh preserves focused job actions. Disconnect/profile
switch clears rows and generation-fences outstanding requests.

History is the most recent 100 machine-associated Hub jobs. It is not an unlimited
local execution archive; standalone diagnostic checks remain separate. Older
unscoped Hub servers fail closed rather than showing another machine’s jobs.
