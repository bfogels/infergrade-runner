# Desktop machine names

Settings reads and saves the Hub-authoritative name of the saved paired Runner. Requests use the saved Hub URL, Runner ID and OS credential; form edits cannot retarget them. Native commands snapshot pairing under a read lock and reject results if the paired identity, normalized Hub URL or credential changed while waiting. Native output contains only the confirmed ID/name. No local profile or OS token is rewritten by naming.

The frontend clears name and controls on disconnect, pairing-status failure and missing native transport. Generation fences prevent late responses from replacing another connection's name. Invalid Unicode controls and names outside 1–120 characters are refused. A failed save preserves the confirmed name, shows the error, and allows retry. The sidebar uses the confirmed name; Hub preserves it across old worker heartbeats.
