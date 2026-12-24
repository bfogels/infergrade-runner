"""Runs inside the sandbox: a server that can only repeat saved replies, and beside it the unmodified harness.

    python -I replay_and_grade.py REPLIES.json PORT -- HARNESS COMMAND ...

REPLIES.json maps the digest of everything the harness says for one item to the model server's whole saved answer
to it. The harness asks its questions again, gets those answers word for word, and runs the programs in them with
the benchmark's own test runner. A question that was never asked gets no answer. Standard library only: this file
runs in the harness's environment, and nothing of Runner is importable there.
"""
import hashlib
import http.server
import json
import subprocess
import sys
import threading


def text(content):
    if isinstance(content, str):
        return content
    return "".join(part.get("text") or "" for part in content or [] if isinstance(part, dict) and part.get("type") == "text")


def digest(messages):
    """As public_harness_livecodebench.sent_digest: every message but the model's own."""
    said = [[message["role"], text(message.get("content") or "")] for message in messages if message["role"] != "assistant"]
    return hashlib.sha256(json.dumps(said, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def server(replies, port):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                found = replies.get(digest(json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"]))
            except (ValueError, KeyError, TypeError):
                found = None
            if found is None:
                return self.send_error(404, "no saved reply to this question")
            body = json.dumps(found).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    return http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main(arguments):
    if len(arguments) < 4 or arguments[2] != "--":
        sys.exit(__doc__)
    with open(arguments[0], encoding="utf-8") as handle:
        replies = json.load(handle)
    repeating = server(replies, int(arguments[1]))
    threading.Thread(target=repeating.serve_forever, daemon=True).start()
    try:
        return subprocess.run(arguments[3:], stdin=subprocess.DEVNULL).returncode
    finally:
        repeating.shutdown()
        repeating.server_close()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
