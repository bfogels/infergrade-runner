#!/usr/bin/env python3
"""Check the signed runtime catalog that production serves, not the committed copy.

Fetches the four public role files, verifies the chain against the pinned
production root, compares the bytes with the checked-in generation and reports
each role's remaining lifetime. Uses no keys and changes nothing it checks.

Writes report.json, the fetched files and, when something needs an owner,
alert.md. Exit codes: 0 healthy or inside the warning window, 1 critical. A
check that could not run (for example without OpenSSL 3) writes no report.
"""

import argparse
import http.client
import importlib.util
import json
from pathlib import Path
import re
import time
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_URL = "https://api.infergrade.com/runtime-catalog/"
REPO_ROOT = Path(__file__).resolve().parents[1]
# The same ceilings the Runner applies in crates/runner-engine/src/runtime_catalog.rs.
SIZE_LIMITS = {"root": 256 * 1024, "timestamp": 256 * 1024,
               "snapshot": 512 * 1024, "targets": 2 * 1024 * 1024}
ROLES = tuple(SIZE_LIMITS)
DAY = 24 * 60 * 60
RANK = {"ok": 0, "warning": 1, "critical": 2}

_spec = importlib.util.spec_from_file_location(
    "build_runtime_catalog_served", Path(__file__).with_name("build_runtime_catalog.py"))
CATALOG = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CATALOG)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def fetch_role(base_url, role, *, attempts=3, pause=5, opener=None):
    if urllib.parse.urlsplit(base_url).scheme != "https":
        raise ValueError("the catalog URL must use https")
    opener = opener or urllib.request.build_opener(_NoRedirect)
    url = urllib.parse.urljoin(base_url, role + ".json")
    limit = SIZE_LIMITS[role]
    for attempt in range(1, attempts + 1):
        try:
            with opener.open(url, timeout=30) as response:
                data = response.read(limit + 1)
            break
        except (OSError, http.client.HTTPException) as error:
            if attempt == attempts:
                # Never repeat text chosen by the server: this ends up in a public issue.
                detail = "HTTP %d" % error.code if isinstance(error, urllib.error.HTTPError) else type(error).__name__
                raise ValueError("could not fetch %s.json (%s)" % (role, detail)) from None
            time.sleep(pause)
    if not data or len(data) > limit:
        raise ValueError("%s.json is empty or larger than %d bytes" % (role, limit))
    return data


def plain(text):
    """Reduce a message to one harmless line: no Markdown, links or mentions."""
    return re.sub(r"[^A-Za-z0-9 .,:;'()/_-]+", " ", str(text)).strip()[:300]


def evaluate(files, committed, pinned_root, now, *, warning_days=14, critical_days=7):
    """Return the report for fetched role bytes. Performs no network access."""
    findings, roles = [], {}
    try:
        parsed = {role: json.loads(files[role]) for role in ROLES}
        if files["root"] != pinned_root:
            raise SystemExit("served root differs from the pinned production root")
        targets_signed, _ = CATALOG.verify_generation(
            **parsed, root_bytes=files["root"], timestamp_bytes=files["timestamp"],
            snapshot_bytes=files["snapshot"], targets_bytes=files["targets"])
        if targets_signed.get("signing_environment") != "production":
            raise SystemExit("served targets are not marked for production")
        for role in ROLES:
            signed = parsed[role]["signed"]
            expires = CATALOG.require_metadata_int(signed.get("expires_unix"), role + " expiry")
            version = CATALOG.require_metadata_int(signed.get("version"), role + " version")
            days = (expires - now) / DAY
            level = "critical" if days <= critical_days else "warning" if days <= warning_days else "ok"
            roles[role] = {"version": version, "expires_unix": expires,
                           "days_remaining": round(days, 2), "status": level}
            if level != "ok":
                when = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(expires))
                text = ("%s expired on %s" if days <= 0 else "%s expires on %s") % (role, when)
                findings.append({"level": level, "code": "expiry_" + role, "message": text})
    except SystemExit as error:  # the builder's own fixed refusal text
        findings.append({"level": "critical", "code": "verification_failed", "message": plain(error)})
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as error:
        findings.append({"level": "critical", "code": "verification_failed",
                         "message": "the served metadata is malformed (%s)" % type(error).__name__})
    for role in ROLES:
        if files[role] != committed[role]:
            findings.append({
                "level": "warning", "code": "differs_from_main_" + role,
                "message": "%s.json served by production is not the copy on main" % role})
    status = max((f["level"] for f in findings), key=RANK.get, default="ok")
    return {"checked_unix": now, "status": status, "roles": roles, "findings": findings}


def alert_markdown(report, url):
    """Plain summary for the tracking issue. Contains public facts only."""
    if report["status"] == "ok":
        return None
    effect = ("New catalog installs are refused or soon will be. Installed builds keep working."
              if report["status"] == "critical" else "Nothing is blocked yet.")
    lines = ["The signed runtime catalog needs attention: **%s**. %s" % (report["status"], effect), ""]
    lines += ["- %s: %s" % (f["level"], f["message"]) for f in report["findings"]]
    lines += ["", "Checked %s at %s." % (
        url, time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(report["checked_unix"]))),
        "", "Next step: the renewal runbook in `docs/runtime_catalog_operations.md`."]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--committed-dir", type=Path, default=REPO_ROOT / "runtime/catalog/signed")
    parser.add_argument("--warning-days", type=float, default=14)
    parser.add_argument("--critical-days", type=float, default=7)
    parser.add_argument("--now", type=int, help="override the clock to rehearse an expiry")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    now = int(time.time()) if args.now is None else args.now
    CATALOG.openssl_binary()  # a missing local tool is not a catalog problem; stop before judging
    try:
        files = {role: fetch_role(args.url, role) for role in ROLES}
    except ValueError as error:
        report = {"checked_unix": now, "status": "critical", "roles": {}, "findings": [
            {"level": "critical", "code": "unreachable", "message": str(error)}]}
    else:
        served = args.output_dir / "served"
        served.mkdir(exist_ok=True)
        for role, data in files.items():
            (served / (role + ".json")).write_bytes(data)
        committed = {role: (args.committed_dir / (role + ".json")).read_bytes() for role in ROLES}
        report = evaluate(files, committed, CATALOG.PRODUCTION_ROOT.read_bytes(), now,
                          warning_days=args.warning_days, critical_days=args.critical_days)
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    (args.output_dir / "report.json").write_text(text, encoding="utf-8")
    alert = alert_markdown(report, args.url)
    if alert:
        (args.output_dir / "alert.md").write_text(alert, encoding="utf-8")
    print(text, end="")
    return 1 if report["status"] == "critical" else 0


if __name__ == "__main__":
    raise SystemExit(main())
