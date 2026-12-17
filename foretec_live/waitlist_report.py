"""Email report of the competition waiting list (see waitlist.py), sent through the Resend API.

Runs once a day (scripts/systemd/foretec-waitlist-report.timer). It emails when there are new sign-ups since the last
report, and every Monday in any case, so a silent week still shows the job is alive. Standard library only.

  env (/etc/foretec-waitlist.env or /root/.env, root only)  RESEND_API_KEY (or RESEND_KEY), REPORT_TO (your address), REPORT_FROM (optional; without
                                              a verified domain Resend sends from onboarding@resend.dev, and then only
                                              to the address the Resend account was opened with)
  reads    /var/lib/foretec-waitlist/waitlist.jsonl
  state    $STATE_DIRECTORY/reported  (how many entries the last report covered)

python3 waitlist_report.py           daily run
python3 waitlist_report.py --new-only  on each change to the list (foretec-waitlist-notify.path): email new sign-ups only
python3 waitlist_report.py --test    send a report now, whatever the count
python3 waitlist_report.py --dry     print the email instead of sending it
"""
from __future__ import annotations

import collections
import datetime as dt
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

LIST = Path(os.environ.get("WAITLIST_FILE", "/var/lib/foretec-waitlist/waitlist.jsonl"))
STATE = Path(os.environ.get("STATE_DIRECTORY", "/var/lib/foretec-waitlist-report")) / "reported"
ROLE = {"participant": "participant", "sponsor": "sponsor", "researcher": "researcher", "curious": "just curious"}


def failures() -> int:
    """Sign-up requests that crashed in the waiting-list service over the last day (tracebacks in its journal)."""
    try:
        out = subprocess.run(["journalctl", "-u", "foretec-waitlist", "--since", "-24h", "-o", "cat", "--no-pager"],
                             capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return 0
    return out.count("Traceback (most recent call last)")


def main(argv: list[str]) -> int:
    rows = [json.loads(x) for x in LIST.read_text().splitlines() if x.strip()] if LIST.exists() else []
    done = int(STATE.read_text()) if STATE.exists() else 0
    if done > len(rows):   # entries were removed by hand: start counting from the list as it is now
        done = len(rows)
    new = rows[done:]
    failed = failures()
    monday = dt.date.today().weekday() == 0
    if "--new-only" in argv and not new:   # run on every change to the list: only a new sign-up is news
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(str(len(rows)))
        return 0
    if not new and not failed and not monday and "--test" not in argv and "--dry" not in argv:
        return 0
    people = {r["email"]: r for r in rows}   # an address may come back with a message (a partner bid): count it once
    roles = collections.Counter(r["role"] for r in people.values())
    bids = [r for r in new if r.get("message", "").startswith("Bid: ")]
    subject = f"Competition waiting list: {len(new)} new, {len(people)} in total" + (f", {failed} FAILED" if failed else "")
    if bids:   # foretec.be's partner form: lead with it
        b = bids[0]
        subject = (f"Partner bid: {b['message'].splitlines()[0][5:]}, {b.get('org') or b['email']}"
                   + (f" (+{len(new) - 1} more)" if len(new) > 1 else ""))
    lines = [f"{len(new)} new since the last report, {len(people)} people in total.", ""]
    if failed:
        lines += [f"WARNING: {failed} sign-up request{'s' if failed != 1 else ''} failed on the server in the last 24 hours",
                  "(the visitor saw an error; addresses are not logged). Check: journalctl -u foretec-waitlist --since -1d", ""]
    if new:
        lines += ["New:"]
        for r in new:
            lines.append(f"  {r['t'][:16].replace('T', ' ')} UTC  {ROLE.get(r['role'], r['role']):<12}  {r['email']}"
                         + (f"  ({r['org']})" if r.get("org") else ""))
            if r.get("message"):
                lines += ["      " + x for x in r["message"].splitlines()]
        lines += [""]
    if rows:
        lines += ["All sign-ups by role:"] + [f"  {ROLE.get(k, k):<12}  {v}" for k, v in roles.most_common()] + [""]
    lines += ["Full list on the server:  ssh transparency 'cat /var/lib/foretec-waitlist/waitlist.jsonl'",
              "Pages: https://energybench.foretec.co/compete.html and https://foretec.be (partner bids)"]
    body = "\n".join(lines)
    if "--dry" in argv:
        print(f"Subject: {subject}\n\n{body}")
        return 0
    key, to = os.environ.get("RESEND_API_KEY") or os.environ.get("RESEND_KEY"), os.environ.get("REPORT_TO")
    if not key or not to:
        print("RESEND_API_KEY and REPORT_TO must be set in /etc/foretec-waitlist.env", file=sys.stderr)
        return 1
    msg = {"from": os.environ.get("REPORT_FROM") or "EnergyBench <onboarding@resend.dev>", "to": [to],
           "subject": subject, "text": body}
    req = urllib.request.Request("https://api.resend.com/emails", data=json.dumps(msg).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                          "User-Agent": "foretec-energy-bench/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            r.read()
    except urllib.error.HTTPError as e:
        print(f"Resend refused the report: HTTP {e.code} {e.read().decode()[:300]}", file=sys.stderr)
        return 1
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(str(len(rows)))
    print(f"report sent: {len(new)} new, {len(rows)} total")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
