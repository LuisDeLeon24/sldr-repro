"""Free dry-run check: can this HF_TOKEN read jobs of the namespace? (GET /api/jobs/<ns>; launches nothing, costs nothing.)
  python hf_jobs_check.py [namespace]      -> prints OK or the exact HTTP error; exit 0 = OK, 2 = blocked
"""
import json
import os
import sys
import urllib.error
import urllib.request

ns = sys.argv[1] if len(sys.argv) > 1 else "Liszt2"
token = os.environ.get("HF_TOKEN")
if not token:
    sys.exit("HF_TOKEN missing in the environment")
req = urllib.request.Request(f"https://huggingface.co/api/jobs/{ns}", headers={"Authorization": f"Bearer {token}"})
try:
    with urllib.request.urlopen(req, timeout=30) as r:
        jobs = json.load(r)
        print(f"OK: HTTP {r.status}, {len(jobs)} job(s) visible in namespace {ns}")
        sys.exit(0)
except urllib.error.HTTPError as e:
    print(f"BLOCKED: HTTP {e.code}: {e.read().decode()[:300]}")
    sys.exit(2)
