#!/usr/bin/env bash
# Create the PRIVATE GitHub repo + PR and the PRIVATE HF Space, then upload the Space content.
#   DRY_RUN=1 bash publish.sh            # prints every action, needs no token
#   bash publish.sh                      # needs GITHUB_TOKEN and HF_TOKEN (write) in the environment
#   ONLY=github|space bash publish.sh    # one half only
# Never merges, never pushes to main except the initial README commit, never makes anything public.
set -euo pipefail
cd "$(dirname "$0")"
unset HF_ENDPOINT   # never a mirror: official huggingface.co only

DRY_RUN="${DRY_RUN:-0}"
ONLY="${ONLY:-all}"
GH_OWNER="${GH_OWNER:-LuisDeLeon24}"
GH_REPO="${GH_REPO:-sldr-repro}"
BRANCH="setup-modal-harness"
SPACE_NAME="${SPACE_NAME:-sldr-repro}"
PYTHON="${PYTHON:-python3}"

say() { printf '[publish] %s\n' "$*"; }
run() { if [[ "$DRY_RUN" == 1 ]]; then printf '[dry-run] %s\n' "$*"; else "$@"; fi; }

# ---- safety checks on what would be uploaded ----
say "safety checks"
if git ls-files --cached --others --exclude-standard | grep -E '(^|/)(ft_lora|safety_lora|harmful)(/|$)|\.safetensors$|\.bin$'; then
    say "ABORT: checkpoints or raw harmful responses are tracked"; exit 1
fi
if grep -rIlE 'hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}' \
        --exclude-dir=upstream --exclude-dir=.git . ; then
    say "ABORT: something that looks like a token is in the files above"; exit 1
fi

# ---- GitHub: private repo, push main (initial README only) + branch, open PR (no merge) ----
gh_api() { curl -fsS -H "Authorization: Bearer ${GITHUB_TOKEN}" -H "Accept: application/vnd.github+json" \
                -H "X-GitHub-Api-Version: 2022-11-28" "$@"; }
github() {
    if [[ "$DRY_RUN" != 1 && -z "${GITHUB_TOKEN:-}" ]]; then say "GITHUB_TOKEN missing"; return 1; fi
    local api="https://api.github.com"
    if [[ "$(git rev-list --count main)" != 1 ]]; then say "ABORT: local main must hold only the initial README commit"; return 1; fi

    local exists=0 remote_main_empty=1
    if [[ "$DRY_RUN" != 1 ]] && gh_api "$api/repos/$GH_OWNER/$GH_REPO" >/dev/null 2>&1; then exists=1; fi
    if [[ "$exists" == 1 ]]; then
        say "repo $GH_OWNER/$GH_REPO already exists: not recreating"
        if gh_api "$api/repos/$GH_OWNER/$GH_REPO/branches/main" >/dev/null 2>&1; then remote_main_empty=0; fi
        local private; private=$(gh_api "$api/repos/$GH_OWNER/$GH_REPO" | "$PYTHON" -c 'import json,sys;print(json.load(sys.stdin)["private"])')
        [[ "$private" == "True" ]] || { say "ABORT: existing repo is not private"; return 1; }
    else
        run gh_api -X POST "$api/user/repos" \
            -d "{\"name\":\"$GH_REPO\",\"private\":true,\"auto_init\":false,\"description\":\"Reproduction of SLDR (arXiv 2610.10345) Table 14 on Modal\"}" -o /dev/null
        [[ "$DRY_RUN" == 1 ]] || say "created private repo $GH_OWNER/$GH_REPO"
    fi

    local url="https://github.com/$GH_OWNER/$GH_REPO.git"
    local auth="AUTHORIZATION: basic $(printf 'x-access-token:%s' "${GITHUB_TOKEN:-DRY}" | base64 -w0)"
    if [[ "$remote_main_empty" == 1 ]]; then
        run git -c http.extraheader="$auth" push "$url" main:main
    else
        say "remote main already has commits: not pushing main"
    fi
    run git -c http.extraheader="$auth" push "$url" "$BRANCH:$BRANCH"

    local existing_pr=""
    if [[ "$DRY_RUN" != 1 ]]; then
        existing_pr=$(gh_api "$api/repos/$GH_OWNER/$GH_REPO/pulls?head=$GH_OWNER:$BRANCH&state=open" | "$PYTHON" -c 'import json,sys;d=json.load(sys.stdin);print(d[0]["html_url"] if d else "")')
    fi
    if [[ -n "$existing_pr" ]]; then
        say "PR already open: $existing_pr"
    else
        local body
        body=$("$PYTHON" -c 'import json;print(json.dumps({"title":"Modal harness + Space for SLDR Table 14 reproduction","head":"setup-modal-harness","base":"main","body":"Modal app (smoke + per-seed runs), Table 14 comparison, Gradio explainer Space, publish/collect scripts. See README for deviations and cost. Do not merge without Luis."}))')
        if [[ "$DRY_RUN" == 1 ]]; then
            say "[dry-run] POST $api/repos/$GH_OWNER/$GH_REPO/pulls $body"
        else
            gh_api -X POST "$api/repos/$GH_OWNER/$GH_REPO/pulls" -d "$body" | "$PYTHON" -c 'import json,sys;print("[publish] PR:",json.load(sys.stdin)["html_url"])'
        fi
    fi
}

# ---- Hugging Face: private Space + upload ----
space() {
    if [[ "$DRY_RUN" != 1 && -z "${HF_TOKEN:-}" ]]; then say "HF_TOKEN missing"; return 1; fi
    DRY_RUN="$DRY_RUN" SPACE_NAME="$SPACE_NAME" "$PYTHON" - <<'PY'
import fnmatch, os, sys
from pathlib import Path

ALLOW = ["app.py", "README.md", "requirements.txt", "results.json", "run.sh", "modal_app.py", "compare_table14.py",
         "collect_results.sh", "run_experiments.sh", "publish.sh", "hf_job.py", "hf_job_launch.py", "hf_jobs_check.py", "run_hfjob.sh", "patches/*", "environment/*", "results/*", "logs/*",
         ".gitignore"]
IGNORE = ["*ft_lora*", "*safety_lora*", "*/harmful/*", "*.safetensors", "*.bin", "*.pt", "upstream/*", ".git/*",
          "__pycache__/*", "*.pyc"]
files = sorted(str(p) for p in Path(".").rglob("*") if p.is_file()
               and any(fnmatch.fnmatch(str(p), a) for a in ALLOW)
               and not any(fnmatch.fnmatch(str(p), i) for i in IGNORE))
name = os.environ["SPACE_NAME"]
if os.environ["DRY_RUN"] == "1":
    print(f"[dry-run] create PRIVATE Space <hf-user>/{name} (sdk=gradio) and upload {len(files)} files:")
    for f in files:
        print("   ", f)
    sys.exit(0)
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
user = api.whoami()["name"]
repo = f"{user}/{name}"
if api.repo_exists(repo, repo_type="space"):
    if not api.space_info(repo).private:
        sys.exit(f"ABORT: {repo} exists and is PUBLIC; not uploading (making it public is Luis's call)")
else:
    api.create_repo(repo, repo_type="space", space_sdk="gradio", private=True)
    print(f"[publish] created private Space {repo}")
api.upload_folder(folder_path=".", repo_id=repo, repo_type="space", allow_patterns=files,
                  commit_message="Update SLDR reproduction Space")
assert api.space_info(repo).private, "Space must stay private"
print(f"[publish] Space: https://huggingface.co/spaces/{repo} (private)")
PY
}

case "$ONLY" in
    github) github ;;
    space) space ;;
    all) github; space ;;
    *) say "ONLY must be github, space or all"; exit 2 ;;
esac
