"""Train on your own git history instead of waiting for captures.

Replays past commits as if you had asked for each message: the diff is the
request and the message you wrote is the answer. Nothing leaves your machine.

    export DISTILL_HOME=~/.distill-commits   # apart from your real captures
    distill init
    python examples/commit_history.py path/to/repo
    distill train commit-message
"""

import re
import subprocess
import sys

from distill import config, proxy

ASK = "Write a commit message for this diff:\n\n"  # what the commit hook sends
MAX_DIFF = 6000  # characters; a longer diff would be cut before training anyway
MAX_SUBJECT = 50  # the usual advice, and it keeps the trained model under distill's limit of 72


def git(repo, *args):
    p = subprocess.run(["git", "-C", repo, *args], capture_output=True, check=True)
    return p.stdout.decode(errors="replace")


def commits(repo):
    """(diff, message) for each small commit written by a person, newest first."""
    log = git(repo, "log", "-z", "--no-merges", "--format=%H%x00%an%x00%s").split("\0")
    for sha, author, msg in zip(log[::3], log[1::3], log[2::3], strict=False):
        msg = re.sub(r" \(#\d+\)$", "", msg)  # the model can't guess a PR number
        if "[bot]" in author or not 0 < len(msg) <= MAX_SUBJECT:
            continue
        diff = git(repo, "show", "--format=", "--stat", "--patch", "--no-color", "--no-textconv", sha)
        diff = diff.strip("\n")
        if 0 < len(diff) <= MAX_DIFF:
            yield diff, msg


def main(repo, limit=240):
    db = config.home() / "distill.db"
    n = 0
    for diff, msg in commits(repo):
        req = {"model": "git history", "messages": [{"role": "user", "content": ASK + diff}]}
        resp = {"content": [{"type": "text", "text": msg}], "stop_reason": "end_turn"}
        proxy.record(db, "api", req, resp, 0)  # scrubs secrets, like a live capture
        n += 1
        if n == limit:
            break
    print(f"Saved {n} commits to {db}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    try:
        main(sys.argv[1])
    except subprocess.CalledProcessError as e:
        sys.exit(e.stderr.decode(errors="replace").strip())
