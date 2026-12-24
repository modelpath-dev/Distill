# distill

[![ci](https://github.com/modelpath-dev/Distill/actions/workflows/ci.yml/badge.svg)](https://github.com/modelpath-dev/Distill/actions/workflows/ci.yml)
[![release](https://img.shields.io/github/v/release/modelpath-dev/Distill)](https://github.com/modelpath-dev/Distill/releases)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

Watch the work a big model does for you, train a small local model to copy it on
tasks you repeat, and switch over once it's good enough.

Everything runs on your machine: captures, training and the model.

A lot of what goes to Claude or GPT every day is the same small job again:
a commit message, a docstring, a lint fix. A 4B model can learn those from your
own history. Once it can, the answer costs nothing, works offline, and never
leaves the laptop. distill does the watching, training and
testing for you, and only hands a task over when the tests say it's ready.

## Try capture without a model

Want to inspect what gets saved before setting up training? This local demo
sends a synthetic response through the real proxy, scrubs a made-up token,
and groups the capture as a commit-message task.

```bash
git clone https://github.com/modelpath-dev/Distill
cd Distill
python3 -m venv .venv   # Python 3.12+
.venv/bin/python -m pip install .
.venv/bin/python examples/capture_demo.py
```

```text
Teacher reply: fix: handle empty input
Reply passed through unchanged: yes
Captured examples: 1
Stored prompt: Write a commit message for: handle empty input. Token: <SECRET_1>
Task: commit-message (collecting)
```

The [demo](examples/capture_demo.py) runs on Mac or Linux without a GPU, API
key, model download, or configuration changes. Installation downloads Python
dependencies; the demo itself runs offline. It uses a temporary database and
removes it on exit. The teacher reply is synthetic: this demonstrates capture
and grouping, not trained-model quality or readiness.

## Quick start (Apple Silicon Mac)

```bash
brew install modelpath-dev/tap/distill
distill init
distill start
```

Always install with the full name `modelpath-dev/tap/distill`: Homebrew only
trusts a third-party tap's formula when you name it, and forgets that on
uninstall.

Without Homebrew (Python 3.12+):
`uv tool install 'distill[mlx] @ git+https://github.com/modelpath-dev/Distill'`.

On Linux with an NVIDIA GPU, install the `cuda` extra instead:
`uv tool install 'distill[cuda] @ git+https://github.com/modelpath-dev/Distill'`.

`distill init` checks your machine, lets you pick a small model and precision,
downloads it from Hugging Face and writes `~/.distill/config.yaml`.

`distill start` runs a capture proxy on `http://localhost:7777` and offers to
point Claude Code (`env.ANTHROPIC_BASE_URL` in `~/.claude/settings.json`) and
Codex (`openai_base_url` in `~/.codex/config.toml`, backed up first) at it. Then
use them as usual. Replies stream through untouched; each request and reply is
scrubbed of secrets and saved to `~/.distill/distill.db`.

On macOS the background proxy uses launchd. On Linux, install Distill without
the `mlx` extra and run `distill start` from a session with a systemd user manager.
It enables `dev.distill.proxy.service` for your account. Use
`journalctl --user -u dev.distill.proxy.service` to view the proxy logs.
If your Linux session has no systemd user manager, use
`distill start --foreground`. Scheduled training is currently available on macOS.

`init` asks where you code besides the terminal. Claude Code reads its settings
file wherever it runs, so it's captured in the terminal, the VS Code, Cursor and
JetBrains extensions, and T3 Code; sessions already open need a restart.
Cursor's own chat and agent run on Cursor's servers and can't be captured, and
T3 Code's built-in Codex keeps its own config. Codex only goes through the proxy
when it's logged in with an API key.

`distill stop` stops the proxy and undoes both config changes.

```bash
distill status
```

Groups what's been captured into task types and shows how many examples each
has. Common chores (commit messages, PR descriptions, changelog entries, release notes,
docstrings, unit tests, lint fixes, explanations) are detected directly.
A small local embedding model groups the remaining tasks as `cluster-N` until you name one with
`distill tasks rename cluster-N <name>`. Steps of multi-step agent sessions
(including server-side tools like web search) and follow-up turns are grouped as
`other` and never trained on. Answers that were cut off (token limit, a dropped
stream, a refusal) are skipped too.

```bash
distill train commit-message
```

Trains a LoRA adapter for one task on the small model (with
[mlx-lm](https://github.com/ml-explore/mlx-lm) on Apple Silicon, or
[PEFT](https://github.com/huggingface/peft) with a 4-bit or 8-bit bitsandbytes base model on an
NVIDIA GPU). The small model
only sees the instruction, not the cloud model's long system prompt and tool list.
15% of each task's inputs are held out and never trained on, so they can be
used for testing. The same input always lands on the same side. Adapters are saved in `~/.distill/adapters/`.

Without a task name it trains every task with at least `min_examples` examples.
`distill start` also schedules this (`train_schedule`: weekly, nightly or manual).
On `manual` nothing trains or tests on its own; run `distill train` yourself.
By default scheduled training only runs when the Mac is idle and plugged in.

On an M-series Mac, training Qwen3 4B (4-bit) on ~120 examples takes about
5 minutes and peaks under 5 GB of memory.

After each training run the trained model is tested on the held-out examples:

```bash
distill eval commit-message
```

shows the scores and five examples side by side, each labelled with the model
that wrote it (e.g. `claude-opus-5-5` vs `Qwen3 4B`).

Use `distill eval commit-message --scores-only` to print the metrics, held-out count
and readiness reasons without example prompts or answers. This only changes the
display. Saved examples stay intact. Review the summary before sharing it because
it still includes model names.

- **match**: how close the trained model's answers are to the cloud model's, by
  embedding similarity (local, free). The untrained base model is scored the same
  way and the trained one has to beat it, so a pass means training actually helped.
- **format**: task checks include the length of a commit message's subject,
  whether a PR description opens with text rather than a heading or code fence,
  and whether a function or class has a docstring (Python) or a `/** ... */`
  comment (JavaScript, TypeScript, Java). Tasks without a dedicated check follow
  the cloud model's answer shape (for example, the same JSON keys or a single line).
- **code parses**: for code tasks, how often the trained model's Python parses on
  the examples where the cloud model's answer parsed. Other languages aren't
  checked, so a task with none shows no score here.
- **median generation time**: how long the trained model took per held-out answer,
  in milliseconds. It isn't part of the readiness test. The first answer includes
  loading the model, and `distill run` and the commit hook load it again each time,
  so expect them to take longer. Older tests show no time.

A task is ready when it has at least 30 held-out examples, match ≥
`ready.match_score` (0.5), beats the untrained model, and format ≥
`ready.format_valid` (98%), or ≥ the cloud model's own format rate if that's lower.
Code tasks also need the trained model's code to parse on at least
1 − `ready.runs_ok_delta` (95%) of those examples. You get one notification (macOS or
Slack, see `notify`) the first time a task gets there; if it can't be sent, the
next passing test tries again.

## Train on your git history

Captures take a while to build up, but every commit you've made is already an
example: a diff and the message you wrote for it. This trains a commit message
model on them today:

```bash
git clone https://github.com/modelpath-dev/Distill && cd Distill
uv venv -p 3.12 && source .venv/bin/activate
uv pip install '.[mlx]'                   # '.[cuda]' on Linux with an NVIDIA GPU
export DISTILL_HOME=~/.distill-commits    # keeps this apart from your captures
distill init --yes
python examples/commit_history.py path/to/your/repo
distill train commit-message
distill eval commit-message
```

[The script](examples/commit_history.py) saves your latest 240 commits, with
secrets replaced as usual. It leaves out merges, bots, subjects over 50 characters
and diffs over 6,000 characters. You need about 200 commits that fit, because a
task can only pass with at least 30 held out for testing.

## Hand a task to the local model

```bash
distill approve commit-message --hook   # --hook: fill in commit messages in this repo
git commit                              # message written by the local model
distill rollback commit-message         # back to Claude / GPT
```

`distill run <task> [input]` runs the trained model directly (input on stdin works
too). It runs fully offline, on the run you approved; later training runs
don't replace it until you approve again. The hook only fills in an empty
message: `git commit -m`, merges and amends are left alone, and it never
replaces a `prepare-commit-msg` hook it didn't install. After a rollback the
hook does nothing.

## Commands

| Command | What it does |
|---|---|
| `distill init` | Detect hardware, pick a model, download it, write config |
| `distill model list` | Show models and whether they fit this machine |
| `distill model set <key>` | Switch model (catalog key or `org/repo`) |
| `distill start` | Start the capture proxy and hook up Claude Code / Codex |
| `distill stop` | Stop the proxy and restore their config |
| `distill status [--json]` | Task types, example counts, readiness |
| `distill tasks rename <old> <new>` | Name a task type |
| `distill train [task]` | Train now instead of waiting for the schedule |
| `distill eval <task> [--scores-only]` | Scores and readiness, with examples unless `--scores-only` is set |
| `distill approve <task> [--hook]` | Hand the task to the trained local model |
| `distill rollback <task>` | Hand the task back to the cloud model |
| `distill run <task> [input]` | Run the trained model directly (for hooks and scripts) |
| `distill export <task> [-o dir]` | Write the trained model out as an mlx-lm (transformers on Linux) model directory |

Set `DISTILL_HOME` to keep config and data somewhere other than `~/.distill`.
The `fallback` and `scrub_secrets` settings from 0.1.x configs did nothing and
are now ignored: scrubbing is always on, and the cloud model is never replaced in
the proxy.

### Status for scripts

`distill status --json` writes one object to stdout. For example, a store with
one small cluster and one evaluated task might return

```json
{
  "total_captured": 121,
  "model": "qwen3-4b",
  "precision": "4bit",
  "tasks": [
    {"id": 1, "name": "commit-message", "detector": "builtin", "status": "ready", "example_count": 120, "latest_match_score": 0.91},
    {"id": 2, "name": "cluster-1", "detector": "cluster", "status": "collecting", "example_count": 1, "latest_match_score": null}
  ]
}
```

Each task has its stored status and latest numeric match score, or `null`
before evaluation. Small clusters get separate entries even when the table
groups them under `unsorted`. An empty store returns `"total_captured": 0`
and `"tasks": []`. The output omits prompts, responses and example snippets.
Progress messages go to stderr.

To print one task name per line, filter by the stored status. An empty task
list or a list with no ready tasks produces no output.

```sh
distill status --json | python -c '
import json, sys
for task in json.load(sys.stdin)["tasks"]:
    if task["status"] == "ready":
        print(task["name"])
'
```

## Privacy

Secrets are replaced with `<SECRET_n>` before anything is written, using the
[gitleaks](https://github.com/gitleaks/gitleaks) rule set (MIT). Raw captures
are deleted after `retention_days` (90 by default), and deleted text is
overwritten in the database file, not just unlinked. Per-token `logprobs` in
responses are never stored. `~/.distill` and everything distill writes in it
are readable only by you. Training data is written to a temporary file for the
run and removed afterwards.

## Uninstall

```bash
distill stop              # stops the proxy and training job, restores Claude Code and Codex config
brew uninstall distill    # or: uv tool uninstall distill
rm -rf ~/.distill         # captures, trained adapters, config
```

Downloaded base models stay in the Hugging Face cache (`~/.cache/huggingface`).
A commit hook left behind by `approve --hook` does nothing once distill is gone;
delete `.git/hooks/prepare-commit-msg` in that repo to remove it.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and the
[good first issues](https://github.com/modelpath-dev/Distill/labels/good%20first%20issue).
Ideas for task types and models are welcome in
[Discussions](https://github.com/modelpath-dev/Distill/discussions).

## License

Apache-2.0
