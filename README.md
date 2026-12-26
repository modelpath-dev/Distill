# distill

[![ci](https://github.com/modelpath-dev/Distill/actions/workflows/ci.yml/badge.svg)](https://github.com/modelpath-dev/Distill/actions/workflows/ci.yml)
[![release](https://img.shields.io/github/v/release/modelpath-dev/Distill)](https://github.com/modelpath-dev/Distill/releases)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![good first issues](https://img.shields.io/github/issues/modelpath-dev/Distill/good%20first%20issue?label=good%20first%20issues&color=7057ff)](https://github.com/modelpath-dev/Distill/labels/good%20first%20issue)
[![GitHub stars for Distill](https://img.shields.io/github/stars/modelpath-dev/Distill?style=social)](https://github.com/modelpath-dev/Distill)

**Train a small local model on the tasks you keep sending to Claude Code and
Codex, and switch over once it passes the test.**

A lot of what goes to a big model every day is the same small task again: a
commit message, a docstring, a lint fix. distill saves those requests and replies
on your machine, trains a 4B model to copy them, and tests it on examples it has
never seen. Once a task passes, you run it locally instead, from a git hook or
with `distill run`. That costs nothing, works offline and keeps your code on your
laptop.

```mermaid
flowchart LR
    you["Claude Code<br/>or Codex"] --> proxy["distill"]
    proxy -->|passed through unchanged| big["Claude<br/>or GPT"]
    proxy -->|copy, secrets removed| db[("your disk")]
    db --> train["train a<br/>small model"] --> test{"good<br/>enough?"}
    test -->|yes| local["run it<br/>locally"]
    test -->|not yet| db
```

It runs on Apple Silicon Macs and on Linux with an NVIDIA GPU.

## Results

I trained it on [Vue's](https://github.com/vuejs/core) commit history and tested it
on 43 commits it had never seen. Training and testing took 20 minutes on a MacBook
Air (M5, 24 GB).

| | Untrained | Untrained, told the format | Trained |
| --- | --- | --- | --- |
| Starts with a type, like Vue's own (`chore:`, `fix(ssr):`) | 1 of 43 | 43 of 43 | 43 of 43 |
| One line of at most 72 characters | 4 of 43 | 43 of 43 | 43 of 43 |
| Match with the real message | 51% | 49% | 55% |

| Real message | Untrained | Trained |
| --- | --- | --- |
| fix(reactivity): fix nested batch edge case | \*\*Fix: Handle nested batch execution edge case in watch effect batching\*\* This commit addresses a … | fix(reactivity): handle nested batch edge case |
| fix(server-renderer): reject CR in attribute names | Fix: Add support for detecting carriage return (`\r`) in attribute names to prevent SSR injection … | fix(ssr): avoid rendering attributes with carriage return |
| fix(ci): use `with` instead of `assert` syntax | Fix JSON import to use `with` instead of `assert` for better compatibility with module resolution. | chore: fix size report |

Training taught it Vue's style without anyone writing the rules down. When you can
put the rules in the prompt, the untrained model follows them just as well. This test
doesn't show that it understands changes any better: with 43 commits the match scores
are too close to call, and the last row is a miss. Read the message before you commit.

Here are [all 43 answers](docs/vue-commits.md), and you can
[try it on your own repo](#train-on-your-git-history).

> ⭐ **Found this project useful?** [Star Distill on GitHub](https://github.com/modelpath-dev/Distill) to help more developers discover it.

## Quick start

```bash
brew install modelpath-dev/tap/distill
distill init                            # pick a small model and download it
distill start                           # save requests from Claude Code and Codex as you work
distill status                          # see which tasks have enough examples
distill train commit-message            # train on one task, then test it
distill approve commit-message --hook   # let it write commit messages in this repo
```

Without Homebrew, use uv and Python 3.12 or newer:

```bash
uv tool install 'distill[mlx] @ git+https://github.com/modelpath-dev/Distill'    # Apple Silicon
uv tool install 'distill[cuda] @ git+https://github.com/modelpath-dev/Distill'   # Linux with an NVIDIA GPU
```

Always give Homebrew the full name, `modelpath-dev/tap/distill`. It only trusts a
third-party tap's formula when you name it, and forgets that on uninstall.

Some providers' terms limit training other models on their output, so check yours
before you hand a task over.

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

## How it works

### Capture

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
`distill start --foreground`.

`init` asks where you code besides the terminal. Claude Code reads its settings
file wherever it runs, so it's captured in the terminal, the VS Code, Cursor and
JetBrains extensions, and T3 Code; sessions already open need a restart.
Cursor's own chat and agent run on Cursor's servers and can't be captured, and
T3 Code's built-in Codex keeps its own config. Codex only goes through the proxy
when it's logged in with an API key.

`distill stop` stops the proxy and undoes both config changes.

### Task types

```bash
distill status
```

Groups what's been captured into task types and shows how many examples each
has and how many input and output tokens they used, cached input included.
Common chores (commit messages, PR descriptions, changelog entries, release notes,
docstrings, type hints, unit tests, lint fixes, explanations) are detected directly.
A small local embedding model groups the remaining tasks as `cluster-N` until you name one with
`distill tasks rename cluster-N <name>`. Steps of multi-step agent sessions
(including server-side tools like web search) and follow-up turns are grouped as
`other` and never trained on. Answers that were cut off (token limit, a dropped
stream, a refusal) are skipped too.

### Training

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
On macOS this uses launchd; on Linux, `distill start` enables an hourly systemd
user timer, `dev.distill.train.timer`. The timer runs the due check, not training
unconditionally. After changing to `manual`, run `distill start` again to remove
the timer; `distill stop` also removes it and stops its training service.
Read Linux training logs with `journalctl --user -u dev.distill.train.service`.
By default scheduled training only runs when the machine has been idle for at
least 10 minutes and is plugged in. On Linux this uses logind's system-wide
idle hint and sysfs power supplies; a confirmed battery-free desktop counts as
plugged in. Training waits if either check is unavailable or uncertain.
On systems that cannot report idle reliably, use manual training or set
`train_when: always` to explicitly opt out of both checks.

On an M-series Mac, training Qwen3 4B (4-bit) on ~120 examples takes about
5 minutes and peaks under 5 GB of memory.

### Testing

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
  way and the trained one has to score higher. With few examples a small lead can
  still be luck, so `distill eval` also shows a 95% range for it. If the range
  includes zero, the improvement may not be real. The range doesn't change the
  ready rule, and older tests show none.
- **format**: task checks include the length of a commit message's subject and
  whether it starts with a conversational introduction, whether a PR
  description opens with text rather than a heading or code fence,
  and whether a function or class has a docstring (Python) or a JSDoc comment
  (JavaScript and TypeScript). Tasks without a dedicated check follow the cloud
  model's answer shape (for example, the same JSON keys or a single line).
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
| `distill model list [--json]` | Show models and whether they fit this machine |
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
Missing or invalid config files are reported as a single error line (exit 1);
`distill model list` still works before initialization.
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
    {"id": 1, "name": "commit-message", "detector": "builtin", "status": "ready", "example_count": 120, "tokens_in": 1944480, "tokens_out": 10800, "latest_match_score": 0.91},
    {"id": 2, "name": "cluster-1", "detector": "cluster", "status": "collecting", "example_count": 1, "tokens_in": null, "tokens_out": null, "latest_match_score": null}
  ]
}
```

Each task has its stored status and latest numeric match score, or `null`
before evaluation. `tokens_in` and `tokens_out` add up the requests that
reported token counts, or are `null` if none did. Small clusters get separate
entries even when the table groups them under `unsorted`. An empty store returns `"total_captured": 0`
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

### Find models that fit before initialization

`distill model list --json` returns an array of catalog entries without
downloading model weights or requiring `distill init`. Use Python's standard
library to print the model keys and estimated download sizes for the entries
that fit this machine:

```sh
distill model list --precision 4bit --json | python -c '
import json, sys

models = [model for model in json.load(sys.stdin) if model["fits"]]
if not models:
    print("No models fit this memory estimate.")
for model in models:
    print(model["key"], model["size_gb"], "GB")
'
```

Change `--precision 4bit` to `--precision 8bit` to compare estimated sizes and fit.
The example also handles an empty array or a catalog with no fitting models.
`size_gb` is the estimated download size, not the training memory requirement.
The `fits` flag uses a rough training-memory budget (three times the weight
size plus 4 GB for the OS); actual memory use can vary. A fitting model is a
candidate, not a guarantee that training will succeed.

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

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and the
[good first issues](https://github.com/modelpath-dev/Distill/labels/good%20first%20issue).
Ideas for task types and models are welcome in
[Discussions](https://github.com/modelpath-dev/Distill/discussions).

From the same author: [ShieldPrompt](https://github.com/modelpath-dev/ShieldPrompt)
masks personal data in a prompt before a model sees it, and puts it back in the
reply.

## License

Apache-2.0
