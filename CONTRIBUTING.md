# Contributing

Bug reports, ideas and pull requests are welcome.

If you’ve found Distill useful, you can also [star the repository](https://github.com/modelpath-dev/Distill) to help others find it.

## Pick a first task

Start with an [unassigned good first issue](https://github.com/modelpath-dev/Distill/issues?q=is%3Aissue%20is%3Aopen%20no%3Aassignee%20label%3A%22good%20first%20issue%22).
For larger tasks, see [help wanted](https://github.com/modelpath-dev/Distill/issues?q=is%3Aissue%20is%3Aopen%20label%3A%22help%20wanted%22).
Comment on the issue before starting so we can avoid duplicate work. Ask in
the issue if a step is unclear; a small reproduction or a docs fix is useful too.

## Setup

The regular tests use fake models; you don't need a GPU or a provider API key.
They run on macOS and Linux; on Windows, use WSL.
Fork the repository on GitHub, then replace `YOUR_USERNAME` below with your
account name:

```bash
git clone https://github.com/YOUR_USERNAME/Distill && cd Distill
git remote add upstream https://github.com/modelpath-dev/Distill
git fetch upstream
git switch -c feat/short-description upstream/stage
uv venv -p 3.12
uv pip install -e '.[dev]' ruff
uv run pytest -q
```

`tests/e2e` downloads and trains a real model, so it isn't part of the default
run. For those tests, install `.[dev,mlx]` on Apple Silicon or `.[dev,cuda]`
on Linux with an NVIDIA GPU, then run `uv run pytest -q tests/e2e`.

Point `DISTILL_HOME` at a fresh temporary directory while you try things, so
your real `~/.distill` stays untouched. Before running `distill init`, use a
command that works without initialization such as `distill model list`:

```bash
scratch=$(mktemp -d)
DISTILL_HOME="$scratch" uv run --no-sync distill model list
rmdir "$scratch"
```

`distill model list` exits `0`, prints the available model catalog, and leaves
the scratch directory empty so `rmdir` removes it cleanly. Once you initialize
a workspace with `distill init`, you can check it with
`DISTILL_HOME="$scratch" uv run --no-sync distill status` (on an uninitialized
directory, `status` exits `1` and asks you to run `distill init` first).

## Pull requests

- Start from the latest `stage` and target the PR at `stage`. Changes reach
  `main` through a separate promotion PR. A maintainer reviews before merging.
- One change per PR, with a test that fails without it.
- `uv run ruff check . && uv run ruff format --check .` must pass; CI runs both
  plus the tests on macOS and Linux.
- Update the README in the same PR if you change something it describes.

## Where things live

| Path | What |
|---|---|
| `src/distill/proxy.py`, `sse.py` | Capture proxy and stream reassembly |
| `src/distill/scrub/` | Secret redaction before anything is stored |
| `src/distill/store.py` | SQLite schema and retention |
| `src/distill/tasks.py`, `prompt.py` | Grouping captures into task types |
| `src/distill/train.py`, `evals.py` | LoRA training and the readiness tests |
| `src/distill/cli/` | One module per command group |

Never commit captures, adapters or anything from a real `~/.distill`.
