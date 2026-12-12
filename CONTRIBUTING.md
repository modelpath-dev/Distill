# Contributing

Bug reports, ideas and pull requests are welcome.

## Setup

```bash
git clone https://github.com/modelpath-dev/Distill && cd Distill
uv venv -p 3.12
uv pip install -e '.[dev,mlx]' ruff   # cuda instead of mlx on Linux with an NVIDIA GPU
uv run pytest -q
```

`tests/e2e` downloads and trains a real model, so it isn't part of the default
run. Run it with `uv run pytest -q tests/e2e` on an Apple Silicon Mac, or on
Linux with an NVIDIA GPU and the `cuda` extra.

Point `DISTILL_HOME` at a scratch directory while you try things, so your real
`~/.distill` stays untouched:

```bash
DISTILL_HOME=/tmp/dh uv run distill status
```

## Pull requests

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
