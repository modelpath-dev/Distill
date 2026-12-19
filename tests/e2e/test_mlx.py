"""Real training with a tiny model. Needs Apple Silicon and the mlx extra.

Run with: uv run pytest tests/e2e
"""

import platform

import pytest

from distill import config, engine, store, tasks, train

pytestmark = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin", reason="needs Apple Silicon"
)
mlx_lm = pytest.importorskip("mlx_lm")

TINY = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"


def test_train_then_generate(tmp_path, monkeypatch):
    monkeypatch.setenv("DISTILL_HOME", str(tmp_path))
    monkeypatch.setattr(train, "iters", lambda n: 30)
    cfg = config.Config(model=TINY, min_examples=10)
    db = store.connect()
    for i in range(24):
        req = {
            "messages": [{"role": "user", "content": f"Write a commit message for: bump version to 1.{i}"}]
        }
        resp = {"content": [{"type": "text", "text": f"Bump version to 1.{i}"}]}
        store.add(db, {"source": "t", "request": req, "response": resp})
    tasks.group(db, cfg.holdout_fraction)
    tid = db.execute("select id from tasks where name = 'commit-message'").fetchone()[0]

    rid = train.run(db, cfg, tid, log=lambda s: None)
    out = train.adapters(tid) / str(rid)
    assert (out / "adapters.safetensors").exists()

    text = engine.generate(
        TINY,
        out,
        train.shorten("Write a commit message for: bump version to 1.99", engine.tokenizer(TINY)),
        20,
        precision=cfg.precision,
    )
    assert "1.99" in text
