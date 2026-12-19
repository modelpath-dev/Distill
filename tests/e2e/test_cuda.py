"""Real training with a tiny model. Needs an NVIDIA GPU and the cuda extra.

Run with: uv run pytest tests/e2e
"""

import os

import pytest

from distill import config, engine, store, tasks, train

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")

TINY = os.environ.get("DISTILL_TINY_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")


def test_train_generate_export(tmp_path, monkeypatch):
    monkeypatch.setenv("DISTILL_HOME", str(tmp_path))
    monkeypatch.setattr(engine, "CUDA", True)
    monkeypatch.setattr(train, "iters", lambda n: 30)
    cfg = config.Config(model=TINY, engine="cuda", min_examples=10)
    db = store.connect()
    for i in range(40):  # 20+ train examples, so a validation split is written
        req = {
            "messages": [{"role": "user", "content": f"Write a commit message for: bump version to 1.{i}"}]
        }
        resp = {"content": [{"type": "text", "text": f"Bump version to 1.{i}"}]}
        store.add(db, {"source": "t", "request": req, "response": resp})
    tasks.group(db, cfg.holdout_fraction)
    tid = db.execute("select id from tasks where name = 'commit-message'").fetchone()[0]

    logged = []
    rid = train.run(db, cfg, tid, log=logged.append)
    out = train.adapters(tid) / str(rid)
    assert (out / "adapter_model.safetensors").exists()
    assert any("val" in s for s in logged)

    text = engine.generate(
        TINY,
        out,
        train.shorten("Write a commit message for: bump version to 1.99", engine.tokenizer(TINY)),
        20,
        precision=cfg.precision,
    )
    assert "1.99" in text

    engine.fuse(TINY, out, tmp_path / "model")
    assert (tmp_path / "model" / "config.json").exists()
