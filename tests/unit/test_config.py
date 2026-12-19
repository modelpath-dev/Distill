import pytest

from distill import config


def test_roundtrip(tmp_path):
    p = tmp_path / "c.yaml"
    cfg = config.Config(model="phi-4-mini", precision="8bit", capture=["codex"])
    cfg.ready.match_score = 0.8
    config.save(cfg, p)
    got = config.load(p)
    assert got.model == "phi-4-mini"
    assert got.precision == "8bit"
    assert got.capture == ["codex"]
    assert got.ready.match_score == 0.8


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        config.load(tmp_path / "nope.yaml")


def test_unknown_key(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("model: x\nmodle: typo\n")
    with pytest.raises(ValueError, match="modle"):
        config.load(p)


@pytest.mark.parametrize(
    "body",
    [
        "precision: 3bit",
        "engine: rocm",
        "capture: [cursor]",
        "notify: email",
        "proxy_port: 0",
        "holdout_fraction: 1.0",
        "min_examples: 0",
        "ready: {match_score: 1.5}",
        "train_schedule: hourly",
        "judge: human",
        "train_when: sometimes",
    ],
)
def test_bad_values(tmp_path, body):
    p = tmp_path / "c.yaml"
    p.write_text(body + "\n")
    with pytest.raises(ValueError):
        config.load(p)


def test_slack_notify_ok(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("notify: slack://hooks.slack.com/x\n")
    assert config.load(p).notify.startswith("slack://")


def test_old_config_with_retired_keys_still_loads(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("model: qwen3-4b\nfallback: true\nscrub_secrets: false\n")
    assert config.load(p).model == "qwen3-4b"
    assert "fallback" not in config.save(config.load(p), p).read_text()


def test_only_mlx_and_cuda_training_are_supported(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("engine: cuda\n")
    assert config.load(p).engine == "cuda"
    p.write_text("engine: unsloth\n")
    with pytest.raises(ValueError, match="engine"):
        config.load(p)


def test_cli_hides_hf_progress_bars_in_a_fresh_process():
    import subprocess
    import sys

    code = "import distill.cli; from huggingface_hub.utils import are_progress_bars_disabled as d; print(d())"
    env = {k: v for k, v in __import__("os").environ.items() if k != "HF_HUB_DISABLE_PROGRESS_BARS"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert out.stdout.strip() == "True"
