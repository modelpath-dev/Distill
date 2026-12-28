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


@pytest.mark.parametrize("target", ["desktop", "macos", "none"])
def test_notify_values(tmp_path, target):
    p = tmp_path / "c.yaml"
    p.write_text(f"notify: {target}\n")
    assert config.load(p).notify == target


def test_slack_notify_ok(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("notify: slack://hooks.slack.com/x\n")
    assert config.load(p).notify.startswith("slack://")


@pytest.mark.parametrize("target", ["slack://", "slack://   ", "slack://\t"])
def test_slack_notify_missing_destination(tmp_path, target):
    p = tmp_path / "c.yaml"
    config.save(config.Config(model="phi-4-mini", notify="desktop"), p)
    original = p.read_text()
    with pytest.raises(config.ConfigError, match="notify"):
        config.save(config.Config(model="qwen3-4b", notify=target), p)
    assert p.read_text() == original

    import yaml

    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"notify": target}))
    with pytest.raises(config.ConfigError, match="notify"):
        config.load(bad)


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


@pytest.mark.parametrize(
    "args", [["status"], ["start"], ["train"], ["eval", "example"], ["model", "set", "qwen3-4b"]]
)
def test_missing_config_cli(tmp_path, monkeypatch, capsys, args):
    from distill.cli import main

    monkeypatch.setenv("DISTILL_HOME", str(tmp_path))
    monkeypatch.setattr("sys.argv", ["distill", *args])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert captured.err == f"no config at {tmp_path / 'config.yaml'}, run `distill init` first\n"


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("min_exmples: 50", "unknown keys: min_exmples"),
        ("ready: [", "invalid YAML"),
        ("model: 2026-02-31", "invalid YAML"),
        ("model: []", "bad value for model"),
        ("model: '  '", "bad value for model"),
        ("proxy_port: nope", "bad value for proxy_port"),
        ("capture: null", "bad value for capture"),
        ("ready: [1]", "expected a mapping"),
        ("[1, 2]", "expected a mapping"),
        ("notify: 123", "bad value for notify"),
        ("apps: null", "bad value for apps"),
        ("holdout_fraction: []", "bad value for holdout_fraction"),
        ("min_examples: nope", "bad value for min_examples"),
        ("retention_days: null", "bad value for retention_days"),
        ("ready: {match_score: nope}", "bad value for ready.match_score"),
        ("ready: {1: 0}", "keys must be strings"),
    ],
)
def test_invalid_config_cli(tmp_path, monkeypatch, capsys, body, message):
    from distill.cli import main

    (tmp_path / "config.yaml").write_text(body)
    monkeypatch.setenv("DISTILL_HOME", str(tmp_path))
    monkeypatch.setattr("sys.argv", ["distill", "status"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert len(captured.err.splitlines()) == 1
    assert message in captured.err


def test_model_list_without_config(tmp_path, monkeypatch, capsys):
    from distill.cli import main

    monkeypatch.setenv("DISTILL_HOME", str(tmp_path))
    monkeypatch.setattr("sys.argv", ["distill", "model", "list"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 0
    assert "Model" in capsys.readouterr().out


def test_model_list_shows_catalog_keys_without_config(tmp_path, monkeypatch, capsys):
    from distill import models
    from distill.cli import main

    monkeypatch.setenv("DISTILL_HOME", str(tmp_path))
    monkeypatch.setattr("sys.argv", ["distill", "model", "list"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 0
    lines = capsys.readouterr().out.splitlines()
    for i, m in enumerate(models.CATALOG, 1):
        assert any(line.startswith(f" {i})") and m.key in line for line in lines), m.key


def test_cli_unrelated_value_error_propagates(monkeypatch):
    from distill import cli

    def fail():
        raise ValueError("unexpected bug")

    monkeypatch.setattr(cli, "app", fail)
    with pytest.raises(ValueError, match="unexpected bug"):
        cli.main()
