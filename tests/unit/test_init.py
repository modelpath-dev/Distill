import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from distill import config, hw, models
from distill.cli import app, init

run = CliRunner().invoke


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("DISTILL_HOME", str(tmp_path))
    mac = hw.Machine(chip="Apple M3", mem_gb=16, disk_gb=200, engine="mlx")
    monkeypatch.setattr(hw, "detect", lambda *a: mac)
    got = []
    monkeypatch.setattr(init, "download", got.append)
    return got


def test_init_defaults(env):
    r = run(app, ["init", "--yes"])
    assert r.exit_code == 0, r.output
    cfg = config.load()
    assert cfg.model == "qwen3-4b"
    assert cfg.engine == "mlx"
    assert env == ["mlx-community/Qwen3-4B-Instruct-2507-4bit"]


def test_init_flags(env):
    r = run(
        app,
        [
            "init",
            "-y",
            "--model",
            "qwen2.5-coder-3b",
            "--precision",
            "8bit",
            "--capture",
            "codex",
            "--notify",
            "none",
        ],
    )
    assert r.exit_code == 0, r.output
    cfg = config.load()
    assert (cfg.model, cfg.precision, cfg.capture, cfg.notify) == (
        "qwen2.5-coder-3b",
        "8bit",
        ["codex"],
        "none",
    )
    assert env == ["mlx-community/Qwen2.5-Coder-3B-Instruct-8bit"]


@pytest.mark.parametrize("folder", ["demo[blue]", "work[dev]"])
def test_init_shows_config_path_with_brackets(env, tmp_path, monkeypatch, folder):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DISTILL_HOME", folder)
    r = run(app, ["init", "-y", "--no-download"])
    assert r.exit_code == 0, r.output
    assert (tmp_path / folder / "config.yaml").exists()
    expected_path = Path(folder) / "config.yaml"
    assert f"Config saved to {expected_path}" in r.output


def test_init_custom_repo(env):
    r = run(app, ["init", "-y", "--model", "someorg/tiny-4bit", "--no-download"])
    assert r.exit_code == 0, r.output
    assert config.load().model == "someorg/tiny-4bit"
    assert env == []


@pytest.mark.parametrize("blank", ["", " ", "\t\n"])
def test_init_blank_model_writes_nothing(env, blank):
    r = run(app, ["init", "-y", "--model", blank])
    assert r.exit_code == 2, r.output
    assert "--model must not be empty" in " ".join(r.output.split())
    assert not config.path().exists()
    assert env == []


@pytest.mark.parametrize("blank", ["", "   "])
def test_init_blank_model_keeps_existing_config(env, blank):
    assert run(app, ["init", "-y", "--no-download"]).exit_code == 0
    previous = config.path().read_bytes()
    r = run(app, ["init", "-y", "--model", blank])
    assert r.exit_code == 2, r.output
    assert config.path().read_bytes() == previous
    assert env == []


def test_init_declining_overwrite_keeps_existing_config(env):
    config.save(config.Config(model="qwen2.5-coder-3b", precision="8bit", capture=["codex"], notify="none"))
    previous = config.path().read_bytes()

    r = run(app, ["init"], input="n\n")

    assert "Config exists. Overwrite?" in r.output
    assert r.exit_code == 0, r.output
    assert config.path().read_bytes() == previous
    assert env == []


def test_init_bad_model_writes_nothing(env):
    r = run(app, ["init", "-y", "--model", "gpt-9"])
    assert r.exit_code == 2
    assert not config.path().exists()
    assert env == []


@pytest.mark.parametrize("capture", ["[api]", "[/api]"])
def test_init_bad_capture_writes_nothing(env, capture):
    r = run(app, ["init", "-y", "--capture", capture, "--no-download"])
    assert r.exit_code == 2, r.output
    assert capture in r.output
    assert not config.path().exists()
    assert env == []


def test_init_no_engine(env, monkeypatch):
    monkeypatch.setattr(hw, "detect", lambda *a: hw.Machine("Intel", 16, 100, None))
    r = run(app, ["init", "-y"])
    assert r.exit_code == 1
    assert not config.path().exists()


def test_model_set(env):
    run(app, ["init", "-y", "--no-download"])
    r = run(app, ["model", "set", "qwen2.5-coder-3b"])
    assert r.exit_code == 0, r.output
    assert config.load().model == "qwen2.5-coder-3b"


@pytest.mark.parametrize("key", ["qwen3-4", "qwen3-[small]", "qwen3-[bold]"])
def test_model_set_unknown_key(env, key):
    assert run(app, ["init", "-y", "--no-download"]).exit_code == 0
    assert run(app, ["model", "set", "qwen2.5-coder-3b"]).exit_code == 0
    previous = config.path().read_bytes()
    r = run(app, ["model", "set", key, "--precision", "8bit"])
    assert r.exit_code == 2, r.output
    assert f"unknown model: {key}" in " ".join(r.output.split())
    assert "distill model list" in " ".join(r.output.split())
    assert config.path().read_bytes() == previous
    assert env == []


def test_fits():
    small, big = models.get("qwen2.5-coder-1.5b"), models.get("qwen2.5-coder-7b")
    assert models.fits(small, "4bit", 8)
    assert not models.fits(big, "8bit", 16)
    assert models.fits(big, "8bit", 32)


def small_mac(monkeypatch, gb):
    monkeypatch.setattr(hw, "detect", lambda *a: hw.Machine("Apple M1", gb, 100, "mlx"))


def test_init_picks_model_that_fits(env, monkeypatch):
    small_mac(monkeypatch, 8)
    r = run(app, ["init", "-y"])
    assert r.exit_code == 0, r.output
    assert config.load().model == "qwen2.5-coder-1.5b"


@pytest.mark.parametrize(
    ("gb", "expected_model", "expected_repo"),
    [
        (16, "qwen2.5-coder-3b", "mlx-community/Qwen2.5-Coder-3B-Instruct-8bit"),
        (32, "qwen3-4b", "mlx-community/Qwen3-4B-Instruct-2507-8bit"),
    ],
)
def test_init_picks_best_8bit_model(env, monkeypatch, gb, expected_model, expected_repo):
    small_mac(monkeypatch, gb)
    r = run(app, ["init", "--yes", "--precision", "8bit"])
    assert r.exit_code == 0, r.output
    cfg = config.load()
    assert (cfg.model, cfg.precision) == (expected_model, "8bit")
    assert env == [expected_repo]


def test_init_rejects_too_big(env, monkeypatch):
    small_mac(monkeypatch, 8)
    r = run(app, ["init", "-y", "--model", "qwen2.5-coder-7b"])
    assert r.exit_code == 2
    assert not config.path().exists()


def test_init_nothing_fits(env, monkeypatch):
    small_mac(monkeypatch, 4)
    assert run(app, ["init", "-y"]).exit_code == 1
    assert run(app, ["init", "-y", "--model", "org/tiny", "--no-download"]).exit_code == 0


def test_bad_precision(env):
    r = run(app, ["init", "-y", "--precision", "3bit"])
    assert r.exit_code == 2
    assert "3bit" in r.output
    assert run(app, ["model", "list", "--precision", "3bit"]).exit_code == 2


def test_model_list_json(env):
    r = run(app, ["model", "list", "--json"])
    assert r.exit_code == 0, r.output
    rows = json.loads(r.output)
    assert all(set(row) == {"key", "name", "precision", "size_gb", "fits"} for row in rows)
    assert [row["key"] for row in rows] == [m.key for m in models.CATALOG]
    assert [row["name"] for row in rows] == [m.name for m in models.CATALOG]
    assert [row["precision"] for row in rows] == ["4bit"] * len(models.CATALOG)
    assert [row["size_gb"] for row in rows] == [m.sizes["4bit"] for m in models.CATALOG]
    assert [row["fits"] for row in rows] == [models.fits(m, "4bit", 16) for m in models.CATALOG]
    assert not config.path().exists()
    assert env == []


def test_model_list_json_precision(env):
    r = run(app, ["model", "list", "--json", "--precision", "8bit"])
    assert r.exit_code == 0, r.output
    rows = json.loads(r.output)
    assert [row["precision"] for row in rows] == ["8bit"] * len(models.CATALOG)
    assert [row["size_gb"] for row in rows] == [m.sizes["8bit"] for m in models.CATALOG]
    assert [row["fits"] for row in rows] == [models.fits(m, "8bit", 16) for m in models.CATALOG]
    assert "Custom" not in r.output
    assert not config.path().exists()
    assert env == []


def test_model_list_json_saved_precision_override(env):
    config.save(config.Config(precision="8bit"))
    previous = config.path().read_bytes()

    for flags, precision in (([], "8bit"), (["--precision", "4bit"], "4bit"), ([], "8bit")):
        r = run(app, ["model", "list", "--json", *flags])
        assert r.exit_code == 0, r.output
        assert json.loads(r.stdout) == [
            {
                "key": m.key,
                "name": m.name,
                "precision": precision,
                "size_gb": m.sizes[precision],
                "fits": models.fits(m, precision, 16),
            }
            for m in models.CATALOG
        ]
        assert config.path().read_bytes() == previous
        assert env == []


def test_model_set_too_big(env, monkeypatch):
    run(app, ["init", "-y", "--no-download"])
    small_mac(monkeypatch, 8)
    previous = config.path().read_bytes()
    r = run(app, ["model", "set", "qwen2.5-coder-7b"])
    assert r.exit_code == 2, r.output
    assert "needs more memory than this machine has; see `distill model list`" in " ".join(r.output.split())
    assert config.path().read_bytes() == previous
    assert env == []


def test_model_set_checks_requested_precision(env):
    config.save(config.Config(model="qwen3-4b", precision="4bit"))
    previous = config.path().read_bytes()

    r = run(app, ["model", "set", "qwen3-4b", "--precision", "8bit"])
    assert r.exit_code == 2, r.output
    assert "needs more memory than this machine has" in " ".join(r.output.split())
    assert config.path().read_bytes() == previous

    r = run(app, ["model", "set", "qwen2.5-coder-3b", "--precision", "8bit"])
    assert r.exit_code == 0, r.output
    saved = config.load()
    assert (saved.model, saved.precision) == ("qwen2.5-coder-3b", "8bit")
    assert env == []


def test_init_asks_where_you_code(env):
    # precision, model, 3 capture questions, then VS Code / Cursor / JetBrains / T3, then notify
    r = run(app, ["init"], input="4bit\n3\ny\ny\nn\nn\ny\nn\ny\nmacos\n")
    assert r.exit_code == 0, r.output
    assert config.load().apps == ["terminal", "cursor", "t3"]


def test_init_offers_desktop_notifications(env):
    assert run(app, ["init", "-y", "--no-download"]).exit_code == 0
    assert config.load().notify == "desktop"


def test_init_app_flag_keeps_terminal(env):
    assert run(app, ["init", "-y", "--app", "t3"]).exit_code == 0
    assert config.load().apps == ["terminal", "t3"]


def test_init_repeated_apps(env):
    r = run(
        app,
        [
            "init",
            "-y",
            "--no-download",
            "--app",
            "t3",
            "--app",
            "cursor",
            "--app",
            "t3",
            "--app",
            "terminal",
            "--app",
            "cursor",
            "--app",
            "terminal",
        ],
    )
    assert r.exit_code == 0, r.output
    assert config.load().apps == ["terminal", "t3", "cursor"]
    assert env == []


def test_init_unknown_app_preserves_existing_config(env):
    assert run(app, ["init", "-y", "--no-download"]).exit_code == 0
    cfg = config.load()
    cfg.apps = ["terminal", "t3", "t3"]
    config.save(cfg)
    previous = config.path().read_bytes()
    assert config.load().apps == ["terminal", "t3", "t3"]

    r = run(app, ["init", "-y", "--no-download", "--app", "unknown", "--app", "unknown"])
    assert r.exit_code == 2, r.output
    assert "bad value for apps: 'unknown'" in " ".join(r.output.split())
    assert config.path().read_bytes() == previous
    assert env == []


def test_custom_model_must_be_on_hugging_face(env, monkeypatch):
    known = {"me/real-model": True, "me/typo": False}
    monkeypatch.setattr(models, "on_hub", lambda repo: known.get(repo))
    # precision, "7" = custom, a typo, then the real id, then defaults
    r = run(
        app, ["init", "--no-download"], input="4bit\n7\nme/typo\nme/real-model\ny\ny\nn\nn\nn\nn\nn\nmacos\n"
    )
    assert r.exit_code == 0, r.output
    assert "me/typo isn't on Hugging Face" in " ".join(r.output.split())
    assert config.load().model == "me/real-model"


def test_on_hub(monkeypatch):
    import huggingface_hub
    from huggingface_hub import errors

    def info(repo):
        if repo == "bad id":
            raise errors.HFValidationError("bad")
        if repo == "offline/x":
            raise OSError("no network")
        if repo != "me/real":
            raise errors.RepositoryNotFoundError.__new__(
                errors.RepositoryNotFoundError
            )  # needs an HTTP response

    monkeypatch.setattr(huggingface_hub, "model_info", info)
    assert models.on_hub("me/real") is True
    assert models.on_hub("me/missing") is False
    assert models.on_hub("bad id") is False
    assert models.on_hub("offline/x") is None


def test_init_on_linux_gpu_uses_full_precision_repo(env, monkeypatch):
    monkeypatch.setattr(hw, "detect", lambda *a: hw.Machine("NVIDIA RTX 4070", 12, 100, "cuda"))
    assert run(app, ["init", "-y"]).exit_code == 0
    assert config.load().engine == "cuda"
    assert env == ["Qwen/Qwen3-4B-Instruct-2507"]
    assert models.label("Qwen/Qwen3-4B-Instruct-2507") == "Qwen3 4B"


def test_detect_linux_gpu(monkeypatch):
    import subprocess

    monkeypatch.setattr(hw.platform, "system", lambda: "Linux")
    smi = "Test GPU A, 8192\nTest GPU B, 24576\n"
    monkeypatch.setattr(hw.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=smi))
    m = hw.detect()
    assert (m.chip, m.mem_gb, m.engine) == ("Test GPU A", 8.0, "cuda")

    def missing(*a, **k):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(hw.subprocess, "run", missing)
    monkeypatch.setattr(hw, "_linux_mem", lambda: 32.0)  # CI runs on macOS: no /proc/meminfo
    assert (hw.detect().mem_gb, hw.detect().engine) == (32.0, None)


def test_detect_linux_gpu_timeout(monkeypatch):
    import subprocess

    def slow_gpu(cmd, *, timeout, **kwargs):
        assert cmd[0] == "nvidia-smi"
        assert 0 < timeout <= 5
        raise subprocess.TimeoutExpired(cmd, timeout)

    monkeypatch.setattr(hw.platform, "system", lambda: "Linux")
    monkeypatch.setattr(hw.platform, "processor", lambda: "Test CPU")
    monkeypatch.setattr(hw, "_linux_mem", lambda: 32.0)
    monkeypatch.setattr(hw.subprocess, "run", slow_gpu)
    m = hw.detect()
    assert (m.chip, m.mem_gb, m.engine) == ("Test CPU", 32.0, None)


@pytest.mark.parametrize("output", ["24564", "  , 24564"])
def test_detect_linux_gpu_malformed_output(monkeypatch, output):
    import subprocess

    monkeypatch.setattr(hw.platform, "system", lambda: "Linux")
    monkeypatch.setattr(hw.platform, "processor", lambda: "Test CPU")
    monkeypatch.setattr(hw, "_linux_mem", lambda: 32.0)
    monkeypatch.setattr(
        hw.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=output)
    )
    assert hw._nvidia() is None
    m = hw.detect()
    assert (m.chip, m.mem_gb, m.engine) == ("Test CPU", 32.0, None)


def test_init_declining_overwrite_keeps_existing_config(env):
    existing = config.Config(model="someorg/keep-me-4bit", precision="8bit")
    existing.precision = "8bit"
    config.save(existing)
    before = config.path().read_bytes()

    r = run(app, ["init"], input="n\n")
    assert r.exit_code == 0, r.output
    assert "Config exists. Overwrite?" in r.output
    assert config.path().read_bytes() == before
    assert env == []
