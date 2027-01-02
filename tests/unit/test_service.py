import json
import subprocess

import pytest

from distill import service


@pytest.mark.parametrize(
    ("shell", "xdg", "expected"),
    [
        ("/usr/bin/fish", None, ".config/fish/config.fish"),
        ("/usr/bin/fish", "", ".config/fish/config.fish"),
        ("/usr/bin/fish", "relative", ".config/fish/config.fish"),
        ("/usr/bin/fish", "absolute", "custom/fish/config.fish"),
        ("/bin/bash", "absolute", ".bashrc"),
        ("/bin/zsh", "absolute", ".zshrc"),
    ],
)
def test_profile_path(tmp_path, monkeypatch, shell, xdg, expected):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SHELL", shell)
    if xdg is None:
        monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    else:
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "custom") if xdg == "absolute" else xdg)
    assert service.profile() == tmp_path / expected


def test_profile_add_remove(tmp_path):
    p = tmp_path / ".zshrc"
    p.write_text("alias ll='ls -l'")
    assert service.add_env(p, 7777)
    assert not service.add_env(p, 7777)
    assert p.read_text().count("ANTHROPIC_BASE_URL") == 1
    service.add_env(p, 8888)  # port change replaces, doesn't stack
    assert p.read_text().count("ANTHROPIC_BASE_URL") == 1
    assert "8888" in p.read_text()
    assert service.remove_env(p)
    assert p.read_text() == "alias ll='ls -l'\n"
    assert not service.remove_env(p)


def test_profile_preserves_user_lines_with_marker(tmp_path):
    p = tmp_path / ".zshrc"
    user = (
        "alias find-distill=\"grep '# added by distill' ~/.zshrc\"\n"
        "export ANTHROPIC_BASE_URL=https://gateway.example  # added by distill previously\n"
    )
    p.write_text(user)
    assert not service.remove_env(p)
    assert service.add_env(p, 7777)
    assert service.add_env(p, 8888)
    assert service.remove_env(p)
    assert p.read_text() == user


def test_codex_new_file(tmp_path):
    p = tmp_path / "config.toml"
    assert service.set_codex(p, 7777) is None
    assert p.read_text().startswith('openai_base_url = "http://localhost:7777/openai/v1"')
    assert service.unset_codex(p)
    assert "openai_base_url" not in p.read_text()


def test_codex_key_goes_before_tables(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text('model = "gpt-5"\n\n[profiles.fast]\nmodel = "x"\n')
    bak = service.set_codex(p, 7777)
    assert bak.read_text() == 'model = "gpt-5"\n\n[profiles.fast]\nmodel = "x"\n'
    text = p.read_text()
    assert text.index("openai_base_url") < text.index("[profiles.fast]")


def test_codex_restores_replaced_url_and_keeps_later_edits(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text('openai_base_url = "https://eu.api.openai.com/v1"\nmodel = "a"\n')
    service.set_codex(p, 7777)
    assert p.read_text().count("openai_base_url") == 1
    p.write_text(p.read_text().replace('model = "a"', 'model = "b"'))  # user edit after start
    assert service.unset_codex(p)
    text = p.read_text()
    assert 'openai_base_url = "https://eu.api.openai.com/v1"' in text
    assert 'model = "b"' in text
    assert "localhost" not in text


def test_codex_port_change_keeps_original(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text('openai_base_url = "https://eu.api.openai.com/v1"\n')
    service.set_codex(p, 7777)
    assert service.set_codex(p, 8888) is None  # no second backup over the first
    assert "8888" in p.read_text() and "7777" not in p.read_text()
    service.unset_codex(p)
    assert p.read_text() == 'openai_base_url = "https://eu.api.openai.com/v1"\n'


def test_codex_table_key_left_alone(tmp_path):
    p = tmp_path / "config.toml"
    orig = '[model_providers.x]\nopenai_base_url = "http://other"\n'
    p.write_text(orig)
    service.set_codex(p, 7777)
    service.unset_codex(p)
    assert p.read_text() == orig


def test_codex_quoted_root_key_replaced(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text('"openai_base_url" = "https://x/v1"\n')
    service.set_codex(p, 7777)
    assert p.read_text().count("openai_base_url") == 1


def test_codex_refuses_bad_edit(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text('x = """\nopenai_base_url = 1\n"""\n')  # key-looking line inside a string
    orig = p.read_text()
    try:
        service.set_codex(p, 7777)
    except ValueError:
        pass
    assert p.read_text() in (
        orig,
        'openai_base_url = "http://localhost:7777/openai/v1"  # added by distill\n' + orig,
    )


def test_proxy_starts_when_store_broken(tmp_path, monkeypatch):
    import sqlite3

    from distill import config, store
    from distill.cli import service as cli

    monkeypatch.setenv("DISTILL_HOME", str(tmp_path))
    config.save(config.Config())

    def broken(*a, **k):
        raise sqlite3.OperationalError("unable to open database file")

    served = []
    monkeypatch.setattr(store, "connect", broken)
    monkeypatch.setattr(cli.proxy, "serve", lambda port, keep_days=None: served.append(port))
    cli.run_proxy(port=None)
    assert served == [7777]


def test_jobs_use_brews_opt_link(monkeypatch):
    monkeypatch.setattr(service.sys, "executable", "/opt/homebrew/Cellar/distill/0.1.0/libexec/bin/python")
    assert service.python() == "/opt/homebrew/opt/distill/libexec/bin/python"
    monkeypatch.setattr(service.sys, "executable", "/Users/me/.venv/bin/python")
    assert service.python() == "/Users/me/.venv/bin/python"


def test_systemd_installs_restarts_and_removes_user_unit(tmp_path, monkeypatch):
    monkeypatch.setattr(service.platform, "system", lambda: "Linux")
    monkeypatch.setattr(service.sys, "executable", "/opt/100% Distill/bin/python")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("DISTILL_HOME", str(tmp_path / "capture % data"))
    commands = []

    def run(args, **kwargs):
        commands.append(args)
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(service.subprocess, "run", run)
    path = service.install(7777)
    contents = path.read_text()
    assert path == tmp_path / "config/systemd/user/dev.distill.proxy.service"
    assert 'ExecStart=:"/opt/100%% Distill/bin/python" -m distill proxy --port 7777\n' in contents
    assert "Environment=" + json.dumps(f"DISTILL_HOME={tmp_path / 'capture %% data'}") in contents
    assert "WantedBy=default.target" in contents
    assert service.install(8888) == path
    assert "--port 8888" in path.read_text()
    service.uninstall()
    service.uninstall()  # already absent
    assert not path.exists()
    install = [
        ["systemctl", "--user", "show-environment"],
        ["systemctl", "--user", "daemon-reload"],
        ["systemctl", "--user", "enable", service.SYSTEMD_UNIT],
        ["systemctl", "--user", "restart", service.SYSTEMD_UNIT],
    ]
    assert commands == install * 2 + [
        ["systemctl", "--user", "disable", "--now", service.SYSTEMD_UNIT],
        ["systemctl", "--user", "daemon-reload"],
    ]


SECRET = "http://ann:s3cret%40@proxy.example:8080"


@pytest.fixture
def behind_proxy(monkeypatch):
    for name in service.PROXY_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HTTPS_PROXY", SECRET)
    monkeypatch.setenv("no_proxy", "localhost,.corp.example")
    monkeypatch.setenv("ALL_PROXY", "")  # set but empty: nothing to pass on


@pytest.mark.usefixtures("behind_proxy")
def test_systemd_jobs_get_the_shells_proxy(tmp_path, monkeypatch):
    monkeypatch.setattr(service.platform, "system", lambda: "Linux")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(service, "_systemctl", lambda *_: None)
    service.install_trainer()
    paths = [service.install(7777), service._systemd_path(service.SYSTEMD_TRAIN_UNIT)]
    for path in paths:
        unit = path.read_text()
        assert 'Environment="HTTPS_PROXY=http://ann:s3cret%%40@proxy.example:8080"\n' in unit
        assert 'Environment="no_proxy=localhost,.corp.example"\n' in unit
        assert "ALL_PROXY" not in unit
        assert path.stat().st_mode & 0o777 == 0o600
        path.chmod(0o644)  # as if a user or an older version had left it readable

    monkeypatch.delenv("HTTPS_PROXY")
    service.install(7777)
    service.install_trainer()
    for path in paths:
        assert "s3cret" not in path.read_text()
        assert path.stat().st_mode & 0o777 == 0o600


@pytest.mark.usefixtures("behind_proxy")
def test_launchd_jobs_get_the_shells_proxy(tmp_path, monkeypatch):
    import plistlib

    monkeypatch.setattr(service.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(service.os, "getuid", lambda: 1000, raising=False)
    monkeypatch.setenv("DISTILL_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(service, "plist_path", lambda label=service.LABEL: tmp_path / f"{label}.plist")
    monkeypatch.setattr(service, "_loaded", lambda label: False)
    monkeypatch.setattr(service, "_launchctl", lambda *a: subprocess.CompletedProcess(a, 0, "", ""))
    (tmp_path / f"{service.LABEL}.plist").write_text("old")  # readable by everyone, as before
    (tmp_path / f"{service.LABEL}.plist").chmod(0o644)
    for path in (service.install(7777), service.install_trainer()):
        assert plistlib.loads(path.read_bytes())["EnvironmentVariables"] == {
            "DISTILL_HOME": str(tmp_path / "home"),
            "HTTPS_PROXY": SECRET,
            "no_proxy": "localhost,.corp.example",
        }
        assert path.stat().st_mode & 0o777 == 0o600


@pytest.mark.usefixtures("behind_proxy")
def test_start_names_the_proxy_settings_without_their_values(claude, mocked_start):
    from typer.testing import CliRunner

    from distill import config
    from distill.cli import app

    config.save(config.Config(apps=["terminal"], train_schedule="manual"))
    r = CliRunner().invoke(app, ["start", "--yes"])
    out = " ".join(r.output.split())
    assert r.exit_code == 0 and "using HTTPS_PROXY, no_proxy from this shell" in out
    assert "s3cret" not in out and "proxy.example" not in out


def test_systemd_keeps_custom_unit(tmp_path, monkeypatch):
    monkeypatch.setattr(service.platform, "system", lambda: "Linux")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setattr(service, "_systemctl", lambda *_: None)
    path = service._systemd_path()
    path.parent.mkdir(parents=True)
    path.write_text("[Service]\nExecStart=/usr/bin/custom\n")
    with pytest.raises(RuntimeError, match="already exists"):
        service.install(7777)
    with pytest.raises(RuntimeError, match="already exists"):
        service.uninstall()
    assert path.read_text() == "[Service]\nExecStart=/usr/bin/custom\n"


@pytest.fixture
def trainer_units(tmp_path, monkeypatch):
    monkeypatch.setattr(service.platform, "system", lambda: "Linux")
    monkeypatch.setattr(service.sys, "executable", "/opt/100% Distill/bin/python")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("DISTILL_HOME", str(tmp_path / "capture % data"))
    monkeypatch.setattr(service, "_load", lambda *a, **k: pytest.fail("launchd used on Linux"))
    commands = []
    monkeypatch.setattr(service, "_systemctl", lambda *args: commands.append(args))
    path = tmp_path / "config/systemd/user"
    return path, commands, tmp_path


def test_systemd_trainer_installs_and_removes_hourly_timer(trainer_units):
    root, commands, tmp_path = trainer_units
    timer = root / "dev.distill.train.timer"
    job = root / "dev.distill.train.service"
    assert service.install_trainer() == timer
    contents = job.read_text()
    assert "Type=oneshot\n" in contents
    assert 'ExecStart=:"/opt/100%% Distill/bin/python" -m distill train --auto\n' in contents
    assert "Environment=" + json.dumps(f"DISTILL_HOME={tmp_path / 'capture %% data'}") in contents
    assert "Nice=10\n" in contents
    assert "OnActiveSec=1h\n" in timer.read_text()
    assert "OnUnitActiveSec=1h\n" in timer.read_text()
    assert "WantedBy=timers.target\n" in timer.read_text()
    assert service.install_trainer() == timer
    service.uninstall(service.TRAINER)
    service.uninstall(service.TRAINER)  # already absent
    assert not timer.exists() and not job.exists()
    install = [
        ("show-environment",),
        ("daemon-reload",),
        ("enable", timer.name),
        ("restart", timer.name),
    ]
    assert commands == install * 2 + [
        ("disable", "--now", timer.name),
        ("stop", job.name),
        ("daemon-reload",),
    ]


@pytest.mark.parametrize("foreign", ["dev.distill.train.timer", "dev.distill.train.service"])
def test_systemd_trainer_does_not_touch_foreign_units(trainer_units, foreign):
    root, commands, _ = trainer_units
    root.mkdir(parents=True)
    path = root / foreign
    path.write_text("# custom unit\n")
    with pytest.raises(RuntimeError, match="already exists"):
        service.install_trainer()
    with pytest.raises(RuntimeError, match="already exists"):
        service.uninstall(service.TRAINER)
    assert list(root.iterdir()) == [path]
    assert path.read_text() == "# custom unit\n"
    assert not commands


@pytest.mark.parametrize("schedule", ["nightly", "weekly", "manual"])
def test_linux_start_schedules_and_stop_cleans_training(trainer_units, monkeypatch, schedule):
    from typer.testing import CliRunner

    from distill import config
    from distill.cli import app
    from distill.cli import service as cli

    root, commands, _ = trainer_units
    cfg = config.Config(capture=[], proxy_port=8888, train_schedule=schedule)
    monkeypatch.setattr(config, "load", lambda: cfg)
    monkeypatch.setattr(cli, "wait_up", lambda port: port == 8888)
    # Manual must remove the timer that an earlier start created.
    if schedule == "manual":
        service.install_trainer()
        commands.clear()

    runner = CliRunner()
    result = runner.invoke(app, ["start", "--yes"])
    assert result.exit_code == 0, result.output
    assert "capture proxy running on http://localhost:8888" in result.output
    proxy = root / service.SYSTEMD_UNIT
    timer = root / service.SYSTEMD_TRAIN_TIMER
    job = root / service.SYSTEMD_TRAIN_UNIT
    assert proxy.exists()
    if schedule == "manual":
        assert not timer.exists() and not job.exists()
        assert ("disable", "--now", timer.name) in commands
        assert ("stop", job.name) in commands
        assert "training scheduled" not in result.output
    else:
        assert timer.exists() and job.exists()
        assert ("enable", timer.name) in commands
        assert ("restart", timer.name) in commands
        assert f"training scheduled {schedule}" in result.output

    result = runner.invoke(app, ["stop", "--keep-config"])
    assert result.exit_code == 0, result.output
    assert not proxy.exists() and not timer.exists() and not job.exists()
    assert ("disable", "--now", proxy.name) in commands
    assert ("disable", "--now", timer.name) in commands
    assert ("stop", job.name) in commands


@pytest.fixture
def claude(tmp_path, monkeypatch):
    monkeypatch.setenv("DISTILL_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    return service.claude_path()


def test_claude_settings_set_and_restore(claude):
    claude.parent.mkdir()
    claude.write_text(json.dumps({"model": "opus", "env": {"FOO": "1"}}))
    assert service.set_claude(claude, 7777)
    assert not service.set_claude(claude, 7777)  # already there
    data = json.loads(claude.read_text())
    assert data == {"model": "opus", "env": {"FOO": "1", "ANTHROPIC_BASE_URL": "http://localhost:7777"}}
    assert service.set_claude(claude, 8888)  # port change: our own value, replaced
    assert service.unset_claude(claude)
    assert json.loads(claude.read_text()) == {"model": "opus", "env": {"FOO": "1"}}
    assert not service.unset_claude(claude)


def test_claude_settings_created_and_removed_cleanly(claude):
    assert service.set_claude(claude, 7777)  # no file yet
    service.unset_claude(claude)
    assert json.loads(claude.read_text()) == {}


def test_claude_settings_leave_other_urls_alone(claude):
    claude.parent.mkdir()
    claude.write_text(json.dumps({"env": {"ANTHROPIC_BASE_URL": "https://gateway.corp"}}))
    with pytest.raises(ValueError, match="already sets"):
        service.set_claude(claude, 7777)
    claude.write_text("{not json")
    with pytest.raises(ValueError, match="valid JSON"):
        service.set_claude(claude, 7777)
    assert claude.read_text() == "{not json"


def test_claude_settings_stop_keeps_a_url_the_user_changed(claude):
    service.set_claude(claude, 7777)
    claude.write_text(json.dumps({"env": {"ANTHROPIC_BASE_URL": "https://gateway.corp"}}))
    assert not service.unset_claude(claude)
    assert json.loads(claude.read_text())["env"]["ANTHROPIC_BASE_URL"] == "https://gateway.corp"


@pytest.fixture
def mocked_start(claude, tmp_path, monkeypatch):
    from distill.cli import service as cli

    rc = tmp_path / ".zshrc"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SHELL", "/bin/zsh")
    monkeypatch.setattr(service, "codex_path", lambda: tmp_path / "codex.toml")
    monkeypatch.setattr(cli.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(service, "install", lambda port: None)
    monkeypatch.setattr(service, "uninstall", lambda *a: None)
    monkeypatch.setattr(cli, "wait_up", lambda port: True)
    return rc


@pytest.mark.parametrize("custom", [False, True])
def test_fish_api_start_and_stop(claude, mocked_start, tmp_path, monkeypatch, custom):
    from typer.testing import CliRunner

    from distill import config
    from distill.cli import app

    monkeypatch.setenv("SHELL", "/usr/bin/fish")
    if custom:
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "custom"))
    else:
        monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    p = tmp_path / ("custom" if custom else ".config") / "fish/config.fish"
    p.parent.mkdir(parents=True)
    user = "set -gx ANTHROPIC_BASE_URL https://gateway.example\n"
    p.write_text(user)
    rc = mocked_start
    legacy = "export ANTHROPIC_BASE_URL=https://gateway.example\n"
    rc.write_text(legacy)
    service.add_env(rc, 7777)  # left by an earlier version
    before = rc.read_text()
    config.save(config.Config(capture=["api"], train_schedule="manual"))
    runner = CliRunner()

    assert runner.invoke(app, ["start", "--yes"]).exit_code == 0
    assert p.read_text() == user + f"export ANTHROPIC_BASE_URL=http://localhost:7777  {service.MARK}\n"
    assert rc.read_text() == before
    assert runner.invoke(app, ["stop", "--keep-config"]).exit_code == 0
    assert service.MARK in p.read_text() and rc.read_text() == before
    assert runner.invoke(app, ["stop"]).exit_code == 0
    assert p.read_text() == user
    assert rc.read_text() == legacy


@pytest.mark.parametrize("blocked", ["fish", "legacy"])
@pytest.mark.parametrize("error", [ValueError, PermissionError])
def test_fish_stop_keeps_cleaning_when_one_profile_fails(mocked_start, tmp_path, monkeypatch, blocked, error):
    from typer.testing import CliRunner

    from distill.cli import app

    monkeypatch.setenv("SHELL", "/usr/bin/fish")
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    fish = tmp_path / ".config/fish/config.fish"
    legacy = mocked_start
    service.add_env(fish, 7777)
    service.add_env(legacy, 7777)
    broken, other = (fish, legacy) if blocked == "fish" else (legacy, fish)
    real = service.remove_env

    def busy(p):
        if p == broken:
            raise error(f"can't edit {p}")
        return real(p)

    monkeypatch.setattr(service, "remove_env", busy)
    result = CliRunner().invoke(app, ["stop"])
    assert result.exit_code == 0 and "can't edit" in result.output
    assert service.MARK in broken.read_text() and service.MARK not in other.read_text()


def test_start_covers_claude_code_in_every_app(claude, mocked_start):
    from typer.testing import CliRunner

    from distill import config
    from distill.cli import app

    config.save(config.Config(apps=["terminal", "t3", "cursor"], train_schedule="manual"))
    rc = mocked_start

    r = CliRunner().invoke(app, ["start", "--yes"])
    assert r.exit_code == 0, r.output
    assert json.loads(claude.read_text())["env"]["ANTHROPIC_BASE_URL"] == "http://localhost:7777"
    assert not rc.exists()  # Claude Code no longer depends on the shell profile
    out = " ".join(r.output.split())
    assert "T3 Code: Claude chats" in out and "Cursor: its own chat" in out

    r = CliRunner().invoke(app, ["stop"])
    assert r.exit_code == 0, r.output
    assert json.loads(claude.read_text()) == {}


def test_settings_permissions_kept(claude):
    claude.parent.mkdir()
    claude.write_text("{}")
    claude.chmod(0o640)
    service.set_claude(claude, 7777)
    assert claude.stat().st_mode & 0o777 == 0o640
    service.unset_claude(claude)
    assert claude.stat().st_mode & 0o777 == 0o640


def test_new_settings_file_is_private(claude):
    service.set_claude(claude, 7777)
    assert claude.stat().st_mode & 0o777 == 0o600


def test_settings_edit_redone_when_claude_code_writes_meanwhile(claude, monkeypatch):
    claude.parent.mkdir()
    claude.write_text("{}")
    real, hits = service.tempfile.mkstemp, []

    def racing(**k):  # Claude Code saves a permission rule while we're mid-edit
        if not hits:
            hits.append(1)
            claude.write_text(json.dumps({"permissions": {"allow": ["Bash(ls)"]}}))
        return real(**k)

    monkeypatch.setattr(service.tempfile, "mkstemp", racing)
    assert service.set_claude(claude, 7777)
    data = json.loads(claude.read_text())
    assert data["permissions"] == {"allow": ["Bash(ls)"]}
    assert data["env"]["ANTHROPIC_BASE_URL"] == "http://localhost:7777"
    assert [f for f in claude.parent.iterdir() if f.name != "settings.json"] == []  # no temp files left


def test_notes_follow_what_got_set_up():
    from distill.cli.service import notes

    apps = ["terminal", "t3", "cursor", "jetbrains"]
    assert not any("Claude chats" in n or "JetBrains" in n for n in notes(apps, claude=False, codex=True))
    only_claude = " ".join(notes(apps, claude=True, codex=False))
    assert "Codex" not in only_claude and "T3 Code: Claude chats" in only_claude
    assert notes(["terminal"], claude=False, codex=False) == []
    assert any("can't be captured" in n for n in notes(["cursor"], claude=False, codex=False))


def test_start_refused_gateway_claims_nothing(claude, mocked_start):
    from typer.testing import CliRunner

    from distill import config
    from distill.cli import app

    config.save(config.Config(capture=["claude-code"], apps=["terminal", "t3"], train_schedule="manual"))
    claude.parent.mkdir()
    claude.write_text(json.dumps({"env": {"ANTHROPIC_BASE_URL": "https://gateway.corp"}}))
    r = CliRunner().invoke(app, ["start", "--yes"])
    out = " ".join(r.output.split())
    assert "already sets" in out and "captured" not in out


def test_start_asks_apps_for_old_configs_and_stop_cleans_old_shell_line(claude, mocked_start):
    from typer.testing import CliRunner

    from distill import config
    from distill.cli import app

    config.path().parent.mkdir(parents=True, exist_ok=True)
    config.path().write_text("model: qwen3-4b\ncapture: [claude-code]\ntrain_schedule: manual\n")  # v0.1.0
    rc = mocked_start
    service.add_env(rc, 7777)  # v0.1.0 put Claude Code in the shell profile
    # VS Code / Cursor / JetBrains / T3, then "point Claude Code at the proxy?"
    r = CliRunner().invoke(app, ["start"], input="n\nn\nn\ny\ny\n")
    assert r.exit_code == 0, r.output
    assert config.load().apps == ["terminal", "t3"]
    assert CliRunner().invoke(app, ["stop"]).exit_code == 0
    assert "ANTHROPIC_BASE_URL" not in rc.read_text()


@pytest.fixture
def launchd(monkeypatch):
    monkeypatch.setattr(service.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(service.os, "getuid", lambda: 1000, raising=False)


@pytest.mark.usefixtures("launchd")
def test_reload_waits_for_the_old_job_to_exit(tmp_path, monkeypatch):
    import subprocess

    monkeypatch.setenv("DISTILL_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(service, "plist_path", lambda label=service.LABEL: tmp_path / f"{label}.plist")
    monkeypatch.setattr(service.time, "sleep", lambda s: None)
    calls, exiting = [], [2]  # the old proxy takes two checks to exit

    def run(cmd, **k):
        calls.append(cmd[1])
        if cmd[1] == "print":
            exiting[0] -= 1
            rc = 0 if exiting[0] >= 0 else 113
        elif cmd[1] == "bootstrap":
            rc = 5 if exiting[0] >= 0 else 0  # launchd's "Input/output error" while still exiting
        else:
            rc = 0
        return subprocess.CompletedProcess(cmd, rc, "", "Bootstrap failed: 5" if rc == 5 else "")

    monkeypatch.setattr(service.subprocess, "run", run)
    service.install(7777)
    assert calls == ["bootout", "print", "print", "print", "bootstrap"]


@pytest.mark.usefixtures("launchd")
def test_failed_load_is_a_clear_error(tmp_path, monkeypatch):
    import subprocess

    monkeypatch.setenv("DISTILL_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(service, "plist_path", lambda label=service.LABEL: tmp_path / f"{label}.plist")
    monkeypatch.setattr(service, "unload", lambda *a, **k: None)
    monkeypatch.setattr(
        service.subprocess,
        "run",
        lambda cmd, **k: subprocess.CompletedProcess(cmd, 5, "", "Bootstrap failed: 5"),
    )
    with pytest.raises(RuntimeError, match="couldn't load dev.distill.proxy"):
        service.install(7777)


@pytest.mark.usefixtures("launchd")
def test_never_loads_over_a_job_that_wont_exit(tmp_path, monkeypatch):
    import subprocess

    monkeypatch.setenv("DISTILL_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(service, "plist_path", lambda label=service.LABEL: tmp_path / f"{label}.plist")
    clock = iter(range(1000))
    monkeypatch.setattr(service.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(service.time, "sleep", lambda s: None)
    calls = []

    def run(cmd, **k):
        calls.append(cmd[1])
        return subprocess.CompletedProcess(cmd, 0, "", "")  # `print` keeps finding it

    monkeypatch.setattr(service.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="still stopping"):
        service.install(7777)
    assert "bootstrap" not in calls


@pytest.mark.usefixtures("launchd")
def test_hung_launchctl_is_an_error(monkeypatch):
    import subprocess

    def hang(cmd, **k):
        raise subprocess.TimeoutExpired(cmd, k["timeout"])

    monkeypatch.setattr(service.subprocess, "run", hang)
    with pytest.raises(RuntimeError, match="isn't responding"):
        service.unload(quiet=True)


@pytest.mark.parametrize("suffix", ["", " demo[blue]", " demo[/blue]"])
def test_start_explains_a_proxy_that_wont_load(claude, mocked_start, monkeypatch, suffix):
    from typer.testing import CliRunner

    from distill import config
    from distill.cli import app

    config.save(config.Config(apps=["terminal"], train_schedule="manual"))

    def fail(port):
        raise RuntimeError(f"launchctl couldn't load dev.distill.proxy: Bootstrap failed: 5{suffix}")

    monkeypatch.setattr(service, "install", fail)
    r = CliRunner().invoke(app, ["start", "--yes"])
    out = " ".join(r.output.split())
    assert r.exit_code == 1 and f"Bootstrap failed: 5{suffix}" in out and "distill stop" in out
    assert not claude.exists()  # nothing pointed at a proxy that isn't there


@pytest.mark.parametrize(
    ("system", "folder", "expected"),
    [
        ("Darwin", "demo[blue]", "demo[blue]/proxy.log"),
        ("Darwin", "work[/red]", "work[/red]/proxy.log"),
        ("Darwin", "plain", "plain/proxy.log"),
        ("Linux", "plain", f"`journalctl --user -u {service.SYSTEMD_UNIT}`"),
    ],
)
def test_start_timeout_preserves_literal_log_hint(mocked_start, monkeypatch, system, folder, expected):
    from typer.testing import CliRunner

    from distill import config
    from distill.cli import app
    from distill.cli import service as cli

    monkeypatch.setenv("DISTILL_HOME", folder)
    monkeypatch.setattr(config, "load", lambda: config.Config())
    monkeypatch.setattr(cli.platform, "system", lambda: system)
    monkeypatch.setattr(cli, "wait_up", lambda port: False)
    result = CliRunner().invoke(app, ["start", "--yes"])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert f"proxy didn't come up; see {expected}" in " ".join(result.output.split())


@pytest.mark.parametrize("suffix", ["", " demo[/blue]", " demo[blue]"])
def test_start_carries_on_when_only_the_trainer_fails(claude, mocked_start, monkeypatch, suffix):
    from typer.testing import CliRunner

    from distill import config
    from distill.cli import app

    config.save(config.Config(apps=["terminal"], capture=["claude-code"]))

    def fail():
        raise RuntimeError(f"launchctl couldn't load dev.distill.train: Bootstrap failed: 5{suffix}")

    monkeypatch.setattr(service, "install_trainer", fail)
    r = CliRunner().invoke(app, ["start", "--yes"])
    assert r.exit_code == 0, r.output
    assert f"dev.distill.train: Bootstrap failed: 5{suffix}" in " ".join(r.output.split())
    assert json.loads(claude.read_text())["env"]["ANTHROPIC_BASE_URL"] == "http://localhost:7777"


@pytest.mark.parametrize("step", ["start", "stop"])
def test_codex_saving_mid_edit_is_kept(tmp_path, monkeypatch, step):
    p = tmp_path / "config.toml"
    p.write_text('model = "a"\n')
    if step == "stop":
        service.set_codex(p, 7777)
    real = service.strip_marked
    once = []

    def codex_saves(text):  # Codex writes its config while we're working on ours
        if not once:
            once.append(1)
            p.write_text(p.read_text() + '\n[projects."/x"]\ntrust_level = "trusted"\n')
        return real(text)

    monkeypatch.setattr(service, "strip_marked", codex_saves)
    service.set_codex(p, 8888) if step == "start" else service.unset_codex(p)
    text = p.read_text()
    assert 'trust_level = "trusted"' in text and 'model = "a"' in text
    assert ("localhost:8888" in text) == (step == "start")


def test_stop_restores_the_rest_when_one_file_keeps_changing(claude, mocked_start, tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from distill import config
    from distill.cli import app

    config.save(config.Config(capture=["claude-code", "codex"], train_schedule="manual"))
    assert CliRunner().invoke(app, ["start", "--yes"]).exit_code == 0
    codex = tmp_path / "codex.toml"
    assert "localhost" in codex.read_text()

    def busy(p):
        raise ValueError(f"{p} kept changing; try again")

    monkeypatch.setattr(service, "unset_claude", busy)
    r = CliRunner().invoke(app, ["stop"])
    assert r.exit_code == 0 and "kept changing" in r.output
    assert "localhost" not in codex.read_text()


def test_start_on_a_manual_schedule_removes_the_trainer(claude, mocked_start, monkeypatch):
    from typer.testing import CliRunner

    from distill import config
    from distill.cli import app

    gone = []
    monkeypatch.setattr(service, "uninstall", lambda label=service.LABEL: gone.append(label))
    monkeypatch.setattr(service, "install_trainer", lambda: pytest.fail("scheduled on manual"))
    config.save(config.Config(capture=["claude-code"], apps=["terminal"], train_schedule="manual"))
    r = CliRunner().invoke(app, ["start", "--yes"])
    assert r.exit_code == 0, r.output
    assert gone == [service.TRAINER]


def test_symlinked_profile_stays_a_symlink(tmp_path):
    real = tmp_path / "dotfiles" / "zshrc"
    real.parent.mkdir()
    real.write_text("alias ll='ls -l'\n")
    link = tmp_path / ".zshrc"
    link.symlink_to(real)
    assert service.add_env(link, 7777)
    assert link.is_symlink() and "ANTHROPIC_BASE_URL" in real.read_text()
    assert service.remove_env(link)
    assert link.is_symlink() and real.read_text() == "alias ll='ls -l'\n"


def test_stop_reports_claude_settings_that_keep_changing(claude, monkeypatch):
    service.set_claude(claude, 7777)
    n = [0]
    real = service._parse

    def churn(p, text):  # Claude Code saves on every attempt
        n[0] += 1
        claude.write_text(claude.read_text().rstrip("\n") + " " * n[0] + "\n")
        return real(p, text)

    monkeypatch.setattr(service, "_parse", churn)
    with pytest.raises(ValueError, match="kept changing"):
        service.unset_claude(claude)


@pytest.mark.parametrize(
    ("env_var", "use_dummy_http_proxy"),
    [
        ("HTTP_PROXY", True),
        ("ALL_PROXY", False),
    ],
)
def test_wait_up_ignores_proxy_env(monkeypatch, env_var, use_dummy_http_proxy):
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from distill.cli import service as cli_service

    class HealthHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == "/distill/health" else 404)
            self.end_headers()

        def log_message(self, format, *args):
            pass

    class DummyProxyHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(502)
            self.end_headers()

        def log_message(self, format, *args):
            pass

    for var in (
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
        "NO_PROXY",
        "no_proxy",
    ):
        monkeypatch.delenv(var, raising=False)

    health_server = HTTPServer(("127.0.0.1", 0), HealthHandler)
    health_port = health_server.server_address[1]
    threading.Thread(target=health_server.serve_forever, daemon=True).start()

    dummy_proxy = None
    try:
        if use_dummy_http_proxy:
            dummy_proxy = HTTPServer(("127.0.0.1", 0), DummyProxyHandler)
            proxy_port = dummy_proxy.server_address[1]
            threading.Thread(target=dummy_proxy.serve_forever, daemon=True).start()
            monkeypatch.setenv(env_var, f"http://127.0.0.1:{proxy_port}")
        else:
            monkeypatch.setenv(env_var, "socks5://127.0.0.1:1080")

        assert cli_service.wait_up(health_port, secs=2) is True
    finally:
        health_server.shutdown()
        health_server.server_close()
        if dummy_proxy is not None:
            dummy_proxy.shutdown()
            dummy_proxy.server_close()


@pytest.mark.parametrize(
    ("value", "expected"),
    [("0", None), ("-1", None), ("65536", None), ("1", 1), ("65535", 65535), (None, 8888)],
)
def test_proxy_port(tmp_path, monkeypatch, value, expected):
    from unittest.mock import patch

    from rich.text import Text
    from typer.testing import CliRunner

    from distill import config, proxy, store
    from distill.cli import app

    monkeypatch.setenv("DISTILL_HOME", str(tmp_path))
    config.save(config.Config(proxy_port=8888))
    args = ["proxy"] if value is None else ["proxy", "--port", value]
    with patch.object(store, "connect") as connect, patch.object(proxy, "serve") as serve:
        result = CliRunner().invoke(app, args)

    if expected is None:
        assert result.exit_code == 2
        assert "--port" in Text.from_ansi(result.output).plain
        connect.assert_not_called()
        serve.assert_not_called()
    else:
        assert result.exit_code == 0, result.output
        serve.assert_called_once()
        assert serve.call_args.args[0] == expected
