import platform
import subprocess

import pytest

from distill import config, sched


@pytest.fixture
def supplies(tmp_path, monkeypatch):
    root = tmp_path / "power_supply"
    root.mkdir()
    monkeypatch.setattr(sched, "POWER_SUPPLY", root, raising=False)
    monkeypatch.setattr(platform, "system", lambda: "Linux")

    def add(name, **attrs):
        path = root / name
        path.mkdir()
        for key, value in attrs.items():
            (path / key).write_text(str(value) + "\n")

    return add


@pytest.mark.parametrize("online", [0, 1])
def test_linux_battery_needs_online_ac(supplies, online):
    supplies("BAT0", type="Battery", scope="System", present=1)
    supplies("AC", type="Mains", online=online)
    assert sched.on_ac() is bool(online)


def test_linux_desktop_without_system_battery_is_plugged_in(supplies):
    supplies("mouse", type="Battery", scope="Device")
    assert sched.on_ac()


def test_linux_absent_system_battery_is_ignored(supplies):
    supplies("BAT0", type="Battery", present=0)
    assert sched.on_ac()


def test_linux_battery_ignores_device_power(supplies):
    supplies("BAT0", type="Battery")
    supplies("USB", type="USB", scope="Device", online=1)
    assert not sched.on_ac()


def test_linux_battery_without_positive_power_evidence_is_not_ac(supplies):
    supplies("BAT0", type="Battery")
    supplies("AC", type="Mains", online="unknown")
    assert not sched.on_ac()


def test_linux_missing_power_supply_data_is_not_ac(tmp_path, monkeypatch):
    monkeypatch.setattr(sched, "POWER_SUPPLY", tmp_path / "missing", raising=False)
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    assert not sched.on_ac()


def test_macos_power_detection_is_unchanged(monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")

    def run(args, **kwargs):
        assert args == ["pmset", "-g", "ps"]
        return subprocess.CompletedProcess(args, 0, "Now drawing from 'AC Power'", "")

    monkeypatch.setattr(sched.subprocess, "run", run)
    assert sched.on_ac()


@pytest.mark.parametrize(
    "attrs",
    [
        {"type": ""},
        {"type": "Unknown"},
        {"type": "Battery", "present": "unknown"},
        {"type": "Battery", "present": ""},
        {"type": "Mains", "scope": "garbled", "online": 1},
        {"type": "Mains", "scope": "Unknown", "online": 1},
        {"type": "Mains", "online": "unknown"},
        {"type": "Mains"},
        {"type": "Mains", "online": 0},
        {"type": "UPS", "online": 1},
    ],
)
def test_linux_unknown_power_supply_is_not_ac(supplies, attrs):
    supplies("uncertain", **attrs)
    assert not sched.on_ac()


def test_linux_empty_power_supply_directory_counts_as_desktop(supplies):
    assert sched.on_ac()


def test_linux_usb_power_counts_as_ac(supplies):
    supplies("BAT0", type="Battery")
    supplies("USB", type="USB", online=1)
    assert sched.on_ac()


@pytest.mark.parametrize(
    ("reply", "returncode", "expected"),
    [
        ("b true\nt 400000000\n", 0, 600.0),
        ("b true\nt 400000001\n", 0, 599.999999),
        ("b true\nt 1\n", 0, 999.999999),
        ("b false\nt 1\n", 0, 0.0),
        ("b true\nt 0\n", 0, 0.0),
        ("b true\nt 1000000001\n", 0, 0.0),
        ("b true\nt -1\n", 0, 0.0),
        ("b true\nt +1\n", 0, 0.0),
        ("b true\nt 1_000\n", 0, 0.0),
        ("b true\nt invalid\n", 0, 0.0),
        ("b true\nu 1\n", 0, 0.0),
        ("b true\n", 0, 0.0),
        ("", 0, 0.0),
        ("b true\nt 1\n", 1, 0.0),
    ],
)
def test_linux_idle_uses_logind_monotonic_time(monkeypatch, reply, returncode, expected):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(sched.time, "monotonic_ns", lambda: 1_000_000_000_000)

    def run(args, **kwargs):
        assert args == [
            "busctl",
            "--system",
            "get-property",
            "org.freedesktop.login1",
            "/org/freedesktop/login1",
            "org.freedesktop.login1.Manager",
            "IdleHint",
            "IdleSinceHintMonotonic",
        ]
        assert kwargs["timeout"] == 5
        return subprocess.CompletedProcess(args, returncode, reply, "")

    monkeypatch.setattr(sched.subprocess, "run", run)
    assert sched.idle_secs() == pytest.approx(expected)
    monkeypatch.setattr(sched, "on_ac", lambda: True)
    assert sched.free(config.Config())[0] is (expected >= 600)


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError("busctl missing"),
        PermissionError("logind inaccessible"),
        subprocess.TimeoutExpired("busctl", 5),
        UnicodeError("invalid output"),
    ],
)
def test_linux_unavailable_logind_is_not_idle(monkeypatch, error):
    monkeypatch.setattr(platform, "system", lambda: "Linux")

    def run(args, **kwargs):
        raise error

    monkeypatch.setattr(sched.subprocess, "run", run)
    assert sched.idle_secs() == 0
    monkeypatch.setattr(sched, "on_ac", lambda: True)
    assert sched.free(config.Config()) == (False, "machine in use")


def test_macos_idle_detection_is_unchanged(monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")

    def run(args, **kwargs):
        assert args == ["ioreg", "-c", "IOHIDSystem"]
        return subprocess.CompletedProcess(args, 0, '"HIDIdleTime" = 600000000000', "")

    monkeypatch.setattr(sched.subprocess, "run", run)
    assert sched.idle_secs() == 600
