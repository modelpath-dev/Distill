from types import SimpleNamespace

import pytest

from distill import hw


@pytest.mark.parametrize(("arch", "engine"), [("arm64", "mlx"), ("x86_64", None)])
def test_detect_mac(tmp_path, monkeypatch, arch, engine):
    monkeypatch.setattr(hw.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hw.platform, "machine", lambda: arch)
    values = {"machdep.cpu.brand_string": "Demo CPU", "hw.memsize": str(16 * 1024**3)}
    monkeypatch.setattr(hw, "_sysctl", values.__getitem__)
    monkeypatch.setattr(hw.shutil, "disk_usage", lambda path: SimpleNamespace(free=80 * 1024**3))

    machine = hw.detect(tmp_path)

    assert machine.chip == "Demo CPU"
    assert machine.mem_gb == 16
    assert machine.disk_gb == 80
    assert machine.engine == engine
