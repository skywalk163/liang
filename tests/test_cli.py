import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_cli(*args: str):
    env = {"PYTHONPATH": str(ROOT / "src"), "PYTHONIOENCODING": "utf-8", "LIANG_HOME": str(ROOT)}
    import os

    env = {**os.environ, **env}
    return subprocess.run([sys.executable, "-m", "liang", *args], cwd=str(ROOT),
                          capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)


def test_help_lists_all_subcommands():
    r = run_cli("--help")
    assert r.returncode == 0, r.stderr
    for word in ["data", "factor", "train", "backtest", "signal", "paper", "fill", "report", "strategies", "research", "auto"]:
        assert word in r.stdout, f"{word} missing from --help"


def test_subcommand_help_and_unknown():
    for cmd in (["data", "sync", "--help"], ["backtest", "--help"], ["auto", "daily", "--help"], ["research", "run", "--help"]):
        r = run_cli(*cmd)
        assert r.returncode == 0, r.stderr
    r = run_cli("data", "sync", "--help")
    assert "--core-only" in r.stdout and "--no-adj" in r.stdout
    r = run_cli("no-such-cmd")
    assert r.returncode != 0


def test_config_defaults_and_redlines(tmp_path):
    sys.path.insert(0, str(ROOT / "src"))
    from liang.config import load_config

    cfg = load_config()
    assert cfg["backtest"]["initial_cash"] == 80000
    assert cfg["execution"]["real_money"] == "forbidden"
    assert cfg["execution"]["broker_api"] == "none"
    assert cfg["execution"]["mode"] == "auto_paper"
    assert cfg["costs"]["commission_rate"] == 0.00025
    assert cfg["costs"]["stamp_tax_rate"] == 0.0005
    assert cfg["lifecycle"]["max_online_strategies"] == 10
    assert cfg["regime"]["confirm_days"] == 5
    # 红线：试图开真实资金必须报错
    bad = tmp_path / "bad.yaml"
    bad.write_text("execution:\n  real_money: allowed\n", encoding="utf-8")
    import pytest

    with pytest.raises(ValueError):
        load_config(bad)


def test_unimplemented_subcommand_returns_3():
    r = run_cli("data", "sync", "--offline")
    assert r.returncode in (0, 3)  # 实现后为 0，骨架期为 3
    if r.returncode == 3:
        assert "尚未实现" in r.stderr