"""T-1225：跨平台可移植性测试——无本机硬编码绝对路径 + verify.py 路径解析可在任意 cwd 工作。"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SCAN_FILES = [
    ROOT / "README.md",
    ROOT / "scripts" / "verify.py",
    ROOT / "conftest.py",
    ROOT / "tests" / "test_e2e.py",
    ROOT / "docs" / "跨平台与扩展接口.md",
]

BANNED = [
    "G:\\dswork",
    "G:/dswork",
    "C:\\Users\\",
    "C:/Users/",
    "/Users/",
    "duan-light-merge",
]


def _load_verify_module():
    path = ROOT / "scripts" / "verify.py"
    spec = importlib.util.spec_from_file_location("liang_verify_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_scan_files_exist_and_have_no_local_absolute_paths():
    for path in SCAN_FILES:
        assert path.exists(), f"缺少文件: {path}"
        text = path.read_text(encoding="utf-8")
        for bad in BANNED:
            assert bad not in text, f"{path.name} 含本机硬编码路径片段: {bad!r}"


def test_temp_dir_env_priority_documented_and_implemented():
    for name in ("README.md", "scripts/verify.py", "conftest.py", "tests/test_e2e.py",
                 "docs/跨平台与扩展接口.md"):
        text = (ROOT / name).read_text(encoding="utf-8") if name in ("README.md",) else (
            ROOT / name).read_text(encoding="utf-8")
        assert "LIANG_TMP" in text, f"{name} 未说明/实现 LIANG_TMP"
        assert "LIANG_SHORT_TMP" in text, f"{name} 未说明/实现 LIANG_SHORT_TMP"

    mod = _load_verify_module()
    old_tmp = os.environ.pop("LIANG_TMP", None)
    old_short = os.environ.pop("LIANG_SHORT_TMP", None)
    try:
        os.environ["LIANG_TMP"] = "/tmp/liang_tmp_a"
        os.environ["LIANG_SHORT_TMP"] = "/tmp/liang_tmp_b"
        assert mod.resolve_short_tmp() == Path("/tmp/liang_tmp_a")  # LIANG_TMP 优先
        del os.environ["LIANG_TMP"]
        assert mod.resolve_short_tmp() == Path("/tmp/liang_tmp_b")  # 次选 LIANG_SHORT_TMP
        del os.environ["LIANG_SHORT_TMP"]
        p = mod.resolve_short_tmp()
        assert p.exists() and p.is_dir()
        if os.name != "nt":
            assert p == Path("/tmp") or p == Path(tempfile.gettempdir())
    finally:
        os.environ.pop("LIANG_TMP", None)
        os.environ.pop("LIANG_SHORT_TMP", None)
        if old_tmp is not None:
            os.environ["LIANG_TMP"] = old_tmp
        if old_short is not None:
            os.environ["LIANG_SHORT_TMP"] = old_short


def test_verify_py_resolves_root_regardless_of_cwd(tmp_path, monkeypatch):
    mod = _load_verify_module()
    assert mod.ROOT == ROOT
    assert Path(mod.__file__).resolve() == (ROOT / "scripts" / "verify.py").resolve()

    # 在任意 cwd（此处为 tmp_path）通过 subprocess 轻量调用 verify.py（--version，不触发测试）
    short_tmp = tmp_path / "short_tmp"
    env = dict(os.environ)
    env["LIANG_TMP"] = str(short_tmp)
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify.py"), "--version"],
        cwd=str(tmp_path), capture_output=True, text=True, env=env, timeout=120)
    assert proc.returncode == 0, f"verify.py 在任意 cwd 失败: {proc.stdout}\n{proc.stderr}"
    out = (proc.stdout + proc.stderr).lower()
    assert "pytest" in out
    assert short_tmp.exists(), "verify.py 应创建 LIANG_TMP 指定的短临时目录"
    # 不应在调用者 cwd 下生成硬编码盘符目录
    assert not any(p.name.startswith("G:") for p in tmp_path.iterdir())


def test_readme_and_docs_cover_cross_platform_and_extension_contract():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "git clone <repo-url> liang" in readme
    assert "PowerShell" in readme and ("bash" in readme or "POSIX" in readme)
    assert "--home" in readme and "LIANG_HOME" in readme
    assert "LIANG_TMP" in readme and "LIANG_SHORT_TMP" in readme
    # 保留原有必需要素
    for kw in ("安装", "快速开始", "data sync", "auto daily", "install_tasks.ps1", "目录", "虚拟资金"):
        assert kw in readme

    doc = (ROOT / "docs" / "跨平台与扩展接口.md").read_text(encoding="utf-8")
    assert "AlternativeDataProvider" in doc
    assert "ALT_COLS" in doc and "available_date" in doc
    for kw in ("ScoreModel", "ModelRegistry", "LGBMModelAdapter", "SequenceModelAdapter",
               "RLPolicyAdapter", "EnvProtocol", "OptionalDependencyError"):
        assert kw in doc
    for kw in ("纯虚拟资金", "不接实盘", "LIANG_TMP", "LIANG_SHORT_TMP", "--home", "LIANG_HOME"):
        assert kw in doc

    # 实现文件应无硬编码盘符临时目录
    verify_text = (ROOT / "scripts" / "verify.py").read_text(encoding="utf-8")
    assert "cache_dir" in verify_text and "basetemp" in verify_text
    assert "ROOT / \"src\"" in verify_text or "ROOT / 'src'" in verify_text