"""统一验证入口：设置短 TMP/TEMP 与 PYTHONPATH 后运行 pytest。

用法（Windows / macOS / Linux 相同）：
    python scripts/verify.py tests/test_cli.py [其他 pytest 参数]

短临时目录按优先级解析（移除本机硬编码路径）：
    LIANG_TMP > LIANG_SHORT_TMP > 系统短目录（Windows 优先已有的 C:\\t / %TEMP%
    中较短者或 tempfile.gettempdir()；非 Windows 用 /tmp 或 tempfile.gettempdir()）。
pytest cache_dir 与 basetemp 都落在该临时目录下；项目根由本文件位置自动定位，
与当前 cwd 无关。
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def resolve_short_tmp() -> Path:
    """解析短临时目录：环境变量 > 系统短目录。不创建目录、无副作用。"""
    for key in ("LIANG_TMP", "LIANG_SHORT_TMP"):
        raw = (os.environ.get(key) or "").strip()
        if raw:
            return Path(raw).expanduser()
    if os.name == "nt":
        cands: list[Path] = []
        for raw in (r"C:\t", os.environ.get("TEMP", ""), tempfile.gettempdir()):
            if raw:
                p = Path(raw)
                if p.exists() and p.is_dir():
                    cands.append(p)
        if cands:
            return min(cands, key=lambda p: len(str(p)))
        return Path(tempfile.gettempdir())
    for raw in ("/tmp", tempfile.gettempdir()):
        if raw:
            p = Path(raw)
            if p.exists() and p.is_dir():
                return p
    return Path(tempfile.gettempdir())


def main() -> int:
    short_tmp = resolve_short_tmp()
    try:
        short_tmp.mkdir(parents=True, exist_ok=True)
    except OSError:
        short_tmp = Path(tempfile.gettempdir())
        try:
            short_tmp.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
    env = dict(os.environ)
    env["TMP"] = str(short_tmp)
    env["TEMP"] = str(short_tmp)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["LIANG_HOME"] = str(ROOT)
    cache_dir = short_tmp / "pytest_cache"
    basetemp = short_tmp / f"pt_{os.getpid()}"
    cmd = [sys.executable, "-m", "pytest", "-q",
           "-o", f"cache_dir={cache_dir}",
           "--basetemp", str(basetemp), *sys.argv[1:]]
    return subprocess.call(cmd, cwd=str(ROOT), env=env)


if __name__ == "__main__":
    sys.exit(main())