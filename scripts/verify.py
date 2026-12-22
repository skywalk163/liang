"""统一验证入口：设置短 TMP/TEMP 与 PYTHONPATH 后运行 pytest。

用法：python scripts/verify.py tests/test_cli.py [其他 pytest 参数]
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHORT_TMP = Path(r"G:\dswork\duan-light-merge\lt")


def main() -> int:
    try:
        SHORT_TMP.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    env = dict(os.environ)
    env["TMP"] = str(SHORT_TMP)
    env["TEMP"] = str(SHORT_TMP)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["LIANG_HOME"] = str(ROOT)
    cmd = [sys.executable, "-m", "pytest", "-q", "-o", "cache_dir=G:/dswork/duan-light-merge/lt/pytest_cache",
           "--basetemp", str(SHORT_TMP / f"pt_{os.getpid()}"), *sys.argv[1:]]
    return subprocess.call(cmd, cwd=str(ROOT), env=env)


if __name__ == "__main__":
    sys.exit(main())