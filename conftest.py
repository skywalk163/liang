# 根 conftest：让 src 布局无需安装即可 import，且 pytest 临时目录用短路径
# （Windows 防 WinError 206；路径跨平台解析，不再硬编码本机绝对路径）
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def resolve_short_tmp() -> Path:
    """解析短临时目录：LIANG_TMP / LIANG_SHORT_TMP > 系统短目录。"""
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


SHORT_TMP = resolve_short_tmp()
try:
    SHORT_TMP.mkdir(parents=True, exist_ok=True)
    if SHORT_TMP.exists():
        os.environ["TMP"] = str(SHORT_TMP)
        os.environ["TEMP"] = str(SHORT_TMP)
except OSError:
    pass

os.environ.setdefault("LIANG_HOME", str(ROOT))