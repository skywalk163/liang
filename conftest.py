# 根 conftest：让 src 布局无需安装即可 import，且 pytest 临时目录用短路径（Windows 防 WinError 206）
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

SHORT_TMP = Path(r"G:\dswork\duan-light-merge\lt")
try:
    SHORT_TMP.mkdir(parents=True, exist_ok=True)
    if SHORT_TMP.exists():
        os.environ["TMP"] = str(SHORT_TMP)
        os.environ["TEMP"] = str(SHORT_TMP)
except OSError:
    pass

os.environ.setdefault("LIANG_HOME", str(ROOT))