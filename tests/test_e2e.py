"""T-17 总验收端到端测试：从零环境（空 data/ outputs/）用 CLI 一条链复现
`data sync → factor run → train → backtest → report → auto daily`，并校验最终文档与 KPI 报告存在。
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def _resolve_short_tmp() -> Path:
    """短临时目录：LIANG_TMP / LIANG_SHORT_TMP > 系统短目录（跨平台，无硬编码路径）。"""
    for key in ("LIANG_TMP", "LIANG_SHORT_TMP"):
        raw = (os.environ.get(key) or "").strip()
        if raw:
            return Path(raw).expanduser()
    if os.name == "nt":
        cands = []
        for raw in (r"C:\t", os.environ.get("TEMP", ""), tempfile.gettempdir()):
            if raw and Path(raw).exists() and Path(raw).is_dir():
                cands.append(Path(raw))
        if cands:
            return min(cands, key=lambda p: len(str(p)))
        return Path(tempfile.gettempdir())
    for raw in ("/tmp", tempfile.gettempdir()):
        if raw and Path(raw).exists() and Path(raw).is_dir():
            return Path(raw)
    return Path(tempfile.gettempdir())


def _prep_home(tmp: Path) -> Path:
    """构造零环境项目根：只带配置与代码入口（research/），data/ 与 outputs/ 为空。"""
    for name in ("configs", "research"):
        src = ROOT / name
        dst = tmp / name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    (tmp / "data").mkdir(exist_ok=True)
    (tmp / "outputs").mkdir(exist_ok=True)
    return tmp


def run_cli(home: Path, *args: str, timeout: int = 600) -> subprocess.CompletedProcess:
    short_tmp = _resolve_short_tmp()
    try:
        short_tmp.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONIOENCODING": "utf-8", "LIANG_HOME": str(home),
           "TMP": str(short_tmp), "TEMP": str(short_tmp)}
    return subprocess.run([PY, "-m", "liang", "--home", str(home), *args], cwd=str(ROOT),
                          capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
                          timeout=timeout)


@pytest.fixture(scope="module")
def zero_env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("liang_zero_env")
    return _prep_home(tmp)


@pytest.fixture(scope="module")
def chain(zero_env):
    """在零环境跑完整一条链（module 级共享，避免每个用例重复跑训练/回测）。"""
    home = zero_env
    steps = []
    logs = {}

    def _run(name, *args, timeout=600):
        r = run_cli(home, *args, timeout=timeout)
        steps.append((name, r.returncode, " ".join(args)))
        logs[name] = (r.stdout or "") + (r.stderr or "")
        return r

    r = _run("data_sync", "data", "sync", "--offline", "--no-aux")
    if r.returncode != 0:
        r = _run("data_sync", "data", "sync", "--offline")
    assert r.returncode == 0, logs["data_sync"][-1500:]
    r = _run("factor_run", "factor", "run", "--offline")
    assert r.returncode == 0, logs["factor_run"][-1500:]
    r = _run("train", "train", "--quick", "--offline")
    assert r.returncode == 0, logs["train"][-2000:]
    r = _run("backtest_s1", "backtest", "--strategy", "s1", "--offline", "--start", "2024-06-01", "--end", "2024-08-12")
    assert r.returncode == 0, logs["backtest_s1"][-2000:]
    r = _run("backtest_lgbm", "backtest", "--strategy", "lgbm", "--offline", "--start", "2024-06-01", "--end", "2024-08-12")
    assert r.returncode == 0, logs["backtest_lgbm"][-2000:]
    r = _run("report_paper", "report", "--paper", "--offline")
    assert r.returncode == 0, logs["report_paper"][-1500:]
    r = _run("auto_daily", "auto", "daily", "--offline")
    assert r.returncode == 0, logs["auto_daily"][-2000:]
    return {"home": home, "steps": steps, "logs": logs}


def test_zero_env_chain_all_commands_succeed(chain):
    home = chain["home"]
    for name, rc, cmd in chain["steps"]:
        assert rc == 0, f"{name} ({cmd}) 失败：\n{chain['logs'][name][-1200:]}"
    # 数据落盘
    raw = list((home / "data").rglob("*.parquet"))
    assert len(raw) > 0, "data/ 下没有任何 parquet 产物"
    # 因子文件
    fdir = home / "data" / "factors"
    assert fdir.exists() and list(fdir.glob("factors_*.parquet")), "因子文件缺失"
    # 模型预测（train --quick 输出 outputs/pred/pred_all.parquet）
    assert (home / "outputs" / "pred" / "pred_all.parquet").exists() or any(
        "pred" in p.name for p in (home / "outputs").rglob("*")), "预测产物缺失"
    # 回测报告（backtest 产出 .html；auto daily 另产出 .md 日报）
    rdir = home / "outputs" / "reports"
    assert rdir.exists()
    reports = list(rdir.glob("*.html"))
    assert len(reports) >= 2, f"回测 HTML 报告不足：{[p.name for p in reports]}"
    txt_all = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in reports[:6])
    assert ("年化" in txt_all) and ("回撤" in txt_all)


def test_zero_env_auto_daily_artifacts(chain):
    home = chain["home"]
    log = chain["logs"]["auto_daily"]
    assert "[auto daily" in log and "成功" in log
    # 日报 + 信号 + 虚拟台账
    daily_reports = list((home / "outputs" / "reports").glob("daily_*.md"))
    assert daily_reports, "日报缺失"
    dtxt = daily_reports[0].read_text(encoding="utf-8")
    assert "每日自动运行日报" in dtxt and "异常与 MISSED 标记" in dtxt
    assert list((home / "outputs" / "signals").glob("*.csv")), "盘后信号 csv 缺失"
    assert list((home / "data" / "paper").glob("ledger*")), "虚拟台账缺失"
    # 因子日快照、regime 落盘
    assert list((home / "outputs" / "factors").glob("*.csv")), "因子打分快照缺失"
    assert (home / "data" / "regime" / "regime_all.parquet").exists(), "regime 未落盘"


def test_zero_env_after_daily_more_commands(chain):
    home = chain["home"]
    # research run dry-run（周度/月度）
    r = run_cli(home, "research", "run", "--weekly", "--dry-run", "--offline", timeout=180)
    assert r.returncode == 0 and "周度挖掘" in r.stdout, (r.stdout + r.stderr)[-800:]
    r = run_cli(home, "research", "run", "--monthly", "--dry-run", "--offline", timeout=180)
    assert r.returncode == 0 and "月度评审" in r.stdout, (r.stdout + r.stderr)[-800:]
    # report 周报/月报（空台账或已有台账都应成功）
    r = run_cli(home, "report", "--weekly", "--offline", timeout=180)
    assert r.returncode == 0, (r.stdout + r.stderr)[-800:]
    assert list((home / "outputs" / "reports").glob("weekly_*.md")), "周报缺失"
    r = run_cli(home, "report", "--monthly", "--offline", timeout=180)
    assert r.returncode == 0, (r.stdout + r.stderr)[-800:]
    assert list((home / "outputs" / "reports").glob("monthly_*.md")), "月报缺失"
    # auto weekly / monthly dry-run
    for sub in ("weekly", "monthly"):
        r = run_cli(home, "auto", sub, "--dry-run", "--offline", timeout=120)
        assert r.returncode == 0 and f"auto {sub}" in r.stdout, (r.stdout + r.stderr)[-600:]


def test_zero_env_idempotent_auto_daily(chain):
    home = chain["home"]
    r = run_cli(home, "auto", "daily", "--offline", timeout=300)
    assert r.returncode == 0, (r.stdout + r.stderr)[-800:]
    assert "幂等跳过" in r.stdout or "已撮合过" in r.stdout, r.stdout[-800:]


def test_final_docs_exist_and_cover_kpis():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for kw in ("安装", "快速开始", "data sync", "auto daily", "install_tasks.ps1", "目录", "虚拟资金"):
        assert kw in readme, f"README 缺少：{kw}"
    rep = ROOT / "docs" / "总验收报告.md"
    assert rep.exists()
    txt = rep.read_text(encoding="utf-8")
    for kw in ("样本外", "分年度", "成本敏感", "压力", "容量", "持有期", "常青", "矩阵", "生命周期", "KPI", "差距"):
        assert kw in txt, f"总验收报告缺少：{kw}"
    exp = (ROOT / "docs" / "实验记录.md").read_text(encoding="utf-8")
    assert "历史条目" in exp and "EXP-" in exp and "research-pipeline" in exp
    assert "暂无" not in exp.split("## 历史条目")[-1][:40]


def test_no_real_trading_redlines_in_repo():
    """红线：仓库代码不得出现券商实盘接口/密钥字段。"""
    cfg = (ROOT / "configs" / "base.yaml").read_text(encoding="utf-8")
    assert "real_money: forbidden" in cfg or "real_money: \"forbidden\"" in cfg or "forbidden" in cfg
    assert "broker_api: none" in cfg or "none" in cfg
    banned = ["xtquant", "easytrader", "ptrade", "miniqmt", "ths_trader", "order_stock"]
    for p in list((ROOT / "src").rglob("*.py")) + list((ROOT / "research").rglob("*.py")):
        low = p.read_text(encoding="utf-8", errors="ignore").lower()
        for b in banned:
            assert b not in low, f"{p} 含疑似实盘接口关键字：{b}"