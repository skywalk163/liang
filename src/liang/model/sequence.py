"""时序模型适配器（LSTM / Transformer）：可选依赖 torch 懒加载。

约定：
- 输入是带 `code`（可选 `date`）列的长表，按 code 分组、date 升序构造长度为
  `seq_len` 的尾部滑窗（不足左侧补 0），每个输入行对应一个窗口与一个分数；
- `predict(df)` 返回与 df 行对齐的 Series（index=code）；
- 未安装 torch 时构造正常完成，`fit` / `predict` 抛 OptionalDependencyError。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .base import OptionalDependencyError, ScoreModel, _score_series

_BACKENDS = ("lstm", "transformer")


def _require_torch():
    try:
        import torch
        return torch
    except Exception as exc:  # noqa: BLE001
        raise OptionalDependencyError(
            "SequenceModelAdapter 需要 PyTorch（可选依赖）：请执行 `pip install torch` 后启用；"
            "当前未安装 torch，fit/predict 不可用。") from exc


def _build_sequences(df: pd.DataFrame, feature_cols: list[str], seq_len: int,
                     target_col: str | None = None):
    """按 code 分组、date 排序构造尾部滑窗序列（输出按原 df 行顺序对齐）。"""
    if not isinstance(df, pd.DataFrame) or len(df) == 0:
        raise ValueError("输入数据不能为空")
    cols = list(feature_cols)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"输入缺少特征列: {missing}")
    n = len(df)
    work = df.reset_index(drop=True).copy()
    work["__orig"] = np.arange(n)
    if "code" in work.columns:
        work["__code"] = work["code"].astype(str).str.zfill(6)
    else:
        work["__code"] = "_all"
    if "date" in work.columns:
        work["__order"] = pd.to_datetime(work["date"], errors="coerce")
        work = work.sort_values(["__code", "__order", "__orig"], kind="mergesort")
    else:
        work = work.sort_values(["__code", "__orig"], kind="mergesort")

    seqs = np.zeros((n, int(seq_len), len(cols)), dtype=np.float32)
    for _, pos in work.groupby("__code", sort=False).indices.items():
        pos = np.asarray(pos)
        arr = (work.iloc[pos][cols].apply(pd.to_numeric, errors="coerce")
               .fillna(0.0).to_numpy(dtype=np.float32))
        for k in range(len(pos)):
            start = max(0, k - int(seq_len) + 1)
            chunk = arr[start:k + 1]
            seqs[pos[k], int(seq_len) - len(chunk):, :] = chunk
    inv = np.argsort(work["__orig"].to_numpy())
    X = seqs[inv]
    if target_col is not None:
        if target_col not in df.columns:
            raise ValueError(f"train_df 缺少目标列: {target_col}")
        y = pd.to_numeric(df[target_col], errors="coerce").to_numpy(dtype=np.float32)
    else:
        y = None
    return X, y


def _build_net(torch, backend: str, n_features: int, hidden_dim: int, nhead: int = 4):
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            if backend == "lstm":
                self.rnn = nn.LSTM(n_features, hidden_dim, batch_first=True)
                self.head = nn.Linear(hidden_dim, 1)
            else:
                heads = max(1, int(nhead))
                while heads > 1 and hidden_dim % heads != 0:
                    heads -= 1
                self.inp = nn.Linear(n_features, hidden_dim)
                layer = nn.TransformerEncoderLayer(
                    d_model=hidden_dim, nhead=heads, dim_feedforward=hidden_dim * 2,
                    batch_first=True)
                self.enc = nn.TransformerEncoder(layer, num_layers=1)
                self.head = nn.Linear(hidden_dim, 1)

        def forward(self, x):
            if backend == "lstm":
                out, _ = self.rnn(x)
                h = out[:, -1, :]
            else:
                z = self.inp(x)
                h = self.enc(z).mean(dim=1)
            return self.head(h).squeeze(-1)

    return Net()


class SequenceModelAdapter(ScoreModel):
    """ScoreModel 的时序模型适配（backend='lstm' | 'transformer'）。"""

    name = "sequence"
    kind = "sequence"

    def __init__(self, backend: str = "lstm", seq_len: int = 10,
                 hidden_dim: int = 32, num_layers: int = 1, epochs: int = 3,
                 lr: float = 1e-2, seed: int = 42, nhead: int = 4, **params):
        backend = str(backend).lower()
        if backend not in _BACKENDS:
            raise ValueError(f"不支持的 backend: {backend}（可选 {_BACKENDS}）")
        if int(seq_len) < 1 or int(hidden_dim) < 1:
            raise ValueError("seq_len 与 hidden_dim 必须为正整数")
        self.backend = backend
        self.seq_len = int(seq_len)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.seed = int(seed)
        self.nhead = int(nhead)
        self.params_ = {"backend": backend, "seq_len": self.seq_len,
                        "hidden_dim": self.hidden_dim, "num_layers": self.num_layers,
                        "epochs": self.epochs, "lr": self.lr, **params}
        self.feature_cols_: list[str] = []
        self.net_ = None
        self.fitted_ = False

    def fit(self, train_df: pd.DataFrame, feature_cols: list[str],
            target_col: str | None = None, **kwargs) -> "SequenceModelAdapter":
        torch = _require_torch()
        if target_col is None:
            target_col = "y"
        cols = list(feature_cols or [])
        if not cols:
            raise ValueError("feature_cols 不能为空")
        X, y = _build_sequences(train_df, cols, self.seq_len, target_col=target_col)
        mask = np.isfinite(y)
        if mask.sum() == 0:
            raise ValueError("没有有效训练样本（目标列全为空）")
        torch.manual_seed(self.seed)
        net = _build_net(torch, self.backend, len(cols), self.hidden_dim, self.nhead)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        X_t = torch.tensor(X[mask], dtype=torch.float32)
        y_t = torch.tensor(y[mask], dtype=torch.float32)
        epochs = int(kwargs.pop("epochs", self.epochs))
        net.train()
        for _ in range(max(1, epochs)):
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(net(X_t), y_t)
            loss.backward()
            opt.step()
        self.net_ = net.eval()
        self.feature_cols_ = cols
        self.fitted_ = True
        return self

    def predict(self, df: pd.DataFrame) -> pd.Series:
        torch = _require_torch()
        if not self.fitted_ or self.net_ is None:
            raise RuntimeError("SequenceModelAdapter 尚未 fit")
        X, _ = _build_sequences(df, self.feature_cols_, self.seq_len, target_col=None)
        with torch.no_grad():
            vals = self.net_(torch.tensor(X, dtype=torch.float32)).detach().cpu().numpy()
        return _score_series(df, vals)

    def save(self, path) -> None:
        torch = _require_torch()
        if not self.fitted_ or self.net_ is None:
            raise RuntimeError("SequenceModelAdapter 尚未 fit，无法保存")
        p = Path(path)
        if p.parent and not p.parent.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": self.name, "kind": self.kind, "backend": self.backend,
            "seq_len": self.seq_len, "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers, "epochs": self.epochs,
            "lr": self.lr, "seed": self.seed, "nhead": self.nhead,
            "feature_cols": list(self.feature_cols_),
            "params": dict(self.params_),
            "state_dict": self.net_.state_dict(),
        }
        torch.save(payload, str(p))

    @classmethod
    def load(cls, path) -> "SequenceModelAdapter":
        torch = _require_torch()
        try:
            payload = torch.load(str(path), map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(str(path), map_location="cpu")
        obj = cls(backend=payload.get("backend", "lstm"),
                  seq_len=payload.get("seq_len", 10),
                  hidden_dim=payload.get("hidden_dim", 32),
                  num_layers=payload.get("num_layers", 1),
                  epochs=payload.get("epochs", 3),
                  lr=payload.get("lr", 1e-2),
                  seed=payload.get("seed", 42),
                  nhead=payload.get("nhead", 4))
        cols = list(payload.get("feature_cols") or [])
        net = _build_net(torch, obj.backend, len(cols), obj.hidden_dim, obj.nhead)
        net.load_state_dict(payload["state_dict"])
        obj.net_ = net.eval()
        obj.feature_cols_ = cols
        obj.fitted_ = True
        return obj


__all__ = ["SequenceModelAdapter"]