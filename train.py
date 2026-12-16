import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import statsmodels.api as sm

from econometrics import build_dataset
from model import HybridVolGRU, QLIKELoss


class StandardScaler3D:
    """Sadece geçmiş (train) veriden öğrenip data leakage engelleyen ölçekleyici."""
    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, X_2d: torch.Tensor):
        self.mean = X_2d.mean(dim=0, keepdim=True)
        self.std = X_2d.std(dim=0, keepdim=True).clamp(min=1e-8)
        return self

    def transform(self, X_2d: torch.Tensor) -> torch.Tensor:
        return (X_2d - self.mean) / self.std


def _build_windows(X_scaled: torch.Tensor, y_part: torch.Tensor, seq_len: int):
    T, N, F = X_scaled.shape
    X_list, y_list = [], []
    for t in range(seq_len, T):
        for i in range(N):
            X_list.append(X_scaled[t - seq_len : t, i, :])
            y_list.append(y_part[t - 1, i])
    return torch.stack(X_list), torch.stack(y_list)


def prepare_loaders(X, y, seq_len=30, batch_size=64, split_ratio=0.8):
    """
    1. SABİT ADIM: Veriyi zamansal böler, ölçekler ve DataLoader'a sarar.
    Tek hisse (T, F) de versen, çoklu hisse (T, N, F) de versen otomatik uyarlar.
    """
    X = torch.as_tensor(X, dtype=torch.float32)
    y = torch.as_tensor(y, dtype=torch.float32)

    if X.ndim == 2:
        X = X.unsqueeze(1)  # (T, F) -> (T, 1, F)
    if y.ndim == 1:
        y = y.unsqueeze(1)  # (T,)   -> (T, 1)

    T, N, F = X.shape
    split_idx = int(T * split_ratio)

    scaler = StandardScaler3D().fit(X[:split_idx].reshape(-1, F))

    X_tr_s = scaler.transform(X[:split_idx].reshape(-1, F)).reshape(split_idx, N, F)
    X_va_s = scaler.transform(X[split_idx:].reshape(-1, F)).reshape(T - split_idx, N, F)

    X_tr, y_tr = _build_windows(X_tr_s, y[:split_idx], seq_len)
    X_va, y_va = _build_windows(X_va_s, y[split_idx:], seq_len)

    train_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_va, y_va), batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, scaler


def train_model(model, train_loader, val_loader, loss_fn, epochs=30, lr=1e-3, device="cpu"):
    """
    2. SABİT ADIM: Herhangi bir PyTorch modelini ve loss fonksiyonunu eğitir.
    Model tek çıktı (preds) veya ikili çıktı (preds, attn) döndürse de bozulmaz.
    """
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    history = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None

    for _ in range(epochs):
        # --- Antrenman Fazı ---
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()

            out = model(xb)
            preds = out[0] if isinstance(out, tuple) else out
            if preds.ndim == 2 and preds.shape[-1] == 1:
                preds = preds.squeeze(-1)

            loss = loss_fn(preds, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * xb.size(0)

        train_loss /= len(train_loader.dataset)

        # --- Sınav (Validation) Fazı ---
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                preds = out[0] if isinstance(out, tuple) else out
                if preds.ndim == 2 and preds.shape[-1] == 1:
                    preds = preds.squeeze(-1)

                loss = loss_fn(preds, yb)
                val_loss += loss.item() * xb.size(0)

        val_loss /= len(val_loader.dataset)
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history


def predict_latest(model, X_full, scaler, seq_len=30, device="cpu"):
    """
    3. SABİT ADIM: En son 'seq_len' günlük pencereden bugünün tahminini üretir.
    """
    model.eval()
    X_full = torch.as_tensor(X_full, dtype=torch.float32)
    if X_full.ndim == 2:
        X_full = X_full.unsqueeze(1)

    _, N, F = X_full.shape
    X_recent = X_full[-seq_len:]
    X_scaled = scaler.transform(X_recent.reshape(-1, F)).reshape(seq_len, N, F)
    x_batch = X_scaled.permute(1, 0, 2).to(device)

    with torch.no_grad():
        out = model(x_batch)

    if isinstance(out, tuple):
        return tuple(t.cpu().numpy() for t in out)
    return out.cpu().numpy()



def qlike_vec(y_true , y_pred , eps=1e-6):
    vt , vp = np.clip(y_true **2 , eps, None), np.clip(y_pred  ** 2, eps, None)
    return np.log(vp) + (vt / vp) 

def diebolod_mariano(y_true , bench_pred , model_pred ,horizon=5):
    d = qlike_vec(y_true , bench_pred) - qlike_vec(y_true,model_pred)
    res = sm.OLS(d, np.ones_like(d)).fit(cov_type="HAC", cov_kwds={"maxlags":horizon-1})
    return {"dm_stat": float(res.tvalues[0]), "p_value": float(res.pvalues[0]), "wins": bool(d.mean()>0)}

def run_pipeline(ticker="NVDA", macro=None,start="2020-01-01",seq_len=30, horizon=5, epoches=40):
    macro = macro or  ["^GSPC", "^VIX", "^TNX", "DX-Y.NYB"]
    torch.manual_seed(42)

    device = "cuda" if torch.cuda.is_available()else "cpu"

    X, y, egarch_bench , dates ,adf = build_dataset([ticker], macro , start=start,horizon=horizon)
    train_loader, val_loader , scaler = prepare_loaders(X,y , seq_len=seq_len)

    model = HybridVolGRU(n_features=X.shape[1])
    model , history = train_model(model , train_loader , val_loader , QLIKELoss(),epochs=40 , device=device)

    model.eval()

    X_va, y_va = val_loader.dataset.tensors 
    with torch.no_grad():
        gru_val ,attn_val = model(X_va.to(device),return_attn=True)
    gru_val , y_val = gru_val.squeeze(-1).cpu().numpy() , y_va.numpy()

    val_slice = slice(int(len(X)*0.8)+ seq_len-1,-1)
    egarch_val , dates_val = egarch_bench[val_slice], dates[val_slice]

    calc = lambda p: {"RMSE": float(np.sqrt(np.mean((y_val - p) ** 2))), "QLIKE": float(qlike_vec(y_val, p).mean())}
    latest_vol = float(predict_latest(model, X, scaler, seq_len=seq_len, device=device).item())


    return {
        "dates_val": dates_val,
        "y_val": y_val,
        "egarch_val": egarch_val,
        "gru_val": gru_val,
        "attn_mean": attn_val.cpu().numpy().mean(axis=0),
        "history": history,
        "metrics": {"EGARCH": calc(egarch_val), "Hybrid_GRU": calc(gru_val)},
        "dm": diebolod_mariano(y_val, egarch_val, gru_val, horizon),
        "adf": adf,
        "latest_vol": latest_vol,
    }


if __name__ == "__main__":
    res = run_pipeline("NVDA")
    print("Skorlar:", res["metrics"])
    print("DM Test:", res["dm"])
    print(f"5 Günlük Tahmin: %{res['latest_vol']:.2f}")