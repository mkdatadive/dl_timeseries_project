"""
energy_forecasting.py
Transformer-Based Forecasting of Renewable Energy Generation
and Electricity Spot Prices Across Europe
DATA612 Deep Learning — Group 11
Ayush Vispute | Mukul Gupta | Nishant Lalge

Run on Google Colab:
  1. Upload this file and the OPSD 60-min CSV.
  2. pip install -r requirements.txt  (torch, pandas, numpy, scikit-learn, etc.)
  3. Set DATA_PATH below and run all cells.
"""

# %% ── 0. Install (Colab) ────────────────────────────────────────────────────
# Uncomment if running on Colab:
# !pip install -q torch pandas numpy scikit-learn matplotlib tqdm

# %% ── 1. Imports ────────────────────────────────────────────────────────────
import os, sys, math, random, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # headless; change to "inline" on Colab/Jupyter
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

warnings.filterwarnings("ignore")

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}  |  PyTorch: {torch.__version__}")

# %% ── 2. Configuration ──────────────────────────────────────────────────────
class Config:
    # ── Paths ────────────────────────────────────────────────────────────────
    DATA_PATH  = "time_series_60min_singleindex.csv"   # adjust if needed
    SAVE_DIR   = "checkpoints"
    FIG_DIR    = "figures"

    # ── Feature columns ──────────────────────────────────────────────────────
    INPUT_COLS = [
        "DE_load_actual_entsoe_transparency",
        "DE_solar_generation_actual",
        "DE_wind_onshore_generation_actual",
        "DE_wind_offshore_generation_actual",
        "DE_price_combined",
    ]
    TARGET_COLS = [
        "DE_solar_generation_actual",
        "DE_wind_onshore_generation_actual",
        "DE_price_combined",
    ]
    N_TARGETS = 3

    # ── Sequence ─────────────────────────────────────────────────────────────
    LOOKBACK = 168    # one week
    HORIZON  = 24     # one day

    # ── Data split ───────────────────────────────────────────────────────────
    TRAIN_END = "2017-12-31"
    VAL_END   = "2018-12-31"

    # ── PatchTST hyperparameters ─────────────────────────────────────────────
    PATCH_SIZE = 24       # one day per patch → 7 patches per week
    D_MODEL    = 128
    N_HEADS    = 8
    N_LAYERS   = 3
    D_FF       = 512
    DROPOUT    = 0.1

    # ── Training ─────────────────────────────────────────────────────────────
    BATCH_SIZE = 64
    EPOCHS     = 100
    LR         = 1e-4
    PATIENCE   = 15       # early-stopping patience

    # ── Loss weights (Solar:Wind:Price) ──────────────────────────────────────
    LOSS_WEIGHTS = (1.0, 1.0, 2.0)

cfg = Config()
os.makedirs(cfg.SAVE_DIR, exist_ok=True)
os.makedirs(cfg.FIG_DIR,  exist_ok=True)

# %% ── 3. Data Loading & Preprocessing ──────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    """Load OPSD CSV and build a complete German price series."""
    df = pd.read_csv(path, parse_dates=["utc_timestamp"],
                     index_col="utc_timestamp", low_memory=False)

    src = ["DE_load_actual_entsoe_transparency",
           "DE_solar_generation_actual",
           "DE_wind_onshore_generation_actual",
           "DE_wind_offshore_generation_actual",
           "AT_price_day_ahead",      # Germany ≡ Austria pre-Oct 2018
           "DE_LU_price_day_ahead"]   # Germany post-Oct 2018

    df_de = df[src].loc["2015":"2020"].copy()

    # Combine price: same bidding zone until 1 Oct 2018
    df_de["DE_price_combined"] = np.where(
        df_de.index < "2018-10-01",
        df_de["AT_price_day_ahead"],
        df_de["DE_LU_price_day_ahead"],
    )

    df_final = df_de[cfg.INPUT_COLS].copy()
    df_final = df_final.ffill(limit=6).bfill(limit=6).dropna()

    print(f"Loaded {len(df_final):,} rows  "
          f"({df_final.index[0].date()} → {df_final.index[-1].date()})")
    return df_final


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hour_sin"]   = np.sin(2 * np.pi * df.index.hour       / 24)
    df["hour_cos"]   = np.cos(2 * np.pi * df.index.hour       / 24)
    df["dow_sin"]    = np.sin(2 * np.pi * df.index.dayofweek  /  7)
    df["dow_cos"]    = np.cos(2 * np.pi * df.index.dayofweek  /  7)
    df["month_sin"]  = np.sin(2 * np.pi * df.index.month      / 12)
    df["month_cos"]  = np.cos(2 * np.pi * df.index.month      / 12)
    df["is_weekend"] = (df.index.dayofweek >= 5).astype(float)
    return df


def split_and_scale(df: pd.DataFrame):
    train = df.loc[: cfg.TRAIN_END]
    val   = df.loc["2018-01-01" : cfg.VAL_END]
    test  = df.loc["2019-01-01" :]

    input_scaler  = StandardScaler()
    target_scaler = StandardScaler()

    train_s = train.copy(); val_s = val.copy(); test_s = test.copy()
    train_s[cfg.INPUT_COLS] = input_scaler.fit_transform(train[cfg.INPUT_COLS])
    val_s  [cfg.INPUT_COLS] = input_scaler.transform(val  [cfg.INPUT_COLS])
    test_s [cfg.INPUT_COLS] = input_scaler.transform(test [cfg.INPUT_COLS])
    target_scaler.fit(train[cfg.TARGET_COLS])

    for name, split in [("Train", train_s), ("Val", val_s), ("Test", test_s)]:
        print(f"{name}: {len(split):,} hours")
    return train_s, val_s, test_s, input_scaler, target_scaler


# Load
df_raw = load_data(cfg.DATA_PATH)
df_raw = add_time_features(df_raw)
train_df, val_df, test_df, in_scaler, tgt_scaler = split_and_scale(df_raw)

# %% ── 4. PyTorch Dataset & DataLoaders ─────────────────────────────────────
FEATURE_COLS = cfg.INPUT_COLS + [
    "hour_sin","hour_cos","dow_sin","dow_cos",
    "month_sin","month_cos","is_weekend"
]
TARGET_IDX = [FEATURE_COLS.index(t) for t in cfg.TARGET_COLS]


class EnergyDataset(Dataset):
    def __init__(self, df):
        self.data       = df[FEATURE_COLS].values.astype(np.float32)
        self.target_idx = TARGET_IDX
        self.n          = len(self.data) - cfg.LOOKBACK - cfg.HORIZON + 1

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        x = self.data[i : i + cfg.LOOKBACK]
        y = self.data[i + cfg.LOOKBACK : i + cfg.LOOKBACK + cfg.HORIZON]
        y = y[:, self.target_idx]
        return torch.from_numpy(x), torch.from_numpy(y)


def make_loader(df, shuffle):
    ds = EnergyDataset(df)
    return DataLoader(ds, batch_size=cfg.BATCH_SIZE, shuffle=shuffle,
                      num_workers=0, pin_memory=(DEVICE == "cuda"))


train_loader = make_loader(train_df, shuffle=True)
val_loader   = make_loader(val_df,   shuffle=False)
test_loader  = make_loader(test_df,  shuffle=False)

sx, sy = next(iter(train_loader))
N_FEATURES = sx.shape[-1]
print(f"\nBatch shapes — X: {sx.shape}, y: {sy.shape}")
print(f"Train batches: {len(train_loader)} | Val: {len(val_loader)} | Test: {len(test_loader)}")

# %% ── 5. EDA Plots ──────────────────────────────────────────────────────────
def eda_plots(df_raw: pd.DataFrame):
    fig, axes = plt.subplots(5, 1, figsize=(14, 11), sharex=True)
    cols   = cfg.INPUT_COLS
    labels = ["Load (MW)","Solar Gen. (MW)","Wind Onshore (MW)",
              "Wind Offshore (MW)","Price (EUR/MWh)"]
    colors = ["#2c7bb6","#f7a11a","#2ca25f","#43a2ca","#d73027"]

    for ax, col, label, color in zip(axes, cols, labels, colors):
        weekly = df_raw[col].resample("W").mean()
        ax.plot(weekly, color=color, lw=1.0)
        ax.set_ylabel(label, fontsize=8)
        ax.grid(alpha=0.3)

    axes[0].set_title("Germany Energy Data — Weekly Mean (2015–2020)",
                      fontweight="bold", fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{cfg.FIG_DIR}/eda_timeseries.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("EDA plots saved.")

eda_plots(df_raw)

# %% ── 6. Model Definitions ──────────────────────────────────────────────────

# ─ 6a. PatchTST ──────────────────────────────────────────────────────────────
class PatchEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_size = cfg.PATCH_SIZE
        self.proj = nn.Linear(cfg.PATCH_SIZE * N_FEATURES, cfg.D_MODEL)
        self.norm = nn.LayerNorm(cfg.D_MODEL)
        self.drop = nn.Dropout(cfg.DROPOUT)

    def forward(self, x):           # (B, T, C)
        B, T, C = x.shape
        N = T // self.patch_size
        x = x.reshape(B, N, self.patch_size * C)
        return self.drop(self.norm(self.proj(x)))


class SinPE(nn.Module):
    def __init__(self, d, max_len=512, drop=0.1):
        super().__init__()
        self.drop = nn.Dropout(drop)
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.drop(x + self.pe[:, : x.size(1)])


class PatchTST(nn.Module):
    """
    PatchTST (Nie et al., 2023) extended for multi-target forecasting.
    Input  : (B, 168, C_in)
    Output : (B, 24, 3)  — Solar, Wind Onshore, Price
    """
    def __init__(self):
        super().__init__()
        n_patches = cfg.LOOKBACK // cfg.PATCH_SIZE
        self.patch_emb = PatchEmbedding()
        self.pos_enc   = SinPE(cfg.D_MODEL, max_len=n_patches, drop=cfg.DROPOUT)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.D_MODEL, nhead=cfg.N_HEADS,
            dim_feedforward=cfg.D_FF, dropout=cfg.DROPOUT,
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.N_LAYERS,
                                             enable_nested_tensor=False)

        flat = n_patches * cfg.D_MODEL
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(flat, 256), nn.GELU(),
                nn.Dropout(cfg.DROPOUT), nn.Linear(256, cfg.HORIZON),
            )
            for _ in range(cfg.N_TARGETS)
        ])

    def forward(self, x):           # (B, T, C)
        x = self.patch_emb(x)       # (B, N, d_model)
        x = self.pos_enc(x)
        x = self.encoder(x)         # (B, N, d_model)
        x = x.flatten(1)            # (B, N*d_model)
        return torch.stack([h(x) for h in self.heads], dim=-1)   # (B, H, 3)


# ─ 6b. BiLSTM ────────────────────────────────────────────────────────────────
class BiLSTM(nn.Module):
    """2-layer Bidirectional LSTM baseline."""
    def __init__(self):
        super().__init__()
        H = 128
        self.lstm = nn.LSTM(N_FEATURES, H, num_layers=2, batch_first=True,
                            bidirectional=True, dropout=cfg.DROPOUT)
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(H * 2, 128), nn.ReLU(),
                nn.Dropout(cfg.DROPOUT), nn.Linear(128, cfg.HORIZON),
            )
            for _ in range(cfg.N_TARGETS)
        ])

    def forward(self, x):
        out, _ = self.lstm(x)            # (B, T, H*2)
        last   = out[:, -1, :]           # (B, H*2)
        return torch.stack([h(last) for h in self.heads], dim=-1)  # (B, H, 3)


# ─ Instantiate ───────────────────────────────────────────────────────────────
patchtst = PatchTST().to(DEVICE)
bilstm   = BiLSTM()  .to(DEVICE)

for name, m in [("PatchTST", patchtst), ("BiLSTM", bilstm)]:
    n = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f"{name}: {n:,} trainable parameters")

# %% ── 7. Training Utilities ─────────────────────────────────────────────────
class WeightedMSE(nn.Module):
    def __init__(self, w=(1.0, 1.0, 2.0)):
        super().__init__()
        self.register_buffer("w", torch.tensor(w))

    def forward(self, pred, tgt):
        return ((pred - tgt) ** 2 * self.w).mean()


def run_epoch(model, loader, opt, crit, train=True):
    model.train() if train else model.eval()
    total = 0.0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            if train:
                opt.zero_grad()
            pred = model(x)
            loss = crit(pred, y)
            if train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            total += loss.item() * x.size(0)
    return total / len(loader.dataset)


def collect_preds(model, loader):
    model.eval()
    preds, tgts = [], []
    with torch.no_grad():
        for x, y in loader:
            preds.append(model(x.to(DEVICE)).cpu().numpy())
            tgts.append(y.numpy())
    return np.concatenate(preds), np.concatenate(tgts)


def train_model(model, name):
    opt   = optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.EPOCHS)
    crit  = WeightedMSE(cfg.LOSS_WEIGHTS)
    best_val, patience_ctr = float("inf"), 0
    history = {"train": [], "val": []}
    ckpt = f"{cfg.SAVE_DIR}/{name}_best.pt"

    print(f"\n{'─'*50}\n Training: {name}\n{'─'*50}")
    for ep in range(1, cfg.EPOCHS + 1):
        tr = run_epoch(model, train_loader, opt, crit, train=True)
        vl = run_epoch(model, val_loader,   opt, crit, train=False)
        sched.step()
        history["train"].append(tr); history["val"].append(vl)

        if vl < best_val:
            best_val = vl
            torch.save(model.state_dict(), ckpt)
            patience_ctr = 0
            mark = " *"
        else:
            patience_ctr += 1
            mark = ""

        if ep % 10 == 0 or ep == 1:
            print(f"  Ep {ep:3d} | train={tr:.5f}  val={vl:.5f}{mark}")

        if patience_ctr >= cfg.PATIENCE:
            print(f"  Early stop at epoch {ep}"); break

    model.load_state_dict(torch.load(ckpt, weights_only=True))
    return history

# %% ── 8. Train Models ───────────────────────────────────────────────────────
hist_patchtst = train_model(patchtst, "patchtst")
hist_bilstm   = train_model(bilstm,   "bilstm")

# %% ── 9. Persistence Baseline ───────────────────────────────────────────────
def persistence_predict(loader):
    """Repeat hour-block from 168h ago (start of the lookback window)."""
    preds, tgts = [], []
    for x, y in loader:
        x_np = x.numpy()
        # positions 0:24 in x correspond to same-hour block one week prior
        p = x_np[:, :24, :][:, :, TARGET_IDX]    # (B, 24, 3)
        preds.append(p); tgts.append(y.numpy())
    return np.concatenate(preds), np.concatenate(tgts)

pers_preds, _ = persistence_predict(test_loader)

# %% ── 10. Evaluation ────────────────────────────────────────────────────────
TARGET_NAMES = ["Solar", "Wind Onshore", "Day-Ahead Price"]

pt_preds,  targets = collect_preds(patchtst, test_loader)
lstm_preds, _      = collect_preds(bilstm,   test_loader)

def metrics(y_true, y_pred):
    out = {}
    for i, name in enumerate(TARGET_NAMES):
        yt = y_true[:, :, i].ravel(); yp = y_pred[:, :, i].ravel()
        mae  = np.mean(np.abs(yt - yp))
        rmse = np.sqrt(np.mean((yt - yp) ** 2))
        mask = np.abs(yt) > 1e-3
        mape = np.mean(np.abs((yt[mask] - yp[mask]) / yt[mask])) * 100
        out[name] = {"MAE": mae, "RMSE": rmse, "MAPE%": mape}
    return out

all_metrics = {
    "PatchTST"   : metrics(targets, pt_preds),
    "BiLSTM"     : metrics(targets, lstm_preds),
    "Persistence": metrics(targets, pers_preds),
}

print(f"\n{'═'*72}")
print(f"{'Model':<15} {'Target':<20} {'MAE':>9} {'RMSE':>9} {'MAPE%':>8}")
print(f"{'─'*72}")
for mname, mvals in all_metrics.items():
    for tgt, v in mvals.items():
        print(f"{mname:<15} {tgt:<20} {v['MAE']:>9.4f} {v['RMSE']:>9.4f} {v['MAPE%']:>7.2f}%")
print(f"{'═'*72}")

# %% ── 11. Plots ─────────────────────────────────────────────────────────────

# Training curves
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for name, hist, color in [("PatchTST", hist_patchtst, "#2c7bb6"),
                           ("BiLSTM",  hist_bilstm,   "#d73027")]:
    axes[0].plot(hist["train"], label=name, color=color, lw=1.5)
    axes[1].plot(hist["val"],   label=name, color=color, lw=1.5)
for ax, title in zip(axes, ["Train Loss", "Validation Loss"]):
    ax.set(xlabel="Epoch", ylabel="Weighted MSE", title=title)
    ax.legend(); ax.grid(alpha=0.3)
plt.suptitle("Training History", fontweight="bold")
plt.tight_layout()
plt.savefig(f"{cfg.FIG_DIR}/training_curves.png", dpi=150, bbox_inches="tight")
plt.close(); print("Saved training_curves.png")

# Forecast comparison (3 random test windows)
rng  = np.random.default_rng(7)
idxs = rng.choice(len(targets), 3, replace=False)
fig, axes = plt.subplots(3, 3, figsize=(17, 10))
colors = {"PatchTST":"#2c7bb6", "BiLSTM":"#d73027", "Persistence":"#2ca25f"}
hours = np.arange(24)
for row, idx in enumerate(idxs):
    for col, tgt in enumerate(TARGET_NAMES):
        ax = axes[row, col]
        ax.plot(hours, targets   [idx, :, col], "k-",  lw=2, label="Actual")
        ax.plot(hours, pt_preds  [idx, :, col], "--",  lw=1.5, color="#2c7bb6", label="PatchTST")
        ax.plot(hours, lstm_preds[idx, :, col], "--",  lw=1.5, color="#d73027", label="BiLSTM")
        ax.plot(hours, pers_preds[idx, :, col], ":",   lw=1.5, color="#2ca25f", label="Persistence")
        ax.set_title(f"{tgt} (sample {idx})", fontsize=9, fontweight="bold")
        ax.set_xlabel("Forecast Hour"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
plt.suptitle("24-h Forecast Comparison on Test Set (2019–2020)",
             fontweight="bold", fontsize=13)
plt.tight_layout()
plt.savefig(f"{cfg.FIG_DIR}/forecast_comparison.png", dpi=150, bbox_inches="tight")
plt.close(); print("Saved forecast_comparison.png")

# Attention heatmap
patchtst.eval()
sx_sample = next(iter(test_loader))[0][0:1].to(DEVICE)
with torch.no_grad():
    pe  = patchtst.patch_emb(sx_sample)
    pe  = patchtst.pos_enc(pe)
    _, attn = patchtst.encoder.layers[0].self_attn(pe, pe, pe, need_weights=True)
    attn_np = attn.squeeze(0).cpu().numpy()

n_patches = cfg.LOOKBACK // cfg.PATCH_SIZE
labels = [f"D{i+1}" for i in range(n_patches)]
fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(attn_np, cmap="Blues", aspect="auto")
ax.set_xticks(range(n_patches)); ax.set_xticklabels(labels)
ax.set_yticks(range(n_patches)); ax.set_yticklabels(labels)
ax.set_xlabel("Key Patch (Day)"); ax.set_ylabel("Query Patch (Day)")
ax.set_title("PatchTST Attention Weights (Layer 1)", fontweight="bold")
plt.colorbar(im, ax=ax)
plt.tight_layout()
plt.savefig(f"{cfg.FIG_DIR}/attention_heatmap.png", dpi=150, bbox_inches="tight")
plt.close(); print("Saved attention_heatmap.png")

print("\n All done!")
