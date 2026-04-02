"""
data_utils.py
Data loading, preprocessing, and PyTorch Dataset for the
Transformer-Based Energy Forecasting project (DATA612, Group 11).
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset, DataLoader


# ── Column names ─────────────────────────────────────────────────────────────
INPUT_COLS = [
    "DE_load_actual_entsoe_transparency",
    "DE_solar_generation_actual",
    "DE_wind_onshore_generation_actual",
    "DE_wind_offshore_generation_actual",
    "DE_price_combined",          # created during load
]

TARGET_COLS = [
    "DE_solar_generation_actual",
    "DE_wind_onshore_generation_actual",
    "DE_price_combined",
]

TIME_COLS = [
    "hour_sin", "hour_cos",
    "dow_sin",  "dow_cos",
    "month_sin","month_cos",
    "is_weekend",
]


# ── Loading ──────────────────────────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    """
    Load the OPSD 60-min single-index CSV, extract Germany features,
    and build a combined price series using AT_price (2015–Sep 2018)
    and DE_LU_price (Oct 2018 onwards). Returns a clean DataFrame.
    """
    print(f"Loading data from: {path}")
    df = pd.read_csv(path, parse_dates=["utc_timestamp"],
                     index_col="utc_timestamp", low_memory=False)

    src_cols = [
        "DE_load_actual_entsoe_transparency",
        "DE_solar_generation_actual",
        "DE_wind_onshore_generation_actual",
        "DE_wind_offshore_generation_actual",
        "AT_price_day_ahead",
        "DE_LU_price_day_ahead",
    ]
    df_de = df[src_cols].loc["2015":"2020"].copy()

    # Germany and Austria were in the same bidding zone until 1 Oct 2018.
    df_de["DE_price_combined"] = np.where(
        df_de.index < "2018-10-01",
        df_de["AT_price_day_ahead"],
        df_de["DE_LU_price_day_ahead"],
    )

    final_cols = INPUT_COLS  # includes DE_price_combined
    df_final = df_de[final_cols].copy()

    # Forward-fill short gaps (e.g. DST, reporting delays), then back-fill
    df_final = df_final.ffill(limit=6).bfill(limit=6).dropna()

    print(f"Loaded {len(df_final):,} hourly records  "
          f"({df_final.index[0].date()} → {df_final.index[-1].date()})")
    return df_final


# ── Feature engineering ──────────────────────────────────────────────────────
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add cyclic time encodings and weekend flag."""
    df = df.copy()
    df["hour_sin"]  = np.sin(2 * np.pi * df.index.hour / 24)
    df["hour_cos"]  = np.cos(2 * np.pi * df.index.hour / 24)
    df["dow_sin"]   = np.sin(2 * np.pi * df.index.dayofweek / 7)
    df["dow_cos"]   = np.cos(2 * np.pi * df.index.dayofweek / 7)
    df["month_sin"] = np.sin(2 * np.pi * df.index.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * df.index.month / 12)
    df["is_weekend"] = (df.index.dayofweek >= 5).astype(float)
    return df


# ── Train / Val / Test split + scaling ──────────────────────────────────────
def split_and_scale(df: pd.DataFrame):
    """
    Chronological split:
        Train : 2015–2017
        Val   : 2018
        Test  : 2019–2020
    Returns scaled DataFrames + fitted scalers for inverse transforms.
    """
    train = df.loc[:"2017-12-31"]
    val   = df.loc["2018-01-01":"2018-12-31"]
    test  = df.loc["2019-01-01":]

    # Scale only the 5 physical features (not time features, already in [-1,1])
    input_scaler = StandardScaler()
    target_scaler = StandardScaler()

    for split in (train, val, test):
        split = split.copy()   # avoid SettingWithCopyWarning

    train_s = train.copy()
    val_s   = val.copy()
    test_s  = test.copy()

    train_s[INPUT_COLS] = input_scaler.fit_transform(train[INPUT_COLS])
    val_s  [INPUT_COLS] = input_scaler.transform(val  [INPUT_COLS])
    test_s [INPUT_COLS] = input_scaler.transform(test [INPUT_COLS])

    target_scaler.fit(train[TARGET_COLS])   # for inverse-transforming predictions

    print(f"Train: {len(train_s):>6,}  Val: {len(val_s):>5,}  Test: {len(test_s):>6,}")
    return train_s, val_s, test_s, input_scaler, target_scaler


# ── PyTorch Dataset ──────────────────────────────────────────────────────────
class EnergyDataset(Dataset):
    """
    Sliding-window dataset.
    X : (lookback, n_features)   — scaled inputs + time features
    y : (horizon,  n_targets)    — scaled target values
    """

    def __init__(self, df: pd.DataFrame, lookback: int = 168, horizon: int = 24):
        feature_cols = INPUT_COLS + TIME_COLS
        # Only keep columns that are present
        feature_cols = [c for c in feature_cols if c in df.columns]

        self.target_idx = [feature_cols.index(t) for t in TARGET_COLS
                           if t in feature_cols]

        self.data     = df[feature_cols].values.astype(np.float32)
        self.lookback = lookback
        self.horizon  = horizon
        self.n        = len(self.data) - lookback - horizon + 1

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.lookback]                              # (L, C)
        y = self.data[idx + self.lookback : idx + self.lookback + self.horizon]
        y = y[:, self.target_idx]                                             # (H, T)
        return torch.from_numpy(x), torch.from_numpy(y)


# ── DataLoader factory ───────────────────────────────────────────────────────
def get_dataloaders(train_df, val_df, test_df,
                    lookback: int = 168, horizon: int = 24,
                    batch_size: int = 64, num_workers: int = 2):
    """Return (train_loader, val_loader, test_loader)."""
    train_ds = EnergyDataset(train_df, lookback, horizon)
    val_ds   = EnergyDataset(val_df,   lookback, horizon)
    test_ds  = EnergyDataset(test_df,  lookback, horizon)

    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    train_loader = DataLoader(train_ds, shuffle=True,  **kw)
    val_loader   = DataLoader(val_ds,   shuffle=False, **kw)
    test_loader  = DataLoader(test_ds,  shuffle=False, **kw)

    print(f"Batches — train: {len(train_loader)}, "
          f"val: {len(val_loader)}, test: {len(test_loader)}")
    return train_loader, val_loader, test_loader
