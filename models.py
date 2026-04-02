"""
models.py
PatchTST (multi-target), Bidirectional LSTM, and Persistence baselines.
DATA612 Deep Learning — Group 11
"""

import math
import numpy as np
import torch
import torch.nn as nn


# ═══════════════════════════════════════════════════════════════════════════════
#  PatchTST — Patch-based Transformer for multi-target time-series forecasting
# ═══════════════════════════════════════════════════════════════════════════════

class PatchEmbedding(nn.Module):
    """
    Divide a multivariate time series (B, T, C) into N non-overlapping
    patches of size P and project each patch to d_model dimensions.
    """
    def __init__(self, patch_size: int, n_features: int, d_model: int,
                 dropout: float = 0.1):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Linear(patch_size * n_features, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (B, T, C)
        B, T, C = x.shape
        assert T % self.patch_size == 0, (
            f"Sequence length {T} must be divisible by patch_size {self.patch_size}")
        n_patches = T // self.patch_size
        x = x.reshape(B, n_patches, self.patch_size * C)   # (B, N, P*C)
        x = self.norm(self.proj(x))                         # (B, N, d_model)
        return self.drop(x)


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding (Vaswani et al., 2017)."""
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float()
                        * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(x + self.pe[:, : x.size(1)])


class PatchTST(nn.Module):
    """
    PatchTST adapted for multi-target multivariate forecasting.

    Architecture
    ────────────
    Input  (B, T=168, C_in)
      → PatchEmbedding   → (B, N_patches=7, d_model)
      → Sinusoidal PE
      → Transformer Encoder (pre-norm, N_layers layers)
      → Flatten           → (B, N_patches * d_model)
      → N_targets linear output heads, each → (B, H=24)
      → Stack             → (B, H, N_targets)

    Adaptations vs. the original Nie et al. (2023) paper
    ─────────────────────────────────────────────────────
    1. Joint patch tokenization across all C_in channels (not channel-independent),
       which allows cross-variate attention — crucial for price–generation coupling.
    2. Three separate output heads for solar, wind, and price, trained with a
       weighted MSE loss (see train_eval.py).
    3. Pre-norm transformer layers (norm_first=True) for stable training on
       electricity data which has heavy-tailed price distributions.
    """

    def __init__(self, n_features: int, n_targets: int,
                 lookback: int = 168, horizon: int = 24,
                 patch_size: int = 24,
                 d_model: int = 128, n_heads: int = 8,
                 n_layers: int = 3, d_ff: int = 512,
                 dropout: float = 0.1):
        super().__init__()

        self.patch_embed = PatchEmbedding(patch_size, n_features, d_model, dropout)
        n_patches = lookback // patch_size
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=n_patches,
                                                    dropout=dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_ff, dropout=dropout,
            batch_first=True, norm_first=True,   # pre-norm
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers,
                                             enable_nested_tensor=False)

        flat_dim = n_patches * d_model
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(flat_dim, 256),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(256, horizon),
            )
            for _ in range(n_targets)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : (B, T, C)  →  out : (B, H, N_targets)"""
        x = self.patch_embed(x)          # (B, N, d_model)
        x = self.pos_enc(x)              # (B, N, d_model)
        x = self.encoder(x)              # (B, N, d_model)
        x = x.flatten(1)                 # (B, N*d_model)
        preds = [h(x) for h in self.heads]          # each (B, H)
        return torch.stack(preds, dim=-1)            # (B, H, T)


# ═══════════════════════════════════════════════════════════════════════════════
#  Bidirectional LSTM Baseline
# ═══════════════════════════════════════════════════════════════════════════════

class BiLSTMForecaster(nn.Module):
    """
    2-layer Bidirectional LSTM with separate output heads per target.
    Identical input features and output horizon as PatchTST.
    """

    def __init__(self, n_features: int, n_targets: int, horizon: int = 24,
                 hidden_size: int = 128, n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=n_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        lstm_out = hidden_size * 2   # bidirectional

        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(lstm_out, 128),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(128, horizon),
            )
            for _ in range(n_targets)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : (B, T, C)  →  out : (B, H, N_targets)"""
        out, _ = self.lstm(x)                        # (B, T, hidden*2)
        last   = out[:, -1, :]                        # (B, hidden*2)
        preds  = [h(last) for h in self.heads]
        return torch.stack(preds, dim=-1)            # (B, H, T)


# ═══════════════════════════════════════════════════════════════════════════════
#  Persistence (Naive) Baseline
# ═══════════════════════════════════════════════════════════════════════════════

class PersistenceBaseline:
    """
    Predicts the next 24 hours by repeating the same hour-block
    from exactly one week (168 h) prior in the input window.

    With lookback=168 the input window starts exactly one week ago,
    so positions [0:24] correspond to the same 24-hour period
    one week before the forecast horizon.
    """

    def __call__(self, x: np.ndarray, target_indices: list) -> np.ndarray:
        """
        x              : (B, lookback, n_features)  numpy array
        target_indices : list of int — indices of target columns in x
        Returns        : (B, 24, n_targets)
        """
        return x[:, :24, :][:, :, target_indices]   # (B, 24, n_targets)


# ═══════════════════════════════════════════════════════════════════════════════
#  Model summary helper
# ═══════════════════════════════════════════════════════════════════════════════

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_summary(model: nn.Module, name: str):
    n = count_parameters(model)
    print(f"{name}: {n:,} trainable parameters")
