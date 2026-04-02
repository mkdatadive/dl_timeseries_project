"""
train_eval.py
Training loop, evaluation utilities, metrics, and visualisation.
DATA612 Deep Learning — Group 11
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Target variable names (matching the order in data_utils.TARGET_COLS)
TARGET_NAMES = ["Solar", "Wind Onshore", "Day-Ahead Price"]
TARGET_UNITS = ["MW", "MW", "EUR/MWh"]


# ══════════════════════════════════════════════════════════════════
#  Loss
# ══════════════════════════════════════════════════════════════════

class WeightedMSELoss(nn.Module):
    """
    MSE loss with per-target weights.
    Price forecasting is weighted higher because large price errors
    have the greatest operational consequence (see proposal §5).
    Default weights: Solar=1, Wind=1, Price=2.
    """
    def __init__(self, weights=(1.0, 1.0, 2.0)):
        super().__init__()
        self.register_buffer("w", torch.tensor(weights, dtype=torch.float32))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # pred, target: (B, H, N_targets)
        se = (pred - target) ** 2          # (B, H, N)
        return (se * self.w).mean()


# ══════════════════════════════════════════════════════════════════
#  Training
# ══════════════════════════════════════════════════════════════════

def train_epoch(model, loader: DataLoader, optimizer, criterion, device: str) -> float:
    model.train()
    total_loss = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        pred = model(x)
        loss = criterion(pred, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * x.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def eval_epoch(model, loader: DataLoader, criterion, device: str):
    model.eval()
    total_loss = 0.0
    preds_list, targets_list = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x)
        total_loss += criterion(pred, y).item() * x.size(0)
        preds_list.append(pred.cpu().numpy())
        targets_list.append(y.cpu().numpy())
    preds   = np.concatenate(preds_list,   axis=0)
    targets = np.concatenate(targets_list, axis=0)
    return total_loss / len(loader.dataset), preds, targets


def train(model, train_loader, val_loader, cfg, device: str,
          model_name: str = "model", save_dir: str = "."):
    """
    Full training loop with cosine LR scheduling and early stopping.
    Saves the best checkpoint and returns (model, training_history).
    """
    optimizer = optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.EPOCHS)
    criterion = WeightedMSELoss()

    best_val = float("inf")
    patience_counter = 0
    history = {"train": [], "val": []}
    ckpt_path = os.path.join(save_dir, f"{model_name}_best.pt")

    print(f"\n{'─'*55}")
    print(f" Training: {model_name}")
    print(f"{'─'*55}")

    for epoch in range(1, cfg.EPOCHS + 1):
        tr_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        vl_loss, _, _ = eval_epoch(model, val_loader, criterion, device)
        scheduler.step()

        history["train"].append(tr_loss)
        history["val"].append(vl_loss)

        if vl_loss < best_val:
            best_val = vl_loss
            torch.save(model.state_dict(), ckpt_path)
            patience_counter = 0
            flag = " ✓"
        else:
            patience_counter += 1
            flag = ""

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{cfg.EPOCHS} | "
                  f"train={tr_loss:.5f}  val={vl_loss:.5f}{flag}")

        if patience_counter >= cfg.PATIENCE:
            print(f"  Early stopping at epoch {epoch}  (best val={best_val:.5f})")
            break

    model.load_state_dict(torch.load(ckpt_path, weights_only=True))
    print(f"  Loaded best checkpoint → {ckpt_path}")
    return model, history


# ══════════════════════════════════════════════════════════════════
#  Metrics
# ══════════════════════════════════════════════════════════════════

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    y_true, y_pred: (N, H, n_targets) in *scaled* space.
    Returns dict[target_name] -> {MAE, RMSE, MAPE}.
    """
    metrics = {}
    for i, name in enumerate(TARGET_NAMES):
        yt = y_true[:, :, i].ravel()
        yp = y_pred[:, :, i].ravel()

        mae  = float(np.mean(np.abs(yt - yp)))
        rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
        mask = np.abs(yt) > 1e-3
        mape = float(np.mean(np.abs((yt[mask] - yp[mask]) / yt[mask])) * 100)

        metrics[name] = {"MAE": mae, "RMSE": rmse, "MAPE": mape}
    return metrics


def print_metrics_table(all_metrics: dict):
    """Pretty-print a comparison table for all models."""
    header = f"{'Model':<20} {'Target':<18} {'MAE':>10} {'RMSE':>10} {'MAPE':>10}"
    print("\n" + "═" * 72)
    print(header)
    print("─" * 72)
    for model_name, metrics in all_metrics.items():
        for tgt, vals in metrics.items():
            print(f"{model_name:<20} {tgt:<18} "
                  f"{vals['MAE']:>10.4f} {vals['RMSE']:>10.4f} "
                  f"{vals['MAPE']:>9.2f}%")
    print("═" * 72)


# ══════════════════════════════════════════════════════════════════
#  Visualisation
# ══════════════════════════════════════════════════════════════════

def plot_training_curves(histories: dict, save_path: str = "figures/training_curves.png"):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    colors = {"PatchTST": "#2c7bb6", "BiLSTM": "#d73027"}
    for name, hist in histories.items():
        c = colors.get(name, "gray")
        axes[0].plot(hist["train"], label=name, color=c, linewidth=1.5)
        axes[1].plot(hist["val"],   label=name, color=c, linewidth=1.5)
    for ax, title in zip(axes, ["Training Loss (MSE)", "Validation Loss (MSE)"]):
        ax.set_xlabel("Epoch"); ax.set_ylabel("Weighted MSE")
        ax.set_title(title, fontweight="bold"); ax.legend(); ax.grid(alpha=0.3)
    plt.suptitle("Model Training History", fontsize=13, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_forecast_comparison(targets, preds_dict: dict, n_samples: int = 3,
                              save_path: str = "figures/forecast_comparison.png"):
    """
    Plot n_samples random test windows for all three targets,
    comparing every model against ground truth.
    """
    rng = np.random.default_rng(0)
    idxs = rng.choice(len(targets), n_samples, replace=False)
    colors = {"PatchTST": "#2c7bb6", "BiLSTM": "#d73027", "Persistence": "#2ca25f"}

    fig, axes = plt.subplots(n_samples, 3, figsize=(17, 4 * n_samples))
    hours = np.arange(24)

    for row, idx in enumerate(idxs):
        for col, (tgt_name, unit) in enumerate(zip(TARGET_NAMES, TARGET_UNITS)):
            ax = axes[row, col]
            ax.plot(hours, targets[idx, :, col], "k-", linewidth=2.0, label="Actual")
            for mname, pred in preds_dict.items():
                ax.plot(hours, pred[idx, :, col],
                        linestyle="--", linewidth=1.4,
                        color=colors.get(mname, "gray"), label=mname)
            ax.set_title(f"{tgt_name} — sample {idx}", fontsize=9, fontweight="bold")
            ax.set_xlabel("Forecast Hour"); ax.set_ylabel(unit)
            ax.legend(fontsize=7); ax.grid(alpha=0.3)

    plt.suptitle("24-Hour Forecast Comparison on Test Set", fontsize=13, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_attention_heatmap(model, sample_x: torch.Tensor,
                           save_path: str = "figures/attention_heatmap.png"):
    """
    Extract and visualise average attention weights from the first
    transformer layer using PyTorch hooks.
    """
    attn_weights = {}

    def _hook(module, input, output):
        # TransformerEncoderLayer stores attn output; we grab the weight
        # by re-running the attention with need_weights=True
        pass

    # Re-run forward with need_weights=True on the first layer's self-attn
    model.eval()
    with torch.no_grad():
        x = sample_x.unsqueeze(0)           # (1, T, C)
        patch_emb = model.patch_embed(x)    # (1, N, d_model)
        patch_pe  = model.pos_enc(patch_emb)

        # Access the first encoder layer's self_attn directly
        first_layer = model.encoder.layers[0]
        _, attn = first_layer.self_attn(
            patch_pe, patch_pe, patch_pe, need_weights=True
        )
        attn = attn.squeeze(0).cpu().numpy()   # (N_patches, N_patches)

    patch_labels = [f"P{i+1}\n(Day {i+1})" for i in range(attn.shape[0])]
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(attn, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(patch_labels))); ax.set_xticklabels(patch_labels, fontsize=9)
    ax.set_yticks(range(len(patch_labels))); ax.set_yticklabels(patch_labels, fontsize=9)
    ax.set_xlabel("Key Patch (attended to)"); ax.set_ylabel("Query Patch")
    ax.set_title("PatchTST Self-Attention (Layer 1, averaged over heads)",
                 fontweight="bold")
    plt.colorbar(im, ax=ax, label="Attention Weight")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")
