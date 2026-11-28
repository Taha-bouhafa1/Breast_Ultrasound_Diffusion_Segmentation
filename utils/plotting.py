from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_loss_plot(history, save_path):
    rows = [
        row
        for row in history
        if "epoch" in row and "train_mse" in row and "val_mse" in row
    ]
    epochs = [int(row["epoch"]) for row in rows]
    train_loss = [float(row["train_mse"]) for row in rows]
    validation_loss = [float(row["val_mse"]) for row in rows]

    figure, axis = plt.subplots(figsize=(8.0, 5.0))
    axis.plot(epochs, train_loss, marker="o", linewidth=1.8, label="train MSE")
    axis.plot(epochs, validation_loss, marker="o", linewidth=1.8, label="validation MSE")
    axis.set_xlabel("epoch")
    axis.set_ylabel("noise-prediction MSE")
    axis.set_title("Conditional DDPM loss")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
