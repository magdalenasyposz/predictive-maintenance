from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.figure


def plot_degradation(
    df: pd.DataFrame,
    engine_ids: list[int],
    sensors: list[str],
    figsize: tuple[int, int] = (14, 8),
) -> matplotlib.figure.Figure:
    """Plot sensor trajectories over engine lifetime for selected engines."""
    n = len(sensors)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    axes_flat = axes.flatten()

    for ax, sensor in zip(axes_flat, sensors):
        for eid in engine_ids:
            sub = df[df["engine_id"] == eid]
            ax.plot(sub["cycle"], sub[sensor], alpha=0.7, lw=1)
        ax.set_title(sensor, fontsize=11)
        ax.set_xlabel("Cycle")
        ax.grid(True, alpha=0.25)

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    fig.suptitle("Sensor Degradation Trajectories", fontsize=13)
    plt.tight_layout()
    return fig


def plot_rul_prediction(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "RUL Prediction vs Ground Truth",
) -> matplotlib.figure.Figure:
    """Scatter plot of predicted vs true RUL plus residual histogram."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    lim = max(float(y_true.max()), float(y_pred.max())) * 1.05
    axes[0].scatter(y_true, y_pred, alpha=0.55, s=22, color="steelblue")
    axes[0].plot([0, lim], [0, lim], "r--", lw=1.5, label="Perfect prediction")
    axes[0].set_xlabel("True RUL")
    axes[0].set_ylabel("Predicted RUL")
    axes[0].set_title("Predicted vs True RUL")
    axes[0].legend()
    axes[0].grid(True, alpha=0.25)

    residuals = y_pred - y_true
    axes[1].hist(residuals, bins=35, color="steelblue", edgecolor="white", lw=0.5)
    axes[1].axvline(0, color="tomato", lw=1.8, ls="--")
    axes[1].axvline(residuals.mean(), color="gold", lw=1.5, ls=":",
                    label=f"Mean = {residuals.mean():.1f}")
    axes[1].set_xlabel("Residual  (Predicted − True)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Residual Distribution")
    axes[1].legend()
    axes[1].grid(True, alpha=0.25)

    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    return fig
