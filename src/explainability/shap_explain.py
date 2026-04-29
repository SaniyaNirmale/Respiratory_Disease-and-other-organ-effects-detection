"""
src/explainability/shap_explain.py
===================================
SHAP-based feature importance for the tabular encoder.
Uses KernelExplainer (model-agnostic) or DeepExplainer (PyTorch).
"""

import sys, logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import FIGURES_DIR, DISEASE_LABELS

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")


def explain_tabular_model(
    predict_fn,
    background_data: np.ndarray,
    explain_data:    np.ndarray,
    feature_names:   list,
    n_samples:       int = 100,
    save_path:       Optional[Path] = None,
):
    """
    Compute SHAP values for a tabular prediction function.

    Parameters
    ----------
    predict_fn      : callable, takes (n, features) numpy array, returns (n, n_classes) probs
    background_data : (n_bg, features) representative background dataset
    explain_data    : (n_explain, features) samples to explain
    feature_names   : list of feature column names
    """
    logger.info("Computing SHAP values (KernelExplainer) …")

    # Sub-sample background for speed
    if len(background_data) > n_samples:
        idx = np.random.choice(len(background_data), n_samples, replace=False)
        background_data = background_data[idx]

    explainer   = shap.KernelExplainer(predict_fn, background_data)
    shap_values = explainer.shap_values(explain_data, nsamples=200)

    # shap_values is list of (n_explain, n_features) – one per class
    # We plot the mean absolute shap across all classes
    mean_shap = np.abs(np.stack(shap_values)).mean(axis=(0, 1))  # (n_features,)
    sorted_idx = np.argsort(mean_shap)[::-1]

    top_k = min(20, len(feature_names))
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(
        [feature_names[i] for i in sorted_idx[:top_k]][::-1],
        mean_shap[sorted_idx[:top_k]][::-1],
        color="#4A90D9",
    )
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("Top Feature Importances (SHAP)")
    plt.tight_layout()

    out = save_path or (FIGURES_DIR / "shap_importance.png")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"SHAP plot saved → {out}")

    return shap_values


def plot_shap_beeswarm(shap_values, explain_data, feature_names, save_path: Optional[Path] = None):
    """Beeswarm summary plot for a single disease class."""
    shap.summary_plot(
        shap_values,
        explain_data,
        feature_names=feature_names,
        show=False,
    )
    out = save_path or (FIGURES_DIR / "shap_beeswarm.png")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"SHAP beeswarm saved → {out}")
