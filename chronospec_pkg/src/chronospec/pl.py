"""Clean publication plotting helpers for ChronoSpec AnnData objects."""

from __future__ import annotations

from typing import Optional, Sequence
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np


def trajectory(
    pb: ad.AnnData,
    genes: Sequence[str],
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plot macro specificity trajectories with pointwise 95% confidence bands."""
    if "chronospec_tau_macro" not in pb.varm:
        raise RuntimeError("Run chronospec.tl.specificity(pb) before plotting trajectories.")
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 3.6))

    strata = pb.uns["chronospec"]["strata"]
    x = np.arange(len(strata))
    var_map = {g: i for i, g in enumerate(pb.var_names)}

    for g in genes:
        if g not in var_map:
            continue
        idx = var_map[g]
        y = pb.varm["chronospec_tau_macro"][idx]
        lo = pb.varm["chronospec_tau_ci_low"][idx]
        hi = pb.varm["chronospec_tau_ci_high"][idx]
        ax.plot(x, y, marker="o", linewidth=1.8, label=g)
        ax.fill_between(x, lo, hi, alpha=0.18)

    ax.set_xticks(x)
    ax.set_xticklabels(strata, rotation=25, ha="right")
    ax.set_ylim(-0.02, 1.25)
    ax.set_ylabel("Macro specificity (ChronoSpec NB-EB)")
    ax.legend(frameon=False, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax
