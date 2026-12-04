"""Charts: smile grid, fitted 3D surface, risk-neutral densities, local vol."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .density import risk_neutral_density
from .localvol import local_vol_surface
from .ssvi import SSVIFit
from .surface import FittedSurface
from .svi import SVIParams, svi_total_variance

plt.switch_backend("Agg")  # files only, no window

BLUE, GREEN, ORANGE, GREY = "#1f6feb", "#39d353", "#f0883e", "#8b949e"


def _save(fig, save_path: str) -> None:
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


def _implied_vol(k: np.ndarray, params: SVIParams, t_years: float) -> np.ndarray:
    return np.sqrt(np.maximum(svi_total_variance(k, params), 1e-12) / t_years)


def _expiry_grid(surface: FittedSurface, draw, ylabel: str, arb_flag: str, title: str,
                 save_path: str) -> None:
    """One panel per expiry. ``draw(ax, i, chain_slice, fit)`` fills each panel."""
    n, cols = len(surface.slices), 3
    rows = max(1, int(np.ceil(n / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(13, 3.6 * rows), squeeze=False)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for i, (ax, s, f) in enumerate(zip(axes.flat, surface.slices, surface.fits)):
        draw(ax, i, s, f)
        flag = "" if f.butterfly_arbitrage_free else f"  [{arb_flag}]"
        ax.set_title(f"{s.expiry}  (T={s.t_years:.2f}y, g_min={f.g_min:+.3f}){flag}", fontsize=9)
        ax.set_xlabel("log-moneyness k")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
    fig.suptitle(f"{surface.ticker} {title} — {surface.asof}")
    _save(fig, save_path)


def plot_smile_grid(surface: FittedSurface, ssvi: SSVIFit, save_path: str) -> None:
    """Market quotes against both fits. ``ssvi`` slices align with ``surface.slices``."""

    def draw(ax, i, s, f):
        grid = np.linspace(s.k.min(), s.k.max(), 200)
        ax.scatter(s.k, np.sqrt(s.w / s.t_years), s=14, color=BLUE, alpha=0.7, label="market")
        ax.plot(grid, _implied_vol(grid, f.params, s.t_years), color=GREEN, lw=2,
                label="raw SVI (slice-wise)")
        ax.plot(grid, _implied_vol(grid, ssvi.slice_params(i), s.t_years), color=ORANGE,
                lw=1.8, ls="--", label="SSVI (no-arb)")

    _expiry_grid(surface, draw, "implied vol", "BUTTERFLY ARB",
                 "implied-vol smiles: raw-SVI vs arbitrage-free SSVI", save_path)


def plot_densities(surface: FittedSurface, ssvi: SSVIFit, save_path: str) -> None:
    """Risk-neutral density per expiry. A dip below zero is butterfly arbitrage."""

    def draw(ax, i, s, f):
        grid = np.linspace(min(float(s.k.min()), -0.5), max(float(s.k.max()), 0.5), 400)
        ax.plot(grid, risk_neutral_density(grid, f.params), color=GREEN, lw=2, label="raw SVI")
        ax.plot(grid, risk_neutral_density(grid, ssvi.slice_params(i)), color=ORANGE,
                lw=1.8, ls="--", label="SSVI (no-arb)")
        ax.axhline(0.0, color=GREY, lw=0.8, ls=":")

    _expiry_grid(surface, draw, "risk-neutral density", "NEG DENSITY",
                 "implied risk-neutral densities: raw SVI vs arbitrage-free SSVI", save_path)


def plot_surface_3d(surface: FittedSurface, save_path: str) -> None:
    """Raw-SVI implied vol over (log-moneyness, maturity)."""
    k_grid = np.linspace(-0.4, 0.4, 60)
    ts = np.array([s.t_years for s in surface.slices])
    iv = np.array([_implied_vol(k_grid, f.params, t) for t, f in zip(ts, surface.fits)])
    kk, tt = np.meshgrid(k_grid, ts)
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(kk, tt, iv, cmap="viridis", edgecolor="none", alpha=0.95)
    ax.set_xlabel("log-moneyness k")
    ax.set_ylabel("maturity (years)")
    ax.set_zlabel("implied vol")
    ax.set_title(f"{surface.ticker} fitted SVI surface — {surface.asof}")
    _save(fig, save_path)


def plot_local_vol(ssvi: SSVIFit, save_path: str) -> None:
    """Dupire local-vol heatmap implied by the SSVI surface."""
    k_grid, t_grid, surf = local_vol_surface(ssvi, n_k=80, n_t=40)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    im = ax.pcolormesh(k_grid, t_grid, surf, cmap="magma", shading="auto")
    fig.colorbar(im, ax=ax, label="local volatility")
    ax.set_xlabel("log-moneyness k")
    ax.set_ylabel("maturity (years)")
    ax.set_title("Dupire local-vol surface from SSVI  (v_L = dw/dt / g)")
    _save(fig, save_path)
