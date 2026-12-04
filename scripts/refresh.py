"""Daily refresh: fetch the chain, fit raw SVI and SSVI, write the snapshot.

Run:  python scripts/refresh.py [TICKER]
Writes data/latest.json and the four charts in charts/.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from svi_lab import (
    calendar_violations,
    check_static_arbitrage,
    density_stats,
    fetch_slices,
    fit_ssvi,
    fit_surface,
    g_function,
)
from svi_lab.plots import plot_densities, plot_local_vol, plot_smile_grid, plot_surface_3d

ROOT = Path(__file__).resolve().parents[1]
G_GRID = np.linspace(-1.0, 1.0, 801)
DENSITY_GRID = np.linspace(-3.0, 3.0, 3001)  # wide enough for the mass to reach ~1

# Yahoo sometimes serves a partial chain (2026-07-21: 2 thin expiries instead of
# 8). Keep the previous snapshot rather than overwrite it with a degenerate one.
MIN_EXPIRIES = 4


def ssvi_report(ssvi) -> dict:
    """SSVI parameters and diagnostics, checked with the raw-SVI g-function."""
    params = [ssvi.slice_params(i) for i in range(len(ssvi.t_years))]
    return {
        "rho": ssvi.rho,
        "eta": ssvi.eta,
        "gamma": ssvi.gamma,
        "bound_eta_1_plus_abs_rho": ssvi.bound,
        "thetas": ssvi.thetas.tolist(),
        "rmse_per_slice": ssvi.rmse_per_slice.tolist(),
        "rmse_global": ssvi.rmse_global,
        "g_min_per_slice": [float(g_function(G_GRID, p).min()) for p in params],
        "calendar_violations": calendar_violations(list(zip(ssvi.t_years.tolist(), params))),
        "corollary_4_1_checks": check_static_arbitrage(ssvi),
    }


def density_report(surface, ssvi) -> dict:
    """Total mass of each implied density; drifting from 1 flags a ragged fit."""
    ssvi_params = [ssvi.slice_params(i) for i in range(len(ssvi.t_years))]
    return {
        "grid": [float(DENSITY_GRID[0]), float(DENSITY_GRID[-1]), int(DENSITY_GRID.size)],
        "raw_total_mass": [density_stats(DENSITY_GRID, f.params)[0] for f in surface.fits],
        "ssvi_total_mass": [density_stats(DENSITY_GRID, p)[0] for p in ssvi_params],
    }


def print_comparison(surface, snapshot: dict) -> None:
    ssvi, density = snapshot["ssvi"], snapshot["density"]
    print(surface.summary())
    print(f"\nSSVI global fit: rho={ssvi['rho']:+.4f} eta={ssvi['eta']:.4f} "
          f"gamma={ssvi['gamma']:.4f}  "
          f"bound eta(1+|rho|)={ssvi['bound_eta_1_plus_abs_rho']:.4f} (<= 2)")
    print(f"Corollary 4.1 checks: {ssvi['corollary_4_1_checks']}")
    print(f"{'expiry':<12} {'raw rmse':>9} {'ssvi rmse':>10} {'raw g_min':>10} {'ssvi g_min':>11}")
    for s, f, rmse, g_min in zip(surface.slices, surface.fits, ssvi["rmse_per_slice"],
                                 ssvi["g_min_per_slice"]):
        print(f"{s.expiry:<12} {f.rmse:>9.5f} {rmse:>10.5f} {f.g_min:>+10.4f} {g_min:>+11.4f}")
    print(f"calendar violations: raw={surface.calendar_violations}  "
          f"ssvi={ssvi['calendar_violations']}")
    print(f"\n{'expiry':<12} {'raw mass':>9} {'ssvi mass':>10}  (arb-free -> ~1.000)")
    for s, raw, arb_free in zip(surface.slices, density["raw_total_mass"],
                                density["ssvi_total_mass"]):
        print(f"{s.expiry:<12} {raw:>9.4f} {arb_free:>10.4f}")


def main() -> int:
    ticker = sys.argv[1] if len(sys.argv) > 1 else "SPY"
    slices = sorted(fetch_slices(ticker), key=lambda s: s.t_years)
    if len(slices) < MIN_EXPIRIES:
        print(f"degenerate chain for {ticker}: {len(slices)} usable expiries "
              f"(< {MIN_EXPIRIES}), keeping the previous snapshot")
        return 1

    surface = fit_surface(ticker, datetime.now(timezone.utc).strftime("%Y-%m-%d"), slices)
    ssvi = fit_ssvi(slices)
    snapshot = {
        **surface.to_dict(),
        "ssvi": ssvi_report(ssvi),
        "density": density_report(surface, ssvi),
    }
    print_comparison(surface, snapshot)

    data, charts = ROOT / "data", ROOT / "charts"
    data.mkdir(exist_ok=True)
    charts.mkdir(exist_ok=True)
    (data / "latest.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    plot_smile_grid(surface, ssvi, str(charts / "smiles.png"))
    plot_surface_3d(surface, str(charts / "surface.png"))
    plot_densities(surface, ssvi, str(charts / "densities.png"))
    plot_local_vol(ssvi, str(charts / "localvol.png"))
    print("wrote data/latest.json, charts/smiles.png, charts/surface.png, "
          "charts/densities.png, charts/localvol.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
