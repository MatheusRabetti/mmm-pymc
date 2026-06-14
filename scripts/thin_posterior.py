"""Create a small, deployable copy of the trained posterior for the dashboard.

The full ``inference_results.nc`` (~800 MB, 500 draws x 4 chains, 112 variables)
is too large for GitHub / Streamlit Cloud. This script writes
``inference_results_dashboard.nc`` (~67 MB) by:

  1. keeping only the ``posterior`` group (drops posterior_predictive, sample_stats, ...),
  2. dropping the large time-series variables the dashboard never reads
     (GP innovations, intermediate ``*_gp`` series, totals, promo internals),
  3. thinning draws 500 -> 100 (every 5th draw; chains preserved).

The dashboard's ``inference_to_posterior`` reads only ~20 time-series variables plus
small scalars, so this is lossless for everything the UI displays — just fewer draws.

Usage:
    uv run python scripts/thin_posterior.py
    uv run python scripts/thin_posterior.py --src inference_results.nc --thin 5
"""

from __future__ import annotations

import argparse
import os

import arviz as az
import xarray as xr

# Generation-channel slugs as they appear in posterior variable names.
GEN = ["tv", "youtube", "meta_prospecting", "tiktok", "display", "podcast"]
TIME = 1036  # length of the daily time dimension


def thin(src: str, dst: str, thin: int) -> None:
    idata = az.from_netcdf(src)
    post = idata.posterior.to_dataset()

    # Large (time-length) variables the dashboard actually consumes.
    big_needed = {"baseline", "mu"}
    for cn in GEN:
        big_needed |= {f"direct_{cn}_beta", f"direct_{cn}_effect"}
    for l in (0, 1, 2):
        big_needed |= {f"indirect_cap{l}_beta", f"indirect_cap{l}_effect"}

    keep = [
        v
        for v in post.data_vars
        if (not any(s == TIME for s in post[v].sizes.values())) or (v in big_needed)
    ]

    thinned = post[keep].isel(draw=slice(None, None, thin))
    xr.DataTree.from_dict({"posterior": thinned}).to_netcdf(dst)

    mb = os.path.getsize(dst) / 1e6
    print(
        f"wrote {dst}: kept {len(keep)}/{len(post.data_vars)} vars, "
        f"draws {post.sizes['draw']}->{thinned.sizes['draw']}, {mb:.1f} MB"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", default="inference_results.nc", help="full posterior to thin")
    p.add_argument("--dst", default="inference_results_dashboard.nc", help="output path")
    p.add_argument("--thin", type=int, default=5, help="keep every Nth draw (default 5)")
    args = p.parse_args()
    thin(args.src, args.dst, args.thin)
