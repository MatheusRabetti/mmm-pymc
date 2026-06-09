"""
Train the Bayesian MMM on the fintech dataset and save the posterior.

Usage:
    uv run python train.py                  # default dev run (draws=300, tune=600, chains=2)
    uv run python train.py --full           # production run (draws=500, tune=1000, chains=4)
    uv run python train.py --smoke          # tiny run to verify the graph compiles/samples

Output:
    inference_results.nc   — ArviZ InferenceData (auto-loaded by the dashboard)
"""

from __future__ import annotations
import argparse
import time
import sys

import arviz as az

from data.loader import load_dataset, ALL_CHANNELS
from model.mmm import build_mmm
from model.inference import run_inference, InferenceConfig, extract_channel_roi


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the fintech Bayesian MMM")
    parser.add_argument("--full", action="store_true", help="production sampling settings")
    parser.add_argument("--smoke", action="store_true", help="tiny run to verify sampling works")
    parser.add_argument("--draws", type=int, default=None)
    parser.add_argument("--tune", type=int, default=None)
    parser.add_argument("--chains", type=int, default=None)
    parser.add_argument("--sampler", type=str, default="nutpie",
                        help="nuts_sampler: nutpie | numpyro | pymc")
    parser.add_argument("--out", type=str, default="inference_results.nc")
    args = parser.parse_args()

    if args.smoke:
        cfg = InferenceConfig(draws=20, tune=20, chains=1,
                              nuts_sampler=args.sampler, target_accept=0.9)
    elif args.full:
        cfg = InferenceConfig(draws=500, tune=1000, chains=4,
                              nuts_sampler=args.sampler, target_accept=0.95)
    else:  # dev default
        cfg = InferenceConfig(draws=300, tune=600, chains=2,
                              nuts_sampler=args.sampler, target_accept=0.9)

    # CLI overrides
    if args.draws is not None:  cfg.draws = args.draws
    if args.tune is not None:   cfg.tune = args.tune
    if args.chains is not None: cfg.chains = args.chains

    print(f"[train] loading dataset…", flush=True)
    data = load_dataset()
    print(f"[train] building model (T_fit = {len(data.dates) - 60} days)…", flush=True)
    model, coords = build_mmm(data)

    n_rvs = len(model.free_RVs)
    print(f"[train] model has {n_rvs} free random variables", flush=True)
    print(f"[train] sampling: draws={cfg.draws} tune={cfg.tune} chains={cfg.chains} "
          f"sampler={cfg.nuts_sampler}", flush=True)

    t0 = time.time()
    idata = run_inference(model, cfg)
    elapsed = time.time() - t0
    print(f"[train] sampling finished in {elapsed/60:.1f} min", flush=True)

    # Convergence diagnostics on key parameters
    try:
        summary = az.summary(idata, var_names=["~_gp", "~_raw", "~_grw"], filter_vars="like")
        max_rhat = float(summary["r_hat"].max())
        min_ess = float(summary["ess_bulk"].min())
        n_divergent = int(idata.sample_stats["diverging"].values.sum())
        print(f"[train] diagnostics: max R-hat = {max_rhat:.3f}, "
              f"min ESS = {min_ess:.0f}, divergences = {n_divergent}", flush=True)
        if max_rhat > 1.05:
            print("[train] WARNING: R-hat > 1.05 — chains may not have converged. "
                  "Consider more tune/draws.", flush=True)
    except Exception as e:
        print(f"[train] diagnostics skipped: {e}", flush=True)

    # Channel ROI summary
    try:
        roi = extract_channel_roi(idata, ALL_CHANNELS)
        print("[train] posterior mean ROI by channel:")
        for ch in ALL_CHANNELS:
            if ch in roi:
                print(f"          {ch:<18} {roi[ch]['mean']:.2f}")
    except Exception as e:
        print(f"[train] ROI extraction skipped: {e}", flush=True)

    print(f"[train] saving → {args.out}", flush=True)
    idata.to_netcdf(args.out, engine="h5netcdf")
    print(f"[train] done.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
