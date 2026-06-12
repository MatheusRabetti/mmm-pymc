"""
Week-over-week stability runs.

Refits the MMM on expanding data windows ending at several consecutive weekly
cutoffs, then saves a compact per-channel posterior summary of time-averaged ROI
(beta) for each week. The dashboard's Evaluation tab loads these to compute the
spec's stability metric: HDI interval overlap between consecutive weekly models
(target 75–90%).

Usage:
    uv run python run_stability.py                 # 4 weekly windows, reduced sampler
    uv run python run_stability.py --n-weeks 5 --step-days 7

Output:
    stability_runs.npz  — keys: weeks (end-date strings), <channel slug> arrays (n_weeks, S)
"""

from __future__ import annotations
import argparse
import dataclasses
import time
import sys
import numpy as np

from data.loader import load_dataset, MMMData, ALL_CHANNELS, GEN_CHANNELS, CAP_CHANNELS
from model.mmm import build_mmm
from model.inference import run_inference, InferenceConfig


def _truncate(data: MMMData, n_days: int) -> MMMData:
    """Return a copy of MMMData with all time series truncated to the first n_days."""
    dates = data.dates[:n_days]
    return dataclasses.replace(
        data,
        dates=dates,
        spend=data.spend.iloc[:n_days],
        account_creations=data.account_creations.iloc[:n_days],
        funded_accounts=data.funded_accounts.iloc[:n_days],
        promotions=data.promotions.iloc[:n_days],
        macro=data.macro.iloc[:n_days],
    )


def _channel_beta_samples(idata, channel: str) -> np.ndarray:
    """Time-averaged beta posterior samples (S,) for one channel, or None."""
    post = idata.posterior
    cn = channel.replace(" ", "_").lower()
    if channel in GEN_CHANNELS:
        var = f"direct_{cn}_beta"
    else:
        var = f"indirect_cap{CAP_CHANNELS.index(channel)}_beta"
    if var not in post.data_vars:
        return None
    arr = post[var].values  # (chain, draw, T)
    arr = arr.reshape(-1, arr.shape[-1])  # (S, T)
    return arr.mean(axis=1)  # (S,)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-weeks", type=int, default=4, help="number of weekly windows")
    ap.add_argument("--step-days", type=int, default=7)
    ap.add_argument("--draws", type=int, default=150)
    ap.add_argument("--tune", type=int, default=400)
    ap.add_argument("--chains", type=int, default=2)
    ap.add_argument("--out", type=str, default="stability_runs.npz")
    args = ap.parse_args()

    data = load_dataset()
    T = len(data.dates)
    # Cutoffs: oldest → newest (e.g. T-21, T-14, T-7, T)
    cutoffs = sorted({T - args.step_days * k for k in range(args.n_weeks)})
    cutoffs = [c for c in cutoffs if c > 400]  # keep enough history to fit

    print(f"[stability] {len(cutoffs)} weekly windows, cutoffs(day-index)={cutoffs}", flush=True)

    week_labels: list[str] = []
    per_channel: dict[str, list[np.ndarray]] = {ch: [] for ch in ALL_CHANNELS}

    for i, n_days in enumerate(cutoffs):
        sub = _truncate(data, n_days)
        end_date = str(sub.dates[-1].date())
        week_labels.append(end_date)
        print(f"[stability] window {i+1}/{len(cutoffs)} → through {end_date} "
              f"({n_days} days)…", flush=True)

        model, _ = build_mmm(sub)
        cfg = InferenceConfig(draws=args.draws, tune=args.tune, chains=args.chains,
                              nuts_sampler="nutpie", target_accept=0.95)
        t0 = time.time()
        idata = run_inference(model, cfg)
        print(f"[stability]   sampled in {(time.time()-t0)/60:.1f} min", flush=True)

        for ch in ALL_CHANNELS:
            s = _channel_beta_samples(idata, ch)
            per_channel[ch].append(s if s is not None else np.array([]))

    # Align sample counts across weeks (use min S) and stack → (n_weeks, S_min)
    save: dict[str, np.ndarray] = {"weeks": np.array(week_labels)}
    for ch in ALL_CHANNELS:
        arrs = per_channel[ch]
        if any(a.size == 0 for a in arrs):
            continue
        s_min = min(a.shape[0] for a in arrs)
        slug = ch.replace(" ", "_").lower()
        save[slug] = np.stack([a[:s_min] for a in arrs], axis=0)

    np.savez(args.out, **save)
    print(f"[stability] saved {len(week_labels)} weekly windows → {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
