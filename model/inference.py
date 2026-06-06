"""
NUTS inference runner.

Wraps pm.sample() with sensible defaults for the fintech MMM.
Full sampling takes ~30-60 minutes for T=1036 daily observations.
Use draws=200, tune=200, chains=2 for development runs.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import pymc as pm
import arviz as az


@dataclass
class InferenceConfig:
    draws: int = 500
    tune: int = 1000
    chains: int = 4
    target_accept: float = 0.9
    random_seed: int = 42
    nuts_sampler: str = "numpyro"
    return_inferencedata: bool = True


def run_inference(model: pm.Model, config: InferenceConfig | None = None) -> az.InferenceData:
    """
    Run NUTS sampling on the given model.

    Returns ArviZ InferenceData with posterior and posterior_predictive.
    """
    if config is None:
        config = InferenceConfig()

    with model:
        idata = pm.sample(
            draws=config.draws,
            tune=config.tune,
            chains=config.chains,
            target_accept=config.target_accept,
            random_seed=config.random_seed,
            nuts_sampler=config.nuts_sampler,
            return_inferencedata=config.return_inferencedata,
            progressbar=True,
        )
        pm.sample_posterior_predictive(idata, extend_inferencedata=True)

    return idata


def extract_channel_roi(idata: az.InferenceData, channel_names: list[str]) -> dict:
    """
    Extract posterior mean ROI estimates per channel from InferenceData.

    Returns dict: channel → {"mean": float, "hdi_50": array, "hdi_95": array}
    """
    posterior = idata.posterior
    result = {}
    for ch in channel_names:
        ch_name = ch.replace(" ", "_").lower()
        beta_var = f"direct_{ch_name}_beta"
        if beta_var in posterior:
            beta_samples = posterior[beta_var].values.reshape(-1, posterior[beta_var].shape[-1])
            mean_roi = beta_samples.mean(axis=1).mean()
            hdi_50 = az.hdi(beta_samples.mean(axis=1), hdi_prob=0.5)
            hdi_95 = az.hdi(beta_samples.mean(axis=1), hdi_prob=0.95)
            result[ch] = {"mean": float(mean_roi), "hdi_50": hdi_50, "hdi_95": hdi_95}
    return result
