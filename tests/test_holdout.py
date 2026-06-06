import numpy as np
import pytest
from evaluation.holdout import HoldoutEvaluator

rng = np.random.default_rng(42)
T = 100
obs   = rng.poisson(500, T).astype(float)
pp_samples = rng.poisson(500, (T, 200)).astype(float)

def test_holdout_evaluator_score():
    evaluator = HoldoutEvaluator(holdout_start=80)
    result = evaluator.evaluate(obs, pp_samples)
    assert "crps_score" in result
    assert "mae" in result
    assert "coverage_50" in result
    assert "coverage_95" in result

def test_coverage_50_in_range():
    evaluator = HoldoutEvaluator(holdout_start=80)
    result = evaluator.evaluate(obs, pp_samples)
    assert 0.0 <= result["coverage_50"] <= 1.0

def test_holdout_evaluator_uses_only_holdout():
    evaluator = HoldoutEvaluator(holdout_start=80)
    result = evaluator.evaluate(obs, pp_samples)
    assert result["n_holdout"] == 20
