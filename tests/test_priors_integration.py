import pytest
from model.priors import prior_predictive_check
from model.mmm import build_mmm
from data.loader import load_dataset

@pytest.fixture(scope="module")
def check_result():
    data = load_dataset()
    model, _ = build_mmm(data)
    return prior_predictive_check(model, data, n_samples=100)

def test_ppc_returns_report(check_result):
    report = check_result
    assert "mean_in_range" in report
    assert "any_negative" in report
    assert "passes" in report

def test_ppc_no_negatives(check_result):
    assert not check_result["any_negative"]

def test_ppc_mean_in_range(check_result):
    assert check_result["mean_in_range"]
