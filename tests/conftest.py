import pytest
import pandas as pd
import numpy as np
from data.loader import load_dataset, MMMData, ALL_CHANNELS

@pytest.fixture(scope="session")
def mmm_data() -> MMMData:
    return load_dataset()

@pytest.fixture
def small_spend():
    """30-day, 9-channel spend array for fast unit tests."""
    rng = np.random.default_rng(0)
    T, C = 30, len(ALL_CHANNELS)
    return rng.uniform(1_000, 100_000, size=(T, C))
