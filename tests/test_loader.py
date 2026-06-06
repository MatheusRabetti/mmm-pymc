from data.loader import load_dataset, ALL_CHANNELS

def test_spend_shape(mmm_data):
    assert mmm_data.spend.shape == (1096, 9)
    assert list(mmm_data.spend.columns) == ALL_CHANNELS

def test_no_negatives(mmm_data):
    assert (mmm_data.spend >= 0).all().all()
    assert (mmm_data.account_creations >= 0).all()
    assert (mmm_data.funded_accounts >= 0).all()

def test_funded_le_created(mmm_data):
    assert (mmm_data.funded_accounts <= mmm_data.account_creations).all()

def test_dates_range(mmm_data):
    assert str(mmm_data.dates[0].date()) == "2022-01-01"
    assert str(mmm_data.dates[-1].date()) == "2024-12-31"
    assert len(mmm_data.dates) == 1096
