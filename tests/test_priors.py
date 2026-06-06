from model.priors import CHANNEL_PRIORS, ADSTOCK_PARAMS, MODEL_CONFIG

def test_all_channels_have_priors():
    expected = ["TV", "YouTube", "Meta Prospecting", "TikTok", "Display",
                "Podcast", "Brand Search", "Affiliate", "Marketplace"]
    assert set(CHANNEL_PRIORS.keys()) == set(expected)

def test_roi_bounds_ordered():
    for ch, p in CHANNEL_PRIORS.items():
        assert p["roi_lb"] < p["roi_ub"], f"{ch}: roi_lb >= roi_ub"

def test_adstock_params_complete():
    for ch, p in ADSTOCK_PARAMS.items():
        assert "peak_day" in p
        assert "half_life" in p
        assert p["peak_day"] >= 0
        assert p["half_life"] >= 1

def test_model_config_has_required_keys():
    for key in ("burn_in", "organic_share_lb", "organic_share_ub"):
        assert key in MODEL_CONFIG
