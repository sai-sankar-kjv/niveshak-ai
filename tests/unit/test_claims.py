import pytest

from niveshak.agents.claims import contradictions

TCS = {"price": 2533.0, "sma50": 2489.73, "sma200": 2327.31, "sma200_slope_pct_month": -0.9, "trend_stage": 1,
       "mansfield_rs": 0.7}


@pytest.mark.parametrize("text", [
    "The close stood above the rising 50- and 200-day averages.",          # TradingAgents' TCS errors
    "The price remains above its rising 50-day and 200-day averages.",
    "Price is above its rising 200-DMA.",
    "The 200-day SMA is rising, which confirms the uptrend.",
    "Price is below the 200-DMA.",
    "TCS is in a Stage 2 uptrend.",
    "TCS is now in Stage 4.",
    "The stock is underperforming the Nifty 500.",
])
def test_detects_contradictions(text):
    assert contradictions([text], TCS), text


@pytest.mark.parametrize("text", [
    "Price 2533 is above both the 50-DMA and the 200-DMA; the 200-DMA is not yet rising.",
    "The 200-day average is still declining, so this is an early recovery.",
    "Stage 1->2 early recovery: wait for the 200-DMA to turn.",
    "It is outperforming the Nifty 500 modestly.",
    "The sector has underperformed the Nifty 500 over 12 months.",
    "Revenue rose 5% while margins were stable.",
    "The market regime is bull, with the Nifty 500 above a rising 200-DMA;",
    "A move below the 200-DMA at Rs 2,327 would weaken the setup.",
    "Upgrade only after Stage 2 confirmation, with price above the 200-DMA and the 200-DMA rising.",
    "Wait for Stage 2 rather than buying now.",
    "Treat sustained weakness below the 50-day average as a risk signal.",
    "A rising 200-DMA would strengthen the early-recovery setup.",
    "The 50-day SMA has been rising, while the 200-day SMA is flatter and remains below the 50-day.",
])
def test_accepts_consistent_text(text):
    assert contradictions([text], TCS) == [], text


def test_missing_metrics_never_flags():
    assert contradictions(["Price is above its rising 200-DMA in Stage 2."], {}) == []


@pytest.mark.parametrize("text,pct,flag", [
    # inverted reading seen in the research eval (HDFCBANK, 13th percentile)
    ("Its P/E is at the 13th percentile; the relative peer discount does not eliminate the historical valuation concern.",
     13, True),
    ("P/E near the 90th percentile of its own history looks cheap.", 90, True),
    ("P/E sits at the 13th percentile of its own five-year history, an undemanding starting point.", 13, False),
    ("Although P/E is at the 13th percentile of its history, the reverse DCF implies demanding growth.", 13, False),
    ("The stock trades at a premium to peers on P/E.", 13, False),
    ("P/E at the 13th percentile of its history is not expensive.", 13, False),
    ("Even with P/E at the 13th percentile of its historical range the reverse DCF implies demanding growth.", 13, False),
    ("P/E, at the 13th percentile of its own history, looks expensive.", 13, True),
])
def test_pe_percentile_direction(text, pct, flag):
    assert bool(contradictions([text], {"pe_percentile_5y": pct})) is flag, text


def test_industry_name_rs_does_not_false_flag_stock_rs_and_should_does_not_hide_contradiction():
    # Live v3 false positives on BHEL and MPHASIS
    bhel = {**TCS, "mansfield_rs": 17.0, "industry": "Capital Goods"}
    mphasis = {**TCS, "mansfield_rs": -1.4, "industry": "Information Technology"}
    assert contradictions(["Capital Goods underperformed the Nifty 500 by 5.5 pp over 6m."], bhel) == []
    assert contradictions(["The market regime is bullish and IT has outperformed the Nifty 500 over 6m."], mphasis) == []
    # "should" must not disable contradiction detection on factual clauses
    assert contradictions(["We should note that TCS is above its rising 200-DMA and in Stage 2."], TCS)
