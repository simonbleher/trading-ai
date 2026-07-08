"""Validierungsregeln der Domänenmodelle aus core.models.domain."""

from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from core.models.domain import DataGap, MarketBar, Order, Side, Signal

NOW = datetime(2026, 7, 8, tzinfo=timezone.utc)


def test_order_quantity_must_be_positive():
    with pytest.raises(ValidationError):
        Order(symbol="AAPL", side=Side.BUY, quantity=0, timestamp=NOW)

    with pytest.raises(ValidationError):
        Order(symbol="AAPL", side=Side.BUY, quantity=-5, timestamp=NOW)


def test_order_symbol_must_be_uppercase():
    with pytest.raises(ValidationError):
        Order(symbol="aapl", side=Side.BUY, quantity=1, timestamp=NOW)


def test_order_accepts_valid_payload():
    order = Order(symbol="AAPL", side=Side.BUY, quantity=10, timestamp=NOW)
    assert order.symbol == "AAPL"
    assert order.quantity == 10


def make_bar(**overrides):
    defaults = dict(
        symbol="AAPL",
        timestamp=NOW,
        open=100.0,
        high=101.0,
        low=99.0,
        close=100.5,
        volume=1000.0,
        is_gap=False,
    )
    defaults.update(overrides)
    return MarketBar(**defaults)


def test_market_bar_accepts_valid_payload():
    bar = make_bar()
    assert bar.symbol == "AAPL"
    assert bar.is_gap is False


def test_market_bar_symbol_must_be_uppercase():
    with pytest.raises(ValidationError):
        make_bar(symbol="aapl")


def test_market_bar_timestamp_must_be_tz_aware():
    with pytest.raises(ValidationError):
        make_bar(timestamp=datetime(2026, 7, 8))


def test_market_bar_rejects_future_timestamp():
    with pytest.raises(ValidationError):
        make_bar(timestamp=datetime(2100, 1, 1, tzinfo=timezone.utc))


def test_market_bar_rejects_high_below_low():
    with pytest.raises(ValidationError):
        make_bar(high=98.0, low=99.0)


def test_market_bar_rejects_negative_volume():
    with pytest.raises(ValidationError):
        make_bar(volume=-1.0)


def test_market_bar_non_gap_requires_all_ohlcv_values():
    with pytest.raises(ValidationError):
        make_bar(close=None)


def test_market_bar_gap_bar_must_not_carry_ohlcv_values():
    gap = MarketBar(symbol="AAPL", timestamp=NOW, is_gap=True)
    assert gap.open is None
    assert gap.volume is None

    with pytest.raises(ValidationError):
        MarketBar(symbol="AAPL", timestamp=NOW, is_gap=True, open=100.0)


def test_data_gap_requires_before_after_after():
    with pytest.raises(ValidationError):
        DataGap(symbol="AAPL", after=NOW, before=NOW - timedelta(hours=1), missing_intervals=1)


def test_data_gap_accepts_valid_payload():
    gap = DataGap(symbol="AAPL", after=NOW, before=NOW + timedelta(hours=2), missing_intervals=1)
    assert gap.missing_intervals == 1


def test_signal_accepts_valid_payload():
    signal = Signal(symbol="AAPL", timestamp=NOW, prediction=1)
    assert signal.symbol == "AAPL"
    assert signal.prediction == 1


def test_signal_symbol_must_be_uppercase():
    with pytest.raises(ValidationError):
        Signal(symbol="aapl", timestamp=NOW, prediction=1)


def test_signal_prediction_must_be_binary():
    with pytest.raises(ValidationError):
        Signal(symbol="AAPL", timestamp=NOW, prediction=2)
