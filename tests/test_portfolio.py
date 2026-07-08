"""Tests fuer core.portfolio.Portfolio.

Deckt Cash-/Positions-Buchhaltung, realisierten/unrealisierten PnL und
die Equity-Curve ab. Portfolio wird hier direkt mit vorgefertigten
Fills gefuettert (core.broker_sim ist fuer die Order->Fill-Uebersetzung
zustaendig, siehe tests/test_broker_sim.py).
"""

from datetime import datetime, timedelta, timezone

import pytest

from core.models.domain import Fill, Side
from core.portfolio import Portfolio

T0 = datetime(2026, 7, 8, tzinfo=timezone.utc)


def make_fill(symbol, side, quantity, price, commission, minutes=0):
    return Fill(
        symbol=symbol,
        side=side,
        quantity=quantity,
        price=price,
        commission=commission,
        timestamp=T0 + timedelta(minutes=minutes),
    )


def test_initial_state_has_no_positions_and_full_cash():
    portfolio = Portfolio(initial_cash=100_000.0)
    assert portfolio.cash == 100_000.0
    assert portfolio.positions == {}
    assert portfolio.fills == []
    assert portfolio.realized_pnl == 0.0
    assert portfolio.equity_curve == []


def test_negative_initial_cash_rejected():
    with pytest.raises(ValueError):
        Portfolio(initial_cash=-1.0)


def test_buy_fill_reduces_cash_and_opens_position():
    portfolio = Portfolio(initial_cash=10_000.0)
    fill = make_fill("AAPL", Side.BUY, quantity=10, price=100.0, commission=1.0)

    portfolio.apply_fill(fill)

    assert portfolio.cash == pytest.approx(10_000.0 - 1000.0 - 1.0)
    position = portfolio.positions["AAPL"]
    assert position.quantity == pytest.approx(10.0)
    assert position.avg_price == pytest.approx((1000.0 + 1.0) / 10.0)
    assert portfolio.fills == [fill]


def test_second_buy_updates_weighted_average_price():
    portfolio = Portfolio(initial_cash=100_000.0)
    portfolio.apply_fill(make_fill("AAPL", Side.BUY, 10, 100.0, 1.0))
    portfolio.apply_fill(make_fill("AAPL", Side.BUY, 10, 120.0, 1.2))

    position = portfolio.positions["AAPL"]
    expected_cost_basis = (1000.0 + 1.0) + (1200.0 + 1.2)
    assert position.quantity == pytest.approx(20.0)
    assert position.avg_price == pytest.approx(expected_cost_basis / 20.0)


def test_full_sell_closes_position_and_realizes_pnl():
    portfolio = Portfolio(initial_cash=100_000.0)
    portfolio.apply_fill(make_fill("AAPL", Side.BUY, 10, 100.0, 1.0))
    avg_price = portfolio.positions["AAPL"].avg_price
    cash_after_buy = portfolio.cash

    sell_fill = make_fill("AAPL", Side.SELL, 10, 110.0, 1.1)
    portfolio.apply_fill(sell_fill)

    assert "AAPL" not in portfolio.positions
    expected_proceeds = 10 * 110.0 - 1.1
    assert portfolio.cash == pytest.approx(cash_after_buy + expected_proceeds)
    expected_realized = (110.0 - avg_price) * 10 - 1.1
    assert portfolio.realized_pnl == pytest.approx(expected_realized)


def test_partial_sell_keeps_avg_price_and_remaining_quantity():
    portfolio = Portfolio(initial_cash=100_000.0)
    portfolio.apply_fill(make_fill("AAPL", Side.BUY, 10, 100.0, 1.0))
    avg_price = portfolio.positions["AAPL"].avg_price

    portfolio.apply_fill(make_fill("AAPL", Side.SELL, 4, 110.0, 0.44))

    position = portfolio.positions["AAPL"]
    assert position.quantity == pytest.approx(6.0)
    assert position.avg_price == pytest.approx(avg_price)
    expected_realized = (110.0 - avg_price) * 4 - 0.44
    assert portfolio.realized_pnl == pytest.approx(expected_realized)


def test_equity_curve_appends_one_snapshot_per_fill():
    portfolio = Portfolio(initial_cash=100_000.0)
    portfolio.apply_fill(make_fill("AAPL", Side.BUY, 10, 100.0, 1.0, minutes=0))
    portfolio.apply_fill(make_fill("AAPL", Side.SELL, 4, 110.0, 0.44, minutes=1))

    assert len(portfolio.equity_curve) == 2
    first, second = portfolio.equity_curve
    assert first.timestamp == T0
    assert second.timestamp == T0 + timedelta(minutes=1)

    # After the sell: 6 shares remain, marked at the last fill price (110.0).
    position = portfolio.positions["AAPL"]
    assert second.cash == pytest.approx(portfolio.cash)
    assert second.market_value == pytest.approx(6.0 * 110.0)
    assert second.equity == pytest.approx(portfolio.cash + 6.0 * 110.0)
    assert second.realized_pnl == pytest.approx(portfolio.realized_pnl)
    assert second.unrealized_pnl == pytest.approx((110.0 - position.avg_price) * 6.0)


def test_market_value_uses_last_fill_price_per_symbol():
    portfolio = Portfolio(initial_cash=100_000.0)
    portfolio.apply_fill(make_fill("AAPL", Side.BUY, 10, 100.0, 1.0, minutes=0))
    portfolio.apply_fill(make_fill("MSFT", Side.BUY, 5, 300.0, 1.5, minutes=1))

    # A later MSFT-only fill must not change AAPL's mark price.
    assert portfolio.market_value() == pytest.approx(10.0 * 100.0 + 5.0 * 300.0)

    portfolio.apply_fill(make_fill("MSFT", Side.SELL, 5, 310.0, 1.55, minutes=2))
    assert "MSFT" not in portfolio.positions
    assert portfolio.market_value() == pytest.approx(10.0 * 100.0)


def test_unrealized_pnl_zero_when_marked_at_avg_price():
    portfolio = Portfolio(initial_cash=100_000.0)
    portfolio.apply_fill(make_fill("AAPL", Side.BUY, 10, 100.0, 0.0))
    position = portfolio.positions["AAPL"]

    portfolio.apply_fill(make_fill("AAPL", Side.BUY, 0.0001, position.avg_price, 0.0, minutes=1))
    assert portfolio.unrealized_pnl() == pytest.approx(0.0, abs=1e-6)
