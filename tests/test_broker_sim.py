"""Tests fuer core.broker_sim.BrokerSim.

core.broker_sim ist gemaess ADR-0002 die einzige Order-Ausfuehrungsstelle
im Repo. Diese Tests decken Validierung (Cash-/Positionsdeckung),
Slippage/Kommission und ein vollstaendiges, deterministisches
Order->Endstand-Szenario ab (siehe test_known_order_sequence_produces_
exact_end_state).
"""

from datetime import datetime, timedelta, timezone

import pytest

from core.broker_sim import BrokerConfig, BrokerSim
from core.models.domain import Fill, Order, OrderRejection, Side
from core.portfolio import Portfolio

T0 = datetime(2026, 7, 8, tzinfo=timezone.utc)


def make_order(symbol, side, quantity, minutes=0):
    return Order(
        symbol=symbol,
        side=side,
        quantity=quantity,
        timestamp=T0 + timedelta(minutes=minutes),
    )


def test_default_broker_config_has_nonzero_costs():
    config = BrokerConfig()
    assert config.commission_bps > 0
    assert config.slippage_bps > 0


def test_negative_config_values_rejected():
    with pytest.raises(ValueError):
        BrokerConfig(commission_bps=-1.0)
    with pytest.raises(ValueError):
        BrokerConfig(slippage_bps=-1.0)


def test_buy_fill_applies_positive_slippage_and_commission():
    portfolio = Portfolio(initial_cash=100_000.0)
    broker = BrokerSim(portfolio, BrokerConfig(commission_bps=10.0, slippage_bps=5.0))

    result = broker.execute(make_order("AAPL", Side.BUY, 10), market_price=150.0)

    assert isinstance(result, Fill)
    expected_fill_price = 150.0 * 1.0005
    assert result.price == pytest.approx(expected_fill_price)
    expected_commission = 10 * expected_fill_price * 0.001
    assert result.commission == pytest.approx(expected_commission)
    assert portfolio.positions["AAPL"].quantity == pytest.approx(10.0)


def test_sell_fill_applies_negative_slippage():
    portfolio = Portfolio(initial_cash=100_000.0)
    broker = BrokerSim(portfolio, BrokerConfig(commission_bps=10.0, slippage_bps=5.0))
    broker.execute(make_order("AAPL", Side.BUY, 10), market_price=150.0)

    result = broker.execute(make_order("AAPL", Side.SELL, 10, minutes=1), market_price=150.0)

    assert isinstance(result, Fill)
    assert result.price == pytest.approx(150.0 * 0.9995)


def test_buy_beyond_available_cash_is_rejected_and_leaves_portfolio_unchanged():
    portfolio = Portfolio(initial_cash=100.0)
    broker = BrokerSim(portfolio)

    result = broker.execute(make_order("AAPL", Side.BUY, 100), market_price=150.0)

    assert isinstance(result, OrderRejection)
    assert result.reason == "insufficient_cash"
    assert portfolio.cash == 100.0
    assert portfolio.positions == {}
    assert portfolio.fills == []
    assert portfolio.equity_curve == []


def test_sell_without_position_is_rejected():
    portfolio = Portfolio(initial_cash=100_000.0)
    broker = BrokerSim(portfolio)

    result = broker.execute(make_order("AAPL", Side.SELL, 1), market_price=150.0)

    assert isinstance(result, OrderRejection)
    assert result.reason == "insufficient_position"
    assert portfolio.fills == []


def test_sell_more_than_held_is_rejected():
    portfolio = Portfolio(initial_cash=100_000.0)
    broker = BrokerSim(portfolio)
    broker.execute(make_order("AAPL", Side.BUY, 5), market_price=150.0)

    result = broker.execute(make_order("AAPL", Side.SELL, 6, minutes=1), market_price=150.0)

    assert isinstance(result, OrderRejection)
    assert result.reason == "insufficient_position"
    assert portfolio.positions["AAPL"].quantity == pytest.approx(5.0)


def test_market_price_must_be_positive():
    portfolio = Portfolio(initial_cash=100_000.0)
    broker = BrokerSim(portfolio)
    with pytest.raises(ValueError):
        broker.execute(make_order("AAPL", Side.BUY, 1), market_price=0.0)


def test_same_order_sequence_is_fully_deterministic():
    def run_sequence():
        portfolio = Portfolio(initial_cash=100_000.0)
        broker = BrokerSim(portfolio)
        broker.execute(make_order("AAPL", Side.BUY, 10), market_price=150.0)
        broker.execute(make_order("AAPL", Side.SELL, 4, minutes=1), market_price=155.0)
        return portfolio

    first = run_sequence()
    second = run_sequence()

    assert first.cash == second.cash
    assert first.realized_pnl == second.realized_pnl
    assert first.positions["AAPL"].avg_price == second.positions["AAPL"].avg_price
    assert [f.price for f in first.fills] == [f.price for f in second.fills]


def test_known_order_sequence_produces_exact_end_state():
    """Fester Ablauf ueber zwei Symbole mit den Default-Kosten
    (commission_bps=10, slippage_bps=5). Erwartete Werte unabhaengig
    per Hand-/Skript-Rechnung ermittelt (siehe PR-Beschreibung / ADR-0003
    fuer die Formeln)."""

    portfolio = Portfolio(initial_cash=100_000.0)
    broker = BrokerSim(portfolio)

    broker.execute(make_order("AAPL", Side.BUY, 10, minutes=0), market_price=150.0)
    broker.execute(make_order("AAPL", Side.BUY, 5, minutes=1), market_price=160.0)
    broker.execute(make_order("AAPL", Side.SELL, 8, minutes=2), market_price=170.0)
    broker.execute(make_order("MSFT", Side.BUY, 20, minutes=3), market_price=300.0)
    broker.execute(make_order("MSFT", Side.SELL, 20, minutes=4), market_price=290.0)

    assert portfolio.cash == pytest.approx(98836.80943)
    assert "MSFT" not in portfolio.positions

    aapl = portfolio.positions["AAPL"]
    assert aapl.quantity == pytest.approx(7.0)
    assert aapl.avg_price == pytest.approx(153.56341)

    assert portfolio.realized_pnl == pytest.approx(-88.2467)
    assert portfolio.market_value() == pytest.approx(1189.405)
    assert portfolio.unrealized_pnl() == pytest.approx(114.46113)
    assert portfolio.equity() == pytest.approx(100026.21443)

    assert len(portfolio.fills) == 5
    assert len(portfolio.equity_curve) == 5
    assert portfolio.equity_curve[-1].equity == pytest.approx(portfolio.equity())
