"""Tests fuer workers.cross_sectional_backtest_runner.

Fokus (siehe ADR-0010): EIN Portfolio fuer mehrere Symbole gleichzeitig,
periodisches Rebalancing (alle `horizon_days`), gleichgewichtete
Positionsgroessen (ADR-0008, Budget pro Symbol VOR der ersten Kauforder
fixiert), derselbe echte core.broker_sim/core.portfolio-Pfad wie
workers.backtest_runner (ADR-0007), Long-only, laute Fehler bei
fehlender Bar-/Kalender-Abdeckung, Determinismus.

Laeuft komplett offline mit synthetisch generierten MarketBar-/
Signal-Sequenzen.
"""

from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from core.models.domain import MarketBar, Side, Signal
from workers.cross_sectional_backtest_runner import (
    CrossSectionalBacktestError,
    CrossSectionalBacktestInput,
    CrossSectionalBacktestOutput,
    run,
)

T0 = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)
SYMBOLS = ["AAA", "BBB", "CCC", "DDD"]


def make_bars(symbol: str, prices: list[float], start: datetime = T0) -> list[MarketBar]:
    return [
        MarketBar(
            symbol=symbol,
            timestamp=start + timedelta(days=i),
            open=price,
            high=price + 0.5,
            low=price - 0.5,
            close=price,
            volume=1_000.0,
            is_gap=False,
        )
        for i, price in enumerate(prices)
    ]


def make_basket(n_days: int, drifts: dict[str, float]) -> dict[str, list[MarketBar]]:
    return {
        symbol: make_bars(symbol, [100.0 + drift * i for i in range(n_days)])
        for symbol, drift in drifts.items()
    }


def make_signal(bars_by_symbol, symbol: str, index: int, prediction: int) -> Signal:
    ts = bars_by_symbol[symbol][index].timestamp
    return Signal(symbol=symbol, timestamp=ts, prediction=prediction)


def make_input(bars_by_symbol, signals, **overrides) -> CrossSectionalBacktestInput:
    defaults: dict = dict(
        bars_by_symbol=bars_by_symbol, signals=signals, horizon_days=3, initial_cash=100_000.0
    )
    defaults.update(overrides)
    return CrossSectionalBacktestInput(**defaults)


# --- CrossSectionalBacktestInput validation ---


def test_input_requires_at_least_two_symbols():
    basket = {"AAA": make_bars("AAA", [100.0] * 10)}
    with pytest.raises(ValidationError):
        make_input(basket, [])


def test_input_rejects_mismatched_symbol_key():
    basket = make_basket(10, {"AAA": 1.0, "BBB": 0.5})
    basket["AAA"] = make_bars("WRONG", [100.0] * 10)
    with pytest.raises(ValidationError, match="AAA"):
        make_input(basket, [])


def test_input_rejects_gap_bars():
    basket = make_basket(10, {"AAA": 1.0, "BBB": 0.5})
    basket["AAA"][2] = MarketBar(symbol="AAA", timestamp=basket["AAA"][2].timestamp, is_gap=True)
    with pytest.raises(ValidationError, match="gap"):
        make_input(basket, [])


def test_input_rejects_duplicate_timestamps():
    basket = make_basket(10, {"AAA": 1.0, "BBB": 0.5})
    basket["AAA"][1] = basket["AAA"][0]
    with pytest.raises(ValidationError, match="duplicate"):
        make_input(basket, [])


def test_input_rejects_unsorted_bars():
    basket = make_basket(10, {"AAA": 1.0, "BBB": 0.5})
    basket["AAA"][0], basket["AAA"][1] = basket["AAA"][1], basket["AAA"][0]
    with pytest.raises(ValidationError, match="chronologically sorted"):
        make_input(basket, [])


def test_input_rejects_mismatched_calendar_across_symbols():
    basket = make_basket(10, {"AAA": 1.0, "BBB": 0.5})
    basket["BBB"] = make_bars("BBB", [100.0] * 10, start=T0 + timedelta(days=1))
    with pytest.raises(ValidationError, match="identical trading calendar"):
        make_input(basket, [])


# --- semantic validation at run() time ---


def test_run_raises_when_signal_timestamp_has_no_matching_common_day():
    basket = make_basket(10, {"AAA": 1.0, "BBB": 0.5})
    stray = Signal(symbol="AAA", timestamp=T0 + timedelta(days=99), prediction=1)
    with pytest.raises(CrossSectionalBacktestError, match="no matching"):
        run(make_input(basket, [stray]))


# --- core execution: single-symbol-selection rebalance sanity ---


def test_single_symbol_selected_at_each_rebalance_behaves_like_sequential_single_asset():
    n_days = 10
    basket = make_basket(n_days, {"AAA": 1.0, "BBB": -0.5, "CCC": 0.1, "DDD": 0.2})
    signals = [make_signal(basket, "AAA", 0, 1)]  # only AAA selected, only at day 0
    output = run(make_input(basket, signals, horizon_days=3))

    assert isinstance(output, CrossSectionalBacktestOutput)
    assert output.n_rebalances == 4  # days 0, 3, 6, 9
    assert output.n_selected_per_rebalance[0] == 1
    assert output.n_selected_per_rebalance[1:] == [0, 0, 0]  # no further signals -> cash
    assert output.n_trades == 1  # only the first rebalance actually bought+sold anything
    assert output.final_equity > output.initial_cash  # AAA rises steadily


def test_no_signals_means_pure_cash_no_trades():
    basket = make_basket(10, {"AAA": 1.0, "BBB": 0.5})
    output = run(make_input(basket, []))
    assert output.n_trades == 0
    assert output.trades == []
    assert output.final_equity == pytest.approx(output.initial_cash)
    assert output.total_return == 0.0


# --- equal-weight sizing (ADR-0008) ---


def test_selected_symbols_receive_equal_pre_cost_budget_at_a_rebalance():
    n_days = 6
    basket = make_basket(n_days, {"AAA": 0.0, "BBB": 0.0, "CCC": 0.0})
    signals = [
        make_signal(basket, "AAA", 0, 1),
        make_signal(basket, "BBB", 0, 1),
        make_signal(basket, "CCC", 0, 1),
    ]
    output = run(make_input(basket, signals, horizon_days=10, commission_bps=0.0, slippage_bps=0.0))

    buys = [f for f in output.trades if f.side is Side.BUY]
    assert len(buys) == 3
    notionals = [f.notional for f in buys]
    # all three symbols start at the same price (100.0) with zero costs
    # -> equal cash budget must produce (near-)equal notional exposure
    assert notionals[0] == pytest.approx(notionals[1], rel=1e-6)
    assert notionals[1] == pytest.approx(notionals[2], rel=1e-6)


def test_rebalance_closes_all_open_positions_before_reopening():
    n_days = 10
    basket = make_basket(n_days, {"AAA": 1.0, "BBB": -1.0, "CCC": 0.5, "DDD": 0.3})
    signals = [
        make_signal(basket, "AAA", 0, 1),
        make_signal(basket, "BBB", 3, 1),  # different symbol selected at next rebalance
    ]
    output = run(make_input(basket, signals, horizon_days=3))

    sells = [f for f in output.trades if f.side is Side.SELL]
    buys = [f for f in output.trades if f.side is Side.BUY]
    assert len(buys) == 2  # AAA at day 0, BBB at day 3
    assert len(sells) == 2  # AAA closed at day 3 (before BBB opens), no open position left dangling


# --- transaction costs ---


def test_higher_transaction_costs_strictly_reduce_final_equity():
    basket = make_basket(10, {"AAA": 1.0, "BBB": 0.2})
    signals = [make_signal(basket, "AAA", 0, 1)]

    cheap = run(make_input(basket, signals, horizon_days=3, commission_bps=1.0, slippage_bps=1.0))
    expensive = run(make_input(basket, signals, horizon_days=3, commission_bps=100.0, slippage_bps=100.0))

    assert expensive.final_equity < cheap.final_equity


# --- determinism ---


def test_run_is_deterministic_for_identical_input():
    basket = make_basket(15, {"AAA": 1.0, "BBB": -0.3, "CCC": 0.4, "DDD": 0.1})
    signals = [
        make_signal(basket, "AAA", 0, 1),
        make_signal(basket, "CCC", 0, 1),
        make_signal(basket, "BBB", 5, 1),
    ]
    out1 = run(make_input(basket, signals, horizon_days=5))
    out2 = run(make_input(basket, signals, horizon_days=5))
    assert out1.final_equity == out2.final_equity
    assert [f.price for f in out1.trades] == [f.price for f in out2.trades]


# --- "buy and hold the whole basket" baseline pattern (ADR-0010, Punkt 4) ---


def test_large_horizon_with_all_symbols_selected_once_behaves_as_buy_and_hold_basket():
    n_days = 20
    basket = make_basket(n_days, {"AAA": 1.0, "BBB": 0.5, "CCC": -0.2, "DDD": 0.3})
    signals = [make_signal(basket, symbol, 0, 1) for symbol in SYMBOLS]
    output = run(make_input(basket, signals, horizon_days=n_days * 10))

    assert output.n_rebalances == 1
    buys = [f for f in output.trades if f.side is Side.BUY]
    assert len(buys) == 4
    assert output.trades == buys  # nothing ever gets sold again within the window


# --- output schema consistency ---


def test_output_rejects_selection_log_length_mismatch_on_direct_construction():
    with pytest.raises(ValidationError):
        CrossSectionalBacktestOutput(
            symbols=SYMBOLS,
            horizon_days=3,
            commission_bps=10.0,
            slippage_bps=5.0,
            position_fraction=1.0,
            n_rebalances=2,
            n_selected_per_rebalance=[1],  # should have 2 entries
            n_trades=0,
            n_rejected_orders=0,
            rejections=[],
            initial_cash=100_000.0,
            final_equity=100_000.0,
            total_return=0.0,
            max_drawdown=0.0,
            win_rate=None,
            mean_return_per_trade=None,
            sharpe_ratio_per_trade=None,
            equity_curve=[],
            trades=[],
            start=T0,
            end=T0 + timedelta(days=1),
            generated_at=T0,
        )
