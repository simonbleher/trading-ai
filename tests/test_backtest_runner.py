"""Tests fuer workers.backtest_runner.

Fokus (siehe ADR-0007): jeder simulierte Trade laeuft durch den echten
`core.broker_sim`/`core.portfolio` (kein vereinfachter Summen-Return wie
in workers.model_training._strategy_metrics), sequentielle (nicht
ueberlappende) Long-only-Ausfuehrung, Kosten immer eingepreist,
Determinismus, laute Fehler bei unzureichender Bar-Abdeckung.

Laeuft komplett offline mit synthetisch generierten MarketBar-/
Signal-Sequenzen (kein Netzwerk-Call, deterministisch reproduzierbar).
"""

from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from core.models.domain import Fill, MarketBar, Side, Signal
from workers.backtest_runner import (
    BacktestRunnerError,
    BacktestRunnerInput,
    BacktestRunnerOutput,
    run,
)

T0 = datetime(2026, 1, 5, 9, 0, tzinfo=timezone.utc)


def make_bars(prices: list[float], symbol: str = "AAPL", start: datetime = T0) -> list[MarketBar]:
    bars = []
    for i, price in enumerate(prices):
        bars.append(
            MarketBar(
                symbol=symbol,
                timestamp=start + timedelta(hours=i),
                open=price,
                high=price + 0.5,
                low=price - 0.5,
                close=price,
                volume=1_000.0,
                is_gap=False,
            )
        )
    return bars


def rising_bars(n: int, symbol: str = "AAPL", start_price: float = 100.0) -> list[MarketBar]:
    return make_bars([start_price + i for i in range(n)], symbol=symbol)


def make_signal(bars: list[MarketBar], index: int, prediction: int) -> Signal:
    bar = bars[index]
    return Signal(symbol=bar.symbol, timestamp=bar.timestamp, prediction=prediction)


def make_input(bars, signals, **overrides) -> BacktestRunnerInput:
    defaults: dict = dict(bars=bars, signals=signals, horizon_bars=3, initial_cash=100_000.0)
    defaults.update(overrides)
    return BacktestRunnerInput(**defaults)


# --- BacktestRunnerInput validation ---


def test_input_requires_exactly_one_symbol_in_bars():
    bars = rising_bars(10) + make_bars([500.0], symbol="MSFT", start=T0 + timedelta(hours=10))
    with pytest.raises(ValidationError, match="exactly one symbol"):
        make_input(bars, [])


def test_input_rejects_duplicate_bar_timestamps():
    bars = rising_bars(10)
    bars[1] = bars[0]
    with pytest.raises(ValidationError, match="duplicate"):
        make_input(bars, [])


def test_input_rejects_unsorted_bars():
    bars = rising_bars(10)
    bars[0], bars[1] = bars[1], bars[0]
    with pytest.raises(ValidationError, match="chronologically sorted"):
        make_input(bars, [])


def test_input_rejects_signal_symbol_mismatch_with_bars():
    bars = rising_bars(10)
    signals = [Signal(symbol="MSFT", timestamp=bars[2].timestamp, prediction=1)]
    with pytest.raises(ValidationError, match="symbol"):
        make_input(bars, signals)


def test_input_rejects_duplicate_signal_timestamps():
    bars = rising_bars(10)
    signals = [make_signal(bars, 2, 1), make_signal(bars, 2, 0)]
    with pytest.raises(ValidationError, match="duplicate"):
        make_input(bars, signals)


# --- semantic validation at run() time: loud errors, no silent skipping ---


def test_run_raises_when_signal_timestamp_has_no_matching_bar():
    bars = rising_bars(10)
    stray = Signal(symbol="AAPL", timestamp=T0 + timedelta(hours=99), prediction=1)
    with pytest.raises(BacktestRunnerError, match="no matching bar"):
        run(make_input(bars, [stray]))


def test_run_raises_when_entry_signal_lacks_full_horizon_coverage():
    bars = rising_bars(10)
    # index 8 + horizon_bars(3) = 11, out of range (only 10 bars, 0..9)
    signal = make_signal(bars, 8, 1)
    with pytest.raises(BacktestRunnerError, match="horizon"):
        run(make_input(bars, [signal], horizon_bars=3))


# --- core execution: real broker_sim/portfolio wiring ---


def test_single_trade_opens_and_closes_through_real_broker_sim():
    bars = rising_bars(10)
    signal = make_signal(bars, 2, 1)  # entry at idx 2, exit at idx 5 (horizon=3)
    output = run(make_input(bars, [signal], horizon_bars=3))

    assert isinstance(output, BacktestRunnerOutput)
    assert output.n_trades == 1
    assert output.n_signals_skipped_overlap == 0
    assert output.n_rejected_orders == 0
    assert output.rejections == []

    assert len(output.trades) == 2
    buy, sell = output.trades
    assert isinstance(buy, Fill) and isinstance(sell, Fill)
    assert buy.side is Side.BUY
    assert sell.side is Side.SELL
    assert buy.timestamp == bars[2].timestamp
    assert sell.timestamp == bars[5].timestamp
    # slippage: buys fill above market price, sells below
    assert buy.price > bars[2].close
    assert sell.price < bars[5].close

    # rising prices, cheap default trade, well above round-trip cost -> net win
    assert output.win_rate == pytest.approx(1.0)
    assert output.final_equity > output.initial_cash
    assert output.total_return > 0


def test_prediction_zero_signals_never_trigger_a_trade():
    bars = rising_bars(10)
    signals = [make_signal(bars, i, 0) for i in range(len(bars))]
    output = run(make_input(bars, signals, horizon_bars=3))

    assert output.n_trades == 0
    assert output.trades == []
    assert output.final_equity == pytest.approx(output.initial_cash)
    assert output.total_return == 0.0
    assert output.win_rate is None
    assert output.mean_return_per_trade is None
    assert output.sharpe_ratio_per_trade is None


def test_overlapping_entry_signal_is_skipped_and_counted_then_reentry_after_close():
    bars = rising_bars(15)
    signals = [
        make_signal(bars, 2, 1),  # opens, exits at idx 6 (horizon=4)
        make_signal(bars, 3, 1),  # overlap -> skipped
        make_signal(bars, 4, 1),  # overlap -> skipped
        make_signal(bars, 8, 1),  # after close -> opens a second trade
    ]
    output = run(make_input(bars, signals, horizon_bars=4))

    assert output.n_signals_skipped_overlap == 2
    assert output.n_trades == 2
    assert len(output.trades) == 4


def test_higher_transaction_costs_strictly_reduce_final_equity():
    bars = rising_bars(10)
    signal = make_signal(bars, 2, 1)

    cheap = run(make_input(bars, [signal], horizon_bars=3, commission_bps=1.0, slippage_bps=1.0))
    expensive = run(make_input(bars, [signal], horizon_bars=3, commission_bps=100.0, slippage_bps=100.0))

    assert expensive.final_equity < cheap.final_equity
    assert expensive.n_trades == cheap.n_trades == 1


def test_run_is_deterministic_for_identical_input():
    bars = rising_bars(20)
    signals = [make_signal(bars, 2, 1), make_signal(bars, 10, 1)]

    out1 = run(make_input(bars, signals, horizon_bars=3))
    out2 = run(make_input(bars, signals, horizon_bars=3))

    assert out1.final_equity == out2.final_equity
    assert [f.price for f in out1.trades] == [f.price for f in out2.trades]


def test_mixed_win_and_loss_trades_produce_meaningful_drawdown_and_sharpe():
    # trade A: idx1 -> idx3, price rises sharply => win
    # trade B: idx6 -> idx8, price falls sharply => loss
    prices = [100.0] * 20
    prices[1] = 100.0
    prices[3] = 130.0
    prices[6] = 130.0
    prices[8] = 90.0
    # fill remaining indices with a smooth-ish path so bars stay well-formed
    for i in range(len(prices)):
        if i not in (1, 3, 6, 8):
            prices[i] = 100.0
    bars = make_bars(prices)
    signals = [
        make_signal(bars, 1, 1),
        make_signal(bars, 6, 1),
    ]
    output = run(make_input(bars, signals, horizon_bars=2))

    assert output.n_trades == 2
    assert output.win_rate == pytest.approx(0.5)
    assert output.max_drawdown > 0
    assert output.sharpe_ratio_per_trade is not None
    assert output.mean_return_per_trade is not None


def test_equity_curve_and_trade_log_are_exposed_and_internally_consistent():
    bars = rising_bars(10)
    signal = make_signal(bars, 2, 1)
    output = run(make_input(bars, [signal], horizon_bars=3))

    assert len(output.equity_curve) == 2  # one snapshot per fill (buy, sell)
    assert output.equity_curve[-1].equity == pytest.approx(output.final_equity)
    assert output.start == bars[0].timestamp
    assert output.end == bars[-1].timestamp


# --- output schema consistency ---


def test_output_rejects_trade_count_mismatch_on_direct_construction():
    with pytest.raises(ValidationError):
        BacktestRunnerOutput(
            symbol="AAPL",
            horizon_bars=3,
            commission_bps=10.0,
            slippage_bps=5.0,
            position_fraction=1.0,
            n_signals=1,
            n_trades=1,  # claims 1 trade...
            n_signals_skipped_overlap=0,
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
            trades=[],  # ...but no fills at all
            start=T0,
            end=T0 + timedelta(hours=1),
            generated_at=T0,
        )
