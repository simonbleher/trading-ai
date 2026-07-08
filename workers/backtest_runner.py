"""Worker: backtest_runner.

Contract (siehe docs/agents/worker-contract.md, ADR-0007):
    Input-Schema: `BacktestRunnerInput` -- Bars eines einzelnen Symbols
        (echte Ausfuehrungspreise, Output von workers.data_pipeline),
        `core.models.domain.Signal`-Liste desselben Symbols (Output von
        workers.model_training.ModelTrainingOutput.oos_signals), der
        Label-Horizont in echten Bars (muss zum Horizont passen, mit dem
        die Signale erzeugt wurden -- Aufrufer-Verantwortung), Startkapital,
        Transaktionskosten (bps) und der Anteil des Cash-Bestands, der pro
        Trade investiert wird.
    Output-Schema: `BacktestRunnerOutput` -- Anzahl Trades/uebersprungener
        ueberlappender Signale/abgelehnter Orders, Endkapital, Gesamt-
        Return, Max Drawdown, Trefferquote, Sharpe Ratio pro Trade
        (nicht annualisiert), vollstaendiger Fill-/Rejection-/Equity-Log.
    Validierung: Bars/Signale gehoeren zu genau einem Symbol (identisch
        zwischen beiden), sind chronologisch sortiert/duplikatfrei; jede
        simulierte Order ging durch `core.broker_sim` (kein anderer
        Ausfuehrungspfad, ADR-0002); fehlt fuer ein Signal ein
        passender Bar oder die volle Horizont-Deckung, wirft `run()`
        einen lauten `BacktestRunnerError` statt das Signal still zu
        uebergehen.

    Aufgabe: deterministische Simulation einer Long-only-Handelsstrategie
    ueber historische Bars gegen den echten Paper-Broker
    (`core.broker_sim.BrokerSim` + `core.portfolio.Portfolio`) -- im
    Unterschied zu workers.model_training._strategy_metrics (vereinfachte,
    nicht kompoundierte Summenmetrik) laeuft hier jeder Trade durch die
    echte Ausfuehrungs-/Kosten-/PnL-Schicht aus Phase 1.

    Ausfuehrungsmodell (siehe ADR-0007 fuer die vollstaendige Begruendung):
    sequentiell, nie ueberlappend. Ist keine Position offen und liegt fuer
    den aktuellen Bar ein Signal mit `prediction == 1` vor, wird eine
    Long-Order ausgefuehrt (Kaufmenge: siehe `_entry_quantity`); die
    Position wird exakt `horizon_bars` echte Bars spaeter vollstaendig
    geschlossen. Signale mit `prediction == 1`, die eintreffen, waehrend
    bereits eine Position offen ist, werden uebersprungen und gezaehlt
    (`n_signals_skipped_overlap`), nie stillschweigend verworfen.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
from pydantic import BaseModel, Field, model_validator

from core.broker_sim import BrokerConfig, BrokerSim
from core.models.domain import Fill, MarketBar, Order, OrderRejection, Side, Signal
from core.portfolio import EquitySnapshot, Portfolio

_BPS = 10_000.0
_QUANTITY_SAFETY_FACTOR = 0.999999


class BacktestRunnerError(Exception):
    """Ein Signal kann nicht gegen die gelieferten Bars ausgefuehrt werden
    (fehlender Bar am Signal-Zeitstempel oder unzureichende
    Horizont-Abdeckung fuer den Exit). Wird laut geworfen statt das
    Signal still zu ignorieren (siehe ADR-0004/ADR-0007: laute Fehler
    statt stiller Degradation)."""


class BacktestRunnerInput(BaseModel):
    """Input-Contract fuer backtest_runner (siehe ADR-0007)."""

    bars: list[MarketBar] = Field(min_length=1)
    signals: list[Signal] = Field(default_factory=list)
    horizon_bars: int = Field(gt=0, default=6)
    initial_cash: float = Field(gt=0, default=100_000.0)
    commission_bps: float = Field(ge=0, default=10.0)
    slippage_bps: float = Field(ge=0, default=5.0)
    position_fraction: float = Field(gt=0, le=1.0, default=1.0)

    @model_validator(mode="after")
    def bars_single_symbol_sorted_and_deduplicated(self) -> "BacktestRunnerInput":
        symbols = {b.symbol for b in self.bars}
        if len(symbols) != 1:
            raise ValueError(f"bars must belong to exactly one symbol, got {sorted(symbols)}")
        timestamps = [b.timestamp for b in self.bars]
        if len(timestamps) != len(set(timestamps)):
            raise ValueError("bars must not contain duplicate timestamps")
        if timestamps != sorted(timestamps):
            raise ValueError("bars must be chronologically sorted")
        return self

    @model_validator(mode="after")
    def signals_single_symbol_sorted_and_deduplicated(self) -> "BacktestRunnerInput":
        if not self.signals:
            return self
        symbols = {s.symbol for s in self.signals}
        if len(symbols) != 1:
            raise ValueError(f"signals must belong to exactly one symbol, got {sorted(symbols)}")
        timestamps = [s.timestamp for s in self.signals]
        if len(timestamps) != len(set(timestamps)):
            raise ValueError("signals must not contain duplicate timestamps")
        if timestamps != sorted(timestamps):
            raise ValueError("signals must be chronologically sorted")
        return self

    @model_validator(mode="after")
    def signals_symbol_matches_bars_symbol(self) -> "BacktestRunnerInput":
        if not self.signals:
            return self
        bar_symbol = self.bars[0].symbol
        signal_symbol = self.signals[0].symbol
        if bar_symbol != signal_symbol:
            raise ValueError(
                f"signals symbol {signal_symbol!r} does not match bars symbol {bar_symbol!r}"
            )
        return self


class BacktestRunnerOutput(BaseModel):
    """Output-Contract fuer backtest_runner. Immer verifizierbar (echte
    Fill-/Rejection-/Equity-Historie, keine unbelegte Erfolgsbehauptung)."""

    symbol: str
    horizon_bars: int
    commission_bps: float
    slippage_bps: float
    position_fraction: float
    n_signals: int = Field(ge=0)
    n_trades: int = Field(ge=0)
    n_signals_skipped_overlap: int = Field(ge=0)
    n_rejected_orders: int = Field(ge=0)
    rejections: list[OrderRejection]
    initial_cash: float
    final_equity: float
    total_return: float
    max_drawdown: float = Field(ge=0)
    win_rate: float | None = Field(default=None, ge=0, le=1)
    mean_return_per_trade: float | None = None
    sharpe_ratio_per_trade: float | None = None
    equity_curve: list[EquitySnapshot]
    trades: list[Fill]
    start: datetime
    end: datetime
    generated_at: datetime

    @model_validator(mode="after")
    def trades_are_matched_buy_sell_pairs_consistent_with_n_trades(self) -> "BacktestRunnerOutput":
        if len(self.trades) != 2 * self.n_trades:
            raise ValueError(
                f"expected {2 * self.n_trades} fills (buy+sell per trade), got {len(self.trades)}"
            )
        n_buys = sum(1 for f in self.trades if f.side is Side.BUY)
        n_sells = sum(1 for f in self.trades if f.side is Side.SELL)
        if n_buys != self.n_trades or n_sells != self.n_trades:
            raise ValueError(
                f"expected {self.n_trades} buy and {self.n_trades} sell fills, "
                f"got {n_buys} buys and {n_sells} sells"
            )
        return self

    @model_validator(mode="after")
    def rejections_count_matches_n_rejected_orders(self) -> "BacktestRunnerOutput":
        if len(self.rejections) != self.n_rejected_orders:
            raise ValueError(
                f"expected {self.n_rejected_orders} rejections, got {len(self.rejections)}"
            )
        return self


def run(payload: BacktestRunnerInput) -> BacktestRunnerOutput:
    """Stateless Entry Point: validierter Input -> validierter Output.

    Jede simulierte Order laeuft durch `core.broker_sim.BrokerSim`
    (ADR-0002) gegen ein frisches `core.portfolio.Portfolio` -- es gibt
    keinen zweiten, vereinfachten Ausfuehrungspfad.
    """
    real_bars = [b for b in payload.bars if not b.is_gap]
    symbol = payload.bars[0].symbol
    timestamp_to_index = {bar.timestamp: i for i, bar in enumerate(real_bars)}

    _validate_signal_coverage(payload.signals, timestamp_to_index, len(real_bars), payload.horizon_bars)

    portfolio = Portfolio(initial_cash=payload.initial_cash)
    broker = BrokerSim(portfolio, BrokerConfig(commission_bps=payload.commission_bps, slippage_bps=payload.slippage_bps))
    signal_by_timestamp = {s.timestamp: s for s in payload.signals}

    rejections: list[OrderRejection] = []
    trade_returns: list[float] = []
    n_signals_skipped_overlap = 0
    in_position = False
    exit_index: int | None = None
    entry_fill: Fill | None = None

    for i, bar in enumerate(real_bars):
        if in_position and i == exit_index:
            order = Order(symbol=symbol, side=Side.SELL, quantity=portfolio.position_quantity(symbol), timestamp=bar.timestamp)
            result = broker.execute(order, market_price=bar.close)
            if isinstance(result, OrderRejection):
                rejections.append(result)
            else:
                assert entry_fill is not None
                invested = entry_fill.notional + entry_fill.commission
                proceeds = result.notional - result.commission
                trade_returns.append((proceeds - invested) / invested)
            in_position = False
            exit_index = None
            entry_fill = None

        signal = signal_by_timestamp.get(bar.timestamp)
        if signal is not None and signal.prediction == 1:
            if in_position:
                n_signals_skipped_overlap += 1
            else:
                quantity = _entry_quantity(
                    portfolio.cash, payload.position_fraction, bar.close, payload.commission_bps, payload.slippage_bps
                )
                order = Order(symbol=symbol, side=Side.BUY, quantity=quantity, timestamp=bar.timestamp)
                result = broker.execute(order, market_price=bar.close)
                if isinstance(result, OrderRejection):
                    rejections.append(result)
                else:
                    in_position = True
                    exit_index = i + payload.horizon_bars
                    entry_fill = result

    n_trades = len(trade_returns)
    final_equity = portfolio.equity()
    total_return = (final_equity - payload.initial_cash) / payload.initial_cash
    max_drawdown = _max_drawdown([payload.initial_cash] + [s.equity for s in portfolio.equity_curve])

    win_rate = float(np.mean([r > 0 for r in trade_returns])) if trade_returns else None
    mean_return_per_trade = float(np.mean(trade_returns)) if trade_returns else None
    sharpe_ratio_per_trade = float(np.mean(trade_returns) / np.std(trade_returns, ddof=1)) if len(trade_returns) >= 2 else None

    return BacktestRunnerOutput(
        symbol=symbol,
        horizon_bars=payload.horizon_bars,
        commission_bps=payload.commission_bps,
        slippage_bps=payload.slippage_bps,
        position_fraction=payload.position_fraction,
        n_signals=len(payload.signals),
        n_trades=n_trades,
        n_signals_skipped_overlap=n_signals_skipped_overlap,
        n_rejected_orders=len(rejections),
        rejections=rejections,
        initial_cash=payload.initial_cash,
        final_equity=final_equity,
        total_return=total_return,
        max_drawdown=max_drawdown,
        win_rate=win_rate,
        mean_return_per_trade=mean_return_per_trade,
        sharpe_ratio_per_trade=sharpe_ratio_per_trade,
        equity_curve=portfolio.equity_curve,
        trades=portfolio.fills,
        start=real_bars[0].timestamp,
        end=real_bars[-1].timestamp,
        generated_at=datetime.now(timezone.utc),
    )


def _validate_signal_coverage(
    signals: list[Signal], timestamp_to_index: dict[datetime, int], n_bars: int, horizon_bars: int
) -> None:
    """Wirft `BacktestRunnerError`, wenn ein Signal keinen passenden Bar
    hat oder ein Long-Signal keine volle Horizont-Abdeckung fuer den
    Exit hat -- laut statt still (siehe ADR-0007, Punkt 7)."""
    for signal in signals:
        index = timestamp_to_index.get(signal.timestamp)
        if index is None:
            raise BacktestRunnerError(
                f"signal at {signal.timestamp.isoformat()} has no matching bar in the supplied bars"
            )
        if signal.prediction == 1 and index + horizon_bars >= n_bars:
            raise BacktestRunnerError(
                f"signal at {signal.timestamp.isoformat()} predicts a long entry but bars only "
                f"cover {n_bars - index - 1} bars past it; need at least horizon_bars={horizon_bars} "
                "for a full exit -- supply more bars or drop this trailing signal"
            )


def _entry_quantity(cash: float, position_fraction: float, price: float, commission_bps: float, slippage_bps: float) -> float:
    """Kaufmenge, die Slippage UND Kommission bereits einpreist, damit
    die Order nicht wegen `insufficient_cash` abgelehnt wird (siehe
    ADR-0007, Punkt 4). `_QUANTITY_SAFETY_FACTOR` faengt Floating-Point-
    Rundung ab (< 1e-4 % Effekt)."""
    cost_multiplier = (1 + slippage_bps / _BPS) * (1 + commission_bps / _BPS)
    return (cash * position_fraction) / (price * cost_multiplier) * _QUANTITY_SAFETY_FACTOR


def _max_drawdown(equities: list[float]) -> float:
    """Peak-zu-Tal-Ruecksetzer ueber die Equity-Kurve (inkl. Startkapital
    als erstem Referenzpunkt), als positiver Bruchteil (0.15 == 15%)."""
    peak = equities[0]
    max_dd = 0.0
    for equity in equities:
        peak = max(peak, equity)
        if peak > 0:
            max_dd = max(max_dd, (peak - equity) / peak)
    return max_dd
