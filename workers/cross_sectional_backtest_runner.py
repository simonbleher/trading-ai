"""Worker: cross_sectional_backtest_runner.

Contract (siehe docs/agents/worker-contract.md, ADR-0010):
    Input-Schema: `CrossSectionalBacktestInput` -- Tages-Bars MEHRERER
        Symbole (`bars_by_symbol`, bereits auf einen gemeinsamen
        Handelskalender ausgerichtet, z. B. via
        `workers.cross_sectional_common.align_common_trading_dates`),
        eine gepoolte `Signal`-Liste (Output von
        workers.cross_sectional_model_training.oos_signals oder eine
        Baseline-Signal-Liste, siehe ADR-0010 Punkt 4), Rebalancing-
        Intervall in Handelstagen, Startkapital, Transaktionskosten,
        Positionsgroessen-Anteil (ADR-0008).
    Output-Schema: `CrossSectionalBacktestOutput` -- Endkapital,
        Gesamt-Return, Max Drawdown, Trefferquote, Sharpe Ratio pro
        Trade (nicht annualisiert), Anzahl Rebalancing-Zeitpunkte und
        tatsaechlich ausgewaehlter Symbole je Zeitpunkt, vollstaendiger
        Fill-/Equity-Log.
    Validierung: Bars je Symbol sind chronologisch sortiert/duplikatfrei
        und ueber alle Symbole IDENTISCH datiert (gleicher gemeinsamer
        Kalender -- Aufrufer-Verantwortung, analog ADR-0007); jede
        simulierte Order laeuft durch `core.broker_sim` (ADR-0002).

    Ausfuehrungsmodell (ADR-0010): EIN Portfolio fuer alle Symbole
    gleichzeitig (core.portfolio.Portfolio unterstuetzt das bereits seit
    Phase 1 -- ein dict[symbol, Position]). Alle `horizon_days`
    gemeinsame Handelstage: alle offenen Positionen schliessen, dann die
    Symbole mit `prediction == 1` an diesem Tag gleichgewichtet neu
    kaufen (ADR-0008) -- Budget pro Symbol wird VOR der ersten Kauforder
    dieses Rebalancing-Zeitpunkts fixiert, nicht sequentiell aus
    verbleibendem Cash neu berechnet.

    Long-only-Einschraenkung (ADR-0010, Punkt 5, bewusst akzeptiert):
    es gibt keinen Short-Pfad -- schwache Symbole werden gemieden, nie
    leerverkauft.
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


class CrossSectionalBacktestError(Exception):
    """Bar-/Signal-Abdeckung reicht nicht aus (fehlender Bar an einem
    Signal-Zeitstempel, oder die Symbolreihen sind nicht identisch
    datiert). Wird laut geworfen statt still zu degradieren (siehe
    ADR-0004/ADR-0007/ADR-0010: laute Fehler statt stiller Degradation)."""


class CrossSectionalBacktestInput(BaseModel):
    """Input-Contract fuer cross_sectional_backtest_runner (ADR-0010)."""

    bars_by_symbol: dict[str, list[MarketBar]] = Field(min_length=2)
    signals: list[Signal] = Field(default_factory=list)
    horizon_days: int = Field(gt=0, default=5)
    initial_cash: float = Field(gt=0, default=100_000.0)
    commission_bps: float = Field(ge=0, default=10.0)
    slippage_bps: float = Field(ge=0, default=5.0)
    position_fraction: float = Field(gt=0, le=1.0, default=1.0)

    @model_validator(mode="after")
    def bars_are_consistent_per_symbol(self) -> "CrossSectionalBacktestInput":
        for key, bars in self.bars_by_symbol.items():
            if not bars:
                raise ValueError(f"symbol {key!r} has no bars")
            symbols_in_bars = {b.symbol for b in bars}
            if symbols_in_bars != {key}:
                raise ValueError(
                    f"bars_by_symbol[{key!r}] must contain only symbol {key!r}, got {sorted(symbols_in_bars)}"
                )
            if any(b.is_gap for b in bars):
                raise ValueError(f"bars for {key!r} must not contain gap bars (align/filter before calling)")
            timestamps = [b.timestamp for b in bars]
            if len(timestamps) != len(set(timestamps)):
                raise ValueError(f"bars for {key!r} must not contain duplicate timestamps")
            if timestamps != sorted(timestamps):
                raise ValueError(f"bars for {key!r} must be chronologically sorted")
        return self

    @model_validator(mode="after")
    def bars_share_an_identical_calendar_across_symbols(self) -> "CrossSectionalBacktestInput":
        timestamp_sets = [
            frozenset(b.timestamp for b in bars) for bars in self.bars_by_symbol.values()
        ]
        if len(set(timestamp_sets)) > 1:
            raise ValueError(
                "all symbols must share an identical trading calendar -- "
                "align bars via workers.cross_sectional_common.align_common_trading_dates first"
            )
        return self


class CrossSectionalBacktestOutput(BaseModel):
    """Output-Contract fuer cross_sectional_backtest_runner. Immer
    verifizierbar (echte Fill-/Equity-Historie)."""

    symbols: list[str]
    horizon_days: int
    commission_bps: float
    slippage_bps: float
    position_fraction: float
    n_rebalances: int = Field(ge=0)
    n_selected_per_rebalance: list[int]
    n_trades: int = Field(ge=0)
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
    def rebalance_count_matches_selection_log(self) -> "CrossSectionalBacktestOutput":
        if len(self.n_selected_per_rebalance) != self.n_rebalances:
            raise ValueError(
                f"expected {self.n_rebalances} n_selected_per_rebalance entries, "
                f"got {len(self.n_selected_per_rebalance)}"
            )
        return self

    @model_validator(mode="after")
    def rejections_count_matches_n_rejected_orders(self) -> "CrossSectionalBacktestOutput":
        if len(self.rejections) != self.n_rejected_orders:
            raise ValueError(
                f"expected {self.n_rejected_orders} rejections, got {len(self.rejections)}"
            )
        return self


def run(payload: CrossSectionalBacktestInput) -> CrossSectionalBacktestOutput:
    """Stateless Entry Point: validierter Input -> validierter Output.

    Jede simulierte Order laeuft durch `core.broker_sim.BrokerSim` gegen
    EIN gemeinsames `core.portfolio.Portfolio` fuer alle Symbole.
    """
    symbols = sorted(payload.bars_by_symbol.keys())
    dates = [b.timestamp for b in payload.bars_by_symbol[symbols[0]]]
    timestamp_to_index = {ts: i for i, ts in enumerate(dates)}

    _validate_signal_coverage(payload.signals, timestamp_to_index)

    close_by_index: dict[str, list[float]] = {
        symbol: [b.close for b in payload.bars_by_symbol[symbol]] for symbol in symbols
    }
    signal_lookup: dict[tuple[datetime, str], int] = {
        (s.timestamp, s.symbol): s.prediction for s in payload.signals
    }

    portfolio = Portfolio(initial_cash=payload.initial_cash)
    broker = BrokerSim(
        portfolio, BrokerConfig(commission_bps=payload.commission_bps, slippage_bps=payload.slippage_bps)
    )

    rejections: list[OrderRejection] = []
    trade_returns: list[float] = []
    entry_fills: dict[str, Fill] = {}
    n_selected_per_rebalance: list[int] = []
    n_rebalances = 0

    next_rebalance_index = 0
    for i, ts in enumerate(dates):
        if i != next_rebalance_index:
            continue
        n_rebalances += 1

        # 1. close all open positions at this rebalance's prices
        for symbol in list(entry_fills.keys()):
            quantity = portfolio.position_quantity(symbol)
            if quantity <= 0:
                del entry_fills[symbol]
                continue
            order = Order(symbol=symbol, side=Side.SELL, quantity=quantity, timestamp=ts)
            result = broker.execute(order, market_price=close_by_index[symbol][i])
            if isinstance(result, OrderRejection):
                rejections.append(result)
            else:
                entry_fill = entry_fills[symbol]
                invested = entry_fill.notional + entry_fill.commission
                proceeds = result.notional - result.commission
                trade_returns.append((proceeds - invested) / invested)
            del entry_fills[symbol]

        # 2. determine today's selection and buy equal-weight (ADR-0008)
        selected = [
            symbol for symbol in symbols if signal_lookup.get((ts, symbol)) == 1
        ]
        n_selected_per_rebalance.append(len(selected))

        if selected:
            budget_per_symbol = portfolio.cash * payload.position_fraction / len(selected)
            for symbol in selected:
                price = close_by_index[symbol][i]
                quantity = _entry_quantity(
                    budget_per_symbol, price, payload.commission_bps, payload.slippage_bps
                )
                order = Order(symbol=symbol, side=Side.BUY, quantity=quantity, timestamp=ts)
                result = broker.execute(order, market_price=price)
                if isinstance(result, OrderRejection):
                    rejections.append(result)
                else:
                    entry_fills[symbol] = result

        next_rebalance_index = i + payload.horizon_days

    n_trades = len(trade_returns)
    final_equity = portfolio.equity()
    total_return = (final_equity - payload.initial_cash) / payload.initial_cash
    max_drawdown = _max_drawdown([payload.initial_cash] + [s.equity for s in portfolio.equity_curve])

    win_rate = float(np.mean([r > 0 for r in trade_returns])) if trade_returns else None
    mean_return_per_trade = float(np.mean(trade_returns)) if trade_returns else None
    sharpe_ratio_per_trade = (
        float(np.mean(trade_returns) / np.std(trade_returns, ddof=1)) if len(trade_returns) >= 2 else None
    )

    return CrossSectionalBacktestOutput(
        symbols=symbols,
        horizon_days=payload.horizon_days,
        commission_bps=payload.commission_bps,
        slippage_bps=payload.slippage_bps,
        position_fraction=payload.position_fraction,
        n_rebalances=n_rebalances,
        n_selected_per_rebalance=n_selected_per_rebalance,
        n_trades=n_trades,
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
        start=dates[0],
        end=dates[-1],
        generated_at=datetime.now(timezone.utc),
    )


def _validate_signal_coverage(signals: list[Signal], timestamp_to_index: dict[datetime, int]) -> None:
    """Wirft `CrossSectionalBacktestError`, wenn ein Signal keinen
    passenden gemeinsamen Handelstag hat -- laut statt still (siehe
    ADR-0007/ADR-0010)."""
    for signal in signals:
        if signal.timestamp not in timestamp_to_index:
            raise CrossSectionalBacktestError(
                f"signal for {signal.symbol} at {signal.timestamp.isoformat()} has no matching "
                "common trading day in the supplied bars"
            )


def _entry_quantity(budget: float, price: float, commission_bps: float, slippage_bps: float) -> float:
    """Kaufmenge fuer ein fest zugewiesenes Budget (ADR-0008), die
    Slippage UND Kommission bereits einpreist (analog ADR-0007
    `_entry_quantity`, hier pro Symbol mit fixem Budget statt Anteil am
    Gesamt-Cash)."""
    cost_multiplier = (1 + slippage_bps / _BPS) * (1 + commission_bps / _BPS)
    return budget / (price * cost_multiplier) * _QUANTITY_SAFETY_FACTOR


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
