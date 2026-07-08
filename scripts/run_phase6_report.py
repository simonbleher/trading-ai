"""Standalone script: Phase 6 honest cross-sectional out-of-sample report.

NOT a test. NOT imported anywhere in tests/. Never runs in CI.

Reuses the already-fetched real 1h bars from Phase 5
(data/raw/*_1h_bars.json, 8 symbols, ~2 years, see
scripts/fetch_live_data.py) and runs the full Phase 6 worker chain:

    data (already fetched) -> cross_sectional_features
    -> cross_sectional_model_training (xgboost + lightgbm)
    -> cross_sectional_backtest_runner (real core.broker_sim)

against three signal sets over the SAME out-of-sample window:

    1. momentum   -- the model's cross-sectional top-N ranking
    2. basket     -- equal-weight buy-and-hold of all 8 symbols (baseline)
    3. random     -- random top-N ranking, same rebalance cadence (baseline)

and writes an honest, numbers-first Markdown report to
docs/reports/phase-6-cross-sectional-backtest.md plus a raw JSON dump
to docs/reports/phase-6-cross-sectional-results.json.

Central question (see CLAUDE.md Phase 6 mandate): does cross-sectional
momentum ranking beat holding the equal-weight basket, out-of-sample,
after costs, on real data -- and "no" is a full, honest phase result,
not a failure.

Run manually:

    python scripts/run_phase6_report.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from core.models.domain import MarketBar, Signal
from workers.cross_sectional_backtest_runner import (
    CrossSectionalBacktestError,
    CrossSectionalBacktestInput,
)
from workers.cross_sectional_backtest_runner import run as run_backtest
from workers.cross_sectional_common import align_common_trading_dates
from workers.cross_sectional_features import CrossSectionalFeatureEngineeringInput, _resample_to_daily
from workers.cross_sectional_features import run as run_features
from workers.cross_sectional_model_training import CrossSectionalModelTrainingInput
from workers.cross_sectional_model_training import run as run_training

DATA_DIR = Path("data/raw")
MODELS_DIR = Path("models/phase6")
REPORT_DIR = Path("docs/reports")

SYMBOLS = ["AAPL", "MSFT", "SPY", "QQQ", "NVDA", "AMZN", "GLD", "TLT"]
HORIZON_DAYS = 5
TOP_N = 3
N_SPLITS = 5
COST_BPS_ROUND_TRIP = 30.0
RANDOM_SEED = 42
MODEL_TYPES = ["xgboost", "lightgbm"]
INITIAL_CASH = 100_000.0
COMMISSION_BPS = 10.0
SLIPPAGE_BPS = 5.0


def load_bars(symbol: str) -> list[MarketBar]:
    path = DATA_DIR / f"{symbol}_1h_bars.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [MarketBar(**row) for row in raw]


def basket_signals(symbols: list[str], first_date: datetime) -> list[Signal]:
    """Buy-and-hold-the-whole-basket baseline signal set (ADR-0010,
    Punkt 4): all symbols marked prediction=1 at exactly one date,
    combined with an oversized horizon_days in the backtest call so it
    never rebalances again."""
    return [Signal(symbol=symbol, timestamp=first_date, prediction=1) for symbol in symbols]


def random_ranking_signals(
    symbols: list[str], dates: list[datetime], top_n: int, seed: int = RANDOM_SEED
) -> list[Signal]:
    """Random top-N-of-basket ranking, same rebalance cadence as the
    momentum strategy (ADR-0010, Punkt 4): every date gets a fresh
    random top-N draw; the backtest engine only acts on it at actual
    rebalance dates, exactly like the model's dense oos_signals."""
    rng = np.random.default_rng(seed)
    signals: list[Signal] = []
    for date in dates:
        chosen = set(rng.choice(symbols, size=top_n, replace=False))
        for symbol in symbols:
            signals.append(Signal(symbol=symbol, timestamp=date, prediction=1 if symbol in chosen else 0))
    return signals


def run_real_backtest(
    bars_by_symbol: dict[str, list[MarketBar]], signals: list[Signal], horizon_days: int
) -> dict[str, Any]:
    try:
        output = run_backtest(
            CrossSectionalBacktestInput(
                bars_by_symbol=bars_by_symbol,
                signals=signals,
                horizon_days=horizon_days,
                initial_cash=INITIAL_CASH,
                commission_bps=COMMISSION_BPS,
                slippage_bps=SLIPPAGE_BPS,
                position_fraction=1.0,
            )
        )
        return output.model_dump(mode="json")
    except CrossSectionalBacktestError as exc:
        return {"error": str(exc)}


def main() -> None:
    print("Loading and aligning real 1h bars for all 8 symbols...")
    raw_bars_by_symbol = {symbol: load_bars(symbol) for symbol in SYMBOLS}
    daily_by_symbol = {symbol: _resample_to_daily(bars) for symbol, bars in raw_bars_by_symbol.items()}
    aligned_daily, dropped = align_common_trading_dates(daily_by_symbol)
    print(f"Common trading days across all 8 symbols: {len(aligned_daily[SYMBOLS[0]])}")
    print(f"Dropped (non-common) days per symbol: {dropped}")

    print("Running cross_sectional_features...")
    feature_output = run_features(
        CrossSectionalFeatureEngineeringInput(
            bars_by_symbol=raw_bars_by_symbol, horizon_days=HORIZON_DAYS, top_n=TOP_N
        )
    )
    print(f"Feature rows: {len(feature_output.rows)} (common days: {feature_output.common_trading_days})")

    result: dict[str, Any] = {
        "symbols": SYMBOLS,
        "horizon_days": HORIZON_DAYS,
        "top_n": TOP_N,
        "n_splits": N_SPLITS,
        "cost_bps_round_trip": COST_BPS_ROUND_TRIP,
        "common_trading_days": feature_output.common_trading_days,
        "dropped_noncommon_dates": dropped,
        "n_feature_rows": len(feature_output.rows),
        "models": {},
    }

    baseline_backtests: dict[str, Any] | None = None

    for model_type in MODEL_TYPES:
        print(f"Training {model_type}...")
        training_output = run_training(
            CrossSectionalModelTrainingInput(
                rows=feature_output.rows,
                model_type=model_type,
                n_splits=N_SPLITS,
                random_seed=RANDOM_SEED,
                cost_bps_round_trip=COST_BPS_ROUND_TRIP,
            ),
            models_dir=MODELS_DIR,
        )

        oos_timestamps = sorted({s.timestamp for s in training_output.oos_signals})
        oos_bars_by_symbol = {
            symbol: [b for b in bars if b.timestamp >= oos_timestamps[0]]
            for symbol, bars in aligned_daily.items()
        }

        if baseline_backtests is None:
            print("Running baseline backtests (basket buy-and-hold, random ranking)...")
            baseline_backtests = {
                "basket_buy_and_hold": run_real_backtest(
                    oos_bars_by_symbol,
                    basket_signals(SYMBOLS, oos_timestamps[0]),
                    horizon_days=len(oos_timestamps) * 10,
                ),
                "random_ranking": run_real_backtest(
                    oos_bars_by_symbol,
                    random_ranking_signals(SYMBOLS, oos_timestamps, TOP_N),
                    horizon_days=HORIZON_DAYS,
                ),
            }

        print(f"Running momentum backtest ({model_type})...")
        momentum_backtest = run_real_backtest(
            oos_bars_by_symbol, training_output.oos_signals, horizon_days=HORIZON_DAYS
        )

        result["models"][model_type] = {
            "n_splits": training_output.n_splits,
            "excluded_unlabeled_rows": training_output.excluded_unlabeled_rows,
            "in_sample_aggregate": training_output.in_sample_aggregate.model_dump(mode="json"),
            "oos_aggregate": training_output.oos_aggregate.model_dump(mode="json"),
            "baseline_random_oos_classifier": training_output.baseline_random_oos.model_dump(mode="json"),
            "overfitting_gap_accuracy": training_output.overfitting_gap_accuracy,
            "overfitting_gap_return": training_output.overfitting_gap_return,
            "beats_random_baseline_classifier": training_output.beats_random_baseline,
            "n_oos_signals": len(training_output.oos_signals),
            "oos_start": oos_timestamps[0].isoformat(),
            "oos_end": oos_timestamps[-1].isoformat(),
            "momentum_backtest": momentum_backtest,
        }

    result["baseline_backtests"] = baseline_backtests

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    results_path = REPORT_DIR / "phase-6-cross-sectional-results.json"
    results_path.write_text(
        json.dumps({"generated_at": datetime.now(timezone.utc).isoformat(), "results": result}, indent=2),
        encoding="utf-8",
    )
    print(f"\nRaw results written to {results_path.resolve()}")


if __name__ == "__main__":
    main()
