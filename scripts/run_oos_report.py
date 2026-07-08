"""Standalone script: Phase 5 honest out-of-sample report.

NOT a test. NOT imported anywhere in tests/. Never runs in CI.

For every symbol fetched by scripts/fetch_live_data.py (data/raw/*.json),
runs the full worker chain on REAL market data:

    data (already fetched) -> feature_engineering -> model_training
    (xgboost + lightgbm) -> backtest_runner (real core.broker_sim)

and writes an honest, numbers-first Markdown report to
docs/reports/phase-5-oos-backtest.md plus a raw JSON dump (for
reproducibility / re-analysis) to docs/reports/phase-5-oos-results.json.

Central question (see CLAUDE.md Phase 5 mandate): does the model beat
both baselines (always-long, random) out-of-sample, after costs, on
real data -- and is the answer allowed to be "no" without being treated
as a failure of this phase. This script does not decide the answer; it
only computes and reports it.

Run manually:

    python scripts/run_oos_report.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from core.models.domain import MarketBar, Signal
from workers.backtest_runner import BacktestRunnerError, BacktestRunnerInput
from workers.backtest_runner import run as run_backtest
from workers.feature_engineering import FeatureEngineeringInput
from workers.feature_engineering import run as run_features
from workers.model_training import ModelTrainingInput
from workers.model_training import run as run_training

DATA_DIR = Path("data/raw")
MODELS_DIR = Path("models/phase5")
REPORT_DIR = Path("docs/reports")

HORIZON_BARS = 6
NEUTRAL_ZONE_BPS = 30.0
N_SPLITS = 5
COST_BPS_ROUND_TRIP = 30.0
RANDOM_SEED = 42
MODEL_TYPES = ["xgboost", "lightgbm"]
INITIAL_CASH = 100_000.0


def load_bars(symbol: str) -> list[MarketBar]:
    path = DATA_DIR / f"{symbol}_1h_bars.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [MarketBar(**row) for row in raw]


def always_long_signals(symbol: str, timestamps: list[datetime]) -> list[Signal]:
    return [Signal(symbol=symbol, timestamp=ts, prediction=1) for ts in timestamps]


def random_signals(symbol: str, timestamps: list[datetime], seed: int = RANDOM_SEED) -> list[Signal]:
    rng = np.random.default_rng(seed)
    preds = (rng.random(len(timestamps)) < 0.5).astype(int)
    return [Signal(symbol=symbol, timestamp=ts, prediction=int(p)) for ts, p in zip(timestamps, preds)]


def run_real_backtest(symbol: str, bars: list[MarketBar], signals: list[Signal]) -> dict[str, Any] | None:
    """Runs backtest_runner; returns None (with a note) if signal coverage
    is insufficient for the trailing end of the series -- this happens
    when a baseline fires on the very last OOS-tested bars, which have no
    room left for a full horizon_bars exit within the fetched window."""
    try:
        output = run_backtest(
            BacktestRunnerInput(
                bars=bars,
                signals=signals,
                horizon_bars=HORIZON_BARS,
                initial_cash=INITIAL_CASH,
                commission_bps=10.0,
                slippage_bps=5.0,
                position_fraction=1.0,
            )
        )
        return output.model_dump(mode="json")
    except BacktestRunnerError as exc:
        return {"error": str(exc)}


def run_symbol(symbol: str) -> dict[str, Any]:
    bars = load_bars(symbol)
    feature_output = run_features(
        FeatureEngineeringInput(bars=bars, horizon_bars=HORIZON_BARS, neutral_zone_bps=NEUTRAL_ZONE_BPS)
    )

    result: dict[str, Any] = {
        "symbol": symbol,
        "n_bars_total": len(bars),
        "n_feature_rows": len(feature_output.rows),
        "gap_bars_skipped": feature_output.gap_bars_skipped,
        "warmup_bars_skipped": feature_output.warmup_bars_skipped,
        "models": {},
    }

    oos_timestamps: list[datetime] | None = None
    baseline_backtests: dict[str, Any] = {}

    for model_type in MODEL_TYPES:
        training_output = run_training(
            ModelTrainingInput(
                rows=feature_output.rows,
                model_type=model_type,
                n_splits=N_SPLITS,
                random_seed=RANDOM_SEED,
                cost_bps_round_trip=COST_BPS_ROUND_TRIP,
            ),
            models_dir=MODELS_DIR,
        )

        this_oos_timestamps = [s.timestamp for s in training_output.oos_signals]
        if oos_timestamps is None:
            oos_timestamps = this_oos_timestamps
            baseline_backtests["always_long"] = run_real_backtest(
                symbol, bars, always_long_signals(symbol, oos_timestamps)
            )
            baseline_backtests["random"] = run_real_backtest(
                symbol, bars, random_signals(symbol, oos_timestamps)
            )

        model_backtest = run_real_backtest(symbol, bars, training_output.oos_signals)

        result["models"][model_type] = {
            "n_splits": training_output.n_splits,
            "excluded_unlabeled_rows": training_output.excluded_unlabeled_rows,
            "in_sample_aggregate": training_output.in_sample_aggregate.model_dump(mode="json"),
            "oos_aggregate": training_output.oos_aggregate.model_dump(mode="json"),
            "baseline_always_long_oos": training_output.baseline_always_long_oos.model_dump(mode="json"),
            "baseline_random_oos": training_output.baseline_random_oos.model_dump(mode="json"),
            "overfitting_gap_accuracy": training_output.overfitting_gap_accuracy,
            "overfitting_gap_return": training_output.overfitting_gap_return,
            "beats_always_long_baseline": training_output.beats_always_long_baseline,
            "beats_random_baseline": training_output.beats_random_baseline,
            "n_oos_signals": len(training_output.oos_signals),
            "real_backtest": model_backtest,
        }

    result["real_backtest_baselines"] = baseline_backtests
    return result


def main() -> None:
    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    symbols = [s for s, entry in manifest.items() if entry.get("status") == "ok"]

    all_results: dict[str, Any] = {}
    for symbol in symbols:
        print(f"Running full pipeline for {symbol}...")
        try:
            all_results[symbol] = run_symbol(symbol)
        except Exception as exc:  # noqa: BLE001 - one bad symbol must not kill the run
            print(f"{symbol}: FAILED: {exc}")
            all_results[symbol] = {"symbol": symbol, "error": str(exc)}

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    results_path = REPORT_DIR / "phase-5-oos-results.json"
    results_path.write_text(
        json.dumps({"generated_at": datetime.now(timezone.utc).isoformat(), "results": all_results}, indent=2),
        encoding="utf-8",
    )
    print(f"\nRaw results written to {results_path.resolve()}")


if __name__ == "__main__":
    main()
