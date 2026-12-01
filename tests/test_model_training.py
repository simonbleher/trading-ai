"""Tests fuer workers.model_training.

Fokus (siehe ADR-0006): walk-forward-only Bewertung (kein Shuffling,
kein Zukunfts-Leck), Transaktionskosten IMMER in jeder Metrik
(ADR-0003), Long-only-Baselines ("Baseline zuerst" -- Projektvorgabe),
Determinismus, Overfitting-Transparenz (In-sample vs. OOS nebeneinander),
Output-Schema-Konsistenz.

Laeuft komplett offline mit synthetisch generierten FeatureRows (kein
Netzwerk-Call, deterministisch reproduzierbar, siehe CLAUDE.md). Modelle
werden immer in ein injiziertes `tmp_path`-Verzeichnis geschrieben, nie
in das echte `models/`-Verzeichnis des Repos.
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import math
import numpy as np
import pytest
from pydantic import ValidationError

from core.models.domain import FeatureRow
from workers.model_training import (
    FoldMetrics,
    ModelTrainingInput,
    ModelTrainingOutput,
    StrategyMetrics,
    _strategy_metrics,
    run,
)

T0 = datetime(2026, 1, 5, 9, 0, tzinfo=timezone.utc)
COST_BPS = 30.0


def make_row(i: int, *, symbol="AAPL", label=None, forward_return=None, features=None) -> FeatureRow:
    return FeatureRow(
        symbol=symbol,
        timestamp=T0 + timedelta(hours=i),
        features=features if features is not None else {"signal": 0.0, "noise": 0.0},
        label=label,
        forward_return=forward_return,
    )


def make_learnable_rows(n: int, symbol: str = "AAPL") -> list[FeatureRow]:
    """Deterministisch perfekt lernbares Muster: `signal` alterniert,
    Label folgt `signal` exakt, Forward-Return liegt klar ueber der
    30-bps-Kostenschwelle. Beweist, dass Fit/Predict/Walk-Forward/
    Kosten-Buchhaltung der Pipeline mechanisch korrekt sind -- kein
    Anspruch auf reale Marktvorhersagbarkeit."""
    rows = []
    for i in range(n):
        signal = 1.0 if i % 2 == 0 else -1.0
        noise = math.sin(i / 3.0) * 0.01
        label = 1 if signal > 0 else 0
        forward_return = 0.02 * signal
        rows.append(
            make_row(
                i,
                symbol=symbol,
                label=label,
                forward_return=forward_return,
                features={"signal": signal, "noise": noise},
            )
        )
    return rows


def make_input(rows: list[FeatureRow], **overrides) -> ModelTrainingInput:
    defaults: dict = dict(rows=rows, model_type="xgboost", n_splits=4, cost_bps_round_trip=COST_BPS)
    defaults.update(overrides)
    return ModelTrainingInput(**defaults)


# --- ModelTrainingInput validation ---


def test_input_requires_exactly_one_symbol():
    rows = make_learnable_rows(40) + [make_row(40, symbol="MSFT", label=1, forward_return=0.02)]
    with pytest.raises(ValidationError, match="exactly one symbol"):
        make_input(rows)


def test_input_rejects_duplicate_timestamps():
    rows = make_learnable_rows(40)
    rows[1] = make_row(0, label=rows[1].label, forward_return=rows[1].forward_return, features=rows[1].features)
    with pytest.raises(ValidationError, match="duplicate timestamps"):
        make_input(rows)


def test_input_rejects_unsorted_rows():
    rows = make_learnable_rows(40)
    rows[0], rows[1] = rows[1], rows[0]
    with pytest.raises(ValidationError, match="chronologically sorted"):
        make_input(rows)


def test_input_rejects_inconsistent_feature_keys():
    rows = make_learnable_rows(40)
    rows[5] = make_row(5, label=rows[5].label, forward_return=rows[5].forward_return, features={"only_one": 1.0})
    with pytest.raises(ValidationError, match="same feature keys"):
        make_input(rows)


def test_input_rejects_too_few_labeled_rows_for_requested_splits():
    rows = make_learnable_rows(6)
    with pytest.raises(ValidationError, match="labeled rows"):
        make_input(rows, n_splits=5)


# --- run() core walk-forward behaviour ---


@pytest.mark.parametrize("model_type", ["xgboost", "lightgbm"])
def test_run_produces_one_fold_metrics_per_split(tmp_path, model_type):
    rows = make_learnable_rows(120)
    output = run(make_input(rows, model_type=model_type, n_splits=4), models_dir=tmp_path)
    assert isinstance(output, ModelTrainingOutput)
    assert len(output.folds) == 4


def test_folds_are_expanding_and_chronologically_forward_only(tmp_path):
    rows = make_learnable_rows(120)
    output = run(make_input(rows, n_splits=4), models_dir=tmp_path)

    for fold in output.folds:
        assert fold.train_start < fold.train_end < fold.test_start <= fold.test_end

    for earlier, later in zip(output.folds, output.folds[1:]):
        # expanding window (never sliding): the training window always
        # starts at the same point and only grows
        assert later.train_start == earlier.train_start
        assert later.n_train > earlier.n_train
        # walk-forward, never shuffled: later folds test strictly later data
        assert later.test_start > earlier.test_start


def test_run_is_deterministic_for_identical_input(tmp_path):
    rows = make_learnable_rows(120)
    out1 = run(make_input(rows), models_dir=tmp_path / "a")
    out2 = run(make_input(rows), models_dir=tmp_path / "b")

    assert out1.oos_aggregate == out2.oos_aggregate
    assert out1.feature_importances == out2.feature_importances


def test_model_saved_to_injected_models_dir(tmp_path):
    rows = make_learnable_rows(120)
    output = run(make_input(rows), models_dir=tmp_path)
    saved_path = Path(output.model_path)
    assert saved_path.exists()
    assert saved_path.parent == tmp_path


# --- learnable-signal sanity: the pipeline must be able to beat baselines ---


def test_model_beats_both_baselines_on_a_perfectly_learnable_signal(tmp_path):
    rows = make_learnable_rows(200)
    output = run(make_input(rows, n_splits=5), models_dir=tmp_path)

    assert output.beats_always_long_baseline is True
    assert output.beats_random_baseline is True
    assert output.oos_aggregate.accuracy > 0.9
    assert output.oos_aggregate.cumulative_net_return > 0


def test_baseline_always_long_takes_every_row_as_a_trade(tmp_path):
    rows = make_learnable_rows(120)
    output = run(make_input(rows, n_splits=4), models_dir=tmp_path)

    total_oos_rows = sum(f.n_test for f in output.folds)
    assert output.baseline_always_long_oos.n_trades == total_oos_rows


# --- cost accounting (ADR-0003/0006: costs in every metric) ---


def test_higher_cost_strictly_reduces_cumulative_net_return(tmp_path):
    rows = make_learnable_rows(200)
    cheap = run(make_input(rows, n_splits=5, cost_bps_round_trip=5.0), models_dir=tmp_path / "cheap")
    expensive = run(make_input(rows, n_splits=5, cost_bps_round_trip=100.0), models_dir=tmp_path / "expensive")

    assert cheap.oos_aggregate.n_trades == expensive.oos_aggregate.n_trades
    assert expensive.oos_aggregate.cumulative_net_return < cheap.oos_aggregate.cumulative_net_return
    assert expensive.oos_aggregate.mean_net_return_per_trade == pytest.approx(
        cheap.oos_aggregate.mean_net_return_per_trade - (0.0100 - 0.0005), abs=1e-9
    )


def test_strategy_metrics_net_return_equals_raw_return_minus_cost_frac():
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 1, 0, 1])
    forward_returns = np.array([0.02, 0.02, -0.02, -0.02])

    metrics = _strategy_metrics(y_true, y_pred, forward_returns, cost_frac=0.003)

    assert metrics.n_trades == 3
    assert metrics.mean_net_return_per_trade == pytest.approx((0.02 - 0.003 + 0.02 - 0.003 + -0.02 - 0.003) / 3)
    assert metrics.cumulative_net_return == pytest.approx(0.02 - 0.003 + 0.02 - 0.003 + -0.02 - 0.003)


# --- StrategyMetrics n_trades == 0 edge case ---


def test_zero_trades_yields_none_hit_rate_and_mean_return_not_zero():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 0, 0])
    forward_returns = np.array([0.01, -0.01, 0.02, -0.02])

    metrics = _strategy_metrics(y_true, y_pred, forward_returns, cost_frac=0.003)
    assert metrics.n_trades == 0
    assert metrics.hit_rate is None
    assert metrics.mean_net_return_per_trade is None
    assert metrics.cumulative_net_return == 0.0


# --- overfitting transparency ---


def test_in_sample_and_out_of_sample_are_both_reported_per_fold(tmp_path):
    rows = make_learnable_rows(120)
    output = run(make_input(rows, n_splits=4), models_dir=tmp_path)
    for fold in output.folds:
        assert isinstance(fold.in_sample, StrategyMetrics)
        assert isinstance(fold.out_of_sample, StrategyMetrics)
    assert output.overfitting_gap_accuracy == pytest.approx(
        output.in_sample_aggregate.accuracy - output.oos_aggregate.accuracy
    )
    assert output.in_sample_aggregate == output.folds[-1].in_sample


# --- output schema consistency ---


def test_output_rejects_fold_count_mismatch_on_direct_construction():
    metrics = StrategyMetrics(accuracy=1, precision=1, recall=1, f1=1, n_trades=0)
    fold = FoldMetrics(
        fold=0,
        train_start=T0,
        train_end=T0 + timedelta(hours=1),
        test_start=T0 + timedelta(hours=2),
        test_end=T0 + timedelta(hours=3),
        n_train=10,
        n_test=5,
        in_sample=metrics,
        out_of_sample=metrics,
    )
    with pytest.raises(ValidationError):
        ModelTrainingOutput(
            symbol="AAPL",
            model_type="xgboost",
            n_splits=2,
            cost_bps_round_trip=30.0,
            excluded_unlabeled_rows=0,
            folds=[fold],  # only 1, but n_splits=2
            baseline_always_long_oos=metrics,
            baseline_random_oos=metrics,
            in_sample_aggregate=metrics,
            oos_aggregate=metrics,
            overfitting_gap_accuracy=0.0,
            overfitting_gap_return=0.0,
            beats_always_long_baseline=True,
            beats_random_baseline=True,
            feature_importances={},
            oos_signals=[],
            model_path="models/x.joblib",
            trained_at=T0,
        )


def test_excluded_unlabeled_rows_are_counted_not_silently_dropped(tmp_path):
    rows = make_learnable_rows(120)
    tail = [make_row(120 + i, label=None, forward_return=None) for i in range(5)]
    output = run(make_input(rows + tail, n_splits=4), models_dir=tmp_path)
    assert output.excluded_unlabeled_rows == 5


# --- oos_signals (ADR-0007: feeds workers.backtest_runner) ---


def test_oos_signals_count_matches_sum_of_fold_test_sizes(tmp_path):
    rows = make_learnable_rows(120)
    output = run(make_input(rows, n_splits=4), models_dir=tmp_path)
    assert len(output.oos_signals) == sum(f.n_test for f in output.folds)


def test_oos_signals_are_chronological_and_reference_the_correct_symbol(tmp_path):
    rows = make_learnable_rows(120, symbol="MSFT")
    output = run(make_input(rows, n_splits=4), models_dir=tmp_path)

    timestamps = [s.timestamp for s in output.oos_signals]
    assert timestamps == sorted(timestamps)
    assert all(s.symbol == "MSFT" for s in output.oos_signals)
    assert all(s.prediction in (0, 1) for s in output.oos_signals)


def test_output_rejects_oos_signals_count_mismatch_on_direct_construction():
    metrics = StrategyMetrics(accuracy=1, precision=1, recall=1, f1=1, n_trades=0)
    fold = FoldMetrics(
        fold=0,
        train_start=T0,
        train_end=T0 + timedelta(hours=1),
        test_start=T0 + timedelta(hours=2),
        test_end=T0 + timedelta(hours=3),
        n_train=10,
        n_test=5,
        in_sample=metrics,
        out_of_sample=metrics,
    )
    with pytest.raises(ValidationError):
        ModelTrainingOutput(
            symbol="AAPL",
            model_type="xgboost",
            n_splits=1,
            cost_bps_round_trip=30.0,
            excluded_unlabeled_rows=0,
            folds=[fold],
            baseline_always_long_oos=metrics,
            baseline_random_oos=metrics,
            in_sample_aggregate=metrics,
            oos_aggregate=metrics,
            overfitting_gap_accuracy=0.0,
            overfitting_gap_return=0.0,
            beats_always_long_baseline=True,
            beats_random_baseline=True,
            feature_importances={},
            oos_signals=[],  # fold.n_test == 5, but 0 signals given
            model_path="models/x.joblib",
            trained_at=T0,
        )
