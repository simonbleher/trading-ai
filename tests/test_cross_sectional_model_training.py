"""Tests fuer workers.cross_sectional_model_training.

Fokus (siehe ADR-0009, Modul-Docstring): datums-gruppierte Walk-Forward-
Splits (kein Split innerhalb eines Handelstages), gepoolter Klassifikator
ueber mehrere Symbole, Zufalls-Baseline mit an die tatsaechliche
Top-N-Basisrate angepasstem `p` (nicht fest 0.5), keine "Immer-Long"-
Baseline, Kosten immer in jeder Metrik, Determinismus,
Overfitting-Transparenz.

Laeuft komplett offline mit synthetisch generierten FeatureRows.
"""

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from core.models.domain import FeatureRow
from workers.cross_sectional_model_training import (
    CrossSectionalModelTrainingInput,
    CrossSectionalModelTrainingOutput,
    run,
)

T0 = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)
COST_BPS = 30.0
SYMBOLS = ["AAA", "BBB", "CCC", "DDD"]


def make_row(symbol: str, i: int, *, label=None, forward_return=None, features=None) -> FeatureRow:
    return FeatureRow(
        symbol=symbol,
        timestamp=T0 + timedelta(days=i),
        features=features if features is not None else {"signal": 0.0, "noise": 0.0},
        label=label,
        forward_return=forward_return,
    )


def make_learnable_rows(n_dates: int, symbols: list[str] = SYMBOLS, top_n: int = 1) -> list[FeatureRow]:
    """Deterministisch perfekt lernbares Cross-Sektional-Muster: jedes
    Symbol bekommt einen deterministischen, day-abhaengigen
    Forward-Return; `signal`-Feature == Forward-Return selbst (bewusst
    "leaky" wie in tests/test_model_training.py -- beweist mechanische
    Korrektheit von Fit/Predict/Datums-Splits/Kosten-Buchhaltung, kein
    Anspruch auf reale Vorhersagbarkeit). Label = Rang <= top_n unter
    den Symbolen an diesem Tag."""
    rows: list[FeatureRow] = []
    for i in range(n_dates):
        forward_returns = {
            symbol: math.sin(i / 3.0 + k * 1.7) * 0.05 for k, symbol in enumerate(symbols)
        }
        ranked = sorted(symbols, key=lambda s: forward_returns[s], reverse=True)
        top_set = set(ranked[:top_n])
        for symbol in symbols:
            fr = forward_returns[symbol]
            label = 1 if symbol in top_set else 0
            rows.append(
                make_row(
                    symbol,
                    i,
                    label=label,
                    forward_return=fr,
                    features={"signal": fr, "noise": math.cos(i / 4.0)},
                )
            )
    return rows


def make_input(rows: list[FeatureRow], **overrides) -> CrossSectionalModelTrainingInput:
    defaults: dict = dict(rows=rows, model_type="xgboost", n_splits=4, cost_bps_round_trip=COST_BPS)
    defaults.update(overrides)
    return CrossSectionalModelTrainingInput(**defaults)


# --- CrossSectionalModelTrainingInput validation ---


def test_input_requires_at_least_two_symbols():
    rows = [make_row("AAA", i, label=i % 2, forward_return=0.01) for i in range(20)]
    with pytest.raises(ValidationError, match="at least 2 symbols"):
        make_input(rows)


def test_input_rejects_unsorted_rows():
    rows = make_learnable_rows(30)
    rows[0], rows[-1] = rows[-1], rows[0]
    with pytest.raises(ValidationError, match="sorted"):
        make_input(rows)


def test_input_allows_same_timestamp_across_different_symbols():
    rows = make_learnable_rows(30)
    # sanity: many rows legitimately share a timestamp (same day, diff symbol)
    timestamps = [r.timestamp for r in rows]
    assert len(set(timestamps)) < len(timestamps)
    make_input(rows)  # must not raise


def test_input_rejects_inconsistent_feature_keys():
    rows = make_learnable_rows(30)
    rows[5] = make_row("AAA", 1, label=rows[5].label, forward_return=rows[5].forward_return, features={"only_one": 1.0})
    with pytest.raises(ValidationError, match="same feature keys"):
        make_input(rows)


def test_input_rejects_too_few_labeled_rows_for_requested_splits():
    rows = make_learnable_rows(3)  # 3 dates * 4 symbols = 12 rows
    with pytest.raises(ValidationError, match="labeled rows"):
        make_input(rows, n_splits=10)


# --- run() core walk-forward behaviour ---


@pytest.mark.parametrize("model_type", ["xgboost", "lightgbm"])
def test_run_produces_one_fold_metrics_per_split(tmp_path, model_type):
    rows = make_learnable_rows(60)
    output = run(make_input(rows, model_type=model_type, n_splits=4), models_dir=tmp_path)
    assert isinstance(output, CrossSectionalModelTrainingOutput)
    assert len(output.folds) == 4


def test_a_trading_day_is_never_split_across_train_and_test(tmp_path):
    rows = make_learnable_rows(80)
    output = run(make_input(rows, n_splits=4), models_dir=tmp_path)

    for fold in output.folds:
        assert fold.train_start < fold.train_end < fold.test_start <= fold.test_end


def test_folds_are_expanding_and_chronologically_forward_only(tmp_path):
    rows = make_learnable_rows(80)
    output = run(make_input(rows, n_splits=4), models_dir=tmp_path)
    for earlier, later in zip(output.folds, output.folds[1:]):
        assert later.train_start == earlier.train_start
        assert later.n_train > earlier.n_train
        assert later.test_start > earlier.test_start


def test_run_is_deterministic_for_identical_input(tmp_path):
    rows = make_learnable_rows(80)
    out1 = run(make_input(rows), models_dir=tmp_path / "a")
    out2 = run(make_input(rows), models_dir=tmp_path / "b")
    assert out1.oos_aggregate == out2.oos_aggregate
    assert out1.feature_importances == out2.feature_importances


def test_model_saved_to_injected_models_dir(tmp_path):
    rows = make_learnable_rows(80)
    output = run(make_input(rows), models_dir=tmp_path)
    saved_path = Path(output.model_path)
    assert saved_path.exists()
    assert saved_path.parent == tmp_path


# --- learnable-signal sanity ---


def test_model_beats_random_baseline_on_a_perfectly_learnable_signal(tmp_path):
    rows = make_learnable_rows(150)
    output = run(make_input(rows, n_splits=5), models_dir=tmp_path)
    assert output.beats_random_baseline is True
    assert output.oos_aggregate.accuracy > 0.8


# --- random baseline uses the actual positive rate, not a fixed 0.5 ---


def test_random_baseline_positive_rate_matches_top_n_ratio_not_fixed_half(tmp_path):
    # top_n=1 of 4 symbols -> true positive rate is 0.25, far from 0.5
    rows = make_learnable_rows(120, top_n=1)
    output = run(make_input(rows, n_splits=4), models_dir=tmp_path)

    total_oos_rows = sum(f.n_test for f in output.folds)
    # a fixed p=0.5 baseline would trade roughly half the rows; the
    # adapted baseline should trade roughly a quarter of them instead
    assert output.baseline_random_oos.n_trades < total_oos_rows * 0.4


# --- cost accounting (ADR-0003: costs in every metric) ---


def test_higher_cost_strictly_reduces_cumulative_net_return(tmp_path):
    rows = make_learnable_rows(150)
    cheap = run(make_input(rows, n_splits=5, cost_bps_round_trip=5.0), models_dir=tmp_path / "cheap")
    expensive = run(make_input(rows, n_splits=5, cost_bps_round_trip=100.0), models_dir=tmp_path / "expensive")

    assert cheap.oos_aggregate.n_trades == expensive.oos_aggregate.n_trades
    assert expensive.oos_aggregate.cumulative_net_return < cheap.oos_aggregate.cumulative_net_return


# --- overfitting transparency ---


def test_in_sample_and_out_of_sample_are_both_reported_per_fold(tmp_path):
    rows = make_learnable_rows(80)
    output = run(make_input(rows, n_splits=4), models_dir=tmp_path)
    assert output.overfitting_gap_accuracy == pytest.approx(
        output.in_sample_aggregate.accuracy - output.oos_aggregate.accuracy
    )
    assert output.in_sample_aggregate == output.folds[-1].in_sample


# --- excluded / unlabeled rows ---


def test_excluded_unlabeled_rows_are_counted_not_silently_dropped(tmp_path):
    rows = make_learnable_rows(80)
    tail = [make_row(s, 80 + i, label=None, forward_return=None) for i in range(3) for s in SYMBOLS]
    output = run(make_input(rows + tail, n_splits=4), models_dir=tmp_path)
    assert output.excluded_unlabeled_rows == len(tail)


# --- oos_signals ---


def test_oos_signals_count_matches_sum_of_fold_test_sizes(tmp_path):
    rows = make_learnable_rows(80)
    output = run(make_input(rows, n_splits=4), models_dir=tmp_path)
    assert len(output.oos_signals) == sum(f.n_test for f in output.folds)


def test_oos_signals_cover_multiple_symbols(tmp_path):
    rows = make_learnable_rows(80)
    output = run(make_input(rows, n_splits=4), models_dir=tmp_path)
    signal_symbols = {s.symbol for s in output.oos_signals}
    assert signal_symbols == set(SYMBOLS)
    assert all(s.prediction in (0, 1) for s in output.oos_signals)
