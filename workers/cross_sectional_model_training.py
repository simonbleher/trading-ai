"""Worker: cross_sectional_model_training.

Contract (siehe docs/agents/worker-contract.md, ADR-0009):
    Input-Schema: `CrossSectionalModelTrainingInput` -- gepoolte
        Feature-/Label-Zeilen MEHRERER Symbole (Output von
        workers.cross_sectional_features, `core.models.domain.
        FeatureRow`), ein Modelltyp (XGBoost oder LightGBM) pro Aufruf,
        Anzahl Walk-Forward-Folds, Round-Trip-Transaktionskosten in bps.
    Output-Schema: `CrossSectionalModelTrainingOutput` -- Pfad zum
        gespeicherten Modell-Artefakt, datum-basierte Walk-Forward-Fold-
        Metriken (In-sample UND Out-of-sample nebeneinander), eine
        Zufalls-Baseline (Basisrate an das tatsaechliche Top-N/Korbgroesse-
        Verhaeltnis angepasst -- siehe Begruendung), Overfitting-Luecke,
        Feature-Importances, und `oos_signals` (chronologische
        Out-of-sample-Vorhersagen als `Signal`-Liste, konsumiert von
        workers.cross_sectional_backtest_runner).
    Validierung: Zeilen decken mindestens 2 Symbole ab, sind insgesamt
        chronologisch sortiert (gleicher Zeitstempel fuer verschiedene
        Symbole erlaubt -- ein Cross-Sektional-Tag hat per Definition
        mehrere Zeilen mit demselben Zeitstempel), tragen alle exakt
        dieselben Feature-Keys; genug gelabelte Zeilen fuer die
        gewuenschte Fold-Zahl vorhanden.

    Unterschied zu workers.model_training (ADR-0006), bewusst und
    dokumentiert:

    1. EIN gepoolter Klassifikator ueber ALLE Symbole gemeinsam, nicht
       ein Klassifikator pro Symbol -- Konsequenz aus dem
       Cross-Sektional-Ranking-Ansatz (ADR-0009), der Symbole
       gegeneinander bewertet, nicht isoliert je Symbol.
    2. Walk-Forward-Splits erfolgen ueber EINDEUTIGE HANDELSTAGE, nicht
       ueber Zeilen-Indizes -- sonst koennten Zeilen desselben Tages
       (verschiedene Symbole, aber cross-sektional voneinander
       abhaengig) in verschiedene Folds fallen, was fuer ein Ranking-
       Problem inkonsistent waere. Ein Handelstag ist immer vollstaendig
       in genau einem Fold (Train oder Test), nie gesplittet.
    3. KEINE "Immer-Long"-Baseline. Bei einem Ranking-Label
       ("ist Symbol X unter den Top-N von N_symbole") ist "immer 1
       vorhersagen" fuer alle Symbole gleichzeitig strukturell
       unmoeglich (nicht alle Symbole koennen gleichzeitig Top-N sein)
       -- die sinnvolle Entsprechung "halte den ganzen Korb" wird
       stattdessen auf Backtest-Ebene verglichen (ADR-0010), nicht als
       Klassifikations-Baseline hier.
    4. Zufalls-Baseline nutzt `p = top_n_effective / n_symbols_that_day`
       (die tatsaechliche Basisrate positiver Labels), NICHT den festen
       `p=0.5` aus ADR-0006 -- ein Muenzwurf mit p=0.5 waere fuer ein
       Top-3-von-8-Ranking (Basisrate ~0.375) kein fairer
       "uninformierter Zufalls"-Vergleich.

    Bewertet wird AUSSCHLIESSLICH out-of-sample (In-sample wird
    geloggt, zaehlt nie als Erfolg) und IMMER inklusive
    Transaktionskosten (ADR-0003), analog ADR-0006. Wiederverwendet
    `workers.model_training._build_model`/`_strategy_metrics`/
    `StrategyMetrics`, um Modell-/Kosten-Buchhaltungslogik nicht zu
    duplizieren.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
from pydantic import BaseModel, Field, model_validator

from core.models.domain import FeatureRow, Signal
from workers.model_training import FoldMetrics, StrategyMetrics, _build_model, _strategy_metrics

DEFAULT_MODELS_DIR = Path("models")
_BPS = 10_000.0


class CrossSectionalModelTrainingInput(BaseModel):
    """Input-Contract fuer cross_sectional_model_training (siehe ADR-0009)."""

    rows: list[FeatureRow] = Field(min_length=1)
    model_type: Literal["xgboost", "lightgbm"]
    n_splits: int = Field(ge=2, default=5)
    random_seed: int = Field(default=42)
    cost_bps_round_trip: float = Field(ge=0, default=30.0)
    hyperparams: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def rows_are_consistent_and_sufficiently_labeled(self) -> "CrossSectionalModelTrainingInput":
        symbols = {r.symbol for r in self.rows}
        if len(symbols) < 2:
            raise ValueError(f"rows must span at least 2 symbols for cross-sectional ranking, got {sorted(symbols)}")

        timestamps = [r.timestamp for r in self.rows]
        if timestamps != sorted(timestamps):
            raise ValueError("rows must be sorted chronologically (ties across symbols on the same date are allowed)")

        feature_key_sets = {frozenset(r.features.keys()) for r in self.rows}
        if len(feature_key_sets) != 1:
            raise ValueError("all rows must declare the exact same feature keys")

        labeled_count = sum(1 for r in self.rows if r.label is not None)
        min_required = self.n_splits * 2
        if labeled_count < min_required:
            raise ValueError(
                f"need at least {min_required} labeled rows for {self.n_splits}-fold "
                f"walk-forward validation, got {labeled_count}"
            )
        return self


class CrossSectionalModelTrainingOutput(BaseModel):
    """Output-Contract fuer cross_sectional_model_training. Immer
    verifizierbar (Fold-Metriken, Zufalls-Baseline, Booleans)."""

    symbols: list[str]
    model_type: Literal["xgboost", "lightgbm"]
    n_splits: int
    cost_bps_round_trip: float
    excluded_unlabeled_rows: int = Field(ge=0)
    folds: list[FoldMetrics]
    baseline_random_oos: StrategyMetrics
    in_sample_aggregate: StrategyMetrics
    oos_aggregate: StrategyMetrics
    overfitting_gap_accuracy: float
    overfitting_gap_return: float
    beats_random_baseline: bool
    feature_importances: dict[str, float]
    oos_signals: list[Signal]
    model_path: str
    trained_at: datetime

    @model_validator(mode="after")
    def exactly_one_fold_metrics_per_split(self) -> "CrossSectionalModelTrainingOutput":
        if len(self.folds) != self.n_splits:
            raise ValueError(
                f"expected exactly {self.n_splits} FoldMetrics entries, got {len(self.folds)}"
            )
        return self

    @model_validator(mode="after")
    def oos_signals_match_tested_row_count(self) -> "CrossSectionalModelTrainingOutput":
        expected = sum(f.n_test for f in self.folds)
        if len(self.oos_signals) != expected:
            raise ValueError(
                f"expected {expected} oos_signals (sum of fold n_test), got {len(self.oos_signals)}"
            )
        return self


def run(
    payload: CrossSectionalModelTrainingInput, models_dir: Path | None = None
) -> CrossSectionalModelTrainingOutput:
    """Stateless Entry Point: validierter Input -> validierter Output.

    `models_dir` erlaubt Dependency Injection (z. B. `tmp_path` in Tests).
    """
    models_dir = models_dir if models_dir is not None else DEFAULT_MODELS_DIR
    symbols = sorted({r.symbol for r in payload.rows})
    labeled_rows = [r for r in payload.rows if r.label is not None]
    excluded_unlabeled_rows = len(payload.rows) - len(labeled_rows)

    feature_names = sorted(labeled_rows[0].features.keys())
    x = np.array([[r.features[name] for name in feature_names] for r in labeled_rows], dtype=float)
    y = np.array([r.label for r in labeled_rows], dtype=int)
    forward_returns = np.array([r.forward_return for r in labeled_rows], dtype=float)
    cost_frac = payload.cost_bps_round_trip / _BPS

    fold_row_indices = _date_grouped_splits(labeled_rows, payload.n_splits)

    folds: list[FoldMetrics] = []
    oos_pred = np.full(len(y), fill_value=-1, dtype=int)

    for fold_idx, (train_idx, test_idx) in enumerate(fold_row_indices):
        model = _build_model(payload.model_type, payload.random_seed, payload.hyperparams)
        model.fit(x[train_idx], y[train_idx])

        pred_train = model.predict(x[train_idx])
        pred_test = model.predict(x[test_idx])
        oos_pred[test_idx] = pred_test

        folds.append(
            FoldMetrics(
                fold=fold_idx,
                train_start=labeled_rows[train_idx[0]].timestamp,
                train_end=labeled_rows[train_idx[-1]].timestamp,
                test_start=labeled_rows[test_idx[0]].timestamp,
                test_end=labeled_rows[test_idx[-1]].timestamp,
                n_train=len(train_idx),
                n_test=len(test_idx),
                in_sample=_strategy_metrics(y[train_idx], pred_train, forward_returns[train_idx], cost_frac),
                out_of_sample=_strategy_metrics(y[test_idx], pred_test, forward_returns[test_idx], cost_frac),
            )
        )

    tested_mask = oos_pred != -1
    oos_aggregate = _strategy_metrics(
        y[tested_mask], oos_pred[tested_mask], forward_returns[tested_mask], cost_frac
    )
    in_sample_aggregate = folds[-1].in_sample

    oos_signals = [
        Signal(symbol=row.symbol, timestamp=row.timestamp, prediction=int(pred))
        for row, pred, tested in zip(labeled_rows, oos_pred, tested_mask)
        if tested
    ]

    # Zufalls-Baseline: Basisrate = tatsaechlicher Anteil positiver Labels
    # unter den getesteten Zeilen (nicht der feste p=0.5 aus ADR-0006 --
    # siehe Modul-Docstring, Punkt 4).
    positive_rate = float(y[tested_mask].mean())
    rng = np.random.default_rng(payload.random_seed)
    random_pred_full = (rng.random(len(y)) < positive_rate).astype(int)
    baseline_random_oos = _strategy_metrics(
        y[tested_mask], random_pred_full[tested_mask], forward_returns[tested_mask], cost_frac
    )

    final_model = _build_model(payload.model_type, payload.random_seed, payload.hyperparams)
    final_model.fit(x, y)
    feature_importances = {
        name: float(value) for name, value in zip(feature_names, final_model.feature_importances_)
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    trained_at = datetime.now(timezone.utc)
    symbols_tag = "-".join(symbols) if len(symbols) <= 4 else f"{len(symbols)}symbols"
    model_path = (
        models_dir / f"xs_{symbols_tag}_{payload.model_type}_{trained_at.strftime('%Y%m%dT%H%M%SZ')}.joblib"
    )
    joblib.dump(final_model, model_path)

    return CrossSectionalModelTrainingOutput(
        symbols=symbols,
        model_type=payload.model_type,
        n_splits=payload.n_splits,
        cost_bps_round_trip=payload.cost_bps_round_trip,
        excluded_unlabeled_rows=excluded_unlabeled_rows,
        folds=folds,
        baseline_random_oos=baseline_random_oos,
        in_sample_aggregate=in_sample_aggregate,
        oos_aggregate=oos_aggregate,
        overfitting_gap_accuracy=in_sample_aggregate.accuracy - oos_aggregate.accuracy,
        overfitting_gap_return=in_sample_aggregate.cumulative_net_return - oos_aggregate.cumulative_net_return,
        beats_random_baseline=oos_aggregate.cumulative_net_return > baseline_random_oos.cumulative_net_return,
        feature_importances=feature_importances,
        oos_signals=oos_signals,
        model_path=str(model_path),
        trained_at=trained_at,
    )


def _date_grouped_splits(rows: list[FeatureRow], n_splits: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Walk-Forward-Splits ueber eindeutige Handelstage (siehe
    Modul-Docstring, Punkt 2): ein Handelstag liegt immer vollstaendig in
    genau einem Fold, nie gesplittet ueber mehrere Symbole hinweg.
    Implementiert dieselbe expandierende TimeSeriesSplit-Semantik wie
    workers.model_training (ADR-0006), nur ueber Datums- statt
    Zeilen-Indizes."""
    from sklearn.model_selection import TimeSeriesSplit

    unique_dates = sorted({r.timestamp for r in rows})
    date_splitter = TimeSeriesSplit(n_splits=n_splits)

    row_indices_by_date: dict = {}
    for i, row in enumerate(rows):
        row_indices_by_date.setdefault(row.timestamp, []).append(i)

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for train_date_idx, test_date_idx in date_splitter.split(unique_dates):
        train_dates = {unique_dates[i] for i in train_date_idx}
        test_dates = {unique_dates[i] for i in test_date_idx}
        train_rows = np.array(
            sorted(i for d in train_dates for i in row_indices_by_date[d]), dtype=int
        )
        test_rows = np.array(
            sorted(i for d in test_dates for i in row_indices_by_date[d]), dtype=int
        )
        splits.append((train_rows, test_rows))
    return splits
