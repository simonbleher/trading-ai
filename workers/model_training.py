"""Worker: model_training.

Contract (siehe docs/agents/worker-contract.md, ADR-0006):
    Input-Schema: `ModelTrainingInput` -- Feature-/Label-Zeilen eines
        einzelnen Symbols (Output von workers.feature_engineering,
        `core.models.domain.FeatureRow`), genau ein Modelltyp
        (XGBoost oder LightGBM) pro Aufruf, Anzahl Walk-Forward-Folds,
        Round-Trip-Transaktionskosten in bps, optionale Hyperparameter.
    Output-Schema: `ModelTrainingOutput` -- Pfad zum gespeicherten
        Modell-Artefakt, Walk-Forward-Fold-Metriken (In-sample UND
        Out-of-sample nebeneinander), zwei Baselines (immer-long,
        Zufall) auf denselben OOS-Fenstern, Overfitting-Luecke,
        Feature-Importances, und `oos_signals` -- die walk-forward
        Out-of-sample-Vorhersagen als `core.models.domain.Signal`-Liste
        (chronologisch, eine pro getesteter Zeile), die
        workers.backtest_runner in echte Orders gegen core.broker_sim
        uebersetzt (siehe ADR-0007).
    Validierung: Zeilen gehoeren zu genau einem Symbol, sind
        chronologisch sortiert/duplikatfrei, tragen alle exakt dieselben
        Feature-Keys; genug gelabelte Zeilen fuer die gewuenschte
        Fold-Zahl vorhanden (siehe `ModelTrainingInput`). Jedes
        `ModelTrainingOutput` traegt fuer jeden Fold eine `FoldMetrics`-
        Instanz (siehe `ModelTrainingOutput.folds_present`).

    Aufgabe: deterministisches, walk-forward-validiertes Training eines
    binaeren XGBoost/LightGBM-Klassifikators auf `FeatureRow`s. Bewertet
    wird AUSSCHLIESSLICH out-of-sample (In-sample wird geloggt, zaehlt
    nie als Erfolg) und IMMER inklusive Transaktionskosten (ADR-0003).
    Siehe ADR-0006 fuer die vollstaendige Begruendung von Walk-Forward-
    Aufbau, Long-only-Strategie-Accounting und den beiden Baselines.

    Long-only-Accounting: da `core.broker_sim` (Phase 1) nur Long
    unterstuetzt, bedeutet Vorhersage `1` ("steigt") einen Long-Trade
    ueber den Label-Horizont (Netto-Return = Forward-Return minus
    Round-Trip-Kosten), Vorhersage `0` ("faellt") bedeutet Cash halten
    (kein Trade, keine Kosten, Return 0) -- niemals ein simuliertes
    Short, das der echte Broker-Simulator nicht ausfuehren koennte.

    Baselines: `baseline_always_long_oos` (immer Long) und
    `baseline_random_oos` (fester Seed, p=0.5) werden auf denselben
    OOS-Testfenstern wie das Modell berechnet -- fairer Vergleich,
    "Baseline zuerst" (Projektvorgabe). `beats_always_long_baseline`/
    `beats_random_baseline` sind explizite, verifizierbare Booleans.

    Determinismus: `random_seed` (Default 42) steuert sowohl die
    Zufalls-Baseline als auch `random_state` von XGBoost/LightGBM.
    Keine Hyperparameter-Suche in Phase 4 (siehe ADR-0006, Punkt 5) --
    konservative, feste Defaults.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
from pydantic import BaseModel, Field, model_validator
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import TimeSeriesSplit

from core.models.domain import FeatureRow, Signal

DEFAULT_MODELS_DIR = Path("models")
_BPS = 10_000.0
_DEFAULT_HYPERPARAMS: dict = {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.05}


class ModelTrainingInput(BaseModel):
    """Input-Contract fuer model_training (siehe ADR-0006)."""

    rows: list[FeatureRow] = Field(min_length=1)
    model_type: Literal["xgboost", "lightgbm"]
    n_splits: int = Field(ge=2, default=5)
    random_seed: int = Field(default=42)
    cost_bps_round_trip: float = Field(ge=0, default=30.0)
    hyperparams: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def rows_are_consistent_and_sufficiently_labeled(self) -> "ModelTrainingInput":
        symbols = {r.symbol for r in self.rows}
        if len(symbols) != 1:
            raise ValueError(f"rows must belong to exactly one symbol, got {sorted(symbols)}")

        timestamps = [r.timestamp for r in self.rows]
        if len(timestamps) != len(set(timestamps)):
            raise ValueError("rows must not contain duplicate timestamps")
        if timestamps != sorted(timestamps):
            raise ValueError("rows must be chronologically sorted")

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


class StrategyMetrics(BaseModel):
    """Klassifikations- + Handels-Metriken, IMMER inklusive
    Transaktionskosten (ADR-0003/0006). `n_trades == 0` bedeutet: keine
    einzige Vorhersage war `1` -- `hit_rate`/`mean_net_return_per_trade`
    sind dann `None` (kein Trade hat keine Trefferquote, das ist nicht
    dasselbe wie eine Trefferquote von 0), `cumulative_net_return`
    bleibt `0.0`."""

    accuracy: float = Field(ge=0, le=1)
    precision: float = Field(ge=0, le=1)
    recall: float = Field(ge=0, le=1)
    f1: float = Field(ge=0, le=1)
    n_trades: int = Field(ge=0)
    hit_rate: float | None = Field(default=None, ge=0, le=1)
    mean_net_return_per_trade: float | None = Field(default=None)
    cumulative_net_return: float = 0.0


class FoldMetrics(BaseModel):
    """Ein Walk-Forward-Fold: In-sample- und Out-of-sample-Metriken
    nebeneinander (Projektvorgabe -- In-sample zaehlt nie als Erfolg, muss
    aber sichtbar bleiben)."""

    fold: int = Field(ge=0)
    train_start: datetime
    train_end: datetime
    test_start: datetime
    test_end: datetime
    n_train: int = Field(gt=0)
    n_test: int = Field(gt=0)
    in_sample: StrategyMetrics
    out_of_sample: StrategyMetrics


class ModelTrainingOutput(BaseModel):
    """Output-Contract fuer model_training. Immer verifizierbar (Fold-
    Metriken, Baselines, Booleans -- kein unbelegter Freitext-Erfolg)."""

    symbol: str
    model_type: Literal["xgboost", "lightgbm"]
    n_splits: int
    cost_bps_round_trip: float
    excluded_unlabeled_rows: int = Field(ge=0)
    folds: list[FoldMetrics]
    baseline_always_long_oos: StrategyMetrics
    baseline_random_oos: StrategyMetrics
    in_sample_aggregate: StrategyMetrics
    oos_aggregate: StrategyMetrics
    overfitting_gap_accuracy: float
    overfitting_gap_return: float
    beats_always_long_baseline: bool
    beats_random_baseline: bool
    feature_importances: dict[str, float]
    oos_signals: list[Signal]
    model_path: str
    trained_at: datetime

    @model_validator(mode="after")
    def exactly_one_fold_metrics_per_split(self) -> "ModelTrainingOutput":
        if len(self.folds) != self.n_splits:
            raise ValueError(
                f"expected exactly {self.n_splits} FoldMetrics entries, got {len(self.folds)}"
            )
        return self

    @model_validator(mode="after")
    def oos_signals_match_tested_row_count(self) -> "ModelTrainingOutput":
        expected = sum(f.n_test for f in self.folds)
        if len(self.oos_signals) != expected:
            raise ValueError(
                f"expected {expected} oos_signals (sum of fold n_test), got {len(self.oos_signals)}"
            )
        return self


def run(payload: ModelTrainingInput, models_dir: Path | None = None) -> ModelTrainingOutput:
    """Stateless Entry Point: validierter Input -> validierter Output.

    `models_dir` erlaubt Dependency Injection (z. B. ein `tmp_path` in
    Tests statt des echten `models/`-Verzeichnisses). Default:
    `DEFAULT_MODELS_DIR` ("models/", siehe ADR-0006).
    """
    models_dir = models_dir if models_dir is not None else DEFAULT_MODELS_DIR
    symbol = payload.rows[0].symbol
    labeled_rows = [r for r in payload.rows if r.label is not None]
    excluded_unlabeled_rows = len(payload.rows) - len(labeled_rows)

    feature_names = sorted(labeled_rows[0].features.keys())
    x = np.array([[r.features[name] for name in feature_names] for r in labeled_rows], dtype=float)
    y = np.array([r.label for r in labeled_rows], dtype=int)
    forward_returns = np.array([r.forward_return for r in labeled_rows], dtype=float)
    cost_frac = payload.cost_bps_round_trip / _BPS

    splitter = TimeSeriesSplit(n_splits=payload.n_splits)
    folds: list[FoldMetrics] = []
    oos_pred = np.full(len(y), fill_value=-1, dtype=int)

    for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(x)):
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
        Signal(symbol=symbol, timestamp=row.timestamp, prediction=int(pred))
        for row, pred, tested in zip(labeled_rows, oos_pred, tested_mask)
        if tested
    ]

    always_long_pred = np.ones(tested_mask.sum(), dtype=int)
    baseline_always_long_oos = _strategy_metrics(
        y[tested_mask], always_long_pred, forward_returns[tested_mask], cost_frac
    )

    rng = np.random.default_rng(payload.random_seed)
    random_pred_full = (rng.random(len(y)) < 0.5).astype(int)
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
    model_path = models_dir / f"{symbol}_{payload.model_type}_{trained_at.strftime('%Y%m%dT%H%M%SZ')}.joblib"
    joblib.dump(final_model, model_path)

    return ModelTrainingOutput(
        symbol=symbol,
        model_type=payload.model_type,
        n_splits=payload.n_splits,
        cost_bps_round_trip=payload.cost_bps_round_trip,
        excluded_unlabeled_rows=excluded_unlabeled_rows,
        folds=folds,
        baseline_always_long_oos=baseline_always_long_oos,
        baseline_random_oos=baseline_random_oos,
        in_sample_aggregate=in_sample_aggregate,
        oos_aggregate=oos_aggregate,
        overfitting_gap_accuracy=in_sample_aggregate.accuracy - oos_aggregate.accuracy,
        overfitting_gap_return=in_sample_aggregate.cumulative_net_return - oos_aggregate.cumulative_net_return,
        beats_always_long_baseline=oos_aggregate.cumulative_net_return
        > baseline_always_long_oos.cumulative_net_return,
        beats_random_baseline=oos_aggregate.cumulative_net_return > baseline_random_oos.cumulative_net_return,
        feature_importances=feature_importances,
        oos_signals=oos_signals,
        model_path=str(model_path),
        trained_at=trained_at,
    )


def _build_model(model_type: Literal["xgboost", "lightgbm"], seed: int, hyperparams: dict):
    """Instanziiert einen frischen, unfitted Klassifikator mit festem
    Seed (Determinismus, siehe ADR-0006) und konservativen Defaults
    (keine Hyperparameter-Suche in Phase 4)."""
    params = {**_DEFAULT_HYPERPARAMS, **hyperparams}
    if model_type == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(random_state=seed, eval_metric="logloss", **params)

    from lightgbm import LGBMClassifier

    return LGBMClassifier(random_state=seed, verbosity=-1, **params)


def _strategy_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, forward_returns: np.ndarray, cost_frac: float
) -> StrategyMetrics:
    """Klassifikations- + Long-only-Handels-Metriken (siehe ADR-0006,
    Punkt 2): Vorhersage `1` ist ein Trade (Netto-Return = Forward-
    Return minus Kosten), Vorhersage `0` ist Cash (kein Trade, kein
    Kostenaufwand)."""
    trade_mask = y_pred == 1
    n_trades = int(trade_mask.sum())

    if n_trades == 0:
        hit_rate = None
        mean_net_return_per_trade = None
        cumulative_net_return = 0.0
    else:
        net_returns = forward_returns[trade_mask] - cost_frac
        hit_rate = float((net_returns > 0).mean())
        mean_net_return_per_trade = float(net_returns.mean())
        cumulative_net_return = float(net_returns.sum())

    return StrategyMetrics(
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        n_trades=n_trades,
        hit_rate=hit_rate,
        mean_net_return_per_trade=mean_net_return_per_trade,
        cumulative_net_return=cumulative_net_return,
    )
