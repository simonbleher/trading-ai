"""Worker: cross_sectional_features.

Contract (siehe docs/agents/worker-contract.md, ADR-0009):
    Input-Schema: `CrossSectionalFeatureEngineeringInput` -- Bars von
        mindestens 2 Symbolen (`bars_by_symbol: dict[str,
        list[MarketBar]]`, Output von workers.data_pipeline je Symbol),
        Horizont in Handelstagen, `top_n` (Groesse der Top-Auswahl
        innerhalb des Korbs).
    Output-Schema: `CrossSectionalFeatureEngineeringOutput` -- gepoolte
        Liste von `core.models.domain.FeatureRow` (ein Eintrag pro
        Symbol/Handelstag), plus Metadaten (gemeinsame Handelstage,
        uebersprungene Warm-up-/Non-Common-/Degenerate-Zeilen).
    Validierung: jedes Symbol traegt eine chronologisch sortierte,
        duplikatfreie Bar-Reihe (analog `FeatureEngineeringInput`);
        jede `FeatureRow` traegt exakt die in `feature_names`
        deklarierten Keys (siehe `core.models.domain.FeatureRow`).

    Aufgabe: deterministische, look-ahead-sichere Transformation eines
    validierten Mehr-Symbol-MarketBar-Stroms (1h-Rohdaten) in ein
    gepooltes, cross-sektionales Feature-/Label-Set. Siehe ADR-0009 fuer
    die vollstaendige Begruendung von Tages-Resampling, gemeinsamem
    Handelskalender, Horizont, Ranking-Label und Feature-Set.

    Resampling: 1h-Bars werden pro Symbol zu Tages-Bars aggregiert
    (open=erster echter Bar, high/low=Max/Min, close=letzter echter Bar,
    volume=Summe). `is_gap=True`-Bars tragen nichts bei; ein Handelstag
    ganz ohne echten Bar erzeugt keinen Tages-Bar.

    Gemeinsamer Handelskalender: `workers.cross_sectional_common
    .align_common_trading_dates` schneidet alle Symbolreihen auf die
    Schnittmenge ihrer Zeitstempel zurueck -- ein Cross-Sektional-Rang
    "unter allen N Symbolen" ist an einem Tag mit fehlendem Symbol nicht
    wohldefiniert.

    Look-ahead-Schutz: alle zeitreihenbasierten Features sind reine
    Funktionen von `bars[0..t]` desselben Symbols (wie ADR-0005). Die
    beiden Cross-Sektional-Features (`xs_rank_return_20d`,
    `xs_zscore_return_20d`) aggregieren an Tag `t` ausschliesslich
    `return_20d`-Werte **desselben Tages** `t` ueber die Symbol-Achse --
    nie einen spaeteren Tag. Truncation-Tests in
    tests/test_cross_sectional_features.py beweisen das empirisch ueber
    alle Symbole hinweg.

    Label-Leakage: `label`/`forward_return` werden ausschliesslich in
    `_compute_cross_sectional_labels` berechnet (einzige Stelle, die
    `shift(-horizon_days)` verwendet); `_compute_time_series_features`
    haengt niemals von dieser Funktion ab.
"""

from __future__ import annotations

from datetime import date, datetime, time, timezone

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator

from core.models.domain import FeatureRow, MarketBar
from workers.cross_sectional_common import align_common_trading_dates
from workers.feature_engineering import _rsi

WARMUP_DAYS = 50  # laengstes Rolling-Fenster (SMA-50), siehe ADR-0009
_BPS = 10_000.0

FEATURE_NAMES: tuple[str, ...] = (
    "return_1d",
    "return_5d",
    "return_20d",
    "sma_ratio_10",
    "sma_ratio_50",
    "volatility_20",
    "rsi_14",
    "macd_hist",
    "bollinger_pct_b",
    "volume_zscore_20",
    "days_since_last_bar",
    "xs_rank_return_20d",
    "xs_zscore_return_20d",
)


class CrossSectionalFeatureEngineeringInput(BaseModel):
    """Input-Contract fuer cross_sectional_features (siehe ADR-0009)."""

    bars_by_symbol: dict[str, list[MarketBar]] = Field(min_length=2)
    horizon_days: int = Field(gt=0, default=5)
    top_n: int = Field(gt=0, default=3)

    @model_validator(mode="after")
    def bars_are_consistent_per_symbol(self) -> "CrossSectionalFeatureEngineeringInput":
        for key, bars in self.bars_by_symbol.items():
            if not bars:
                raise ValueError(f"symbol {key!r} has no bars")
            symbols_in_bars = {b.symbol for b in bars}
            if symbols_in_bars != {key}:
                raise ValueError(
                    f"bars_by_symbol[{key!r}] must contain only symbol {key!r}, got {sorted(symbols_in_bars)}"
                )
            timestamps = [b.timestamp for b in bars]
            if len(timestamps) != len(set(timestamps)):
                raise ValueError(f"bars for {key!r} must not contain duplicate timestamps")
            if timestamps != sorted(timestamps):
                raise ValueError(f"bars for {key!r} must be chronologically sorted")
        return self

    @model_validator(mode="after")
    def top_n_smaller_than_basket(self) -> "CrossSectionalFeatureEngineeringInput":
        if self.top_n >= len(self.bars_by_symbol):
            raise ValueError(
                f"top_n ({self.top_n}) must be smaller than the basket size ({len(self.bars_by_symbol)})"
            )
        return self


class CrossSectionalFeatureEngineeringOutput(BaseModel):
    """Output-Contract fuer cross_sectional_features. Immer verifizierbar
    (schema-validierte, gepoolte Feature-/Label-Zeilen, siehe ADR-0009)."""

    symbols: list[str]
    horizon_days: int
    top_n: int
    feature_names: list[str]
    rows: list[FeatureRow]
    common_trading_days: int = Field(ge=0)
    warmup_days_skipped: int = Field(ge=0)
    non_finite_rows_skipped: int = Field(ge=0, default=0)
    dropped_noncommon_dates: dict[str, int]
    generated_at: datetime

    @model_validator(mode="after")
    def rows_match_declared_feature_names(self) -> "CrossSectionalFeatureEngineeringOutput":
        expected = set(self.feature_names)
        for row in self.rows:
            if set(row.features.keys()) != expected:
                raise ValueError(
                    f"row for {row.symbol} at {row.timestamp} has feature keys "
                    f"{sorted(row.features.keys())}, expected {sorted(expected)}"
                )
        return self


def run(payload: CrossSectionalFeatureEngineeringInput) -> CrossSectionalFeatureEngineeringOutput:
    """Stateless Entry Point: validierter Input -> validierter Output."""
    daily_by_symbol = {
        symbol: _resample_to_daily(bars) for symbol, bars in payload.bars_by_symbol.items()
    }
    aligned, dropped = align_common_trading_dates(daily_by_symbol)
    symbols = sorted(aligned.keys())
    n_common = len(aligned[symbols[0]]) if symbols else 0

    if n_common <= WARMUP_DAYS:
        return CrossSectionalFeatureEngineeringOutput(
            symbols=symbols,
            horizon_days=payload.horizon_days,
            top_n=payload.top_n,
            feature_names=list(FEATURE_NAMES),
            rows=[],
            common_trading_days=n_common,
            warmup_days_skipped=n_common,
            dropped_noncommon_dates=dropped,
            generated_at=datetime.now(timezone.utc),
        )

    close_by_symbol: dict[str, pd.Series] = {}
    features_by_symbol: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        df = _bars_to_frame(aligned[symbol])
        close_by_symbol[symbol] = df["close"]
        features_by_symbol[symbol] = _compute_time_series_features(df)

    dates = close_by_symbol[symbols[0]].index

    return_20d_matrix = pd.DataFrame(
        {symbol: features_by_symbol[symbol]["return_20d"] for symbol in symbols}
    )
    n_symbols = len(symbols)
    xs_rank = return_20d_matrix.rank(axis=1, method="average")
    xs_rank_pct = (xs_rank - 1) / (n_symbols - 1)
    xs_mean = return_20d_matrix.mean(axis=1)
    xs_std = return_20d_matrix.std(axis=1, ddof=0)
    xs_zscore = return_20d_matrix.sub(xs_mean, axis=0).div(xs_std, axis=0)

    for symbol in symbols:
        features_by_symbol[symbol]["xs_rank_return_20d"] = xs_rank_pct[symbol]
        features_by_symbol[symbol]["xs_zscore_return_20d"] = xs_zscore[symbol]

    labels_by_symbol, forward_returns_by_symbol = _compute_cross_sectional_labels(
        close_by_symbol, symbols, payload.horizon_days, payload.top_n
    )

    rows: list[FeatureRow] = []
    non_finite_rows_skipped = 0
    for row_idx in range(WARMUP_DAYS, n_common):
        ts = dates[row_idx].to_pydatetime()
        for symbol in symbols:
            feature_values = {
                name: float(features_by_symbol[symbol].iloc[row_idx][name]) for name in FEATURE_NAMES
            }
            if not all(np.isfinite(v) for v in feature_values.values()):
                non_finite_rows_skipped += 1
                continue
            rows.append(
                FeatureRow(
                    symbol=symbol,
                    timestamp=ts,
                    features=feature_values,
                    label=labels_by_symbol[symbol][row_idx],
                    forward_return=forward_returns_by_symbol[symbol][row_idx],
                )
            )

    return CrossSectionalFeatureEngineeringOutput(
        symbols=symbols,
        horizon_days=payload.horizon_days,
        top_n=payload.top_n,
        feature_names=list(FEATURE_NAMES),
        rows=rows,
        common_trading_days=n_common,
        warmup_days_skipped=WARMUP_DAYS,
        non_finite_rows_skipped=non_finite_rows_skipped,
        dropped_noncommon_dates=dropped,
        generated_at=datetime.now(timezone.utc),
    )


def _resample_to_daily(bars: list[MarketBar]) -> list[MarketBar]:
    """Aggregiert eine (intraday-)Bar-Reihe eines Symbols zu Tages-Bars.
    Nur echte (nicht-Gap) Bars tragen bei; ein Handelstag ganz ohne
    echten Bar erzeugt keinen Tages-Bar (siehe ADR-0009, Punkt 1)."""
    real_bars = [b for b in bars if not b.is_gap]
    if not real_bars:
        return []

    by_date: dict[date, list[MarketBar]] = {}
    for bar in real_bars:
        by_date.setdefault(bar.timestamp.date(), []).append(bar)

    symbol = real_bars[0].symbol
    daily_bars: list[MarketBar] = []
    for day in sorted(by_date):
        day_bars = sorted(by_date[day], key=lambda b: b.timestamp)
        daily_bars.append(
            MarketBar(
                symbol=symbol,
                timestamp=datetime.combine(day, time.min, tzinfo=timezone.utc),
                open=day_bars[0].open,
                high=max(b.high for b in day_bars),
                low=min(b.low for b in day_bars),
                close=day_bars[-1].close,
                volume=sum(b.volume for b in day_bars),
                is_gap=False,
            )
        )
    return daily_bars


def _bars_to_frame(bars: list[MarketBar]) -> pd.DataFrame:
    index = pd.DatetimeIndex([b.timestamp for b in bars])
    return pd.DataFrame(
        {
            "open": [b.open for b in bars],
            "high": [b.high for b in bars],
            "low": [b.low for b in bars],
            "close": [b.close for b in bars],
            "volume": [b.volume for b in bars],
        },
        index=index,
    )


def _compute_time_series_features(df: pd.DataFrame) -> pd.DataFrame:
    """Berechnet die 11 zeitreihenbasierten Features (siehe ADR-0009)
    als reine Funktion der Vergangenheit desselben Symbols -- identisches
    Truncation-Prinzip wie workers.feature_engineering._compute_features,
    Fensterlaengen jetzt in Handelstagen statt Stunden."""
    close, volume = df["close"], df["volume"]

    out = pd.DataFrame(index=df.index)
    out["return_1d"] = close.pct_change(1)
    out["return_5d"] = close.pct_change(5)
    out["return_20d"] = close.pct_change(20)

    sma_10 = close.rolling(window=10, min_periods=10).mean()
    sma_50 = close.rolling(window=50, min_periods=50).mean()
    out["sma_ratio_10"] = close / sma_10 - 1
    out["sma_ratio_50"] = close / sma_50 - 1

    out["volatility_20"] = close.pct_change(1).rolling(window=20, min_periods=20).std()
    out["rsi_14"] = _rsi(close, window=14)

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema_12 - ema_26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    out["macd_hist"] = (macd_line - signal_line) / close

    sma_20 = close.rolling(window=20, min_periods=20).mean()
    std_20 = close.rolling(window=20, min_periods=20).std()
    band_width = 4 * std_20  # (sma + 2*std) - (sma - 2*std)
    out["bollinger_pct_b"] = (close - (sma_20 - 2 * std_20)) / band_width

    vol_mean_20 = volume.rolling(window=20, min_periods=20).mean()
    vol_std_20 = volume.rolling(window=20, min_periods=20).std()
    out["volume_zscore_20"] = (volume - vol_mean_20) / vol_std_20

    days_since = pd.Series(df.index, index=df.index).diff().dt.total_seconds() / 86400.0
    out["days_since_last_bar"] = days_since

    return out


def _compute_cross_sectional_labels(
    close_by_symbol: dict[str, pd.Series], symbols: list[str], horizon_days: int, top_n: int
) -> tuple[dict[str, list[int | None]], dict[str, list[float | None]]]:
    """Einzige Stelle, die in die Zukunft schaut (`shift(-horizon_days)`).
    Rang wird PRO TAG ueber alle Symbole des Forward-Returns gebildet;
    Symbole mit Rang <= top_n bekommen label=1, sonst 0. Ist der
    Forward-Preis fuer ein Symbol an einem Tag nicht verfuegbar (Ende
    der Serie -- durch die gemeinsame Ausrichtung identisch fuer alle
    Symbole), ist label=None fuer ALLE Symbole an diesem Tag (siehe
    ADR-0009, Punkt 7)."""
    forward_return_matrix = pd.DataFrame(
        {symbol: close_by_symbol[symbol].shift(-horizon_days) / close_by_symbol[symbol] - 1 for symbol in symbols}
    )
    # rank 1 == highest forward return; ties averaged (rare on real price data)
    fwd_rank = forward_return_matrix.rank(axis=1, ascending=False, method="average")
    is_top_n = fwd_rank <= top_n

    labels: dict[str, list[int | None]] = {symbol: [] for symbol in symbols}
    forward_returns: dict[str, list[float | None]] = {symbol: [] for symbol in symbols}

    for _, row in forward_return_matrix.iterrows():
        row_has_data = row.notna().all()
        for symbol in symbols:
            if not row_has_data:
                labels[symbol].append(None)
                forward_returns[symbol].append(None)
            else:
                idx = row.name
                labels[symbol].append(int(is_top_n.loc[idx, symbol]))
                forward_returns[symbol].append(float(row[symbol]))

    return labels, forward_returns
