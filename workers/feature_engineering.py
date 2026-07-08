"""Worker: feature_engineering.

Contract (siehe docs/agents/worker-contract.md, ADR-0005):
    Input-Schema: `FeatureEngineeringInput` -- Bars eines einzelnen
        Symbols (Output von workers.data_pipeline), Horizont in echten
        Bars, neutrale-Zone-Schwelle in bps.
    Output-Schema: `FeatureEngineeringOutput` -- Liste von
        `core.models.domain.FeatureRow` (Features + Label + Forward-
        Return), plus Metadaten (Feature-Namen, uebersprungene
        Gap-/Warmup-/Degenerate-Bars).
    Validierung: alle Bars gehoeren zu genau einem Symbol und sind
        chronologisch sortiert/duplikatfrei (siehe
        `FeatureEngineeringInput`); jede `FeatureRow` traegt exakt die
        in `feature_names` deklarierten Keys, alle Feature-/Forward-
        Return-Werte sind endlich (siehe `core.models.domain.FeatureRow`).

    Aufgabe: deterministische, look-ahead-sichere Transformation eines
    validierten MarketBar-Stroms in ein kleines (13), interpretierbares
    Feature-Set plus binaeres Klassifikations-Label (steigt/faellt ueber
    `horizon_bars` echte Bars, mit kosten-basierter neutraler Zone).
    Siehe ADR-0005 fuer die vollstaendige Begruendung von Feature-Set,
    Zielhorizont, Gap-Handling und Truncation-Sicherheit.

    Look-ahead-Schutz: jedes Feature ist eine reine Funktion von
    `bars[0..t]` -- ausschliesslich rueckwaertsgerichtete
    Rolling-/EWM-/Diff-Operationen (nie ein negativer `shift`-Offset,
    nie `center=True`). Truncation-Tests in
    tests/test_feature_engineering.py beweisen das empirisch: Feature(t)
    ist identisch, unabhaengig davon, ob Bars nach `t` existieren.

    Label-Leakage: `label`/`forward_return` werden ausschliesslich in
    `_compute_labels` berechnet (einzige Stelle, die `shift(-horizon)`
    verwendet); `_compute_features` haengt niemals von dieser Funktion
    ab. Struktureller Schutz zusaetzlich ueber getrennte Felder in
    `core.models.domain.FeatureRow`.

    Gap-Handling: `is_gap=True`-Bars tragen keine OHLCV-Werte (ADR-0004)
    und werden vor jeder Berechnung entfernt -- es wird nie eine
    FeatureRow fuer einen Gap-Bar erzeugt, und Rolling-Fenster zaehlen
    ausschliesslich echte Bars (keine NaN-Propagierung). Die dadurch
    verlorene Kalenderzeit-Information wird explizit als
    `hours_since_last_bar`-Feature zurueckgegeben.
"""

from datetime import datetime, timezone

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator

from core.models.domain import FeatureRow, MarketBar

WARMUP_BARS = 50  # laengstes Rolling-Fenster (SMA-50), siehe ADR-0005
_BPS = 10_000.0

FEATURE_NAMES: tuple[str, ...] = (
    "return_1h",
    "return_4h",
    "return_24h",
    "sma_ratio_10",
    "sma_ratio_50",
    "volatility_20",
    "rsi_14",
    "macd_hist",
    "bollinger_pct_b",
    "volume_zscore_20",
    "high_low_range_pct",
    "close_open_pct",
    "hours_since_last_bar",
)


class FeatureEngineeringInput(BaseModel):
    """Input-Contract fuer feature_engineering (siehe ADR-0005)."""

    bars: list[MarketBar] = Field(min_length=1)
    horizon_bars: int = Field(gt=0, default=6)
    neutral_zone_bps: float = Field(ge=0, default=30.0)

    @model_validator(mode="after")
    def bars_single_symbol_sorted_and_deduplicated(self) -> "FeatureEngineeringInput":
        symbols = {b.symbol for b in self.bars}
        if len(symbols) != 1:
            raise ValueError(f"bars must belong to exactly one symbol, got {sorted(symbols)}")
        timestamps = [b.timestamp for b in self.bars]
        if len(timestamps) != len(set(timestamps)):
            raise ValueError("bars must not contain duplicate timestamps")
        if timestamps != sorted(timestamps):
            raise ValueError("bars must be chronologically sorted")
        return self


class FeatureEngineeringOutput(BaseModel):
    """Output-Contract fuer feature_engineering. Immer verifizierbar
    (schema-validierte Feature-/Label-Zeilen, siehe ADR-0005)."""

    symbol: str
    horizon_bars: int
    neutral_zone_bps: float
    feature_names: list[str]
    rows: list[FeatureRow]
    gap_bars_skipped: int = Field(ge=0)
    warmup_bars_skipped: int = Field(ge=0)
    non_finite_rows_skipped: int = Field(ge=0, default=0)
    generated_at: datetime

    @model_validator(mode="after")
    def rows_match_declared_feature_names(self) -> "FeatureEngineeringOutput":
        expected = set(self.feature_names)
        for row in self.rows:
            if set(row.features.keys()) != expected:
                raise ValueError(
                    f"row at {row.timestamp} has feature keys {sorted(row.features.keys())}, "
                    f"expected {sorted(expected)}"
                )
        return self


def run(payload: FeatureEngineeringInput) -> FeatureEngineeringOutput:
    """Stateless Entry Point: validierter Input -> validierter Output."""
    symbol = payload.bars[0].symbol
    real_bars = [b for b in payload.bars if not b.is_gap]
    gap_bars_skipped = len(payload.bars) - len(real_bars)

    if len(real_bars) <= WARMUP_BARS:
        return FeatureEngineeringOutput(
            symbol=symbol,
            horizon_bars=payload.horizon_bars,
            neutral_zone_bps=payload.neutral_zone_bps,
            feature_names=list(FEATURE_NAMES),
            rows=[],
            gap_bars_skipped=gap_bars_skipped,
            warmup_bars_skipped=len(real_bars),
            generated_at=datetime.now(timezone.utc),
        )

    df = _bars_to_frame(real_bars)
    features_df = _compute_features(df)
    labels, forward_returns = _compute_labels(df["close"], payload.horizon_bars, payload.neutral_zone_bps)

    rows: list[FeatureRow] = []
    non_finite_rows_skipped = 0
    for i in range(WARMUP_BARS, len(df)):
        feature_values = {name: float(features_df.iloc[i][name]) for name in FEATURE_NAMES}
        if not all(np.isfinite(v) for v in feature_values.values()):
            non_finite_rows_skipped += 1
            continue
        rows.append(
            FeatureRow(
                symbol=symbol,
                timestamp=df.index[i].to_pydatetime(),
                features=feature_values,
                label=labels[i],
                forward_return=forward_returns[i],
            )
        )

    return FeatureEngineeringOutput(
        symbol=symbol,
        horizon_bars=payload.horizon_bars,
        neutral_zone_bps=payload.neutral_zone_bps,
        feature_names=list(FEATURE_NAMES),
        rows=rows,
        gap_bars_skipped=gap_bars_skipped,
        warmup_bars_skipped=WARMUP_BARS,
        non_finite_rows_skipped=non_finite_rows_skipped,
        generated_at=datetime.now(timezone.utc),
    )


def _bars_to_frame(bars: list[MarketBar]) -> pd.DataFrame:
    """Baut einen OHLCV-DataFrame aus einer Liste echter (nicht-Gap)
    Bars. Reihenfolge/Eindeutigkeit ist bereits durch
    `FeatureEngineeringInput` erzwungen."""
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


def _compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Berechnet alle 13 Features (siehe ADR-0005) als reine Funktion
    der Vergangenheit: ausschliesslich `rolling`, `ewm`, `diff`,
    `pct_change` mit Default-Ausrichtung (rueckwaertsgerichtet, kein
    `center=True`, kein negativer `shift`). Der Wert an Zeile `i` haengt
    dadurch strukturell nie von Zeilen `> i` ab."""
    close, open_, high, low, volume = df["close"], df["open"], df["high"], df["low"], df["volume"]

    out = pd.DataFrame(index=df.index)
    out["return_1h"] = close.pct_change(1)
    out["return_4h"] = close.pct_change(4)
    out["return_24h"] = close.pct_change(24)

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

    out["high_low_range_pct"] = (high - low) / close
    out["close_open_pct"] = (close - open_) / open_

    hours_since = pd.Series(df.index, index=df.index).diff().dt.total_seconds() / 3600.0
    out["hours_since_last_bar"] = hours_since

    return out


def _rsi(close: pd.Series, window: int) -> pd.Series:
    """Kausaler RSI: Durchschnitt von Gain/Loss ueber ein rueckwaerts-
    gerichtetes Rolling-Fenster (kein Wilder-Smoothing-Rekursions-
    Sonderfall noetig, da `rolling().mean()` bereits rein rueckwaerts-
    gerichtet ist)."""
    delta = close.diff(1)
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=window, min_periods=window).mean()
    avg_loss = loss.rolling(window=window, min_periods=window).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def _compute_labels(
    close: pd.Series, horizon_bars: int, neutral_zone_bps: float
) -> tuple[list[int | None], list[float | None]]:
    """Einzige Stelle im Worker, die in die Zukunft schaut
    (`shift(-horizon_bars)`) -- ausschliesslich fuer Label/Forward-
    Return, nie fuer `_compute_features`. Label ist `None` (aus
    Training/Evaluation ausgeschlossen), wenn kein Forward-Preis
    verfuegbar ist (Ende der Serie) oder die Bewegung kleiner als die
    kosten-basierte neutrale Zone ist (siehe ADR-0005)."""
    forward_close = close.shift(-horizon_bars)
    forward_return = forward_close / close - 1
    threshold = neutral_zone_bps / _BPS

    labels: list[int | None] = []
    returns: list[float | None] = []
    for r in forward_return:
        if pd.isna(r):
            labels.append(None)
            returns.append(None)
        elif abs(r) < threshold:
            labels.append(None)
            returns.append(float(r))
        else:
            labels.append(1 if r > 0 else 0)
            returns.append(float(r))
    return labels, returns
