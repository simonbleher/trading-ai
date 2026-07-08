"""Worker: data_pipeline.

Contract (siehe docs/agents/worker-contract.md):
    Input-Schema: `DataPipelineInput` — Symbol-Liste, Zeitraum
        (start/end, tz-aware, nicht in der Zukunft), Intervall
        (Phase 2: nur "1h").
    Output-Schema: `DataPipelineOutput` — validierte, chronologisch
        sortierte, duplikatfreie OHLCV-Zeitreihe (`bars`,
        `core.models.domain.MarketBar`) je angefragtem Symbol, plus
        erkannte Zeitluecken (`gaps`, `core.models.domain.DataGap`).
    Validierung: kein NaN in OHLC ohne explizites Luecken-Flag
        (`MarketBar.is_gap`), Volume >= 0, High >= Low, keine
        Zukunfts-Timestamps — alles ueber pydantic-Validatoren auf
        `MarketBar` erzwungen (siehe core/models/domain.py). Verletzt
        ein von der Datenquelle gelieferter Balken diese Regeln (ausser
        NaN, siehe unten), ist das ein lauter Fehler
        (`pydantic.ValidationError`), keine stille Korrektur.

    Aufgabe: Rohdaten (Marktdaten) ueber einen `DataSource`-Adapter
    laden (siehe workers/data_sources/base.py, ADR-0004) und in ein
    validiertes, konsistentes Format bringen. Nur lesender Zugriff auf
    externe Datenquellen — kein Order-Ausfuehrungspfad (siehe
    ADR-0002).

    NaN-Behandlung: eine von der Quelle gelieferte Zeile mit NaN in
    OHLC wird NIE still gedroppt und NIE still gefuellt. Stattdessen
    wird sie zu einem `MarketBar(is_gap=True, ...)` mit allen
    OHLCV-Feldern auf None — sichtbar im Output, kein erfundener Wert.

    Luecken-Erkennung: zusaetzlich zu NaN-Zeilen erkennt diese Pipeline
    zeitliche Spruenge zwischen zwei aufeinanderfolgenden echten Balken
    je Symbol (Differenz > 1 Intervall) und meldet sie als `DataGap` in
    `DataPipelineOutput.gaps`. Das ist eine grobe, kalender-unbewusste
    Schaetzung — sie unterscheidet nicht zwischen regulaerem
    Marktschluss (Wochenende/Feiertag) und einem echten
    Datenqualitaetsproblem. Siehe ADR-0004 fuer die Begruendung, warum
    das fuer Phase 2 akzeptiert ist.

    Normalisierung (keine "Verletzung", sondern regulaerer
    Pipeline-Schritt): Duplikate (gleicher Symbol+Timestamp) werden
    dedupliziert (erstes Vorkommen behalten), Balken werden
    chronologisch sortiert.
"""

from datetime import datetime, timedelta, timezone
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field, field_validator, model_validator

from core.models.domain import DataGap, MarketBar
from workers.data_sources.base import DataSource
from workers.data_sources.yfinance_source import YFinanceDataSource

_INTERVAL_TIMEDELTA: dict[str, timedelta] = {"1h": timedelta(hours=1)}


class DataPipelineInput(BaseModel):
    """Input-Contract fuer data_pipeline."""

    symbols: list[str] = Field(min_length=1)
    start: datetime
    end: datetime
    interval: Literal["1h"] = "1h"

    @field_validator("symbols")
    @classmethod
    def symbols_must_be_uppercase(cls, v: list[str]) -> list[str]:
        for symbol in v:
            if symbol != symbol.upper():
                raise ValueError(f"symbol must be uppercase: {symbol!r}")
        return v

    @field_validator("start", "end")
    @classmethod
    def timestamps_must_be_tz_aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("start/end must be timezone-aware (UTC)")
        return v

    @model_validator(mode="after")
    def start_before_end_and_not_future(self) -> "DataPipelineInput":
        if self.start >= self.end:
            raise ValueError("start must be before end")
        if self.end > datetime.now(timezone.utc):
            raise ValueError("end must not lie in the future")
        return self


class DataPipelineOutput(BaseModel):
    """Output-Contract fuer data_pipeline. Immer verifizierbar (schema-
    validierte Balken- und Luecken-Listen)."""

    symbols: list[str]
    interval: str
    requested_start: datetime
    requested_end: datetime
    source: str
    fetched_at: datetime
    bars: list[MarketBar]
    gaps: list[DataGap]

    @model_validator(mode="after")
    def bars_sorted_and_deduplicated_per_symbol(self) -> "DataPipelineOutput":
        last_seen: dict[str, datetime] = {}
        for bar in self.bars:
            prev = last_seen.get(bar.symbol)
            if prev is not None:
                if bar.timestamp == prev:
                    raise ValueError(f"duplicate timestamp for {bar.symbol}: {bar.timestamp}")
                if bar.timestamp < prev:
                    raise ValueError(f"bars for {bar.symbol} are not chronologically sorted")
            last_seen[bar.symbol] = bar.timestamp
        return self


def run(payload: DataPipelineInput, source: DataSource | None = None) -> DataPipelineOutput:
    """Stateless Entry Point: validierter Input -> validierter Output.

    `source` erlaubt Dependency Injection (z. B. ein Fake in Tests statt
    echter yfinance-Netzwerk-Calls). Default: `YFinanceDataSource()`.
    """
    source = source or YFinanceDataSource()
    fetched_at = datetime.now(timezone.utc)

    all_bars: list[MarketBar] = []
    all_gaps: list[DataGap] = []
    for symbol in payload.symbols:
        raw = source.fetch(symbol, payload.start, payload.end, payload.interval)
        bars = _normalize(symbol, raw)
        all_bars.extend(bars)
        all_gaps.extend(_detect_gaps(symbol, bars, payload.interval))

    return DataPipelineOutput(
        symbols=payload.symbols,
        interval=payload.interval,
        requested_start=payload.start,
        requested_end=payload.end,
        source=source.name,
        fetched_at=fetched_at,
        bars=all_bars,
        gaps=all_gaps,
    )


def _normalize(symbol: str, raw: pd.DataFrame) -> list[MarketBar]:
    """Baut aus einem rohen DataSource-DataFrame eine chronologisch
    sortierte, duplikatfreie Liste von `MarketBar`.

    Erwartet einen tz-aware UTC-DatetimeIndex und die Spalten open,
    high, low, close, volume (Vertrag von `DataSource.fetch`, siehe
    workers/data_sources/base.py). Zeilen mit NaN in OHLC werden zu
    is_gap=True-Balken ohne Werte, nie still gedroppt oder gefuellt.
    """
    if raw.empty:
        return []

    if raw.index.tz is None:
        raise ValueError(f"DataSource contract violation for {symbol!r}: index is not tz-aware")

    deduplicated = raw[~raw.index.duplicated(keep="first")].sort_index()

    bars: list[MarketBar] = []
    for ts, row in deduplicated.iterrows():
        ohlc = (row["open"], row["high"], row["low"], row["close"])
        has_nan = any(pd.isna(v) for v in ohlc) or pd.isna(row["volume"])
        if has_nan:
            bars.append(MarketBar(symbol=symbol, timestamp=ts.to_pydatetime(), is_gap=True))
        else:
            bars.append(
                MarketBar(
                    symbol=symbol,
                    timestamp=ts.to_pydatetime(),
                    open=float(row["open"]),
                    high=float(row["high"]),
                    low=float(row["low"]),
                    close=float(row["close"]),
                    volume=float(row["volume"]),
                    is_gap=False,
                )
            )
    return bars


def _detect_gaps(symbol: str, bars: list[MarketBar], interval: str) -> list[DataGap]:
    """Meldet Zeitspruenge > 1 Intervall zwischen aufeinanderfolgenden
    echten (nicht is_gap) Balken. Grobe, kalender-unbewusste Schaetzung
    (siehe ADR-0004) — kein Ersatz fuer eine Trading-Calendar-Pruefung."""
    step = _INTERVAL_TIMEDELTA[interval]
    real_bars = [b for b in bars if not b.is_gap]

    gaps: list[DataGap] = []
    for prev_bar, next_bar in zip(real_bars, real_bars[1:]):
        delta = next_bar.timestamp - prev_bar.timestamp
        if delta > step:
            missing = int(delta / step) - 1
            gaps.append(
                DataGap(
                    symbol=symbol,
                    after=prev_bar.timestamp,
                    before=next_bar.timestamp,
                    missing_intervals=max(missing, 1),
                )
            )
    return gaps
