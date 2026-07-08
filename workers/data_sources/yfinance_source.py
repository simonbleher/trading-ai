"""yfinance-Implementierung des DataSource-Adapter-Interfaces.

Contract:
    Siehe ADR-0004 fuer die vollstaendige Begruendung. Kurzfassung:
    yfinance liefert 1h-Intraday-Daten nur ca. 730 Tage zurueck (harte,
    empirisch bekannte Grenze der kostenlosen Yahoo-Finance-API). Diese
    Klasse prueft das explizit vor jedem Abruf und wirft eine laute
    `DataSourceError`, statt still eine leere/unvollstaendige Antwort
    zurueckzugeben.

    `fetch()` normalisiert nur Spaltennamen (lowercase) und Zeitzone
    (UTC) — inhaltliche Validierung/Luecken-Behandlung passiert in
    workers/data_pipeline.py, nicht hier.
"""

from datetime import datetime, timedelta, timezone

import pandas as pd
import yfinance as yf

from workers.data_sources.base import DataSource, DataSourceError

_YFINANCE_1H_LOOKBACK_LIMIT = timedelta(days=730)
_SUPPORTED_INTERVALS = {"1h"}
_OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]


class YFinanceDataSource(DataSource):
    """Adapter fuer die kostenlose yfinance/Yahoo-Finance-API."""

    name = "yfinance"

    def fetch(self, symbol: str, start: datetime, end: datetime, interval: str) -> pd.DataFrame:
        if interval not in _SUPPORTED_INTERVALS:
            raise DataSourceError(
                f"YFinanceDataSource unterstuetzt Intervall {interval!r} nicht "
                f"(unterstuetzt: {sorted(_SUPPORTED_INTERVALS)})"
            )

        oldest_allowed = datetime.now(timezone.utc) - _YFINANCE_1H_LOOKBACK_LIMIT
        if start < oldest_allowed:
            raise DataSourceError(
                f"yfinance liefert 1h-Daten nur ca. {_YFINANCE_1H_LOOKBACK_LIMIT.days} Tage "
                f"zurueck; angefragter Start {start.isoformat()} liegt vor "
                f"{oldest_allowed.isoformat()}. Siehe ADR-0004 fuer Begruendung und "
                f"Alternativen (z. B. bezahlter Intraday-Anbieter)."
            )

        try:
            raw = yf.Ticker(symbol).history(start=start, end=end, interval=interval, auto_adjust=False)
        except Exception as exc:  # yfinance wirft diverse, undokumentierte Exception-Typen
            raise DataSourceError(f"yfinance-Abruf fuer {symbol!r} fehlgeschlagen: {exc}") from exc

        if raw.empty:
            return pd.DataFrame(columns=_OHLCV_COLUMNS).set_axis(
                pd.DatetimeIndex([], tz="UTC"), axis=0
            )

        raw = raw.rename(columns=str.lower)
        if raw.index.tz is None:
            raw.index = raw.index.tz_localize("UTC")
        else:
            raw.index = raw.index.tz_convert("UTC")

        return raw[_OHLCV_COLUMNS]
