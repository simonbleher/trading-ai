"""Tests fuer workers.data_sources.yfinance_source.YFinanceDataSource.

Laeuft komplett offline: `yf.Ticker` wird monkeypatched, damit
`.history()` eine aus tests/fixtures/yfinance_aapl_1h_raw.csv geladene
Fixture zurueckgibt statt einen echten Netzwerk-Call zu machen (siehe
CLAUDE.md: Tests muessen offline und reproduzierbar laufen). Die
Fixture ist ein echter, einmalig gezogener yfinance-Rohexport (10 Tage
AAPL, 1h-Intervall, enthaelt eine natuerliche Wochenend-Luecke).
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from workers.data_sources import yfinance_source as yfs
from workers.data_sources.base import DataSourceError
from workers.data_sources.yfinance_source import YFinanceDataSource

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "yfinance_aapl_1h_raw.csv"
NOW = datetime.now(timezone.utc)


class _FakeTicker:
    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df

    def history(self, **kwargs):
        return self._df


def _load_fixture() -> pd.DataFrame:
    return pd.read_csv(FIXTURE_PATH, index_col=0, parse_dates=True)


def test_fetch_normalizes_columns_to_lowercase_ohlcv(monkeypatch):
    raw = _load_fixture()
    monkeypatch.setattr(yfs.yf, "Ticker", lambda symbol: _FakeTicker(raw))

    source = YFinanceDataSource()
    df = source.fetch("AAPL", start=NOW - timedelta(days=10), end=NOW, interval="1h")

    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert len(df) == len(raw)


def test_fetch_converts_index_to_utc(monkeypatch):
    raw = _load_fixture()
    assert str(raw.index.tz) != "UTC"
    monkeypatch.setattr(yfs.yf, "Ticker", lambda symbol: _FakeTicker(raw))

    source = YFinanceDataSource()
    df = source.fetch("AAPL", start=NOW - timedelta(days=10), end=NOW, interval="1h")

    assert str(df.index.tz) == "UTC"


def test_fetch_handles_tz_naive_fixture(monkeypatch):
    raw = _load_fixture()
    raw = raw.tz_localize(None)
    monkeypatch.setattr(yfs.yf, "Ticker", lambda symbol: _FakeTicker(raw))

    source = YFinanceDataSource()
    df = source.fetch("AAPL", start=NOW - timedelta(days=10), end=NOW, interval="1h")

    assert str(df.index.tz) == "UTC"


def test_fetch_rejects_unsupported_interval():
    source = YFinanceDataSource()
    with pytest.raises(DataSourceError):
        source.fetch("AAPL", start=NOW - timedelta(days=1), end=NOW, interval="1d")


def test_fetch_rejects_start_beyond_730_day_limit():
    source = YFinanceDataSource()
    with pytest.raises(DataSourceError, match="730"):
        source.fetch("AAPL", start=NOW - timedelta(days=800), end=NOW, interval="1h")


def test_fetch_wraps_network_errors_as_data_source_error(monkeypatch):
    class _BoomTicker:
        def history(self, **kwargs):
            raise RuntimeError("network is down")

    monkeypatch.setattr(yfs.yf, "Ticker", lambda symbol: _BoomTicker())

    source = YFinanceDataSource()
    with pytest.raises(DataSourceError):
        source.fetch("AAPL", start=NOW - timedelta(days=1), end=NOW, interval="1h")


def test_fetch_returns_empty_frame_with_correct_columns_when_no_data(monkeypatch):
    empty = pd.DataFrame()
    monkeypatch.setattr(yfs.yf, "Ticker", lambda symbol: _FakeTicker(empty))

    source = YFinanceDataSource()
    df = source.fetch("AAPL", start=NOW - timedelta(days=1), end=NOW, interval="1h")

    assert df.empty
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
