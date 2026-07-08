"""End-to-End-Integrationstest: workers.data_pipeline.run() zusammen mit
dem echten YFinanceDataSource-Adapter, aber offline gegen die
gespeicherte Fixture (tests/fixtures/yfinance_aapl_1h_raw.csv) statt
Live-yfinance. Prueft, dass beide Bausteine zusammen ein reales,
lueckenhaftes 10-Tage-Sample (echter yfinance-Export, enthaelt zwei
natuerliche Wochenend-Luecken) korrekt in validierte MarketBar/DataGap
umwandeln — kein Netzwerk-Call, deterministisch reproduzierbar.
"""

from datetime import timedelta, timezone
from pathlib import Path

import pandas as pd

from workers.data_pipeline import DataPipelineInput, run
from workers.data_sources import yfinance_source as yfs
from workers.data_sources.yfinance_source import YFinanceDataSource

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "yfinance_aapl_1h_raw.csv"


class _FakeTicker:
    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df

    def history(self, **kwargs):
        return self._df


def test_pipeline_with_real_yfinance_adapter_detects_weekend_gaps(monkeypatch):
    raw = pd.read_csv(FIXTURE_PATH, index_col=0, parse_dates=True)
    monkeypatch.setattr(yfs.yf, "Ticker", lambda symbol: _FakeTicker(raw))

    first_ts = raw.index[0].to_pydatetime()
    last_ts = raw.index[-1].to_pydatetime()
    payload = DataPipelineInput(
        symbols=["AAPL"],
        start=first_ts - timedelta(hours=1),
        end=last_ts + timedelta(hours=1),
        interval="1h",
    )

    output = run(payload, source=YFinanceDataSource())

    assert output.source == "yfinance"
    assert len(output.bars) == len(raw)
    assert all(not b.is_gap for b in output.bars)
    # ten calendar days of hourly bars span two weekends -> at least two
    # detected time gaps (market-closed periods, not calendar-aware, see
    # ADR-0004)
    assert len(output.gaps) >= 2
    for gap in output.gaps:
        assert gap.symbol == "AAPL"
        assert gap.before > gap.after
        assert gap.missing_intervals >= 1


def test_pipeline_bars_are_chronologically_sorted_and_utc(monkeypatch):
    raw = pd.read_csv(FIXTURE_PATH, index_col=0, parse_dates=True)
    monkeypatch.setattr(yfs.yf, "Ticker", lambda symbol: _FakeTicker(raw))

    first_ts = raw.index[0].to_pydatetime()
    last_ts = raw.index[-1].to_pydatetime()
    payload = DataPipelineInput(
        symbols=["AAPL"],
        start=first_ts - timedelta(hours=1),
        end=last_ts + timedelta(hours=1),
        interval="1h",
    )

    output = run(payload, source=YFinanceDataSource())

    timestamps = [b.timestamp for b in output.bars]
    assert timestamps == sorted(timestamps)
    assert all(ts.tzinfo == timezone.utc for ts in timestamps)
