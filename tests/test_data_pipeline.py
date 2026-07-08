"""Tests fuer workers.data_pipeline.

Laeuft komplett offline ueber eine FakeDataSource (implementiert das
workers.data_sources.base.DataSource-Interface) — kein Netzwerk-Call,
kein echtes yfinance in diesen Tests (siehe CLAUDE.md: Tests muessen
offline und reproduzierbar laufen). Der yfinance-Adapter selbst wird
separat in tests/test_yfinance_source.py getestet.
"""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from core.models.domain import MarketBar
from workers.data_pipeline import DataPipelineInput, DataPipelineOutput, run
from workers.data_sources.base import DataSource

NOW = datetime.now(timezone.utc)
T0 = (NOW - timedelta(days=5)).replace(minute=0, second=0, microsecond=0)


def make_raw(rows: list[tuple]) -> pd.DataFrame:
    """rows: Liste von (timestamp, open, high, low, close, volume)."""
    index = pd.DatetimeIndex([r[0] for r in rows], tz="UTC")
    return pd.DataFrame(
        {
            "open": [r[1] for r in rows],
            "high": [r[2] for r in rows],
            "low": [r[3] for r in rows],
            "close": [r[4] for r in rows],
            "volume": [r[5] for r in rows],
        },
        index=index,
    )


class FakeDataSource(DataSource):
    name = "fake"

    def __init__(self, frames: dict[str, pd.DataFrame]) -> None:
        self._frames = frames

    def fetch(self, symbol, start, end, interval) -> pd.DataFrame:
        return self._frames[symbol]


def make_input(**overrides) -> DataPipelineInput:
    defaults = dict(symbols=["AAPL"], start=T0, end=T0 + timedelta(hours=10))
    defaults.update(overrides)
    return DataPipelineInput(**defaults)


# --- DataPipelineInput ---


def test_input_symbols_must_be_uppercase():
    with pytest.raises(ValidationError):
        make_input(symbols=["aapl"])


def test_input_requires_at_least_one_symbol():
    with pytest.raises(ValidationError):
        make_input(symbols=[])


def test_input_start_must_be_before_end():
    with pytest.raises(ValidationError):
        make_input(start=T0 + timedelta(hours=10), end=T0)


def test_input_end_must_not_be_in_the_future():
    with pytest.raises(ValidationError):
        make_input(end=NOW + timedelta(days=1))


def test_input_timestamps_must_be_tz_aware():
    with pytest.raises(ValidationError):
        make_input(start=T0.replace(tzinfo=None))


# --- run() core behaviour ---


def test_run_returns_bars_for_continuous_data():
    rows = [
        (T0, 100.0, 101.0, 99.0, 100.5, 1000),
        (T0 + timedelta(hours=1), 100.5, 102.0, 100.0, 101.5, 1100),
        (T0 + timedelta(hours=2), 101.5, 103.0, 101.0, 102.5, 1200),
    ]
    source = FakeDataSource({"AAPL": make_raw(rows)})

    output = run(make_input(), source=source)

    assert isinstance(output, DataPipelineOutput)
    assert len(output.bars) == 3
    assert all(isinstance(b, MarketBar) for b in output.bars)
    assert all(not b.is_gap for b in output.bars)
    assert output.gaps == []
    assert output.source == "fake"


def test_run_sorts_bars_chronologically_even_if_source_returns_unsorted():
    rows = [
        (T0 + timedelta(hours=2), 101.5, 103.0, 101.0, 102.5, 1200),
        (T0, 100.0, 101.0, 99.0, 100.5, 1000),
        (T0 + timedelta(hours=1), 100.5, 102.0, 100.0, 101.5, 1100),
    ]
    source = FakeDataSource({"AAPL": make_raw(rows)})

    output = run(make_input(), source=source)

    timestamps = [b.timestamp for b in output.bars]
    assert timestamps == sorted(timestamps)


def test_run_drops_duplicate_timestamps_keeping_first():
    rows = [
        (T0, 100.0, 101.0, 99.0, 100.5, 1000),
        (T0, 999.0, 999.0, 999.0, 999.0, 999),  # duplicate timestamp, should be dropped
        (T0 + timedelta(hours=1), 100.5, 102.0, 100.0, 101.5, 1100),
    ]
    source = FakeDataSource({"AAPL": make_raw(rows)})

    output = run(make_input(), source=source)

    assert len(output.bars) == 2
    assert output.bars[0].open == 100.0


def test_run_converts_nan_row_to_explicit_gap_bar_without_dropping_it():
    rows = [
        (T0, 100.0, 101.0, 99.0, 100.5, 1000),
        (T0 + timedelta(hours=1), np.nan, np.nan, np.nan, np.nan, np.nan),
        (T0 + timedelta(hours=2), 101.5, 103.0, 101.0, 102.5, 1200),
    ]
    source = FakeDataSource({"AAPL": make_raw(rows)})

    output = run(make_input(), source=source)

    assert len(output.bars) == 3
    gap_bar = output.bars[1]
    assert gap_bar.is_gap is True
    assert gap_bar.open is None
    assert gap_bar.volume is None


def test_run_detects_time_gap_between_consecutive_real_bars():
    rows = [
        (T0, 100.0, 101.0, 99.0, 100.5, 1000),
        (T0 + timedelta(hours=4), 100.5, 102.0, 100.0, 101.5, 1100),  # 3 missing hourly bars
    ]
    source = FakeDataSource({"AAPL": make_raw(rows)})

    output = run(make_input(), source=source)

    assert len(output.gaps) == 1
    gap = output.gaps[0]
    assert gap.symbol == "AAPL"
    assert gap.after == T0
    assert gap.before == T0 + timedelta(hours=4)
    assert gap.missing_intervals == 3


def test_run_nan_row_also_produces_time_gap_between_surrounding_real_bars():
    rows = [
        (T0, 100.0, 101.0, 99.0, 100.5, 1000),
        (T0 + timedelta(hours=1), np.nan, np.nan, np.nan, np.nan, np.nan),
        (T0 + timedelta(hours=2), 101.5, 103.0, 101.0, 102.5, 1200),
    ]
    source = FakeDataSource({"AAPL": make_raw(rows)})

    output = run(make_input(), source=source)

    # the gap-bar itself is excluded from the interval math (it is not a
    # "real" bar), so the two surrounding real bars are 2 intervals apart
    # and that jump is correctly reported as a DataGap
    assert len(output.gaps) == 1
    assert output.gaps[0].after == T0
    assert output.gaps[0].before == T0 + timedelta(hours=2)
    assert output.gaps[0].missing_intervals == 1


def test_run_aggregates_multiple_symbols_into_flat_lists():
    rows_a = [(T0, 100.0, 101.0, 99.0, 100.5, 1000)]
    rows_b = [(T0, 50.0, 51.0, 49.0, 50.5, 500)]
    source = FakeDataSource({"AAPL": make_raw(rows_a), "MSFT": make_raw(rows_b)})

    output = run(make_input(symbols=["AAPL", "MSFT"]), source=source)

    symbols_in_bars = {b.symbol for b in output.bars}
    assert symbols_in_bars == {"AAPL", "MSFT"}


def test_run_raises_on_tz_naive_source_output():
    raw = make_raw([(T0, 100.0, 101.0, 99.0, 100.5, 1000)])
    raw.index = raw.index.tz_localize(None)
    source = FakeDataSource({"AAPL": raw})

    with pytest.raises(ValueError, match="tz-aware"):
        run(make_input(), source=source)


def test_run_empty_source_result_yields_no_bars():
    empty = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    empty.index = pd.DatetimeIndex([], tz="UTC")
    source = FakeDataSource({"AAPL": empty})

    output = run(make_input(), source=source)

    assert output.bars == []
    assert output.gaps == []


# --- DataPipelineOutput belt-and-suspenders validator ---


def test_output_rejects_unsorted_bars_on_direct_construction():
    bars = [
        MarketBar(symbol="AAPL", timestamp=T0 + timedelta(hours=1), open=1, high=1, low=1, close=1, volume=1),
        MarketBar(symbol="AAPL", timestamp=T0, open=1, high=1, low=1, close=1, volume=1),
    ]
    with pytest.raises(ValidationError):
        DataPipelineOutput(
            symbols=["AAPL"],
            interval="1h",
            requested_start=T0,
            requested_end=T0 + timedelta(hours=2),
            source="fake",
            fetched_at=NOW,
            bars=bars,
            gaps=[],
        )


def test_output_rejects_duplicate_timestamps_on_direct_construction():
    bars = [
        MarketBar(symbol="AAPL", timestamp=T0, open=1, high=1, low=1, close=1, volume=1),
        MarketBar(symbol="AAPL", timestamp=T0, open=2, high=2, low=2, close=2, volume=2),
    ]
    with pytest.raises(ValidationError):
        DataPipelineOutput(
            symbols=["AAPL"],
            interval="1h",
            requested_start=T0,
            requested_end=T0 + timedelta(hours=2),
            source="fake",
            fetched_at=NOW,
            bars=bars,
            gaps=[],
        )
