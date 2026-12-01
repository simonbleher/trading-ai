"""Tests fuer workers.feature_engineering.

Deckt die Projektvorgaben aus CLAUDE.md ab, die fuer Phase 3 nicht
verhandelbar sind (siehe ADR-0005 fuer die volle Begruendung):

1. Look-ahead-Schutz: Truncation-Tests beweisen, dass Feature(t)
   identisch ist, unabhaengig davon, ob Bars nach `t` existieren.
2. Label-Leakage ist strukturell unmoeglich (getrennte Felder, eigene
   Berechnungsfunktion).
3. Klassifikations-Target: binaer + kosten-basierte neutrale Zone.
4. `is_gap=True`-Bars: dokumentierte Regel, kein NaN, kein Look-ahead
   durchs Gap-Handling; Rolling-Fenster zaehlen echte Bars, nicht
   Kalender-Slots.

Laeuft komplett offline mit synthetisch generierten Bars (kein
Netzwerk-Call, deterministisch reproduzierbar, siehe CLAUDE.md).
"""

import math
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from core.models.domain import MarketBar
from workers.feature_engineering import (
    FEATURE_NAMES,
    WARMUP_BARS,
    FeatureEngineeringInput,
    FeatureEngineeringOutput,
    run,
)

T0 = datetime(2026, 1, 5, 9, 0, tzinfo=timezone.utc)  # Monday, arbitrary fixed anchor


def _bar(symbol: str, ts: datetime, price: float, volume: float) -> MarketBar:
    return MarketBar(
        symbol=symbol,
        timestamp=ts,
        open=price - 0.05,
        high=price + 0.3,
        low=price - 0.3,
        close=price,
        volume=volume,
        is_gap=False,
    )


def bars_from_prices(prices: list[float], start: datetime = T0, symbol: str = "AAPL") -> list[MarketBar]:
    """Baut eine luecken-freie, stuendliche MarketBar-Reihe aus einer
    festen Preisliste (deterministisch, keine Zufallskomponente)."""
    return [
        _bar(symbol, start + timedelta(hours=i), p, 1000.0 + (i % 7) * 50.0) for i, p in enumerate(prices)
    ]


def wave_prices(n: int) -> list[float]:
    """Preisreihe mit echtem Rauschen (nicht flach/linear), damit
    Rolling-Std/Varianz-basierte Features (volatility, RSI, Bollinger,
    Volumen-Zscore) nie degenerieren (Nenner = 0)."""
    return [100.0 + math.sin(k / 5.0) * 5.0 + k * 0.05 for k in range(n)]


def make_bars(n: int, symbol: str = "AAPL") -> list[MarketBar]:
    return bars_from_prices(wave_prices(n), symbol=symbol)


def make_input(bars: list[MarketBar], **overrides) -> FeatureEngineeringInput:
    defaults: dict = dict(bars=bars)
    defaults.update(overrides)
    return FeatureEngineeringInput(**defaults)


def insert_gap_after(bars: list[MarketBar], index: int) -> list[MarketBar]:
    """Fuegt direkt nach `bars[index]` einen `is_gap=True`-Bar ein und
    verschiebt alle nachfolgenden Bars um +1h. Die Preise/Reihenfolge
    der echten Bars bleiben unveraendert -- nur die Lueckenstelle im
    Zeitstempel-Raster aendert sich."""
    before = bars[: index + 1]
    after = bars[index + 1 :]
    gap_ts = before[-1].timestamp + timedelta(hours=1)
    gap_bar = MarketBar(symbol=before[-1].symbol, timestamp=gap_ts, is_gap=True)
    shifted_after = [
        MarketBar(
            symbol=b.symbol,
            timestamp=b.timestamp + timedelta(hours=1),
            open=b.open,
            high=b.high,
            low=b.low,
            close=b.close,
            volume=b.volume,
            is_gap=False,
        )
        for b in after
    ]
    return before + [gap_bar] + shifted_after


def with_forced_forward_return(
    bars: list[MarketBar], at_index: int, horizon: int, pct_return: float
) -> list[MarketBar]:
    """Ueberschreibt ausschliesslich den Bar bei `at_index + horizon`,
    sodass sein Close relativ zu `bars[at_index].close` exakt
    `pct_return` betraegt. Alle anderen Bars (inkl. `at_index` selbst)
    bleiben unveraendert -- insbesondere die Vergangenheit von
    `at_index`, deren Rolling-Fenster dadurch nicht gestoert wird."""
    bars = list(bars)
    base_close = bars[at_index].close
    target_close = base_close * (1 + pct_return)
    target_ts = bars[at_index + horizon].timestamp
    volume = bars[at_index + horizon].volume
    bars[at_index + horizon] = _bar(bars[at_index].symbol, target_ts, target_close, volume)
    return bars


# --- FeatureEngineeringInput validation ---


def test_input_requires_at_least_one_bar():
    with pytest.raises(ValidationError):
        FeatureEngineeringInput(bars=[])


def test_input_requires_exactly_one_symbol():
    bars = make_bars(5) + [_bar("MSFT", T0 + timedelta(hours=5), 50.0, 500.0)]
    with pytest.raises(ValidationError, match="exactly one symbol"):
        make_input(bars)


def test_input_rejects_duplicate_timestamps():
    bars = make_bars(5)
    bars[1] = _bar("AAPL", bars[0].timestamp, 999.0, 1.0)
    with pytest.raises(ValidationError, match="duplicate timestamps"):
        make_input(bars)


def test_input_rejects_unsorted_bars():
    bars = make_bars(5)
    bars[0], bars[1] = bars[1], bars[0]
    with pytest.raises(ValidationError, match="chronologically sorted"):
        make_input(bars)


def test_input_horizon_bars_must_be_positive():
    with pytest.raises(ValidationError):
        make_input(make_bars(5), horizon_bars=0)


def test_input_neutral_zone_bps_must_be_non_negative():
    with pytest.raises(ValidationError):
        make_input(make_bars(5), neutral_zone_bps=-1.0)


# --- warm-up / insufficient history ---


def test_run_returns_no_rows_when_history_at_or_below_warmup():
    bars = make_bars(WARMUP_BARS)
    output = run(make_input(bars))
    assert output.rows == []
    assert output.warmup_bars_skipped == WARMUP_BARS


def test_run_skips_exactly_warmup_bars_before_first_row():
    n = WARMUP_BARS + 10
    bars = make_bars(n)
    output = run(make_input(bars, horizon_bars=6))
    assert len(output.rows) == n - WARMUP_BARS
    assert output.rows[0].timestamp == bars[WARMUP_BARS].timestamp
    assert output.warmup_bars_skipped == WARMUP_BARS


# --- gap handling (Projektvorgabe #5) ---


def test_gap_bars_never_produce_a_feature_row():
    bars = make_bars(WARMUP_BARS + 20)
    gap_index = WARMUP_BARS + 5
    gap_ts = bars[gap_index].timestamp
    bars[gap_index] = MarketBar(symbol="AAPL", timestamp=gap_ts, is_gap=True)
    output = run(make_input(bars))
    assert all(r.timestamp != gap_ts for r in output.rows)
    assert output.gap_bars_skipped == 1


def test_rolling_windows_count_real_bars_not_calendar_slots():
    """Kernanspruch aus ADR-0005: eine Zeitluecke darf Rolling-Fenster
    nicht mit NaN 'durchloechern' -- sie zaehlt nur echte Bars weiter,
    unabhaengig davon, wie viel Kalenderzeit die Luecke verschlingt."""
    n = WARMUP_BARS + 20
    bars_no_gap = make_bars(n)
    bars_with_gap = insert_gap_after(bars_no_gap, index=WARMUP_BARS - 1)

    out_no_gap = run(make_input(bars_no_gap, horizon_bars=6))
    out_with_gap = run(make_input(bars_with_gap, horizon_bars=6))

    assert len(out_no_gap.rows) == len(out_with_gap.rows) == n - WARMUP_BARS

    for row_a, row_b in zip(out_no_gap.rows, out_with_gap.rows):
        feats_a = {k: v for k, v in row_a.features.items() if k != "hours_since_last_bar"}
        feats_b = {k: v for k, v in row_b.features.items() if k != "hours_since_last_bar"}
        assert feats_a == feats_b

    # the bar immediately after the gap correctly reports 2h elapsed
    # (vs. 1h in the no-gap version) -- the lost calendar time is made
    # visible via this feature, not silently absorbed by the rolling
    # windows above
    assert out_no_gap.rows[0].features["hours_since_last_bar"] == pytest.approx(1.0)
    assert out_with_gap.rows[0].features["hours_since_last_bar"] == pytest.approx(2.0)


# --- look-ahead / truncation safety (Projektvorgabe #1, nicht verhandelbar) ---


def test_truncation_features_are_byte_identical_to_full_run():
    bars = make_bars(90)
    full = run(make_input(bars, horizon_bars=6))

    cutoff = 75  # well past warmup + horizon
    truncated = run(make_input(bars[: cutoff + 1], horizon_bars=6))

    full_by_ts = {r.timestamp: r for r in full.rows}
    assert len(truncated.rows) > 0
    for trow in truncated.rows:
        frow = full_by_ts[trow.timestamp]
        assert frow.features == trow.features


def test_truncation_features_identical_even_when_label_becomes_unavailable():
    bars = make_bars(90)
    horizon = 6
    full = run(make_input(bars, horizon_bars=horizon))

    cutoff = 75
    truncated = run(make_input(bars[: cutoff + 1], horizon_bars=horizon))

    last_row_trunc = truncated.rows[-1]
    assert last_row_trunc.timestamp == bars[cutoff].timestamp
    # no future data available in the truncated series -> no label
    assert last_row_trunc.label is None
    assert last_row_trunc.forward_return is None

    # but the SAME timestamp in the full run (which has future data)
    # has a computable forward_return, proving the truncation only
    # affected the label, never the features
    full_row_same_ts = next(r for r in full.rows if r.timestamp == last_row_trunc.timestamp)
    assert full_row_same_ts.forward_return is not None
    assert full_row_same_ts.features == last_row_trunc.features


def test_run_is_deterministic_for_identical_input():
    bars = make_bars(WARMUP_BARS + 15)
    out1 = run(make_input(bars, horizon_bars=6))
    out2 = run(make_input(bars, horizon_bars=6))
    assert [r.model_dump() for r in out1.rows] == [r.model_dump() for r in out2.rows]


# --- label / neutral-zone classification target (ADR-0005) ---


def test_label_is_one_when_forward_return_exceeds_positive_neutral_zone():
    horizon = 6
    bars = make_bars(WARMUP_BARS + horizon + 5)
    at_index = WARMUP_BARS
    bars = with_forced_forward_return(bars, at_index=at_index, horizon=horizon, pct_return=0.01)

    output = run(make_input(bars, horizon_bars=horizon, neutral_zone_bps=30.0))
    row = next(r for r in output.rows if r.timestamp == bars[at_index].timestamp)

    assert row.label == 1
    assert row.forward_return == pytest.approx(0.01, rel=1e-9)


def test_label_is_zero_when_forward_return_exceeds_negative_neutral_zone():
    horizon = 6
    bars = make_bars(WARMUP_BARS + horizon + 5)
    at_index = WARMUP_BARS
    bars = with_forced_forward_return(bars, at_index=at_index, horizon=horizon, pct_return=-0.01)

    output = run(make_input(bars, horizon_bars=horizon, neutral_zone_bps=30.0))
    row = next(r for r in output.rows if r.timestamp == bars[at_index].timestamp)

    assert row.label == 0
    assert row.forward_return == pytest.approx(-0.01, rel=1e-9)


def test_label_is_none_inside_neutral_zone_but_forward_return_is_reported():
    horizon = 6
    bars = make_bars(WARMUP_BARS + horizon + 5)
    at_index = WARMUP_BARS
    # 10 bps move, inside the default 30 bps neutral zone
    bars = with_forced_forward_return(bars, at_index=at_index, horizon=horizon, pct_return=0.001)

    output = run(make_input(bars, horizon_bars=horizon, neutral_zone_bps=30.0))
    row = next(r for r in output.rows if r.timestamp == bars[at_index].timestamp)

    assert row.label is None
    assert row.forward_return == pytest.approx(0.001, rel=1e-9)


def test_last_horizon_bars_have_no_label_or_forward_return():
    horizon = 6
    n = WARMUP_BARS + 20
    bars = make_bars(n)
    output = run(make_input(bars, horizon_bars=horizon))

    last_rows = output.rows[-horizon:]
    assert len(last_rows) == horizon
    for row in last_rows:
        assert row.label is None
        assert row.forward_return is None
    # rows before the tail (with sufficient forward data) DO have a
    # forward_return -- proves the None-tail is structural, not a bug
    assert output.rows[-horizon - 1].forward_return is not None


# --- structural label-leakage prevention ---


def test_features_dict_never_contains_label_or_forward_return_keys():
    bars = make_bars(WARMUP_BARS + 10)
    output = run(make_input(bars))
    assert len(output.rows) > 0
    for row in output.rows:
        assert "label" not in row.features
        assert "forward_return" not in row.features
        assert set(row.features.keys()) == set(FEATURE_NAMES)


# --- output schema consistency ---


def test_output_feature_names_match_declared_constant():
    bars = make_bars(WARMUP_BARS + 5)
    output = run(make_input(bars))
    assert output.feature_names == list(FEATURE_NAMES)


def test_output_rejects_row_with_mismatched_feature_keys_on_direct_construction():
    from core.models.domain import FeatureRow

    bad_row = FeatureRow(
        symbol="AAPL",
        timestamp=T0,
        features={"only_one_feature": 1.0},
    )
    with pytest.raises(ValidationError):
        FeatureEngineeringOutput(
            symbol="AAPL",
            horizon_bars=6,
            neutral_zone_bps=30.0,
            feature_names=list(FEATURE_NAMES),
            rows=[bad_row],
            gap_bars_skipped=0,
            warmup_bars_skipped=WARMUP_BARS,
            generated_at=T0,
        )
