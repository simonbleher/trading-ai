"""Tests fuer workers.cross_sectional_features.

Deckt die Phase-6-Vorgaben aus CLAUDE.md/ADR-0009 ab:

1. Tages-Resampling aus 1h-Bars ist korrekt (OHLCV-Aggregation).
2. Gemeinsamer Handelskalender: ein an einem Symbol fehlender Tag wird
   fuer ALLE Symbole verworfen, sichtbar gezaehlt.
3. Look-ahead-Schutz (Truncation-Test), jetzt ueber mehrere Symbole
   gleichzeitig abgeschnitten -- inklusive der beiden neuen
   Cross-Sektional-Features.
4. Label ist ein Rang unter dem Korb (Top-N), nicht absolute Richtung.
5. Struktureller Schutz gegen Label-Leakage (getrennte Felder).

Laeuft komplett offline mit synthetisch generierten Bars (kein
Netzwerk-Call, deterministisch reproduzierbar, siehe CLAUDE.md).
"""

import math
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from core.models.domain import MarketBar
from workers.cross_sectional_features import (
    FEATURE_NAMES,
    WARMUP_DAYS,
    CrossSectionalFeatureEngineeringInput,
    CrossSectionalFeatureEngineeringOutput,
    run,
)

T0 = datetime(2026, 1, 5, 13, 30, tzinfo=timezone.utc)  # Monday, US market open UTC
BARS_PER_DAY = 7  # coarse stand-in for ~6.5 real hourly bars/day


def _hourly_bar(symbol: str, ts: datetime, price: float, volume: float) -> MarketBar:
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


def wave_prices(n: int, phase: float = 0.0, drift: float = 0.05, base: float = 100.0) -> list[float]:
    """Preisreihe mit echtem Rauschen (kein Nenner=0 in Rolling-Std/RSI/
    Bollinger/Volumen-Zscore/Cross-Sektional-Std)."""
    return [base + math.sin(k / 5.0 + phase) * 5.0 + k * drift for k in range(n)]


def hourly_bars_for_days(
    n_days: int, symbol: str, phase: float = 0.0, drift: float = 0.05, start: datetime = T0
) -> list[MarketBar]:
    """Baut BARS_PER_DAY stuendliche Bars pro Handelstag (Mo-Fr,
    Wochenenden werden uebersprungen -- wie echte Marktdaten)."""
    prices = wave_prices(n_days * BARS_PER_DAY, phase=phase, drift=drift)
    bars = []
    day_cursor = start
    price_idx = 0
    day_count = 0
    while day_count < n_days:
        if day_cursor.weekday() < 5:  # Monday-Friday
            for h in range(BARS_PER_DAY):
                ts = day_cursor + timedelta(hours=h)
                # modulo 13 is coprime with BARS_PER_DAY (7): daily summed
                # volume varies from day to day instead of being constant
                # (a constant daily volume would make the 20-day rolling
                # std used by volume_zscore_20 divide by zero -> NaN).
                bars.append(_hourly_bar(symbol, ts, prices[price_idx], 1000.0 + (price_idx % 13) * 50.0))
                price_idx += 1
            day_count += 1
        day_cursor += timedelta(days=1)
    return bars


def make_basket(n_days: int, symbols: list[str], start: datetime = T0) -> dict[str, list[MarketBar]]:
    return {
        symbol: hourly_bars_for_days(n_days, symbol, phase=i * 1.3, drift=0.03 + i * 0.01, start=start)
        for i, symbol in enumerate(symbols)
    }


def make_input(bars_by_symbol, **overrides) -> CrossSectionalFeatureEngineeringInput:
    defaults: dict = dict(bars_by_symbol=bars_by_symbol)
    defaults.update(overrides)
    return CrossSectionalFeatureEngineeringInput(**defaults)


SYMBOLS = ["AAA", "BBB", "CCC", "DDD"]


# --- CrossSectionalFeatureEngineeringInput validation ---


def test_input_requires_at_least_two_symbols():
    basket = make_basket(5, ["AAA"])
    with pytest.raises(ValidationError):
        make_input(basket)


def test_input_rejects_top_n_at_or_above_basket_size():
    basket = make_basket(5, SYMBOLS)
    with pytest.raises(ValidationError, match="top_n"):
        make_input(basket, top_n=4)


def test_input_rejects_mismatched_symbol_key():
    basket = make_basket(5, SYMBOLS)
    basket["AAA"] = [
        MarketBar(symbol="WRONG", timestamp=b.timestamp, open=b.open, high=b.high, low=b.low, close=b.close, volume=b.volume)
        for b in basket["AAA"]
    ]
    with pytest.raises(ValidationError, match="AAA"):
        make_input(basket)


def test_input_rejects_duplicate_timestamps_within_a_symbol():
    basket = make_basket(5, SYMBOLS)
    basket["AAA"][1] = basket["AAA"][0]
    with pytest.raises(ValidationError, match="duplicate"):
        make_input(basket)


def test_input_rejects_unsorted_bars_within_a_symbol():
    basket = make_basket(5, SYMBOLS)
    basket["AAA"][0], basket["AAA"][1] = basket["AAA"][1], basket["AAA"][0]
    with pytest.raises(ValidationError, match="chronologically sorted"):
        make_input(basket)


# --- daily resampling ---


def test_resampling_aggregates_intraday_bars_into_one_daily_bar_per_day():
    n_days = WARMUP_DAYS + 10
    basket = make_basket(n_days, SYMBOLS)
    output = run(make_input(basket, horizon_days=5, top_n=1))
    assert output.common_trading_days == n_days


def test_resampling_ohlcv_matches_manual_aggregation_for_one_symbol():
    # Build a single trading day with known open/high/low/close/volume,
    # then a second day so the first day is a real (non-tail) row after
    # warmup is bypassed via a small horizon check on raw resampling only.
    day1 = [
        _hourly_bar("AAA", T0, 100.0, 500.0),
        _hourly_bar("AAA", T0 + timedelta(hours=1), 110.0, 300.0),
        _hourly_bar("AAA", T0 + timedelta(hours=2), 90.0, 700.0),
        _hourly_bar("AAA", T0 + timedelta(hours=3), 105.0, 200.0),
    ]
    from workers.cross_sectional_features import _resample_to_daily

    daily = _resample_to_daily(day1)
    assert len(daily) == 1
    bar = daily[0]
    assert bar.open == pytest.approx(day1[0].open)
    assert bar.high == pytest.approx(max(b.high for b in day1))
    assert bar.low == pytest.approx(min(b.low for b in day1))
    assert bar.close == pytest.approx(day1[-1].close)
    assert bar.volume == pytest.approx(sum(b.volume for b in day1))


# --- common trading-day alignment (ADR-0009, Punkt 2) ---


def test_a_day_missing_from_one_symbol_is_dropped_for_all_symbols():
    n_days = WARMUP_DAYS + 10
    basket = make_basket(n_days, SYMBOLS)

    # remove all hourly bars for AAA on the 10th trading day (keep others)
    from workers.cross_sectional_features import _resample_to_daily

    aaa_daily = _resample_to_daily(basket["AAA"])
    missing_date = aaa_daily[9].timestamp.date()
    basket["AAA"] = [b for b in basket["AAA"] if b.timestamp.date() != missing_date]

    output = run(make_input(basket, horizon_days=5, top_n=1))

    # every symbol lost exactly one common day (the one missing from AAA)
    assert output.dropped_noncommon_dates["AAA"] == 0  # AAA itself simply never had it
    for symbol in ["BBB", "CCC", "DDD"]:
        assert output.dropped_noncommon_dates[symbol] == 1
    assert output.common_trading_days == n_days - 1
    assert all(row.timestamp.date() != missing_date for row in output.rows)


# --- look-ahead / truncation safety (Projektvorgabe, nicht verhandelbar) ---


def test_truncation_all_features_including_cross_sectional_are_identical_to_full_run():
    n_days = WARMUP_DAYS + 30
    basket = make_basket(n_days, SYMBOLS)
    full = run(make_input(basket, horizon_days=5, top_n=1))

    cutoff_days = WARMUP_DAYS + 20
    truncated_basket = {
        symbol: [b for b in bars if b.timestamp.date() <= _nth_trading_date(bars, cutoff_days - 1)]
        for symbol, bars in basket.items()
    }
    truncated = run(make_input(truncated_basket, horizon_days=5, top_n=1))

    full_by_key = {(r.symbol, r.timestamp): r for r in full.rows}
    assert len(truncated.rows) > 0
    for trow in truncated.rows:
        frow = full_by_key[(trow.symbol, trow.timestamp)]
        assert frow.features == trow.features


def _nth_trading_date(bars: list[MarketBar], n: int):
    """n-th unique trading date (0-indexed) present in an hourly bar list."""
    seen = sorted({b.timestamp.date() for b in bars})
    return seen[n]


def test_truncation_features_identical_even_when_label_becomes_unavailable():
    n_days = WARMUP_DAYS + 30
    basket = make_basket(n_days, SYMBOLS)
    horizon = 5
    full = run(make_input(basket, horizon_days=horizon, top_n=1))

    cutoff_days = WARMUP_DAYS + 20
    truncated_basket = {
        symbol: [b for b in bars if b.timestamp.date() <= _nth_trading_date(bars, cutoff_days - 1)]
        for symbol, bars in basket.items()
    }
    truncated = run(make_input(truncated_basket, horizon_days=horizon, top_n=1))

    last_ts = max(r.timestamp for r in truncated.rows)
    last_rows_trunc = [r for r in truncated.rows if r.timestamp == last_ts]
    assert all(r.label is None for r in last_rows_trunc)
    assert all(r.forward_return is None for r in last_rows_trunc)

    full_rows_same_ts = [r for r in full.rows if r.timestamp == last_ts]
    assert all(r.forward_return is not None for r in full_rows_same_ts)
    full_by_symbol = {r.symbol: r for r in full_rows_same_ts}
    for trow in last_rows_trunc:
        assert full_by_symbol[trow.symbol].features == trow.features


def test_run_is_deterministic_for_identical_input():
    n_days = WARMUP_DAYS + 10
    basket = make_basket(n_days, SYMBOLS)
    out1 = run(make_input(basket, horizon_days=5, top_n=1))
    out2 = run(make_input(basket, horizon_days=5, top_n=1))
    assert [r.model_dump() for r in out1.rows] == [r.model_dump() for r in out2.rows]


# --- warm-up ---


def test_run_returns_no_rows_when_history_at_or_below_warmup():
    basket = make_basket(WARMUP_DAYS, SYMBOLS)
    output = run(make_input(basket, horizon_days=5, top_n=1))
    assert output.rows == []
    assert output.warmup_days_skipped == WARMUP_DAYS


# --- cross-sectional ranking label (ADR-0009, Punkt 4) ---


def test_top_n_label_selects_symbol_with_highest_forward_return():
    n_days = WARMUP_DAYS + 10
    basket = make_basket(n_days, SYMBOLS)
    horizon = 5

    # force a clean, known ranking of forward returns at a specific date
    # by directly overriding the future daily closes used to compute it.
    from workers.cross_sectional_features import _resample_to_daily

    daily_by_symbol = {s: _resample_to_daily(bars) for s, bars in basket.items()}
    target_day_idx = WARMUP_DAYS + 2
    target_date = daily_by_symbol["AAA"][target_day_idx].timestamp.date()
    exit_date = daily_by_symbol["AAA"][target_day_idx + horizon].timestamp.date()

    forced_returns = {"AAA": 0.10, "BBB": 0.05, "CCC": -0.02, "DDD": 0.01}
    for symbol, forced_return in forced_returns.items():
        base_close = next(b.close for b in daily_by_symbol[symbol] if b.timestamp.date() == target_date)
        target_close = base_close * (1 + forced_return)
        # rewrite every hourly bar on exit_date for this symbol to the forced close
        basket[symbol] = [
            _hourly_bar(symbol, b.timestamp, target_close, b.volume)
            if b.timestamp.date() == exit_date
            else b
            for b in basket[symbol]
        ]

    output = run(make_input(basket, horizon_days=horizon, top_n=1))
    rows_at_target = {r.symbol: r for r in output.rows if r.timestamp.date() == target_date}

    assert rows_at_target["AAA"].label == 1  # highest forward return, top_n=1
    for symbol in ["BBB", "CCC", "DDD"]:
        assert rows_at_target[symbol].label == 0
    assert rows_at_target["AAA"].forward_return == pytest.approx(0.10, abs=1e-6)


# --- structural label-leakage prevention ---


def test_features_dict_never_contains_label_or_forward_return_keys():
    basket = make_basket(WARMUP_DAYS + 5, SYMBOLS)
    output = run(make_input(basket, horizon_days=5, top_n=1))
    assert len(output.rows) > 0
    for row in output.rows:
        assert "label" not in row.features
        assert "forward_return" not in row.features
        assert set(row.features.keys()) == set(FEATURE_NAMES)


# --- output schema consistency ---


def test_output_feature_names_match_declared_constant():
    basket = make_basket(WARMUP_DAYS + 5, SYMBOLS)
    output = run(make_input(basket, horizon_days=5, top_n=1))
    assert output.feature_names == list(FEATURE_NAMES)


def test_output_rejects_row_with_mismatched_feature_keys_on_direct_construction():
    from core.models.domain import FeatureRow

    bad_row = FeatureRow(symbol="AAA", timestamp=T0, features={"only_one_feature": 1.0})
    with pytest.raises(ValidationError):
        CrossSectionalFeatureEngineeringOutput(
            symbols=SYMBOLS,
            horizon_days=5,
            top_n=1,
            feature_names=list(FEATURE_NAMES),
            rows=[bad_row],
            common_trading_days=WARMUP_DAYS + 5,
            warmup_days_skipped=WARMUP_DAYS,
            dropped_noncommon_dates={s: 0 for s in SYMBOLS},
            generated_at=T0,
        )
