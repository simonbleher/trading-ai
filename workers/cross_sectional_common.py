"""Shared helper: gemeinsamer Handelskalender ueber mehrere Symbole.

Contract (siehe ADR-0009, Punkt 2):
    `align_common_trading_dates(bars_by_symbol)` schneidet jede
    Symbol-Bar-Reihe auf die Schnittmenge der Zeitstempel zurueck, die
    bei ALLEN gelieferten Symbolen vorkommen. Tage, die nicht bei allen
    Symbolen vorhanden sind, werden fuer ALLE Symbole verworfen (nicht
    nur fuer das fehlende) -- ein Cross-Sektional-Ranking "unter allen
    N Symbolen" ist an einem Tag mit fehlendem Symbol nicht wohldefiniert.

    Genutzt von workers.cross_sectional_features und
    workers.cross_sectional_backtest_runner, damit beide denselben
    Kalender verwenden (Signal-Zeitstempel aus der Feature-/Label-Stufe
    passen dadurch garantiert zu vorhandenen Bars in der Backtest-Stufe).
"""

from __future__ import annotations

from datetime import datetime

from core.models.domain import MarketBar


def align_common_trading_dates(
    bars_by_symbol: dict[str, list[MarketBar]],
) -> tuple[dict[str, list[MarketBar]], dict[str, int]]:
    """Reduziert jede Symbolreihe auf die gemeinsamen, nicht-Gap-Zeitstempel.

    Rueckgabe: (aligned_bars_by_symbol, dropped_count_by_symbol) --
    `dropped_count_by_symbol[symbol]` ist die Anzahl echter Bars dieses
    Symbols, die verworfen wurden, weil der Zeitstempel nicht bei allen
    anderen Symbolen ebenfalls vorkam (sichtbar statt still, siehe
    ADR-0009).
    """
    real_bars_by_symbol = {
        symbol: [b for b in bars if not b.is_gap] for symbol, bars in bars_by_symbol.items()
    }

    timestamp_sets = [set(b.timestamp for b in bars) for bars in real_bars_by_symbol.values()]
    common_timestamps: set[datetime] = set.intersection(*timestamp_sets) if timestamp_sets else set()

    aligned: dict[str, list[MarketBar]] = {}
    dropped: dict[str, int] = {}
    for symbol, bars in real_bars_by_symbol.items():
        kept = [b for b in bars if b.timestamp in common_timestamps]
        kept.sort(key=lambda b: b.timestamp)
        aligned[symbol] = kept
        dropped[symbol] = len(bars) - len(kept)

    return aligned, dropped
