"""Standalone script: fetch ~2 years of real 1h OHLCV data for a fixed
symbol universe via workers.data_pipeline and save the raw results to
disk under data/raw/.

NOT a test. NOT imported anywhere in tests/. Never runs in CI. Run
manually:

    python scripts/fetch_live_data.py

Requires live internet access (hits the real Yahoo Finance API via
workers/data_sources/yfinance_source.py::YFinanceDataSource).

Fetches symbols one at a time (not one batched data_pipeline call for
all 8) so that a single flaky network request cannot lose the whole
run. Each symbol gets its own try/except; failures are logged and
retried once at the end.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from workers.data_pipeline import DataPipelineInput, DataPipelineOutput, run

SYMBOLS = ["AAPL", "MSFT", "SPY", "QQQ", "NVDA", "AMZN", "GLD", "TLT"]

OUTPUT_DIR = Path("data/raw")


def fetch_one(symbol: str, start: datetime, end: datetime) -> DataPipelineOutput:
    """Fetch one symbol via the data_pipeline worker contract."""
    payload = DataPipelineInput(symbols=[symbol], start=start, end=end, interval="1h")
    return run(payload)


def save_symbol_output(symbol: str, output: DataPipelineOutput) -> dict[str, Any]:
    """Persist bars/gaps for one symbol and return its manifest entry."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    bars_path = OUTPUT_DIR / f"{symbol}_1h_bars.json"
    gaps_path = OUTPUT_DIR / f"{symbol}_1h_gaps.json"

    with bars_path.open("w", encoding="utf-8") as f:
        json.dump([bar.model_dump(mode="json") for bar in output.bars], f, indent=2)

    with gaps_path.open("w", encoding="utf-8") as f:
        json.dump([gap.model_dump(mode="json") for gap in output.gaps], f, indent=2)

    n_bars = len(output.bars)
    n_gap_bars = sum(1 for bar in output.bars if bar.is_gap)
    n_real_bars = n_bars - n_gap_bars
    timestamps = [bar.timestamp for bar in output.bars]

    return {
        "n_bars": n_bars,
        "n_gap_bars": n_gap_bars,
        "n_real_bars": n_real_bars,
        "n_data_gaps": len(output.gaps),
        "first_timestamp": min(timestamps).isoformat() if timestamps else None,
        "last_timestamp": max(timestamps).isoformat() if timestamps else None,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "status": "ok",
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    now = datetime.now(timezone.utc)
    start = now - timedelta(days=729)
    end = now

    manifest: dict[str, Any] = {}
    failed: list[str] = []

    for symbol in SYMBOLS:
        try:
            output = fetch_one(symbol, start, end)
            entry = save_symbol_output(symbol, output)
            manifest[symbol] = entry
            print(f"{symbol}: fetched {entry['n_bars']} bars ({entry['n_gap_bars']} gap bars), "
                  f"{entry['n_data_gaps']} data gaps")
        except Exception as exc:  # noqa: BLE001 - one bad symbol must not kill the run
            print(f"{symbol}: FAILED: {exc}")
            failed.append(symbol)

    if failed:
        print(f"\nRetrying {len(failed)} failed symbol(s): {', '.join(failed)}")
        still_failed: list[str] = []
        for symbol in failed:
            try:
                output = fetch_one(symbol, start, end)
                entry = save_symbol_output(symbol, output)
                manifest[symbol] = entry
                print(f"{symbol}: retry succeeded - fetched {entry['n_bars']} bars "
                      f"({entry['n_gap_bars']} gap bars), {entry['n_data_gaps']} data gaps")
            except Exception as exc:  # noqa: BLE001
                print(f"{symbol}: retry FAILED: {exc}")
                manifest[symbol] = {"status": "failed", "error": str(exc)}
                still_failed.append(symbol)

    manifest_path = OUTPUT_DIR / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\n=== Summary ===")
    header = f"{'symbol':<8} {'status':<8} {'real_bars':>10} {'gap_bars':>10}  date range"
    print(header)
    print("-" * len(header))
    for symbol in SYMBOLS:
        entry = manifest.get(symbol, {"status": "missing"})
        status = entry.get("status", "unknown")
        if status == "ok":
            real_bars = entry["n_real_bars"]
            gap_bars = entry["n_gap_bars"]
            date_range = f"{entry['first_timestamp']} -> {entry['last_timestamp']}"
            print(f"{symbol:<8} {status:<8} {real_bars:>10} {gap_bars:>10}  {date_range}")
        else:
            error = entry.get("error", "")
            print(f"{symbol:<8} {status:<8} {'-':>10} {'-':>10}  {error}")

    print(f"\nManifest written to {manifest_path.resolve()}")


if __name__ == "__main__":
    main()
