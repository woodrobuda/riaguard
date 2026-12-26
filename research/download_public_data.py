#!/usr/bin/env python3
"""Download and cache the public data locked in the pre-registration.

Analysis, not financial advice.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.data import fetch_fred, fetch_histdata_m1, fetch_yahoo_daily


def main():
    print("Analysis, not financial advice.", flush=True)
    print("Yahoo daily...", flush=True)
    fetch_yahoo_daily()
    print("FRED...", flush=True)
    fetch_fred("CPIAUCSL")
    fetch_fred("DFEDTARU")
    fetch_fred("DFF")
    for pair in ("USDJPY", "EURUSD", "SPXUSD", "GRXEUR"):
        print(f"HistData {pair} M1", flush=True)
        df, meta = fetch_histdata_m1(pair)
        print(f"  rows={len(df)} first={meta.get('first')} last={meta.get('last')} "
              f"missing={meta.get('missing')}", flush=True)


if __name__ == "__main__":
    main()
