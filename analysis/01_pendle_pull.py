"""Feasibility pull from the public Pendle API (no key).

    uv run python projects/onchain-lab/analysis/01_pendle_pull.py

Writes, unchanged, to data/raw/pendle/:
  chains.json
  markets_<chainId>_<active|inactive>.json
  history/<chainId>-<market>.json     daily series per market
  manifest.jsonl                      one line per request (url, time, status, bytes, sha256)
Existing history files are skipped, so the script can be re-run after a failure.
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE = "https://api-v2.pendle.finance/core"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "pendle"
HIST = RAW / "history"
FIELDS = ("timestamp,impliedApy,underlyingApy,underlyingInterestApy,underlyingRewardApy,"
          "ptPrice,ytPrice,syPrice,tvl,totalTvl,tradingVolume")
PAUSE = 0.45  # stays under the 200 requests/minute limit


def get(url: str, out: Path) -> bytes | None:
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-script", "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                body, status = r.read(), r.status
            break
        except urllib.error.HTTPError as e:
            status, body = e.code, b""
            if e.code == 429 or e.code >= 500:
                time.sleep(15 * (attempt + 1))
                continue
            break
        except Exception as e:  # network error: retry
            status, body = -1, repr(e).encode()
            time.sleep(10 * (attempt + 1))
    ok = status == 200
    if ok:
        out.write_bytes(body)
    with (RAW / "manifest.jsonl").open("a") as f:
        f.write(json.dumps({
            "url": url, "file": str(out.relative_to(RAW)) if ok else None, "status": status,
            "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest() if ok else None,
            "pulled_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }) + "\n")
    time.sleep(PAUSE)
    return body if ok else None


def main() -> None:
    HIST.mkdir(parents=True, exist_ok=True)
    chains = json.loads(get(f"{BASE}/v1/chains", RAW / "chains.json"))["chainIds"]
    markets: list[tuple[int, str]] = []
    for c in chains:
        for state in ("active", "inactive"):
            body = get(f"{BASE}/v1/{c}/markets/{state}", RAW / f"markets_{c}_{state}.json")
            if body:
                markets += [(c, m["address"]) for m in json.loads(body)["markets"]]
    print(f"{len(chains)} chains, {len(markets)} markets")
    failed = 0
    for i, (c, a) in enumerate(markets, 1):
        out = HIST / f"{c}-{a}.json"
        if out.exists():
            continue
        if get(f"{BASE}/v3/{c}/markets/{a}/historical-data?time_frame=day&fields={FIELDS}", out) is None:
            failed += 1
        if i % 100 == 0:
            print(f"{i}/{len(markets)} done, {failed} failed", flush=True)
    print(f"finished: {len(markets)} markets, {failed} failed")


if __name__ == "__main__":
    main()
