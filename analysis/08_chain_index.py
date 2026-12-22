"""Daily on-chain exchange rate of each market's wrapped (SY) token, from archive nodes.

    python3 -I analysis/08_chain_index.py --estimate                     # calls and earliest blocks, no RPC
    python3 -I analysis/08_chain_index.py --test                         # one historical call per endpoint
    python3 -I analysis/08_chain_index.py --chains 1 --samples main      # extract
    ALCHEMY_API_KEY=... python3 analysis/08_chain_index.py --provider alchemy --chains 42161 8453 56 10

(Do not pass -I with --provider alchemy: -I hides environment variables from Python.)

Calls `exchangeRate()` (selector 0x3ba0b9a9) on the SY contract at the block of each 00:00 UTC
day in the market's life. Blocks come from the DefiLlama block API and are cached.

Providers
  public   free public archive endpoints, tried in order (default; no key, no cost)
  alchemy  https://<network>.g.alchemy.com/v2/$ALCHEMY_API_KEY ; the key is read from the
           environment only and is never written to disk or printed.

Output (append-only, resumable): data/raw/chain/exchange_rate/<chainId>.jsonl, one line per
(sy, timestamp); data/raw/chain/blocks_<chainId>.json caches timestamp -> block.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "chain"
SELECTOR = "0x3ba0b9a9"
LLAMA = {1: "ethereum", 42161: "arbitrum", 8453: "base", 56: "bsc", 10: "optimism"}
PUBLIC = {
    1: ["https://eth.drpc.org", "https://mainnet.gateway.tenderly.co", "https://eth-mainnet.public.blastapi.io"],
    42161: ["https://arbitrum.gateway.tenderly.co", "https://arbitrum-one.public.blastapi.io"],
    8453: ["https://base.drpc.org", "https://mainnet.base.org", "https://base.gateway.tenderly.co"],
    56: ["https://bsc-mainnet.public.blastapi.io"],
    10: ["https://optimism.drpc.org", "https://mainnet.optimism.io", "https://optimism.gateway.tenderly.co"],
}
ALCHEMY = {1: "eth-mainnet", 42161: "arb-mainnet", 8453: "base-mainnet", 56: "bnb-mainnet", 10: "opt-mainnet"}
UA = {"User-Agent": "research-script", "Content-Type": "application/json"}


def endpoints(chain: int, provider: str) -> list[tuple[str, str]]:
    """[(label safe to log, url)]"""
    if provider == "alchemy":
        key = os.environ.get("ALCHEMY_API_KEY")
        if not key:
            raise SystemExit("ALCHEMY_API_KEY is not set in the environment.")
        return [(f"alchemy:{ALCHEMY[chain]}", f"https://{ALCHEMY[chain]}.g.alchemy.com/v2/{key}")]
    return [(u.split("//")[1], u) for u in PUBLIC[chain]]


def http_json(url: str, body: dict | None = None, timeout: int = 40) -> dict:
    try:
        data = json.dumps(body).encode() if body is not None else None
        with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=UA), timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        return {"error": {"http": e.code, "message": e.read()[:200].decode(errors="replace")}}
    except Exception as e:
        return {"error": {"message": type(e).__name__}}


def targets(chains: list[int], samples: list[str]) -> pd.DataFrame:
    cls = pd.read_csv(ROOT / "data" / "asset_classification.csv")
    mk = pd.read_csv(ROOT / "data" / "interim" / "pendle_markets.csv")[["chain_id", "market", "sy"]]
    cls = cls.merge(mk, on=["chain_id", "market"])
    if "promoted" in samples:                       # markets promoted under addendum 4
        pr = pd.read_csv(ROOT / "data" / "promotion_check.csv")
        pr = pr[pr.decision == "promote"][["chain_id", "market"]].assign(_p=1)
        cls = cls.merge(pr, on=["chain_id", "market"], how="left")
        cls.loc[cls._p == 1, "sample"] = "promoted"
    cls = cls[cls.chain_id.isin(chains) & cls["sample"].isin(samples)]
    md = pd.read_csv(ROOT / "data" / "interim" / "pendle_market_day.csv", usecols=["chain_id", "market", "timestamp", "days_to_expiry"],
                     parse_dates=["timestamp"])
    md = md[md.days_to_expiry > 0].merge(cls[["chain_id", "market", "sy", "sample"]], on=["chain_id", "market"])
    md["ts"] = (md.timestamp - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().astype("int64")
    md["sy_addr"] = md.sy.str.split("-").str[1]
    return md[["chain_id", "sy_addr", "ts", "timestamp"]].drop_duplicates(["chain_id", "sy_addr", "ts"])


class Blocks:
    def __init__(self, chain: int):
        self.chain, self.path = chain, RAW / f"blocks_{chain}.json"
        self.cache = json.loads(self.path.read_text()) if self.path.exists() else {}

    def get(self, ts: int) -> int | None:
        if str(ts) not in self.cache:
            for attempt in range(4):
                r = http_json(f"https://coins.llama.fi/block/{LLAMA[self.chain]}/{ts}")
                if "height" in r:
                    self.cache[str(ts)] = r["height"]
                    if len(self.cache) % 50 == 0:
                        self.save()
                    break
                time.sleep(2 * (attempt + 1))
            time.sleep(0.12)
        return self.cache.get(str(ts))

    def save(self) -> None:
        self.path.write_text(json.dumps(self.cache))


def done_keys(path: Path) -> set[tuple[str, int]]:
    keys = set()
    if path.exists():
        for line in path.open():
            r = json.loads(line)
            if r.get("result"):
                keys.add((r["sy"], r["ts"]))
    return keys


def call(eps, sy: str, block: int) -> tuple[str | None, str, str]:
    body = {"jsonrpc": "2.0", "id": 1, "method": "eth_call", "params": [{"to": sy, "data": SELECTOR}, hex(block)]}
    err = ""
    for label, url in eps:
        for attempt in range(3):
            r = http_json(url, body)
            res = r.get("result")
            if isinstance(res, str) and len(res) > 2:
                return res, label, ""
            if res == "0x":                        # no contract code at this block (before deployment)
                return None, label, "empty result: no contract at block"
            err = json.dumps(r.get("error", r))[:200]
            if "429" in err or "rate" in err.lower():   # rate limited: move to the next endpoint
                time.sleep(1.0)
                break
            if "revert" in err.lower():            # contract not deployed yet or call reverts: no retry
                return None, label, err
            time.sleep(1.5 * (attempt + 1))
    return None, eps[-1][0], err


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chains", type=int, nargs="+", default=[1])
    ap.add_argument("--samples", nargs="+", default=["main"])
    ap.add_argument("--provider", choices=["public", "alchemy"], default="public")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--max-calls", type=int, default=0)
    ap.add_argument("--pause", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    (RAW / "exchange_rate").mkdir(parents=True, exist_ok=True)

    if a.estimate:
        for smp in (["main"], ["main", "wide", "points"]):
            t = targets(list(LLAMA), smp)
            for c, g in t.groupby("chain_id"):
                first = int(g.ts.min())
                print(f"samples={'+'.join(smp):18s} chain {c:6d}: {len(g):6d} calls, {g.sy_addr.nunique():3d} contracts, "
                      f"earliest {datetime.fromtimestamp(first, timezone.utc).date()} block {Blocks(c).get(first)}")
        return

    for c in a.chains:
        t = targets([c], a.samples).sort_values(["sy_addr", "ts"])
        eps = endpoints(c, a.provider)
        blocks = Blocks(c)
        if a.test:
            row = t.iloc[len(t) // 2]
            for ep in eps:
                res, label, err = call([ep], row.sy_addr, blocks.get(int(row.ts)))
                print(f"chain {c} {label}: {'ok ' + str(int(res, 16) / 1e18) if res else 'FAILED ' + err}")
            continue
        out = RAW / "exchange_rate" / f"{c}.jsonl"
        have = done_keys(out)
        todo = [r for r in t.itertuples() if (r.sy_addr, int(r.ts)) not in have]
        if a.max_calls:
            todo = todo[: a.max_calls]
        print(f"chain {c}: {len(t)} targets, {len(have)} already stored, {len(todo)} to call via {a.provider}", flush=True)
        ok = fail = 0
        start = time.time()
        for r in todo:                              # resolve blocks first (one lookup per distinct day, cached)
            blocks.get(int(r.ts))
        blocks.save()

        def one(r):
            blk = blocks.cache.get(str(int(r.ts)))
            k = int(r.ts) // 86400 % len(eps)          # spread load across endpoints
            res, label, err = (None, "", "no block") if blk is None else call(eps[k:] + eps[:k], r.sy_addr, blk)
            time.sleep(a.pause)
            return {"chain_id": c, "sy": r.sy_addr, "ts": int(r.ts), "block": blk, "result": res, "provider": label,
                    "error": err, "pulled_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}

        with out.open("a") as f, ThreadPoolExecutor(a.workers) as pool:
            for i, rec in enumerate(pool.map(one, todo), 1):
                f.write(json.dumps(rec) + "\n")
                ok += rec["result"] is not None
                fail += rec["result"] is None
                if i % 500 == 0:
                    f.flush()
                    print(f"  {i}/{len(todo)} ok {ok} failed {fail} ({(time.time() - start) / i:.2f}s per call)", flush=True)
        blocks.save()
        print(f"chain {c} finished: ok {ok}, failed {fail}", flush=True)


if __name__ == "__main__":
    main()
