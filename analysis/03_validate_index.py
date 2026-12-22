"""Validate the price-based yield index against the wrapped token's on-chain exchangeRate().

    python3 -I projects/onchain-lab/analysis/03_validate_index.py

Analysis plan, section 2: 20 random markets (seed 20261221) from the classified sample,
three dates each (60 days to expiry, mid-life, last day before expiry). Block numbers come
from the DefiLlama block API; calls go to public dRPC archive nodes. Writes
data/raw/chain/index_validation_calls.jsonl (raw) and output/tables/index_validation.csv.
"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RPC = {1: ("ethereum", "https://eth.drpc.org"), 42161: ("arbitrum", "https://arbitrum.drpc.org"),
       8453: ("base", "https://base.drpc.org"), 56: ("bsc", "https://bsc.drpc.org"),
       10: ("optimism", "https://optimism.drpc.org")}
UA = {"User-Agent": "research-script", "Content-Type": "application/json"}


def get_json(url, data=None):
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, data=data, headers=UA)
            return json.load(urllib.request.urlopen(req, timeout=40))
        except Exception as e:
            err = repr(e)
            time.sleep(3 * (attempt + 1))
    return {"error": err}


def main() -> None:
    cls = pd.read_csv(ROOT / "data" / "asset_classification.csv", parse_dates=["expiry"])
    mk = pd.read_csv(ROOT / "data" / "interim" / "pendle_markets.csv")[["chain_id", "market", "sy"]]
    cls = cls.merge(mk, on=["chain_id", "market"])
    cls = cls[cls.chain_id.isin(RPC)]
    pick = cls.sample(20, random_state=20261221)
    md = pd.read_csv(ROOT / "data" / "interim" / "pendle_market_day.csv", parse_dates=["timestamp"])
    md = md[md.days_to_expiry > 0]
    md["index_api"] = md.syPrice / (md.ptPrice + md.ytPrice)
    raw = ROOT / "data" / "raw" / "chain"
    raw.mkdir(parents=True, exist_ok=True)
    rows = []
    with (raw / "index_validation_calls.jsonl").open("a") as log:
        for r in pick.itertuples():
            d = md[(md.chain_id == r.chain_id) & (md.market == r.market)].sort_values("timestamp")
            targets = [d.iloc[(d.days_to_expiry - 60).abs().argmin()], d.iloc[len(d) // 2], d.iloc[-1]]
            chain, url = RPC[r.chain_id]
            for t in targets:
                ts = int(t.timestamp.timestamp())
                blk = get_json(f"https://coins.llama.fi/block/{chain}/{ts}")
                res = {"error": "no block"}
                if "height" in blk:
                    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "eth_call",
                                       "params": [{"to": r.sy.split("-")[1], "data": "0x3ba0b9a9"}, hex(blk["height"])]}).encode()
                    res = get_json(url, body)
                log.write(json.dumps({"chain_id": r.chain_id, "market": r.market, "sy": r.sy, "ts": ts,
                                      "block": blk, "response": res}) + "\n")
                val = int(res["result"], 16) / 1e18 if isinstance(res.get("result"), str) and len(res["result"]) > 2 else np.nan
                rows.append({"chain_id": r.chain_id, "market": r.market, "name": r.name, "sample": r.sample,
                             "date": t.timestamp.date(), "days_to_expiry": round(t.days_to_expiry),
                             "index_api": t.index_api, "index_chain": val})
                time.sleep(0.4)
    out = pd.DataFrame(rows)
    out["gap_bp"] = (out.index_api / out.index_chain - 1) * 1e4
    out.to_csv(ROOT / "output" / "tables" / "index_validation.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))
    ok = out.dropna(subset=["index_chain"])
    print(f"\ncalls answered {len(ok)}/{len(out)}; median |gap| {ok.gap_bp.abs().median():.2f} bp; "
          f"p90 {ok.gap_bp.abs().quantile(.9):.2f} bp; max {ok.gap_bp.abs().max():.2f} bp")
    # growth between first and last date per market: what the realised yield uses
    g = ok.sort_values("date").groupby("market").agg(a0=("index_api", "first"), a1=("index_api", "last"),
                                                      c0=("index_chain", "first"), c1=("index_chain", "last"), n=("date", "size"))
    g = g[g.n >= 2]
    g["growth_gap_bp"] = (np.log(g.a1 / g.a0) - np.log(g.c1 / g.c0)) * 1e4
    print(f"growth gap over the window, markets {len(g)}: median |gap| {g.growth_gap_bp.abs().median():.2f} bp, "
          f"max {g.growth_gap_bp.abs().max():.2f} bp")


if __name__ == "__main__":
    main()
