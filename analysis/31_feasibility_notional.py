"""Feasibility count for Notional: fixed-rate (fCash) markets by currency and maturity, read from
the Notional contracts at the block of the first day of every month. No yields are computed.

    python3 -I analysis/31_feasibility_notional.py

`getActiveMarkets(currencyId)` is called at each monthly block. Contract addresses are those in
the Notional documentation (docs.notional.finance, "Deployed Contracts"), read on 2026-12-22.
The subgraphs named in that documentation no longer answer, so the contracts are read directly.
Output: data/raw/notional/active_markets.jsonl (raw answers, resumable) and
output/tables/feasibility_notional_markets.csv (one row per deployment, currency and maturity).
"""
from __future__ import annotations
import csv, datetime as dt, json, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; RAW = ROOT / "data" / "raw" / "notional"; RAW.mkdir(parents=True, exist_ok=True)
def keccak256(data: bytes) -> bytes:
    RC = [0x0000000000000001, 0x0000000000008082, 0x800000000000808A, 0x8000000080008000, 0x000000000000808B, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009, 0x000000000000008A, 0x0000000000000088, 0x0000000080008009, 0x000000008000000A,
          0x000000008000808B, 0x800000000000008B, 0x8000000000008089, 0x8000000000008003, 0x8000000000008002, 0x8000000000000080, 0x000000000000800A, 0x800000008000000A, 0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008]
    ROT = [[0, 36, 3, 41, 18], [1, 44, 10, 45, 2], [62, 6, 43, 15, 61], [28, 55, 25, 21, 56], [27, 20, 39, 8, 14]]; M = (1 << 64) - 1; rol = lambda x, n: ((x << n) | (x >> (64 - n))) & M if n else x
    rate = 136; p = bytearray(data); p.append(0x01); p.extend(b"\x00" * ((-len(p)) % rate)); p[-1] |= 0x80; S = [[0] * 5 for _ in range(5)]
    for off in range(0, len(p), rate):
        for i in range(rate // 8): S[i % 5][i // 5] ^= int.from_bytes(p[off + 8 * i: off + 8 * i + 8], "little")
        for rc in RC:
            C = [S[x][0] ^ S[x][1] ^ S[x][2] ^ S[x][3] ^ S[x][4] for x in range(5)]; D = [C[(x - 1) % 5] ^ rol(C[(x + 1) % 5], 1) for x in range(5)]
            S = [[S[x][y] ^ D[x] for y in range(5)] for x in range(5)]; B = [[0] * 5 for _ in range(5)]
            for x in range(5):
                for y in range(5): B[y][(2 * x + 3 * y) % 5] = rol(S[x][y], ROT[x][y])
            S = [[B[x][y] ^ ((~B[(x + 1) % 5][y]) & B[(x + 2) % 5][y]) for y in range(5)] for x in range(5)]; S[0][0] ^= rc
    return b"".join(S[i % 5][i // 5].to_bytes(8, "little") for i in range(4))
DEP = {"mainnet_0x1344": ("ethereum", "0x1344A36A1B56144C3Bc62E7757377D288fDE0369", "2021-11-01", ["https://eth.drpc.org", "https://mainnet.gateway.tenderly.co", "https://eth-mainnet.public.blastapi.io"]),
       "mainnet_0x6e70": ("ethereum", "0x6e7058c91f85e0f6db4fc9da2ca41241f5e4263f", "2023-10-01", ["https://eth.drpc.org", "https://mainnet.gateway.tenderly.co", "https://eth-mainnet.public.blastapi.io"]),
       "arbitrum_0x1344": ("arbitrum", "0x1344A36A1B56144C3Bc62E7757377D288fDE0369", "2023-06-01", ["https://arbitrum.gateway.tenderly.co", "https://arbitrum-one.public.blastapi.io"])}
SYM = {"ethereum": {1: "ETH", 2: "DAI", 3: "USDC", 4: "WBTC", 5: "wstETH", 6: "FRAX", 7: "rETH", 8: "USDT", 9: "cbETH", 10: "sDAI", 11: "GHO", 12: "tBTC"},
       "arbitrum": {1: "ETH", 2: "DAI", 3: "USDC.e", 4: "WBTC", 5: "wstETH", 6: "FRAX", 7: "rETH", 8: "USDT", 9: "cbETH", 10: "GMX", 11: "ARB", 12: "RDNT", 13: "UNI", 14: "LINK", 15: "LDO", 16: "tBTC"}}
sel = lambda s: "0x" + keccak256(s.encode())[:4].hex()
UA = {"User-Agent": "research-script", "Content-Type": "application/json"}

def get(url, body=None):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=json.dumps(body).encode() if body else None, headers=UA), timeout=40) as r: return json.load(r)
    except Exception as e: return {"error": type(e).__name__}

def call(urls, to, data, block):
    body = {"jsonrpc": "2.0", "id": 1, "method": "eth_call", "params": [{"to": to, "data": data}, hex(block)]}
    for a in range(3):
        for u in urls[a % len(urls):] + urls[:a % len(urls)]:
            j = get(u, body)
            if isinstance(j.get("result"), str): return j["result"], ""
            if "revert" in json.dumps(j).lower(): return None, "revert"
        time.sleep(1 + a)
    return None, "no answer"

def months(start):
    d = dt.date.fromisoformat(start); out = []
    while d <= dt.date(2026, 12, 1):
        out.append(int(dt.datetime(d.year, d.month, 1, tzinfo=dt.timezone.utc).timestamp())); d = dt.date(d.year + d.month // 12, d.month % 12 + 1, 1)
    return out

path = RAW / "active_markets.jsonl"; done = set()
if path.exists():
    for l in path.open():
        r = json.loads(l)
        if r["error"] in ("", "revert"): done.add((r["dep"], r["ts"], r["currency"]))
bc = RAW / "blocks.json"; blocks = json.loads(bc.read_text()) if bc.exists() else {}
for dep, (chain, addr, start, urls) in DEP.items():
    for ts in months(start):
        k = f"{chain}:{ts}"
        if k not in blocks:
            j = get(f"https://coins.llama.fi/block/{chain}/{ts}"); blocks[k] = j.get("height"); time.sleep(0.15)
bc.write_text(json.dumps(blocks))

def one(t):
    dep, chain, addr, urls, ts, cur = t; blk = blocks.get(f"{chain}:{ts}")
    if blk is None: return {"dep": dep, "ts": ts, "currency": cur, "block": None, "result": None, "error": "no block"}
    res, err = call(urls, addr, sel("getActiveMarkets(uint16)") + hex(cur)[2:].rjust(64, "0"), blk)
    return {"dep": dep, "ts": ts, "currency": cur, "block": blk, "result": res, "error": err}
todo = [(dep, chain, addr, urls, ts, cur) for dep, (chain, addr, start, urls) in DEP.items() for ts in months(start) for cur in SYM[chain] if (dep, ts, cur) not in done]
print(len(todo), "calls to make", flush=True)
with ThreadPoolExecutor(4) as ex, path.open("a") as f:
    for i, r in enumerate(ex.map(one, todo), 1):
        f.write(json.dumps(r) + "\n")
        if i % 200 == 0: f.flush(); print(i, flush=True)

M = {}; fails = 0
for l in path.open():
    r = json.loads(l); h = r["result"]
    if r["error"] == "no answer" or r["error"] == "no block": fails += 1
    if not h or len(h) < 130: continue
    b = bytes.fromhex(h[2:]); w = lambda i: int.from_bytes(b[32 * i:32 * i + 32], "big"); s = lambda i: int.from_bytes(b[32 * i:32 * i + 32], "big", signed=True); n = w(1)
    if len(b) != 64 + n * 256: continue
    chain = DEP[r["dep"]][0]
    for j in range(n):
        o = 2 + 8 * j; mat = w(o + 1)
        x = M.setdefault((r["dep"], r["currency"], mat), {"deployment": r["dep"], "currency": SYM[chain][r["currency"]], "maturity": dt.datetime.fromtimestamp(mat, dt.timezone.utc).date().isoformat(), "months_seen": 0, "months_with_liquidity": 0, "max_fcash": 0.0, "trade_times": set(), "rates": []})
        x["months_seen"] += 1; fc = s(o + 2) / 1e8
        if s(o + 4) > 0: x["months_with_liquidity"] += 1; x["max_fcash"] = max(x["max_fcash"], fc); x["rates"].append(w(o + 5) / 1e9)
        if w(o + 7): x["trade_times"].add(w(o + 7))
rows = []
for x in M.values():
    x["distinct_last_trade_times"] = len(x.pop("trade_times")); rt = x.pop("rates"); x["mean_fixed_rate"] = round(sum(rt) / len(rt), 4) if rt else None; x["max_fcash"] = round(x["max_fcash"], 2); x["matured"] = x["maturity"] < "2026-12-22"; rows.append(x)
rows.sort(key=lambda x: (x["deployment"], x["currency"], x["maturity"]))
T = ROOT / "output" / "tables" / "feasibility_notional_markets.csv"
with T.open("w", newline="") as f:
    w_ = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w_.writeheader(); w_.writerows(rows)
print(len(rows), "currency-maturities written;", fails, "calls without an answer")
