"""Notional: fixed rates and the floating index at the forecast dates of Addendum 11.

    python3 -I analysis/32_notional_collect.py

For every deployment, currency and date (a maturity date less 0, 30, ..., 120 days, 00:00 UTC) three
contract calls are made at the block of that date and stored as received:
  markets   getActiveMarkets(currencyId)        fixed rate, fCash, liquidity, last trade time
  rates     getCurrencyAndRates(currencyId)     asset token, underlying token, asset rate
  ctoken    exchangeRateStored() of the Compound token (first version only)
Prices of the underlying tokens on forecast dates come from the DefiLlama price interface.
Output (append-only, resumable): data/raw/notional/calls.jsonl, prices.json, blocks.json;
output/tables/notional_panel.csv, one row per deployment, currency, maturity and horizon.
"""
from __future__ import annotations
import csv, datetime as dt, json, math, time, urllib.request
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
DAY, Q = 86400, 90 * 86400
E = ["https://eth.drpc.org", "https://mainnet.gateway.tenderly.co", "https://eth-mainnet.public.blastapi.io"]; A = ["https://arbitrum.gateway.tenderly.co", "https://arbitrum-one.public.blastapi.io"]
# deployment: chain, contract, version, first and last maturity considered, currency ids
DEP = {"eth_v2": ("ethereum", "0x1344A36A1B56144C3Bc62E7757377D288fDE0369", 2, "2021-12-01", "2024-12-31", range(1, 5), E),
       "eth_v3": ("ethereum", "0x6e7058c91f85e0f6db4fc9da2ca41241f5e4263f", 3, "2024-03-01", "2026-12-21", range(1, 13), E),
       "arb_v3": ("arbitrum", "0x1344A36A1B56144C3Bc62E7757377D288fDE0369", 3, "2023-06-01", "2026-12-21", range(1, 17), A)}
SYM = {"ethereum": {1: "ETH", 2: "DAI", 3: "USDC", 4: "WBTC", 5: "wstETH", 6: "FRAX", 7: "rETH", 8: "USDT", 9: "cbETH", 10: "sDAI", 11: "GHO", 12: "tBTC"},
       "arbitrum": {1: "ETH", 2: "DAI", 3: "USDC", 4: "WBTC", 5: "wstETH", 6: "FRAX", 7: "rETH", 8: "USDT", 9: "cbETH", 10: "GMX", 11: "ARB", 12: "RDNT", 13: "UNI", 14: "LINK", 15: "LDO", 16: "tBTC"}}
HS = (30, 45, 60, 75, 90, 105, 120)
sel = lambda s: "0x" + keccak256(s.encode())[:4].hex(); arg = lambda i: hex(i)[2:].rjust(64, "0")
UA = {"User-Agent": "research-script", "Content-Type": "application/json"}
unix = lambda s: int(dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc).timestamp()); day = lambda t: dt.datetime.fromtimestamp(t, dt.timezone.utc).date().isoformat()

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

def maturities(dep):
    lo, hi = unix(DEP[dep][3]), unix(DEP[dep][4]); return [k * Q for k in range(lo // Q + 1, hi // Q + 1)]
def stamps(dep):   # forecast dates, their 90-day lags (= the forecast dates of the previous maturity) and maturities
    ms = maturities(dep); return sorted({T - h * DAY for T in [ms[0] - Q] + ms for h in (0,) + HS})

if __name__ == "__main__":
    bc = RAW / "blocks.json"; blocks = json.loads(bc.read_text()) if bc.exists() else {}
    for dep, v in DEP.items():
        for ts in stamps(dep):
            k = f"{v[0]}:{ts}"
            if blocks.get(k) is None: blocks[k] = get(f"https://coins.llama.fi/block/{v[0]}/{ts}").get("height"); time.sleep(0.12)
    bc.write_text(json.dumps(blocks))
    path = RAW / "calls.jsonl"; done = {}
    if path.exists():
        for l in path.open():
            r = json.loads(l)
            if r["error"] in ("", "revert"): done[(r["dep"], r["ts"], r["currency"], r["method"])] = r
    def one(t):
        dep, ts, cur, method, to, data = t; v = DEP[dep]; blk = blocks.get(f"{v[0]}:{ts}")
        res, err = (None, "no block") if blk is None else call(v[6], to, data, blk)
        return {"dep": dep, "ts": ts, "currency": cur, "method": method, "to": to, "block": blk, "result": res, "error": err, "pulled_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    def run(todo):
        with ThreadPoolExecutor(4) as ex, path.open("a") as f:
            for i, r in enumerate(ex.map(one, todo), 1):
                f.write(json.dumps(r) + "\n"); done[(r["dep"], r["ts"], r["currency"], r["method"])] = r
                if i % 250 == 0: f.flush(); print(i, "of", len(todo), flush=True)
    todo = [(dep, ts, c, m, v[1], sel(s) + arg(c)) for dep, v in DEP.items() for ts in stamps(dep) for c in v[5] for m, s in (("markets", "getActiveMarkets(uint16)"), ("rates", "getCurrencyAndRates(uint16)")) if (dep, ts, c, m) not in done]
    print(len(todo), "contract calls", flush=True); run(todo)
    ct = {}                                             # first version: the Compound token named as asset token at the earliest answered date
    for (dep, ts, c, m), r in sorted(done.items()):
        if dep == "eth_v2" and m == "rates" and r["result"] and len(r["result"]) >= 66 and c not in ct: ct[c] = "0x" + r["result"][26:66]
    print("Compound tokens", ct, flush=True)
    todo = [("eth_v2", ts, c, "ctoken", a, sel("exchangeRateStored()")) for c, a in ct.items() for ts in stamps("eth_v2") if ("eth_v2", ts, c, "ctoken") not in done]
    print(len(todo), "Compound calls", flush=True); run(todo)

    W = lambda h: [int(h[2 + 64 * i:66 + 64 * i], 16) for i in range((len(h) - 2) // 64)] if h and len(h) >= 66 else None
    S = lambda x: x - (1 << 256) if x >> 255 else x
    R = {k: W(r["result"]) for k, r in done.items()}
    pc = RAW / "prices.json"; prices = json.loads(pc.read_text()) if pc.exists() else {}
    def coin(chain, w): return "coingecko:ethereum" if int(w[5]) == 0 else f"{chain}:0x{w[5]:040x}"
    need = {}
    for dep, v in DEP.items():
        for T in maturities(dep):
            for h in HS:
                for c in v[5]:
                    w = R.get((dep, T - h * DAY, c, "rates"))
                    if w and len(w) >= 17: need.setdefault(T - h * DAY, set()).add(coin(v[0], w))
    for ts, coins in sorted(need.items()):
        miss = [x for x in coins if f"{ts}:{x}" not in prices]
        if miss:
            j = get(f"https://coins.llama.fi/prices/historical/{ts}/{','.join(miss)}?searchWidth=12h").get("coins", {})
            for x in miss: prices[f"{ts}:{x}"] = (j.get(x) or {}).get("price")
            time.sleep(0.15)
    pc.write_text(json.dumps(prices))

    rows = []
    for dep, v in DEP.items():
        chain, ver = v[0], v[2]
        def index(ts, c):     # (index value, asset token)
            w = R.get((dep, ts, c, "rates")); asset = f"0x{w[0]:040x}" if w and len(w) >= 17 else None
            if ver == 2:
                x = R.get((dep, ts, c, "ctoken")); return (x[0] if x else None), asset
            return (w[16] if asset is not None and w[16] > 0 else None), asset
        for T in maturities(dep):
            for c in v[5]:
                for h in HS:
                    t = T - h * DAY; mk = R.get((dep, t, c, "markets"))
                    if not mk or len(mk) < 2 or len(mk) != 2 + 8 * mk[1]: continue
                    hit = [mk[2 + 8 * j:10 + 8 * j] for j in range(mk[1]) if mk[2 + 8 * j + 1] == T]
                    if not hit: continue
                    _, _, fc, cash, liq, rate, orate, ptt = hit[0]; fc, liq = S(fc), S(liq)
                    It, at = index(t, c); IT, aT = index(T, c); I0, a0 = index(t - Q, c); w = R.get((dep, t, c, "rates"))
                    ctk = done.get((dep, t, c, "ctoken"), {}).get("to", "").lower()      # first version: asset token must be the Compound token at t and at T
                    same = True if ver == 3 else bool(at is not None and at == aT and at == ctk)
                    ok = bool(It and IT and same)
                    px = prices.get(f"{t}:{coin(chain, w)}") if w and len(w) >= 17 else None
                    rows.append({"dep": dep, "version": ver, "chain": chain, "currency": SYM[chain][c], "maturity": day(T), "obs_date": day(t), "h": h, "mk": f"{dep}:{SYM[chain][c]}:{day(T)}",
                                 "y": rate / 1e9 * 365 / 360 if rate else None, "y_oracle": orate / 1e9 * 365 / 360 if orate else None,
                                 "r": math.log(IT / It) / (h / 365) if ok else None,
                                 "m90": math.log(It / I0) * 365 / 90 if (It and I0 and (ver == 3 or (same and a0 in (at, None)))) else None,
                                 "fcash": fc / 1e8, "liquidity": liq / 1e8, "price": px, "size_usd": fc / 1e8 * px if px else None,
                                 "days_since_trade": (t - ptt) / DAY if ptt else None, "asset_t": at, "asset_T": aT, "asset_same": same})
    T_ = ROOT / "output" / "tables" / "notional_panel.csv"
    with T_.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    na = sum(1 for r in done.values() if r["error"] not in ("", "revert"))
    print(len(rows), "market-horizon rows;", sum(r["r"] is not None and r["y"] is not None for r in rows), "with y and r;", sum(r["r"] is not None and r["m90"] is not None and r["y"] is not None for r in rows), "with m;", na, "calls unanswered")
