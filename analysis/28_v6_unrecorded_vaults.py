"""Returns outside the exchange rate in high-spread markets; results without the vault tokens.
Rules: letter/analysis_plan.md, Addendum 10.

    python3 -I analysis/28_v6_unrecorded_vaults.py [--no-rpc]
"""
from __future__ import annotations
import importlib.util, json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "output" / "tables"; RAW = ROOT / "data" / "raw" / "chain"
def load(n, f):
    spec = importlib.util.spec_from_file_location(n, ROOT / "analysis" / f); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
m19 = load("m19", "19_v3_mean_reversion.py"); m08 = load("m08", "08_chain_index.py"); reg, hd, ch = m19.reg, m19.hd, m19.ch; bp, DAY, REPS = 1e4, 86400, 2000
pd.set_option("display.width", 320); pd.set_option("display.max_columns", 40); pd.set_option("display.float_format", lambda v: f"{v:,.3f}")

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
assert "0x" + keccak256(b"exchangeRate()")[:4].hex() == m08.SELECTOR, "keccak self-test failed"
SEL = "0x" + keccak256(b"getRewardTokens()")[:4].hex()

A = pd.read_csv(OUT / "v3_panel.csv"); B = A.dropna(subset=["m90"]).reset_index(drop=True).copy(); B["vault"] = B.fam != "none"
M = B.assign(gap=(B.y - B.r) * bp, spread=(B.y - B.m90) * bp, miss=(B.m90 - B.r) * bp).groupby("mk").agg(gap=("gap", "mean"), spread=("spread", "mean"), miss=("miss", "mean"), n=("gap", "size"), pool=("tvl_obs", "median"), token=("name", "first"), chain_id=("chain_id", "first"), market=("market", "first"), sy_addr=("sy_addr", "first"),
                                                                                                             underlying_asset=("underlying_asset", "first"), expiry_date=("expiry_date", "first"), vault=("vault", "first"), cls=("asset_class", "first")).reset_index()
cut = M.spread.quantile(2 / 3); M["high"] = M.spread >= cut
print(f"=== A. High-spread markets: top third by mean spread y - m (cut {cut:.0f} bp): {int(M.high.sum())} of {len(M)} markets; mean spread {M[M.high].spread.mean():.0f} against {M[~M.high].spread.mean():.0f} bp; mean gap {M[M.high].gap.mean():.0f} against {M[~M.high].gap.mean():.0f}")

# A1 reward tokens on chain
cache = RAW / "reward_tokens.json"; got = json.loads(cache.read_text()) if cache.exists() else {}
if "--no-rpc" not in sys.argv:
    for r in M.drop_duplicates(["chain_id", "sy_addr"]).itertuples():
        k = f"{r.chain_id}:{r.sy_addr}"
        if k in got and "tokens" in got[k]: continue
        for lab, url in m08.endpoints(int(r.chain_id), "public"):
            res = m08.http_json(url, {"jsonrpc": "2.0", "id": 1, "method": "eth_call", "params": [{"to": r.sy_addr, "data": SEL}, "latest"]})
            if "result" in res and isinstance(res["result"], str) and len(res["result"]) >= 130:
                h = res["result"][2:]; n = int(h[64:128], 16); got[k] = {"tokens": ["0x" + h[128 + 64 * i + 24: 128 + 64 * (i + 1)] for i in range(n)], "endpoint": lab}; break
            got[k] = {"error": str(res.get("error", res.get("result")))[:160], "endpoint": lab}
        cache.write_text(json.dumps(got, indent=1))
M["rw"] = [got.get(f"{r.chain_id}:{r.sy_addr}", {}).get("tokens") for r in M.itertuples()]; M["n_rw"] = M.rw.map(lambda v: np.nan if v is None else len(v))
print(f"   1. getRewardTokens() (selector {SEL}): answered for {int(M.n_rw.notna().sum())} of {len(M)} markets ({M.drop_duplicates(['chain_id','sy_addr']).n_rw.notna().sum()} of {M.drop_duplicates(['chain_id','sy_addr']).shape[0]} wrappers)")
for lab, g in (("high-spread", M[M.high]), ("other", M[~M.high])):
    a = g.dropna(subset=["n_rw"]); print(f"      {lab}: {len(a)} markets answered; with reward tokens {int((a.n_rw > 0).sum())}; mean spread with {a[a.n_rw > 0].spread.mean():.0f}, without {a[a.n_rw == 0].spread.mean():.0f}")
a = M.dropna(subset=["n_rw"]); print("      markets with reward tokens:"); print(a[a.n_rw > 0][["token", "chain_id", "expiry_date", "spread", "gap", "pool", "high", "n_rw"]].to_string(index=False) if (a.n_rw > 0).any() else "      none")

# A2 API underlying yield against the exchange-rate yield
md = pd.read_csv(ROOT / "data" / "interim" / "pendle_market_day.csv", usecols=["chain_id", "market", "timestamp", "underlyingApy", "underlyingRewardApy"], parse_dates=["timestamp"]); md["day"] = md.timestamp.dt.tz_localize(None).dt.normalize()
grp = {k: g.set_index("day").sort_index() for k, g in md.groupby(["chain_id", "market"])}; rows = []
for r in B.itertuples():
    g = grp[(r.chain_id, r.market)]; w = g.loc[pd.Timestamp(r.obs_date): pd.Timestamp(r.expiry_date) - pd.Timedelta(days=1)]
    rows.append({"api": np.log1p(w.underlyingApy.clip(lower=-0.99)).mean() if len(w) else np.nan, "api_days": len(w), "rw_days": int((w.underlyingRewardApy.fillna(0) > 0).sum())})
B = pd.concat([B, pd.DataFrame(rows)], axis=1); B["d_api"] = (B.api - B.r) * bp
print(f"   2. API underlying yield less exchange-rate yield over the outcome window: forecasts with API days {int(B.api.notna().sum())}; days with a reward yield in the API {int(B.rw_days.sum())}; all forecasts mean {B.d_api.mean():.0f}, median {B.d_api.median():.0f}, sd {B.d_api.std():.0f} bp; corr(API, r) {B.api.corr(B.r):.3f}")
M = M.merge(B.groupby("mk").d_api.mean().rename("d_api"), on="mk")
for lab, g in (("high-spread", M[M.high]), ("other", M[~M.high])): print(f"      {lab}: mean difference {g.d_api.mean():.0f} bp, median {g.d_api.median():.0f}; mean spread {g.spread.mean():.0f}; markets with difference above 25 bp: {int((g.d_api > 25).sum())} of {len(g)}")
b, se, p, V, n, G, r2 = reg(M.dropna(subset=["d_api"]), "spread", ["d_api"]); print(f"      market spread on market API difference: slope {b[1]:.2f} ({se[1]:.2f}, p={p[1]:.3f}), R2 {r2:.2f}, n {n}")
b, se, p, V, n, G, r2 = reg(M.assign(h=M.high * 1.0).dropna(subset=["d_api"]), "d_api", ["h"]); print(f"      API difference, high-spread less other: {b[1]:.0f} ({se[1]:.0f}, p={p[1]:.3f})")
print("      high-spread markets:"); print(M[M.high].sort_values("spread", ascending=False)[["token", "chain_id", "expiry_date", "n", "spread", "gap", "miss", "d_api", "pool", "n_rw", "vault"]].to_string(index=False))
M.drop(columns=["rw"]).to_csv(OUT / "v6_unrecorded.csv", index=False)

# ---------- B. without the vault tokens
print("\n=== B. Without the four vault tokens")
def block(d, lab):
    d = d.reset_index(drop=True); out = {"sample": lab, "n": len(d), "markets": d.mk.nunique()}
    x = d.assign(dl=((d.m90 - d.r).abs() - (d.y - d.r).abs()) * bp); b, se, p, V, n, G, _ = reg(x, "dl", []); tc = stats.t.ppf(.975, max(G - 1, 1)); out.update(mae_m=(d.m90 - d.r).abs().mean() * bp, mae_y=(d.y - d.r).abs().mean() * bp, gain=b[0], gain_se=se[0], gain_lo=b[0] - tc * se[0], gain_hi=b[0] + tc * se[0])
    e = (d.y - d.r).values; mu = pd.Series(e).groupby(d.mk.values).transform("mean").values; out["share_between"] = 1 - ((e - mu) ** 2).sum() / ((e - e.mean()) ** 2).sum()
    for v in ("y", "m90"): ee = (d[v] - d.r) * bp; d[f"d_{v}"] = ee - ee.groupby(d.mk).transform("mean")
    x = d.assign(dl=d.d_m90.abs() - d.d_y.abs()); b, se, p, V, n, G, _ = reg(x, "dl", []); tc = stats.t.ppf(.975, max(G - 1, 1)); out.update(w_mae_m=d.d_m90.abs().mean(), w_mae_y=d.d_y.abs().mean(), w_gain=b[0], w_se=se[0], w_lo=b[0] - tc * se[0], w_hi=b[0] + tc * se[0])
    Mm = d.assign(gap=(d.y - d.r) * bp, spread=(d.y - d.m90) * bp, miss=(d.m90 - d.r) * bp).groupby("mk").agg(gap=("gap", "mean"), spread=("spread", "mean"), miss=("miss", "mean"), pool=("tvl_obs", "median"), underlying_asset=("underlying_asset", "first"), expiry_date=("expiry_date", "first")).reset_index(); Mm["lpool"] = np.log(Mm.pool); Mm["small"] = (Mm.pool < 1e6) * 1.0
    for yv, xv, k in (("gap", "spread", "gap_on_spread"), ("miss", "spread", "miss_on_spread"), ("spread", "lpool", "spread_on_lpool"), ("spread", "small", "spread_small_less_large")):
        b, se, p, V, n, G, _ = reg(Mm, yv, [xv]); tc = stats.t.ppf(.975, max(G - 1, 1)); out.update({k: b[1], k + "_se": se[1], k + "_lo": b[1] - tc * se[1], k + "_hi": b[1] + tc * se[1]})
    out.update(spread_small=Mm[Mm.small == 1].spread.mean(), spread_large=Mm[Mm.small == 0].spread.mean(), n_small=int(Mm.small.sum()), n_large=int((1 - Mm.small).sum()), sd_gap=Mm.gap.std(), sd_spread=Mm.spread.std())
    return out
R = pd.DataFrame([block(B, "all"), block(B[~B.vault], "without vault tokens"), block(B[B.vault], "vault tokens only")]); R.to_csv(OUT / "v6_without_vaults.csv", index=False); print(R.T.to_string())

# simulation of the within-market gain on the sample without vault tokens
D = B[~B.vault].reset_index(drop=True); cr = ch.chain_rates(); ser = {k: g.set_index("ts").rate.sort_index() for k, g in cr.groupby(["chain_id", "sy_addr"])}
D["t"] = [int(pd.Timestamp(d).timestamp()) for d in D.obs_date]; D["T"] = [int(pd.Timestamp(e).timestamp()) for e in D.expiry]; mk = []
for k, g in D.groupby("mk", sort=False):
    s_ = ser[(g.chain_id.iloc[0], g.sy_addr.iloc[0])]; d0, T = g.t.min() - 90 * DAY, g["T"].iloc[0]; grid = np.arange(d0, T + 1, DAY); x = np.diff(np.interp(grid, s_.index.values, np.log(s_.values)))
    mk.append({"idx": g.index.values, "x": x, "it": ((g.t.values - d0) // DAY).astype(int), "iT": len(grid) - 1, "yrs": (T - g.t.values) / DAY / 365})
def rm(m, x):
    c = np.concatenate([[0], np.cumsum(x)]); return (c[m["iT"]] - c[m["it"]]) / m["yrs"], (c[m["it"]] - c[m["it"] - 90]) * 365 / 90
codes = pd.factorize(D.mk.values)[0]; cnt = np.bincount(codes); dm = lambda v: v - (np.bincount(codes, v, len(cnt)) / cnt)[codes]
gain = lambda r, y, m: ((np.abs(dm(m - r)) - np.abs(dm(y - r))) * bp).mean()
act = gain(D.r.values, D.y.values, D.m90.values); rng = np.random.default_rng(20261222); spread = (D.y - D.m90).values; rows = []
def sim(m, kind):
    x = m["x"]; n = len(x); mu, sd = x.mean(), x.std()
    if kind == "AR(1)":
        d = x - mu; den = (d[:-1] ** 2).sum(); phi = float(np.clip((d[1:] * d[:-1]).sum() / den, 0, .99)) if den > 0 else 0.0; e = rng.standard_normal(n) * sd * np.sqrt(1 - phi ** 2); z = np.empty(n); z[0] = rng.standard_normal() * sd
        for i in range(1, n): z[i] = phi * z[i - 1] + e[i]
        return mu + z
    k = int(np.ceil(n / 30)); st = rng.integers(0, n, k); return np.concatenate([np.take(x, np.arange(s, s + 30), mode="wrap") for s in st])[:n]
for kind in ("AR(1)", "block bootstrap"):
    ga, gb = [], []
    for _ in range(REPS):
        r, m_ = np.empty(len(D)), np.empty(len(D))
        for m in mk: r[m["idx"]], m_[m["idx"]] = rm(m, sim(m, kind))
        ga.append(gain(r, m_ + spread, m_)); gb.append(gain(r, D.y.values, m_))
    for form, v in (("(a) simulated m + actual spread", np.array(ga)), ("(b) actual y", np.array(gb))): rows.append({"process": kind, "fixed_yield": form, "data": act, "sim_mean": v.mean(), "p2.5": np.percentile(v, 2.5), "p97.5": np.percentile(v, 97.5), "share_sim_ge_data": (v >= act).mean()})
S = pd.DataFrame(rows); S.to_csv(OUT / "v6_simulation_without_vaults.csv", index=False); print("\n   gain of y over m with market means removed, without vault tokens, against simulated yields:"); print(S.to_string(index=False))

# ---------- C. not in the addendum: the main results without the markets flagged in A
print("\n=== C. (not in the addendum) Without the markets flagged in A")
flag_rw = set(M[M.n_rw > 0].mk); flag_api = set(M[M.d_api > 100].mk)
print(f"   wrappers with a reward token: {len(flag_rw)} markets; API difference above 100 bp: {len(flag_api)} markets ({', '.join(sorted(M[M.mk.isin(flag_api)].token))})")
C = pd.DataFrame([block(B[~B.mk.isin(flag_rw)], "without reward-token wrappers"), block(B[~B.mk.isin(flag_rw | flag_api)], "without reward-token wrappers and API-difference markets"), block(B[~B.vault & ~B.mk.isin(flag_rw)], "without vault tokens and reward-token wrappers")])
C.to_csv(OUT / "v6_without_flagged.csv", index=False); print(C[["sample", "n", "markets", "mae_m", "mae_y", "gain", "gain_se", "share_between", "w_mae_m", "w_mae_y", "w_gain", "w_se", "gap_on_spread", "gap_on_spread_se", "spread_small", "spread_large", "spread_small_less_large", "spread_small_less_large_se", "spread_on_lpool", "spread_on_lpool_se"]].T.to_string())
