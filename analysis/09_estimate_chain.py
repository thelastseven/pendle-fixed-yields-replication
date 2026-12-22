"""Re-estimate with the yield index rebuilt from on-chain SY exchange rates (analysis/08).

    python3 -I analysis/09_estimate_chain.py

The fixed yield y still comes from PT and YT prices. Only the index behind the realised yield r and
the current yield s changes: the API index syPrice / (ptPrice + ytPrice) is replaced by the SY
contract's exchangeRate() at the 00:00 UTC block of each day.

Specifications kept side by side (60 days, and 30/90/120 for the first three):
  A  Ethereum only, on-chain index
  B  Ethereum only, API index, restricted to the markets in A
  C  Ethereum only, API index, all Ethereum markets
  D  Full sample, API index                      (the frozen plan's estimate)
  E  Full sample, on-chain index where extracted (reported only when other chains are present)

Writes data/processed/panel_chain_h<h>.csv and output/tables/results_chain_*.csv.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "tables"
PROC = ROOT / "data" / "processed"
spec = importlib.util.spec_from_file_location("est", ROOT / "analysis" / "04_estimate.py")
est = importlib.util.module_from_spec(spec)
spec.loader.exec_module(est)


def chain_rates() -> pd.DataFrame:
    rows = []
    for f in sorted((ROOT / "data" / "raw" / "chain" / "exchange_rate").glob("*.jsonl")):
        for line in f.open():
            r = json.loads(line)
            if r.get("result"):
                rows.append((r["chain_id"], r["sy"].lower(), r["ts"], int(r["result"][:66], 16)))
    x = pd.DataFrame(rows, columns=["chain_id", "sy_addr", "ts", "rate"]).drop_duplicates(["chain_id", "sy_addr", "ts"], keep="last")
    x["rate"] = x.rate.astype(float)
    return x[x.rate > 0]


def market_days() -> pd.DataFrame:
    md = pd.read_csv(ROOT / "data" / "interim" / "pendle_market_day.csv", parse_dates=["timestamp"])
    md = md[md.days_to_expiry > 0].sort_values(["chain_id", "market", "timestamp"])
    mk = pd.read_csv(ROOT / "data" / "interim" / "pendle_markets.csv")[["chain_id", "market", "sy"]]
    md = md.merge(mk, on=["chain_id", "market"])
    md["sy_addr"] = md.sy.str.split("-").str[1].str.lower()
    md["ts"] = (md.timestamp - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().astype("int64")
    md["A"] = md.ptPrice + md.ytPrice
    md["I_api"] = md.syPrice / md.A
    md = md.merge(chain_rates(), on=["chain_id", "sy_addr", "ts"], how="left").rename(columns={"rate": "I_chain"})
    return md


def build(md: pd.DataFrame, h: int, col: str, spot_days: int = 7) -> pd.DataFrame:
    """Same rules as 04_estimate.build, with the index column chosen by `col`."""
    cls = pd.read_csv(ROOT / "data" / "asset_classification.csv", parse_dates=["expiry"])
    rows = []
    for (c, m), d in md.groupby(["chain_id", "market"]):
        d = d.reset_index(drop=True)
        k = (d.days_to_expiry - h).abs().idxmin()
        t, last = d.loc[k], d.iloc[-1]
        if abs(t.days_to_expiry - h) > 1.5 or last.days_to_expiry > 2.5 or k < 7:
            continue
        prev = d[d.timestamp == t.timestamp - pd.Timedelta(days=spot_days)]
        elapsed = (last.timestamp - t.timestamp).days / 365
        if prev.empty or elapsed <= 0:
            continue
        It, Il, Ip = t[col], last[col], prev[col].iloc[0]
        if not (np.isfinite(It) and np.isfinite(Il) and np.isfinite(Ip)) or min(It, Il, Ip) <= 0:
            continue
        win = d[(d.timestamp < t.timestamp) & (d.timestamp >= t.timestamp - pd.Timedelta(days=30))]
        dl = np.log(win[col]).diff().dropna()
        rows.append({"chain_id": c, "market": m, "obs_date": t.timestamp.date(),
                     "y": -np.log(t.ptPrice / t.A) / (t.days_to_expiry / 365),
                     "r": np.log(Il / It) / elapsed, "s": np.log(It / Ip) * 365 / spot_days,
                     "vol": dl.std() * np.sqrt(365) if len(dl) >= 15 else np.nan,
                     "tvl_obs": t.tvl, "implied_api": t.impliedApy})
    p = pd.DataFrame(rows).merge(cls, on=["chain_id", "market"])
    p["dy"], p["dr"], p["gap"] = p.y - p.s, p.r - p.s, (p.y - p.r) * 1e4
    p["flag_price"] = (p.implied_api <= 0) | (p.implied_api > 1)
    p["expiry_date"] = p.expiry.dt.date.astype(str)
    return p


def unrestricted(p: pd.DataFrame) -> dict:
    """r = a + b y + c s. Under the hypothesis b = 1 and c = 0; a no-change forecast has b = 0, c = 1."""
    n = len(p)
    if n < 10:
        return {}
    X = np.column_stack([np.ones(n), p.y.values, p.s.values])
    b, V, _, G = est.ols(p.r.values, X, [p.underlying_asset.values, p.expiry_date.values])
    se, df = np.sqrt(np.diag(V)), max(G - 1, 1)
    w = np.array([0.0, 1.0, 1.0])
    se_sum = float(np.sqrt(w @ V @ w))
    return {"u_b_fixed": b[1], "u_se_b": se[1], "u_p_b0": 2 * stats.t.sf(abs(b[1] / se[1]), df),
            "u_c_current": b[2], "u_se_c": se[2], "u_p_c0": 2 * stats.t.sf(abs(b[2] / se[2]), df),
            "u_sum": b[1] + b[2], "u_p_sum1": 2 * stats.t.sf(abs((b[1] + b[2] - 1) / se_sum), df)}


def forecast(p: pd.DataFrame) -> dict:
    e_nc, e_fx, e_av = (p.s - p.r) * 1e4, (p.y - p.r) * 1e4, ((p.s + p.y) / 2 - p.r) * 1e4
    return {"mae_nochange": e_nc.abs().mean(), "mae_fixed": e_fx.abs().mean(), "mae_average": e_av.abs().mean(),
            "rmse_nochange": np.sqrt((e_nc ** 2).mean()), "rmse_fixed": np.sqrt((e_fx ** 2).mean()),
            "rmse_average": np.sqrt((e_av ** 2).mean())}


def row(p: pd.DataFrame, spec_name: str, h: int, boot: bool) -> dict:
    a = est.h1(p, spec_name, boot=boot)
    g = est.h2(p, spec_name)
    return {"spec": spec_name, "horizon": h, **{k: v for k, v in a.items() if k != "sample"},
            **{f"gap_{k}": v for k, v in g.items() if k not in ("sample", "n")}, **unrestricted(p), **forecast(p)}


def main() -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
    md = market_days()
    cov = md.merge(pd.read_csv(ROOT / "data" / "asset_classification.csv")[["chain_id", "market", "sample"]], on=["chain_id", "market"])
    cov = cov[cov["sample"] == "main"].groupby("chain_id").agg(days=("ts", "size"), with_chain=("I_chain", "count"))
    print("Main-sample market-days with an on-chain rate\n", cov.to_string())

    # how far the two indices differ, where both exist
    both = md.dropna(subset=["I_chain", "I_api"]).copy()
    both = both[(both.I_api > 0)]
    both["g_api"] = both.groupby(["chain_id", "market"]).I_api.transform(lambda v: np.log(v).diff(7))
    both["g_chain"] = both.groupby(["chain_id", "market"]).I_chain.transform(lambda v: np.log(v).diff(7))
    dg = ((both.g_api - both.g_chain) * 365 / 7 * 1e4).dropna()
    print(f"\n7-day annualised growth, API minus on-chain (bp), {len(dg)} market-days: median {dg.median():.2f}, "
          f"median abs {dg.abs().median():.2f}, p90 abs {dg.abs().quantile(.9):.1f}, p99 abs {dg.abs().quantile(.99):.1f}")

    out, comp = [], []
    for h in (60, 30, 90, 120):
        pa, pc = build(md, h, "I_api"), build(md, h, "I_chain")
        pa, pc = pa[~pa.flag_price & (pa["sample"] == "main")], pc[~pc.flag_price & (pc["sample"] == "main")]
        pc.to_csv(PROC / f"panel_chain_h{h}.csv", index=False)
        eth_c = pc[pc.chain_id == 1]
        eth_a = pa[pa.chain_id == 1]
        eth_a_same = eth_a.merge(eth_c[["chain_id", "market"]], on=["chain_id", "market"])
        boot = h == 60
        out.append(row(eth_c, "A Ethereum, on-chain index", h, boot))
        out.append(row(eth_a_same, "B Ethereum, API index, same markets", h, boot))
        out.append(row(eth_a, "C Ethereum, API index, all", h, False))
        out.append(row(pa, "D Full sample, API index", h, False))
        if (pc.chain_id != 1).any():
            hyb = pd.concat([pc, pa.merge(pc[["chain_id", "market"]], on=["chain_id", "market"], how="left", indicator=True)
                            .query("_merge == 'left_only'").drop(columns="_merge")])
            out.append(row(pc, "E Full sample, on-chain index where extracted", h, boot))
            out.append(row(hyb, "F Full sample, on-chain where extracted, API otherwise", h, False))
        m = pa.merge(pc, on=["chain_id", "market"], suffixes=("_api", "_chain"))
        m["h"] = h
        comp.append(m[["h", "chain_id", "market", "underlying_asset_api", "r_api", "r_chain", "s_api", "s_chain"]])
    res = pd.DataFrame(out)
    res.to_csv(OUT / "results_chain_specs.csv", index=False)
    comp = pd.concat(comp)
    comp["d_r_bp"], comp["d_s_bp"] = (comp.r_api - comp.r_chain) * 1e4, (comp.s_api - comp.s_chain) * 1e4
    comp.to_csv(OUT / "results_chain_index_compare.csv", index=False)

    show = ["spec", "n", "assets", "dates", "alpha_bp", "se_alpha_bp", "beta", "se_beta", "p_beta_eq_0", "p_beta_eq_1", "p_joint", "r2",
            "gap_mean_gap_bp", "gap_se_bp", "gap_p", "gap_share_positive"]
    for h in (60, 30, 90, 120):
        print(f"\nSpread regression and mean gap, {h} days\n", res[res.horizon == h][show].to_string(index=False))
    r60 = res[res.horizon == 60]
    print("\nWild-cluster bootstrap joint p, 60 days\n", r60[["spec", "p_joint_wild_date", "p_joint_wild_asset"]].dropna().to_string(index=False))
    print("\nUnrestricted r = a + b y + c s, 60 days\n", r60[["spec", "n"] + [c for c in res.columns if c.startswith("u_")]].to_string(index=False))
    print("\nForecast errors (bp), 60 days\n", r60[["spec", "n"] + [c for c in res.columns if c.startswith(("mae", "rmse"))]].to_string(index=False))
    c60 = comp[comp.h == 60]
    print(f"\nPer-market difference API minus on-chain at 60 days ({len(c60)} markets): realised r median abs "
          f"{c60.d_r_bp.abs().median():.2f} bp, max abs {c60.d_r_bp.abs().max():.1f}; current s median abs "
          f"{c60.d_s_bp.abs().median():.2f} bp, max abs {c60.d_s_bp.abs().max():.1f}")
    print(c60.reindex(c60.d_s_bp.abs().sort_values(ascending=False).index).head(8)[
        ["market", "underlying_asset_api", "r_api", "r_chain", "s_api", "s_chain", "d_r_bp", "d_s_bp"]].to_string(index=False))


if __name__ == "__main__":
    main()
