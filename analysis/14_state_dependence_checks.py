"""Exploratory checks of the state-dependent-yield protocol (2026-12-22). Not pre-specified.

    python3 -I analysis/14_state_dependence_checks.py          # 59-market test sample
    python3 -I analysis/14_state_dependence_checks.py all      # plus the 3 markets promoted by documentation (62)

Protocol: design/Pendle_State_Dependent_Yield_Research_Protocol.docx. Main sample, on-chain index.
r realised yield, s current (7-day) floating yield, y fixed (implied) yield, V uncertainty known at t.
V (primary) = SD of daily changes in the 7-day floating yield over the 30 days ending at t.
Writes output/tables/state_dependence_*.csv.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "tables"
TAG = ""


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "analysis" / file)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


est, ch = load("est", "04_estimate.py"), load("ch", "09_estimate_chain.py")
CL = ["underlying_asset", "expiry_date"]


def uncertainty(md: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Uncertainty measures and trailing means at each market's forecast date, from data up to t only."""
    rows = []
    md = md.set_index(["chain_id", "market"]).sort_index()
    for row in panel.itertuples():
        d = md.loc[(row.chain_id, row.market)].sort_values("timestamp")
        d = d[d.timestamp.dt.date <= pd.Timestamp(row.obs_date).date()]
        li = np.log(d.I_chain.where(d.I_chain > 0)).reset_index(drop=True)
        s7 = (li - li.shift(7)) * 365 / 7
        ds7, d1 = s7.diff(), li.diff() * 365
        out = {"chain_id": row.chain_id, "market": row.market, "hist_days": int(li.notna().sum())}
        for w in (14, 30, 60):
            x = ds7.iloc[-w:].dropna()
            out[f"V{w}"] = x.std() if len(x) >= max(10, int(0.7 * w)) else np.nan
        x = ds7.iloc[-30:].dropna()
        out["Vmad30"] = x.abs().mean() if len(x) >= 21 else np.nan
        x = d1.iloc[-30:].dropna()
        out["Vdaily30"] = x.std() if len(x) >= 21 else np.nan
        out["shock7"] = abs(s7.iloc[-1] - s7.iloc[-8]) if len(s7) > 8 else np.nan
        out["s30"] = (li.iloc[-1] - li.iloc[-31]) * 365 / 30 if len(li) > 30 else np.nan
        rows.append(out)
    return panel.merge(pd.DataFrame(rows), on=["chain_id", "market"])


def reg(d, yv, cols, cl=CL):
    d = d.dropna(subset=[yv] + cols)
    X = np.column_stack([np.ones(len(d))] + [d[c].values for c in cols])
    b, V, _, G = est.ols(d[yv].values, X, [d[c].values for c in cl])
    se = np.sqrt(np.diag(V)); df = max(G - 1, 1)
    return b, se, 2 * stats.t.sf(np.abs(b / se), df), V, len(d), G


def z(x):
    return (x - x.mean()) / x.std()


def model2(d, vcol, tag):
    d = d.dropna(subset=[vcol, "r", "s", "y"]).copy()
    d["v"] = z(d[vcol]); d["yv"], d["sv"] = d.y * d.v, d.s * d.v
    b, se, p, V, n, G = reg(d, "r", ["s", "y", "v", "yv", "sv"])
    res = {"spec": tag, "n": n, "clusters": G, "b_s": b[1], "b_y": b[2], "se_y": se[2], "b4_yxV": b[4], "se_b4": se[4],
           "p_b4": p[4], "b5_sxV": b[5], "se_b5": se[5], "p_b5": p[5]}
    for q in (0.1, 0.5, 0.9):
        v = d.v.quantile(q); w = np.zeros(6); w[2], w[4] = 1, v
        res[f"slope_y_q{int(q*100)}"] = w @ b; res[f"se_q{int(q*100)}"] = float(np.sqrt(w @ V @ w))
    return res


def model3(d, vcol, bench, tag):
    d = d.dropna(subset=[vcol, "r", bench, "y"]).copy()
    d["v"] = z(d[vcol])
    out = []
    for loss, f, scale in (("absolute", np.abs, 1e4), ("squared", np.square, 1e8)):
        d["fa"] = (f(d.r - d[bench]) - f(d.r - d.y)) * scale
        b, se, p, V, n, G = reg(d, "fa", ["v"])
        v90 = d.v.quantile(0.9); w = np.array([1, v90]); fa90, se90 = w @ b, float(np.sqrt(w @ V @ w))
        out.append({"spec": tag, "benchmark": bench, "loss": loss, "n": n, "mean_FA": d.fa.mean(), "delta": b[1], "se_delta": se[1],
                    "p_delta": p[1], "FA_at_p90": fa90, "se_FA_p90": se90, "spearman": stats.spearmanr(d.v, d.fa)[0],
                    "p_spearman": stats.spearmanr(d.v, d.fa)[1]})
    return out


def terciles(d, vcol):
    d = d.dropna(subset=[vcol]).copy()
    d["tercile"] = pd.qcut(d[vcol], 3, labels=["low", "medium", "high"])
    rows = []
    for t, g in d.groupby("tercile", observed=True):
        e = {k: (g.r - f) * 1e4 for k, f in (("current", g.s), ("current30", g.s30), ("fixed", g.y), ("average", (g.s + g.y) / 2))}
        rows.append({"tercile": t, "n": len(g), "V_median_bp": g[vcol].median() * 1e4,
                     **{f"MAE_{k}": v.abs().mean() for k, v in e.items()}, **{f"RMSE_{k}": np.sqrt((v ** 2).mean()) for k, v in e.items()},
                     "fixed_closer_share": float((e["fixed"].abs() < e["current"].abs()).mean()),
                     "abs_move_median_bp": ((g.r - g.s).abs() * 1e4).median()})
    return pd.DataFrame(rows)


def model4(d, vcol, min_train=20):
    """Chronological: weights fitted on markets that expired before the forecast date. Squared training loss."""
    d = d.dropna(subset=[vcol, "r", "s", "y"]).copy()
    d["obs"] = pd.to_datetime(d.obs_date); d["exp"] = pd.to_datetime(d.expiry).dt.tz_localize(None)
    f_state, f_const, w_state = [], [], []
    for row in d.itertuples():
        tr = d[d.exp < row.obs]
        if len(tr) < min_train:
            f_state.append(np.nan); f_const.append(np.nan); w_state.append(np.nan); continue
        mu, sd = np.log(tr[vcol]).mean(), np.log(tr[vcol]).std()
        vt, v0 = (np.log(tr[vcol]) - mu) / sd, (np.log(getattr(row, vcol)) - mu) / sd

        def loss(th, state=True):
            w = 1 / (1 + np.exp(-(th[0] + (th[1] * vt if state else 0))))
            return (((1 - w) * tr.s + w * tr.y - tr.r) ** 2).mean() * 1e4 + 1e-3 * np.sum(np.square(th))

        a = optimize.minimize(loss, [0.0, 0.0], method="Nelder-Mead").x
        c = optimize.minimize(lambda th: loss([th[0], 0.0], False), [0.0], method="Nelder-Mead").x
        w = 1 / (1 + np.exp(-(a[0] + a[1] * v0))); wc = 1 / (1 + np.exp(-c[0]))
        f_state.append((1 - w) * row.s + w * row.y); f_const.append((1 - wc) * row.s + wc * row.y); w_state.append(w)
    d["M4"], d["Mconst"], d["w_state"] = f_state, f_const, w_state
    d["M1"], d["M2"], d["M3"] = d.s, d.y, (d.s + d.y) / 2
    c = d.dropna(subset=["M4"])
    rows = []
    for m in ("M1", "M2", "M3", "Mconst", "M4"):
        e = (c.r - c[m]) * 1e4
        r_ = {"forecast": m, "n": len(c), "MAE_bp": e.abs().mean(), "RMSE_bp": np.sqrt((e ** 2).mean())}
        if m != "M4":
            e4 = (c.r - c.M4) * 1e4
            for loss, f in (("abs", np.abs), ("sq", np.square)):
                c2 = c.assign(dl=(f(e) - f(e4)).values)
                b, se, p, *_ = reg(c2, "dl", [])
                r_[f"M4_gain_{loss}"], r_[f"p_{loss}"] = b[0], p[0]
        rows.append(r_)
    return pd.DataFrame(rows), c.w_state.describe()


def main() -> None:
    pd.set_option("display.width", 250); pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
    md = ch.market_days()
    use_all = len(sys.argv) > 1 and sys.argv[1] == "all"
    global TAG
    TAG = "_all" if use_all else ""
    pr = pd.read_csv(ROOT / "data" / "promotion_check.csv")
    pr = pr[pr.decision == "promote"][["chain_id", "market"]].assign(promoted=True)
    panels = {}
    for h in (60, 30, 90, 120):
        p = ch.build(md, h, "I_chain").merge(pr, on=["chain_id", "market"], how="left")
        p["promoted"] = p.promoted.fillna(False).astype(bool)
        p = p[~p.flag_price & ((p["sample"] == "main") | (p.promoted & use_all))]
        panels[h] = uncertainty(md, p)
    print("sample:", "62-market (test plus promoted)" if use_all else "59-market test sample", "| n at 60 days:", len(panels[60]))
    d = panels[60]
    vs = ["V30", "V14", "V60", "Vmad30", "Vdaily30", "shock7"]
    print("0. Coverage and distribution of V at 60 days (bp of annual yield)")
    print((d[vs] * 1e4).describe(percentiles=[.1, .5, .9]).T[["count", "mean", "10%", "50%", "90%", "max"]].to_string())
    print("   history days at t: min", d.hist_days.min(), "median", d.hist_days.median())
    d["move"] = (d.r - d.s).abs()
    print("   does V known at t predict the size of the later move |r - s|? Spearman:",
          {v: round(stats.spearmanr(d[v], d.move, nan_policy="omit")[0], 2) for v in vs})
    print("   V30 by asset class (median bp):", (d.groupby("asset_class").V30.median() * 1e4).round(1).to_dict(),
          "n", d.groupby("asset_class").size().to_dict())

    print("\n1. What drives the squared-error advantage of the fixed yield (60 days)")
    d["fa_sq"] = ((d.r - d.s) ** 2 - (d.r - d.y) ** 2) * 1e8
    d["fa_abs"] = ((d.r - d.s).abs() - (d.r - d.y).abs()) * 1e4
    top = d.reindex(d.fa_sq.abs().sort_values(ascending=False).index).head(6)
    print(f"   sum of squared-loss differences {d.fa_sq.sum():,.0f} bp^2; mean {d.fa_sq.mean():,.0f}")
    print((top.assign(s_bp=top.s * 1e4, y_bp=top.y * 1e4, r_bp=top.r * 1e4, V30_bp=top.V30 * 1e4,
                      V30_pct=d.V30.rank(pct=True).loc[top.index])[["name", "expiry_date", "s_bp", "y_bp", "r_bp", "fa_sq", "fa_abs", "V30_bp", "V30_pct"]]).to_string(index=False))
    for k in (1, 2, 3):
        rest = d.drop(top.index[:k])
        print(f"   without the top {k}: RMSE no-change {np.sqrt(((rest.r-rest.s)**2).mean())*1e4:.0f}, fixed {np.sqrt(((rest.r-rest.y)**2).mean())*1e4:.0f}; "
              f"MAE {((rest.r-rest.s).abs().mean())*1e4:.0f} vs {((rest.r-rest.y).abs().mean())*1e4:.0f}")

    print("\n2. Terciles of V30, 60 days (errors in bp)")
    t = terciles(d, "V30"); t.to_csv(OUT / f"state_dependence_terciles{TAG}.csv", index=False); print(t.to_string(index=False))

    print("\n3. Model 2: r = a + b1 s + b2 y + b3 V + b4 y*V + b5 s*V, V standardised")
    d["lV30"] = np.log(d.V30); d["rankV30"] = d.V30.rank(pct=True)
    m2 = [model2(d, v, f"60d {v}") for v in ["V30", "lV30", "rankV30", "V14", "V60", "Vmad30", "Vdaily30", "shock7"]]
    pooled = pd.concat([panels[h].assign(h=h) for h in (30, 60, 90, 120)])
    pooled["lV30"] = np.log(pooled.V30)
    for v in ("V30", "lV30"):
        x = pooled.dropna(subset=[v]).copy(); x["v"] = z(x[v]); x["yv"], x["sv"] = x.y * x.v, x.s * x.v
        b, se, p, V, n, G = reg(x, "r", ["s", "y", "v", "yv", "sv"])
        m2.append({"spec": f"pooled 30-120d {v}", "n": n, "clusters": G, "b_s": b[1], "b_y": b[2], "se_y": se[2], "b4_yxV": b[4],
                   "se_b4": se[4], "p_b4": p[4], "b5_sxV": b[5], "se_b5": se[5], "p_b5": p[5]})
    m2 = pd.DataFrame(m2); m2.to_csv(OUT / f"state_dependence_model2{TAG}.csv", index=False); print(m2.to_string(index=False))
    loo = []
    for a in d.underlying_asset.unique():
        loo.append(model2(d[d.underlying_asset != a], "lV30", a)["b4_yxV"])
    print(f"   leave one asset out, log V30: b4 between {min(loo):.3f} and {max(loo):.3f}")

    print("\n4. Model 3: FA = |r - bench| - |r - y| (bp) and squared (bp^2) on standardised V; positive = fixed yield closer")
    m3 = []
    for v in ("V30", "lV30", "V14", "V60", "shock7"):
        m3 += model3(d, v, "s", f"60d {v}")
    m3 += model3(d, "lV30", "s30", "60d lV30, 30-day current yield as benchmark")
    for h in (30, 90, 120):
        x = panels[h].copy(); x["lV30"] = np.log(x.V30); m3 += model3(x, "lV30", "s", f"{h}d lV30")
    m3 = pd.DataFrame(m3); m3.to_csv(OUT / f"state_dependence_model3{TAG}.csv", index=False); print(m3.to_string(index=False))
    loo = [model3(d[d.underlying_asset != a], "lV30", "s", a) for a in d.underlying_asset.unique()]
    print(f"   leave one asset out, log V30: delta(abs) between {min(x[0]['delta'] for x in loo):.1f} and {max(x[0]['delta'] for x in loo):.1f}; "
          f"delta(sq) between {min(x[1]['delta'] for x in loo):,.0f} and {max(x[1]['delta'] for x in loo):,.0f}")

    print("\n5. Is it the market or mean reversion? 30-day trailing yield against the 7-day one, same test")
    x = d.dropna(subset=["s30", "lV30"]).copy(); x["v"] = z(x.lV30)
    for loss, f, sc in (("absolute", np.abs, 1e4), ("squared", np.square, 1e8)):
        x["fa"] = (f(x.r - x.s) - f(x.r - x.s30)) * sc
        b, se, p, *_ = reg(x, "fa", ["v"])
        print(f"   {loss}: mean gain of s30 over s7 {x.fa.mean():,.1f}; slope on V {b[1]:,.1f} (s.e. {se[1]:,.1f}, p = {p[1]:.3f}), n = {len(x)}")
    e = {k: (x.r - f) * 1e4 for k, f in (("s7", x.s), ("s30", x.s30), ("fixed", x.y), ("avg s30+fixed", (x.s30 + x.y) / 2))}
    print("   MAE / RMSE:", {k: (round(v.abs().mean()), round(np.sqrt((v ** 2).mean()))) for k, v in e.items()})

    print("\n6. Model 4: uncertainty-dependent weight, chronological, 60 days")
    m4, w = model4(d, "V30"); m4.to_csv(OUT / f"state_dependence_model4{TAG}.csv", index=False)
    print(m4.to_string(index=False)); print("   weight on the fixed yield out of sample: ", w[["min", "50%", "max"]].round(2).to_dict())
    d.to_csv(OUT / f"state_dependence_panel_h60{TAG}.csv", index=False)


if __name__ == "__main__":
    main()
