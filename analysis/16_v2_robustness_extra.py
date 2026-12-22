"""Version 2, further checks on the 58 markets: stronger benchmarks, robust estimators,
out-of-sample nested comparison, panel of forecast origins.

    python3 -I analysis/16_v2_robustness_extra.py
"""
from __future__ import annotations
import importlib.util, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "tables"
spec = importlib.util.spec_from_file_location("v2", ROOT / "analysis" / "15_v2_tables.py")
v2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v2)
sd, est, ch, reg, z = v2.sd, v2.est, v2.ch, v2.reg, v2.z
bp = 1e4


def long_yields(md, p):
    """Trailing yields over 14, 30 and 60 days and since the first reading, at each market's forecast date."""
    m = md.set_index(["chain_id", "market"]).sort_index(); rows = []
    for r in p.itertuples():
        d = m.loc[(r.chain_id, r.market)].sort_values("timestamp")
        d = d[d.timestamp.dt.date <= pd.Timestamp(r.obs_date).date()]
        li = np.log(d.I_chain.where(d.I_chain > 0)).dropna().reset_index(drop=True)
        o = {"chain_id": r.chain_id, "market": r.market}
        for w in (14, 60):
            o[f"s{w}"] = (li.iloc[-1] - li.iloc[-1 - w]) * 365 / w if len(li) > w else np.nan
        o["s_all"] = (li.iloc[-1] - li.iloc[0]) * 365 / (len(li) - 1)
        rows.append(o)
    return p.merge(pd.DataFrame(rows), on=["chain_id", "market"])


def fit(d, cols, yv="r"):
    b, se, p, V, n, G = reg(d, yv, cols)
    return dict(zip(["const"] + cols, zip(b, se, p))), n, G, (b, V)


def line(tag, res, keys, n, G):
    print(f"   {tag} (n={n}, G={G}): " + "; ".join(f"{k} {res[k][0]:.3f} ({res[k][1]:.3f}, p={res[k][2]:.3f})" for k in keys))


def main():
    pd.set_option("display.width", 250); pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
    md = ch.market_days()
    d = pd.read_csv(OUT / "v2_panel_h60.csv")
    keep = d[["chain_id", "market"]]
    d = long_yields(md, d)
    d["v"] = z(d.V30); d["lv"] = z(np.log(d.V30))
    for c in ("y", "s", "s14", "s30", "s60", "s_all"):
        d[c + "v"] = d[c] * d.v; d[c + "lv"] = d[c] * d.lv

    print("=== A. Stronger backward-looking benchmarks (levels of V; then log V)")
    for vs, tag in (("v", "levels"), ("lv", "log")):
        for bench in (["s"], ["s30"], ["s", "s30"], ["s", "s14", "s30"], ["s", "s30", "s_all"]):
            cols = bench + ["y", vs, "y" + vs] + [b + vs for b in bench]
            x = d.dropna(subset=cols)
            res, n, G, (b, V) = fit(x, cols)
            w = np.zeros(len(b)); iy, iyv = 1 + cols.index("y"), 1 + cols.index("y" + vs)
            out = []
            for q in (0.1, 0.5, 0.9):
                w[:] = 0; w[iy], w[iyv] = 1, x[vs].quantile(q); out.append(f"q{int(q*100)} {w@b:.2f} ({np.sqrt(w@V@w):.2f})")
            # joint test that all benchmark interactions are zero is not needed; report y x V
            print(f"   [{tag}] benchmark {'+'.join(bench)} with all interactions: y x V {res['y'+vs][0]:.3f} ({res['y'+vs][1]:.3f}, p={res['y'+vs][2]:.3f}); slope on y: {', '.join(out)}; n={n}")
    # collinearity
    print("   correlations:", d[["y", "s", "s30", "s_all"]].corr().round(2).loc["y"].to_dict(), "| s vs s30", round(d.s.corr(d.s30), 3))
    hi = d[d.V30 >= d.V30.quantile(2 / 3)]
    print("   top tercile: corr(s,s30)", round(hi.s.corr(hi.s30), 2), "corr(y,s30)", round(hi.y.corr(hi.s30), 2), "corr(y,s)", round(hi.y.corr(hi.s), 2))
    # top tercile horse race
    for cols in (["s", "y"], ["s30", "y"], ["s", "s30", "y"]):
        res, n, G, _ = fit(hi, cols); line(f"top tercile r on {'+'.join(cols)}", res, cols, n, G)
    lo = d[d.V30 < d.V30.quantile(2 / 3)]
    for cols in (["s", "y"], ["s30", "y"], ["s", "s30", "y"]):
        res, n, G, _ = fit(lo, cols); line(f"lower two terciles r on {'+'.join(cols)}", res, cols, n, G)

    print("\n=== B. Robust estimators for equation (3)")
    import statsmodels.api as sm
    cols = ["s", "y", "v", "yv", "sv"]; X = sm.add_constant(d[cols]); 
    for name, m in (("Huber M", sm.RLM(d.r, X, M=sm.robust.norms.HuberT()).fit()), ("Tukey bisquare", sm.RLM(d.r, X, M=sm.robust.norms.TukeyBiweight()).fit()),
                    ("Median regression", sm.QuantReg(d.r, X).fit(q=0.5))):
        print(f"   {name}: y x V {m.params['yv']:.3f} ({m.bse['yv']:.3f}); y {m.params['y']:.3f} ({m.bse['y']:.3f}); s x V {m.params['sv']:.3f}")
    cols = ["s", "y", "lv", "ylv", "slv"]; X = sm.add_constant(d[cols])
    for name, m in (("Huber M, log V", sm.RLM(d.r, X, M=sm.robust.norms.HuberT()).fit()), ("Median regression, log V", sm.QuantReg(d.r, X).fit(q=0.5))):
        print(f"   {name}: y x V {m.params['ylv']:.3f} ({m.bse['ylv']:.3f})")
    # weighted by inverse residual scale ~ V (heteroskedasticity): WLS with weights 1/(V^2 floor)
    wgt = 1 / np.maximum(d.V30, d.V30.quantile(0.25)) ** 1
    cols = ["s", "y", "v", "yv", "sv"]; X = sm.add_constant(d[cols])
    m = sm.WLS(d.r, X, weights=wgt).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.underlying_asset)[0]})
    print(f"   WLS, weights 1/V: y x V {m.params['yv']:.3f} ({m.bse['yv']:.3f})")
    # permutation test: shuffle V across markets
    rng = np.random.default_rng(7); b0 = fit(d, cols)[0]["yv"][0]; hits = 0; N = 4999
    Xb = d[["s", "y"]].values; vv = d.v.values
    for _ in range(N):
        pv = rng.permutation(vv); Xp = np.column_stack([np.ones(len(d)), Xb, pv, Xb[:, 1] * pv, Xb[:, 0] * pv])
        hits += abs(np.linalg.lstsq(Xp, d.r.values, rcond=None)[0][4]) >= abs(b0)
    print(f"   permutation p for y x V (uncertainty shuffled across markets, {N} draws): {(hits+1)/(N+1):.4f}")

    print("\n=== C. Out-of-sample nested comparison (expanding window, markets expired before the forecast date)")
    d["obs"] = pd.to_datetime(d.obs_date); d["exp"] = pd.to_datetime(d.expiry).dt.tz_localize(None)
    def oos(cols_small, cols_big, min_train=20, vs="lv"):
        rows = []
        for r in d.itertuples():
            tr = d[d.exp < r.obs]
            if len(tr) < min_train: continue
            mu, sg = np.log(tr.V30).mean(), np.log(tr.V30).std()
            def prep(x):
                x = x.copy(); x["u"] = (np.log(x.V30) - mu) / sg
                for c in ("y", "s", "s30"): x[c + "u"] = x[c] * x.u
                return x
            t, o = prep(tr), prep(d.loc[[r.Index]])
            f = {}
            for nm, cols in (("small", cols_small), ("big", cols_big)):
                Xt = np.column_stack([np.ones(len(t))] + [t[c].values for c in cols])
                bb = np.linalg.lstsq(Xt, t.r.values, rcond=None)[0]
                f[nm] = float(np.r_[1, [o[c].iloc[0] for c in cols]] @ bb)
            rows.append({"r": r.r, **f, "asset": r.underlying_asset, "date": r.expiry_date})
        x = pd.DataFrame(rows); e1, e2 = (x.r - x.small) * bp, (x.r - x.big) * bp
        cw = e1 ** 2 - (e2 ** 2 - ((x.small - x.big) * bp) ** 2)
        b, V, _, G = est.ols(cw.values, np.ones((len(x), 1)), [x.asset.values, x.date.values]); tcw = b[0] / np.sqrt(V[0, 0])
        dm = e1 ** 2 - e2 ** 2; b2, V2, _, _ = est.ols(dm.values, np.ones((len(x), 1)), [x.asset.values, x.date.values])
        return {"n": len(x), "RMSE_small": np.sqrt((e1 ** 2).mean()), "RMSE_big": np.sqrt((e2 ** 2).mean()), "MAE_small": e1.abs().mean(), "MAE_big": e2.abs().mean(),
                "OOS_R2": 1 - (e2 ** 2).sum() / (e1 ** 2).sum(), "CW_t": tcw, "CW_p_one_sided": stats.t.sf(tcw, max(G - 1, 1)), "DM_p": 2 * stats.t.sf(abs(b2[0] / np.sqrt(V2[0, 0])), max(G - 1, 1))}
    tests = [("s  vs  s + y", ["s"], ["s", "y"]),
             ("s, V, s x V  vs  + y", ["s", "u", "su"], ["s", "u", "su", "y"]),
             ("s, V, s x V  vs  + y, y x V", ["s", "u", "su"], ["s", "u", "su", "y", "yu"]),
             ("s, y  vs  s, y, V, s x V, y x V", ["s", "y"], ["s", "y", "u", "su", "yu"]),
             ("s, s30, V, s x V, s30 x V  vs  + y, y x V", ["s", "s30", "u", "su", "s30u"], ["s", "s30", "u", "su", "s30u", "y", "yu"]),
             ("s30, V, s30 x V  vs  + y, y x V", ["s30", "u", "s30u"], ["s30", "u", "s30u", "y", "yu"])]
    O = pd.DataFrame([{"comparison": t, **oos(a, b_)} for t, a, b_ in tests]); O.to_csv(OUT / "v2_oos_nested.csv", index=False); print(O.to_string(index=False))
    O2 = pd.DataFrame([{"comparison": t + " (min train 25)", **oos(a, b_, 25)} for t, a, b_ in tests[2:4]]); print(O2.to_string(index=False))

    print("\n=== D. Panel of forecast origins (every 15 days from 120 to 30 days before expiry), the 58 markets")
    frames = []
    for h in (30, 45, 60, 75, 90, 105, 120):
        p = v2.panel(md, h).merge(keep, on=["chain_id", "market"]); p["h"] = h; frames.append(p)
    P = pd.concat(frames).dropna(subset=["V30", "r", "s", "y"]).reset_index(drop=True)
    P["mk"] = P.chain_id.astype(str) + P.market
    print("   observations", len(P), "markets", P.mk.nunique(), "by horizon", P.groupby("h").size().to_dict())
    for hh in sorted(P.h.unique()): P[f"h{hh}"] = (P.h == hh).astype(float)
    hd = [f"h{hh}" for hh in sorted(P.h.unique())[1:]]
    for vs, tag in (("V30", "levels"), ("lV", "log"), ("rk", "rank within horizon")):
        P["lV"] = np.log(P.V30); P["rk"] = P.groupby("h").V30.rank(pct=True)
        P["v"] = P.groupby("h")[vs].transform(z) if vs != "rk" else z(P.rk)
        P["yv"], P["sv"] = P.y * P.v, P.s * P.v
        cols = ["s", "y", "v", "yv", "sv"] + hd
        res, n, G, (b, V) = fit(P, cols)
        out = []
        for q in (0.1, 0.5, 0.9):
            w = np.zeros(len(b)); w[2], w[4] = 1, P.v.quantile(q); out.append(f"q{int(q*100)} {w@b:.2f} ({np.sqrt(w@V@w):.2f})")
        print(f"   [{tag}, standardised within horizon] y x V {res['yv'][0]:.3f} ({res['yv'][1]:.3f}, p={res['yv'][2]:.4f}); s x V {res['sv'][0]:.3f} ({res['sv'][1]:.3f}); slope on y {', '.join(out)}; n={n}, G={G}")
        if vs == "V30":
            for hh in sorted(P.h.unique()):
                g = P[P.h == hh]; r_, n_, G_, _ = fit(g, ["s", "y", "v", "yv", "sv"]); print(f"      h={hh}: y x V {r_['yv'][0]:.3f} ({r_['yv'][1]:.3f}) n={n_}")
        if vs == "lV":
            for hh in sorted(P.h.unique()):
                g = P[P.h == hh]; r_, n_, G_, _ = fit(g, ["s", "y", "v", "yv", "sv"]); print(f"      h={hh} log: y x V {r_['yv'][0]:.3f} ({r_['yv'][1]:.3f}) n={n_}")
    # what happens at 30 days in levels
    g = P[P.h == 30].copy(); g["v"] = z(g.V30); g["yv"], g["sv"] = g.y * g.v, g.s * g.v
    print("   30 days, most uncertain markets:\n", g.sort_values("V30", ascending=False)[["name", "expiry_date", "V30", "y", "s", "r"]].head(6).assign(V30=lambda x: x.V30 * bp).round(4).to_string(index=False))
    loo = [(a, fit(g[g["name"] != a].assign(v=lambda x: z(x.V30)).assign(yv=lambda x: x.y * x.v, sv=lambda x: x.s * x.v), ["s", "y", "v", "yv", "sv"])[0]["yv"][0]) for a in g["name"].unique()]
    print("   30 days leave one token out, y x V from", min(loo, key=lambda t: t[1]), "to", max(loo, key=lambda t: t[1]))
    P.to_csv(OUT / "v2_panel_origins.csv", index=False)


if __name__ == "__main__":
    main()
