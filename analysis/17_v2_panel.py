"""Version 2 of the letter, final design: panel of forecast dates on all 62 verified markets.

    python3 -I analysis/17_v2_panel.py

Each market is observed 30, 45, 60, 75, 90, 105 and 120 days before expiry. An observation enters when the
30-day uncertainty measure exists at that date. U is the percentile rank of uncertainty among observations at
the same horizon (0 to 1). Writes output/tables/v2p_*.csv and output/figures/Figure_1_v2.{png,pdf}.
"""
from __future__ import annotations
import importlib.util, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import optimize, stats
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "tables"
spec = importlib.util.spec_from_file_location("v2", ROOT / "analysis" / "15_v2_tables.py")
v2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v2)
sd, est, ch, z = v2.sd, v2.est, v2.ch, v2.z
HS = (30, 45, 60, 75, 90, 105, 120)
CL = ["underlying_asset", "expiry_date"]
bp = 1e4


def build(md, col="I_chain", hs=HS):
    fr = []
    for h in hs:
        p = v2.panel(md, h, col); p["h"] = h; fr.append(p)
    A = pd.concat(fr).dropna(subset=["r", "s", "y", "V30"]).reset_index(drop=True)
    A["mk"] = A.chain_id.astype(str) + A.market
    return prep(A)


def prep(A):
    A = A.copy()
    A["U"] = A.groupby("h").V30.rank(pct=True)
    for c, v in (("U14", "V14"), ("U60", "V60"), ("Ud", "Vdaily30"), ("Um", "Vmad30"), ("Ush", "shock7")):
        A[c] = A.groupby("h")[v].rank(pct=True)
    lv = np.log(A.V30.clip(lower=1e-12)); A["lnV"] = z(lv.clip(lv.quantile(.01), lv.quantile(.99)))
    A["q"] = pd.cut(A.U, [0, .2, .4, .6, .8, 1], labels=[1, 2, 3, 4, 5], include_lowest=True).astype(int)
    A["ter"] = pd.cut(A.U, [0, 1 / 3, 2 / 3, 1], labels=[1, 2, 3], include_lowest=True).astype(int)
    for hh in sorted(A.h.unique()): A[f"h{hh}"] = (A.h == hh).astype(float)
    A["staked"] = (A.asset_class == "staked").astype(float); A["ltvl"] = np.log(A.tvl_obs); A["eth"] = (A.chain_id == 1).astype(float)
    A["obs"] = pd.to_datetime(A.obs_date); A["exp"] = pd.to_datetime(A.expiry).dt.tz_localize(None)
    return A


def hd(A):
    hs = sorted(A.h.unique()); return [f"h{x}" for x in hs[1:]]


def reg(d, yv, cols, cl=CL):
    d = d.dropna(subset=[yv] + cols)
    X = np.column_stack([np.ones(len(d))] + [d[c].values for c in cols])
    b, V, u, G = est.ols(d[yv].values, X, [d[c].values for c in cl])
    se = np.sqrt(np.diag(V)); df = max(G - 1, 1)
    r2 = 1 - u @ u / ((d[yv] - d[yv].mean()) ** 2).sum()
    return b, se, 2 * stats.t.sf(np.abs(b / se), df), V, len(d), G, r2


def inter(A, u="U", s="s", extra=(), cl=CL, tag="", boot=False):
    d = A.dropna(subset=[u, "r", s, "y"] + list(extra)).copy()
    d["yu"], d["su"] = d.y * d[u], d[s] * d[u]
    cols = [s, "y", u, "yu", "su"] + list(extra) + hd(d)
    b, se, p, V, n, G, r2 = reg(d, "r", cols, cl)
    res = {"spec": tag, "n": n, "markets": d.mk.nunique(), "clusters": G, "b_s": b[1], "se_s": se[1], "p_s": p[1], "b_y": b[2], "se_y": se[2], "p_y": p[2],
           "b_u_bp": b[3] * bp, "se_u_bp": se[3] * bp, "b4": b[4], "se_b4": se[4], "p_b4": p[4], "b5": b[5], "se_b5": se[5], "p_b5": p[5], "r2": r2}
    for q in (0.1, 0.5, 0.9):
        w = np.zeros(len(b)); w[2], w[4] = 1, d[u].quantile(q)
        res[f"slope_q{int(q*100)}"], res[f"se_q{int(q*100)}"] = w @ b, float(np.sqrt(w @ V @ w))
    if boot:
        res["p_wild_asset"] = v2.wild_coef(d, "r", cols, 4, "underlying_asset"); res["p_wild_date"] = v2.wild_coef(d, "r", cols, 4, "expiry_date")
    return res


def accuracy(d, cols, bench="s"):
    rows = []
    for name, f in cols.items():
        e = (d.r - f) * bp; e = e.dropna(); dd = d.loc[e.index]
        row = {"forecast": name, "n": len(e), "MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()), "mean_error": e.mean()}
        if name != "Current yield":
            e0 = (dd.r - dd[bench]) * bp
            for loss, g in (("abs", np.abs), ("sq", np.square)):
                b, se, p, *_ = reg(dd.assign(dl=(g(e0) - g(e)).values), "dl", [])
                row[f"gain_{loss}"], row[f"se_{loss}"], row[f"p_{loss}"] = b[0], se[0], p[0]
            row["share_closer"] = float((e.abs() < e0.abs()).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def combination(A, min_markets=20, kind="U"):
    """Chronological: parameters fitted on observations of markets that expired before the forecast date.
    The uncertainty percentile is taken within the training observations, so nothing later is used."""
    A = A.sort_values("obs"); out = []
    for r in A.itertuples():
        tr = A[A.exp < r.obs]
        if tr.mk.nunique() < min_markets: continue
        if kind == "U":
            ut = tr.V30.rank(pct=True).values; u0 = float((tr.V30 < r.V30).mean())
        else:
            src = getattr(r, kind); col = tr[kind]; ut = col.rank(pct=True).values; u0 = float((col < src).mean())
        def loss(th, state=True):
            w = 1 / (1 + np.exp(-(th[0] + (th[1] * (ut - 0.5) if state else 0))))
            return (((1 - w) * tr.s + w * tr.y - tr.r) ** 2).mean() * 1e4 + 1e-4 * np.sum(np.square(th))
        a = optimize.minimize(loss, [0.0, 0.0], method="Nelder-Mead").x
        c = optimize.minimize(lambda th: loss([th[0], 0.0], False), [0.0], method="Nelder-Mead").x
        w = 1 / (1 + np.exp(-(a[0] + a[1] * (u0 - 0.5)))); wc = 1 / (1 + np.exp(-c[0]))
        out.append({"idx": r.Index, "w": w, "wc": wc, "b": a[1], "F_state": (1 - w) * r.s + w * r.y, "F_const": (1 - wc) * r.s + wc * r.y})
    o = pd.DataFrame(out).set_index("idx"); c = A.loc[o.index].join(o)
    rows = []
    fc = {"Current yield": c.s, "Fixed yield": c.y, "Simple average": (c.s + c.y) / 2, "30-day trailing yield": c.s30, "Combination, constant weight": c.F_const, "Combination, uncertainty-dependent": c.F_state}
    e4 = (c.r - c.F_state) * bp
    for name, f in fc.items():
        e = ((c.r - f) * bp); ok = e.notna(); row = {"forecast": name, "n": int(ok.sum()), "markets": c[ok].mk.nunique(), "MAE": e[ok].abs().mean(), "RMSE": np.sqrt((e[ok] ** 2).mean())}
        if name != "Combination, uncertainty-dependent":
            for lossn, g in (("abs", np.abs), ("sq", np.square)):
                b, se, p, *_ = reg(c[ok].assign(dl=(g(e[ok]) - g(e4[ok])).values), "dl", [])
                row[f"gain_{lossn}"], row[f"se_{lossn}"], row[f"p_{lossn}"] = b[0], se[0], p[0]
        rows.append(row)
    return pd.DataFrame(rows), c


def show(t, df):
    print(f"\n=== {t}\n{df.to_string(index=False) if isinstance(df, pd.DataFrame) else df}")


def main():
    pd.set_option("display.width", 320); pd.set_option("display.max_columns", 80); pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
    md = ch.market_days()
    A = build(md)
    A.to_csv(OUT / "v2p_panel.csv", index=False)
    H = hd(A)
    print(f"=== Sample: {len(A)} observations, {A.mk.nunique()} markets, {A['name'].nunique()} tokens, {A.underlying_asset.nunique()} asset addresses, {A.expiry_date.nunique()} expiry dates "
          f"{A.exp.min().date()} to {A.exp.max().date()}")
    m1 = A.drop_duplicates("mk")
    print("by horizon", A.groupby("h").size().to_dict(), "| markets by class", m1.asset_class.value_counts().to_dict(), "| by chain", m1.chain_id.value_counts().to_dict(),
          "| obs by class", A.asset_class.value_counts().to_dict(), "| obs per market min/median/max", A.groupby("mk").size().agg(["min", "median", "max"]).to_dict())
    print("tokens:", sorted(A["name"].unique()))
    allobs = pd.concat([v2.panel(md, h).assign(h=h) for h in HS]).dropna(subset=["r", "s", "y"]); print("observations without the 30-day measure:", len(allobs) - len(A), allobs[allobs.V30.isna()][["name", "h"]].values.tolist())
    desc = pd.DataFrame({"Fixed yield y (%)": A.y * 100, "Realised yield r (%)": A.r * 100, "Current yield s (%)": A.s * 100, "Premium y-r (bp)": A.gap,
                         "Change r-s (pp)": (A.r - A.s) * 100, "Uncertainty V (bp)": A.V30 * bp, "Pool size (USD m)": A.tvl_obs / 1e6}).describe(percentiles=[.1, .25, .5, .75, .9]).T
    desc.to_csv(OUT / "v2p_descriptives.csv"); show("Descriptives", desc.reset_index())
    print("Spearman U with |r-s|:", stats.spearmanr(A.U, (A.r - A.s).abs()))
    show("By quintile: descriptives", A.groupby("q").agg(n=("y", "size"), markets=("mk", "nunique"), tokens=("name", "nunique"), Vmin=("V30", lambda x: x.min() * bp), Vmed=("V30", lambda x: x.median() * bp),
                                                         Vmax=("V30", lambda x: x.max() * bp), y=("y", lambda x: x.mean() * 100), s=("s", lambda x: x.mean() * 100), r=("r", lambda x: x.mean() * 100),
                                                         prem=("gap", "mean"), absmove=("dr", lambda x: x.abs().median() * bp), lending=("staked", lambda x: 1 - x.mean())).reset_index())

    # ---------- baseline
    rows = []
    for tag, g in [("Pooled", A)] + [(f"{h} days", A[A.h == h]) for h in HS]:
        hh = hd(g) if tag == "Pooled" else []
        b, se, p, V, n, G, _ = reg(g, "gap", hh if False else [])
        row = {"sample": tag, "n": n, "premium": b[0], "se": se[0], "p": p[0], "median": g.gap.median(), "share_pos": (g.gap > 0).mean()}
        b, se, p, V, n, G, r2 = reg(g, "dr", ["dy"] + hh)
        W = est.wald(np.array([b[0], b[1]]), V[:2, :2], np.eye(2), np.array([0.0, 1.0])) if tag != "Pooled" else np.nan
        row.update({"alpha_bp": b[0] * bp, "beta": b[1], "se_beta": se[1], "p_beta1": 2 * stats.t.sf(abs((b[1] - 1) / se[1]), max(G - 1, 1)), "p_joint": stats.f.sf(W / 2, 2, max(G - 1, 1)) if tag != "Pooled" else np.nan})
        b, se, p, V, n, G, r2 = reg(g, "r", ["y", "s"] + hh); row.update({"u_y": b[1], "u_se_y": se[1], "u_p_y": p[1], "u_s": b[2], "u_se_s": se[2], "u_r2": r2})
        rows.append(row)
    B = pd.DataFrame(rows); B.to_csv(OUT / "v2p_baseline.csv", index=False); show("Baseline", B)
    fc = lambda g: {"Current yield": g.s, "Fixed yield": g.y, "Simple average": (g.s + g.y) / 2, "30-day trailing yield": g.s30}
    FA = accuracy(A, fc(A)); FA.to_csv(OUT / "v2p_forecast_average.csv", index=False); show("Average forecast accuracy, pooled", FA)

    # ---------- main
    M = [inter(A, tag="(2) U percentile, primary", boot=True)]
    b, se, p, V, n, G, r2 = reg(A, "r", ["s", "y"] + H); print(f"\n(1) baseline: s {b[1]:.3f} ({se[1]:.3f}, p={p[1]:.3f}); y {b[2]:.3f} ({se[2]:.3f}, p={p[2]:.4f}); R2 {r2:.3f}; n={n}; G={G}")
    M += [inter(A, u="lnV", tag="(3) log V, standardised, winsorised 1/99", boot=True), inter(A, u="U14", tag="U from 14-day measure"), inter(A, u="U60", tag="U from 60-day measure"),
          inter(A, u="Ud", tag="U from SD of daily yield"), inter(A, u="Um", tag="U from mean abs change"), inter(A, u="Ush", tag="U from abs 7-day shock"),
          inter(A, s="s30", tag="30-day current yield in place of 7-day"), inter(A[A.asset_class == "stable"], tag="Lending and savings"), inter(A[A.asset_class == "staked"], tag="Staking")]
    d = A.dropna(subset=["s30"]).copy(); d["s30u"] = d.s30 * d.U
    M.append(inter(d, extra=["s30", "s30u"], tag="7-day and 30-day current yields, both interacted"))
    M = pd.DataFrame(M); M.to_csv(OUT / "v2p_main.csv", index=False)
    show("Main regressions", M[["spec", "n", "markets", "clusters", "b_s", "se_s", "b_y", "se_y", "p_y", "b_u_bp", "se_u_bp", "b4", "se_b4", "p_b4", "b5", "se_b5", "p_b5", "r2", "slope_q10", "se_q10", "slope_q50", "se_q50", "slope_q90", "se_q90", "p_wild_asset", "p_wild_date"]])
    # slope at U=0 and U=1
    r0 = M.iloc[0]; print(f"   slope on y at U=0: {r0.b_y:.3f}; at U=1: {r0.b_y + r0.b4:.3f}; slope on s at U=0: {r0.b_s:.3f}; at U=1: {r0.b_s + r0.b5:.3f}")

    # quintile slopes
    Q = []
    d = A.copy()
    for k in range(2, 6):
        d[f"q{k}"] = (d.q == k).astype(float); d[f"yq{k}"] = d.y * d[f"q{k}"]; d[f"sq{k}"] = d.s * d[f"q{k}"]
    cols = ["s", "y"] + [f"q{k}" for k in range(2, 6)] + [f"yq{k}" for k in range(2, 6)] + [f"sq{k}" for k in range(2, 6)] + H
    b, se, p, V, n, G, r2 = reg(d, "r", cols)
    iy = 1 + cols.index("y"); isx = 1 + cols.index("s")
    for k in range(1, 6):
        w = np.zeros(len(b)); w[iy] = 1; ws = np.zeros(len(b)); ws[isx] = 1
        if k > 1: w[1 + cols.index(f"yq{k}")] = 1; ws[1 + cols.index(f"sq{k}")] = 1
        g = A[A.q == k]
        Q.append({"quintile": k, "n": len(g), "markets": g.mk.nunique(), "V_lo": g.V30.min() * bp, "V_med": g.V30.median() * bp, "V_hi": g.V30.max() * bp, "slope_y": w @ b, "se_y": np.sqrt(w @ V @ w),
                  "slope_s": ws @ b, "se_s": np.sqrt(ws @ V @ ws), "p_y": 2 * stats.t.sf(abs(w @ b / np.sqrt(w @ V @ w)), G - 1)})
    Q = pd.DataFrame(Q)
    k5 = 1 + cols.index("yq5"); print(f"\n   difference Q5 - Q1 in slope on y: {b[k5]:.3f} ({se[k5]:.3f}, p={p[k5]:.4f}); on s: {b[1+cols.index('sq5')]:.3f} ({se[1+cols.index('sq5')]:.3f}); R2 {r2:.3f}")
    acc_q = []
    for k in range(1, 6):
        g = A[A.q == k]; a = accuracy(g, fc(g)).set_index("forecast")
        e30, ey = (g.r - g.s30).abs() * bp, (g.r - g.y).abs() * bp; x = g.assign(dl=(e30 - ey).values).dropna(subset=["dl"]); b_, se_, p_, *_ = reg(x, "dl", [])
        acc_q.append({"quintile": k, "MAE_s": a.MAE["Current yield"], "MAE_y": a.MAE["Fixed yield"], "MAE_avg": a.MAE["Simple average"], "MAE_s30": a.MAE["30-day trailing yield"],
                      "RMSE_s": a.RMSE["Current yield"], "RMSE_y": a.RMSE["Fixed yield"], "gain_y_vs_s": a.gain_abs["Fixed yield"], "se": a.se_abs["Fixed yield"], "p": a.p_abs["Fixed yield"],
                      "p_sq": a.p_sq["Fixed yield"], "share_closer": a.share_closer["Fixed yield"], "gain_y_vs_s30": b_[0], "se30": se_[0], "p30": p_[0], "premium": g.gap.mean()})
    Q = Q.merge(pd.DataFrame(acc_q), on="quintile"); Q.to_csv(OUT / "v2p_quintiles.csv", index=False); show("Quintiles of uncertainty: slopes and accuracy", Q)
    # accuracy advantage on U
    for bench in ("s", "s30"):
        for loss, g in (("abs", np.abs), ("sq", np.square)):
            x = A.assign(fa=(g((A.r - A[bench]) * bp) - g((A.r - A.y) * bp))).dropna(subset=["fa"])
            b, se, p, V, n, G, _ = reg(x, "fa", ["U"] + H); print(f"   accuracy advantage of y over {bench} ({loss}) on U: {b[1]:,.1f} ({se[1]:,.1f}, p={p[1]:.4f}); Spearman {stats.spearmanr(x.U, x.fa)[0]:.3f} (p={stats.spearmanr(x.U, x.fa)[1]:.4f})")
    b, se, p, *_ = reg(A, "gap", ["U"] + H); print(f"   premium on U: {b[1]:.1f} ({se[1]:.1f}, p={p[1]:.3f})")

    # ---------- combination
    C, cdat = combination(A); C.to_csv(OUT / "v2p_combination.csv", index=False); show("Combination out of sample (min 20 expired markets)", C)
    print("   weights on fixed yield: ", cdat.w.describe().round(3).to_dict(), "| constant weight median", round(cdat.wc.median(), 3), "| forecast dates", cdat.obs.min().date(), cdat.obs.max().date(),
          "| weight by tercile of training percentile:", cdat.groupby(pd.qcut(cdat.w, 3, duplicates="drop")).size().to_dict())
    CS = []
    for mm in (15, 25, 30):
        c_, _ = combination(A, mm); c_.insert(0, "spec", f"min {mm} markets"); CS.append(c_)
    for kind in ("V14", "V60"):
        c_, _ = combination(A.dropna(subset=[kind]), 20, kind); c_.insert(0, "spec", kind); CS.append(c_)
    c_, _ = combination(A[A.asset_class == "stable"], 10); c_.insert(0, "spec", "lending and savings, min 10"); CS.append(c_)
    c_, _ = combination(A[A.h == 60], 20); c_.insert(0, "spec", "60-day observations only"); CS.append(c_)
    CS = pd.concat(CS); CS.to_csv(OUT / "v2p_combination_sens.csv", index=False); show("Combination sensitivity", CS)

    # ---------- robustness
    R = []
    for h in HS: R.append(inter(A[A.h == h].assign(U=lambda x: x.V30.rank(pct=True)), tag=f"horizon {h}"))
    R.append(inter(A[A.h.isin([30, 60, 90, 120])], tag="four forecast dates (30, 60, 90, 120)"))
    R.append(inter(A[A.h >= 60], tag="horizons of 60 days and more"))
    R.append(inter(A, cl=["mk", "expiry_date"], tag="cluster market x date")); R.append(inter(A, cl=["name", "expiry_date"], tag="cluster token x date"))
    R.append(inter(A, cl=["underlying_asset"], tag="cluster asset")); R.append(inter(A, cl=["expiry_date"], tag="cluster date"))
    R.append(inter(A, extra=["ltvl", "staked", "eth"], tag="controls"))
    d = A.copy(); d["yk"], d["sk"] = d.y * d.staked, d.s * d.staked; R.append(inter(d, extra=["staked", "yk", "sk"], tag="staking interactions added"))
    b, se, p, *_ = reg(d.assign(yu=d.y * d.U, su=d.s * d.U), "r", ["s", "y", "U", "yu", "su", "staked", "yk", "sk"] + H); print(f"\n   y x staking with U interactions: {b[7]:.3f} ({se[7]:.3f}, p={p[7]:.3f})")
    R.append(inter(A[A.chain_id == 1], tag="Ethereum")); R.append(inter(A[A.chain_id != 1], tag="other chains"))
    R.append(inter(A[A.tvl_obs >= 1e6], tag="pool >= USD 1m")); R.append(inter(A[A.tvl_obs < 1e6], tag="pool < USD 1m"))
    for nm in (["gDAI"], ["gUSDC"], ["gDAI", "gUSDC"], ["sBOLD", "ysyBOLD"], ["stTAO"], ["wstETH"], ["gDAI", "gUSDC", "sBOLD", "ysyBOLD"]):
        R.append(inter(A[~A["name"].isin(nm)], tag="without " + ", ".join(nm)))
    R.append(inter(A[~A.promoted], tag="without the three markets admitted by documentation"))
    for yr in sorted(A.exp.dt.year.unique()): R.append(inter(A[A.exp.dt.year != yr], tag=f"without expiries in {yr}"))
    R.append(inter(A[A.U <= 0.95], tag="without the top 5% of uncertainty")); R.append(inter(A[A.V30 * bp <= 220], tag="uncertainty up to 220 bp"))
    lv = np.log(A.V30.clip(lower=1e-12))
    for f in (0.1, 1.0):
        R.append(inter(A.assign(lf=z(np.log(A.V30.clip(lower=f / bp)))), u="lf", tag=f"log V, floor {f} bp (standardised)"))
    R.append(inter(A.assign(lf=z(A.V30)), u="lf", tag="V in levels (standardised)"))
    R.append(inter(A.assign(lf=z(A.V30.clip(upper=A.V30.quantile(.95)))), u="lf", tag="V in levels, winsorised at 95th pct (standardised)"))
    R.append(inter(A.assign(lf=z(A.V30.clip(upper=A.V30.quantile(.90)))), u="lf", tag="V in levels, winsorised at 90th pct (standardised)"))
    R.append(inter(A.assign(Up=A.V30.rank(pct=True)), u="Up", tag="percentile over all observations"))
    R.append(inter(A.assign(hi=(A.ter == 3).astype(float)), u="hi", tag="top-tercile indicator"))
    wts = 1 / A.groupby("mk").mk.transform("size")
    import statsmodels.api as sm
    X = sm.add_constant(A.assign(yu=A.y * A.U, su=A.s * A.U)[["s", "y", "U", "yu", "su"] + H])
    for name, m in (("market-weighted WLS (cluster asset)", sm.WLS(A.r, X, weights=wts).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(A.underlying_asset)[0]})),
                    ("Huber M-estimator", sm.RLM(A.r, X, M=sm.robust.norms.HuberT()).fit()), ("Median regression", sm.QuantReg(A.r, X).fit(q=0.5))):
        print(f"   {name}: y x U {m.params['yu']:.3f} ({m.bse['yu']:.3f}); y {m.params['y']:.3f}; s x U {m.params['su']:.3f} ({m.bse['su']:.3f})")
    try:
        Aa = build(md, "I_api"); R.append(inter(Aa, tag="price-based index"))
    except Exception as e: print("price-based index failed:", e)
    RB = pd.DataFrame(R); RB.to_csv(OUT / "v2p_robustness.csv", index=False)
    show("Robustness of the interaction", RB[["spec", "n", "markets", "clusters", "b_y", "se_y", "b4", "se_b4", "p_b4", "b5", "se_b5", "slope_q10", "se_q10", "slope_q50", "se_q50", "slope_q90", "se_q90", "r2"]])
    loo = [(a, inter(A[A["name"] != a])["b4"]) for a in A["name"].unique()]; print("   leave one token out: b4 from", min(loo, key=lambda t: t[1]), "to", max(loo, key=lambda t: t[1]))
    lod = [(a, inter(A[A.expiry_date != a])["b4"]) for a in A.expiry_date.unique()]; print("   leave one expiry date out: b4 from", min(lod, key=lambda t: t[1]), "to", max(lod, key=lambda t: t[1]))
    # permutation: shuffle uncertainty paths across markets within horizon
    rng = np.random.default_rng(11); b0 = M.iloc[0].b4; hits = 0; N = 1999
    Xb = A[["s", "y"]].values; Hm = A[H].values; rv = A.r.values; hcodes = A.h.values; U0 = A.U.values
    for _ in range(N):
        u = U0.copy()
        for hh in HS:
            ix = np.where(hcodes == hh)[0]; u[ix] = rng.permutation(u[ix])
        Xp = np.column_stack([np.ones(len(A)), Xb, u, Xb[:, 1] * u, Xb[:, 0] * u, Hm]); hits += abs(np.linalg.lstsq(Xp, rv, rcond=None)[0][4]) >= abs(b0)
    print(f"   permutation p (uncertainty shuffled within horizon, {N} draws): {(hits + 1) / (N + 1):.4f}")
    # spread form
    d = A.assign(dyu=A.dy * A.U); b, se, p, V, n, G, r2 = reg(d, "dr", ["dy", "U", "dyu"] + H)
    print(f"   spread form: beta at U=0 {b[1]:.3f} ({se[1]:.3f}); beta x U {b[3]:.3f} ({se[3]:.3f}, p={p[3]:.5f}); beta at U=1 {b[1]+b[3]:.3f}")

    # ---------- figure
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#c8641e"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, ax = plt.subplots(figsize=(5.6, 4.0), dpi=300); tc = stats.t.ppf(0.975, 22); xq = np.arange(1, 6)
    ax.axhline(0, color=MUTED, lw=0.8, ls=(0, (3, 3))); ax.axhline(1, color=MUTED, lw=0.8, ls=(0, (3, 3)))
    ax.errorbar(xq - 0.08, Q.slope_y, yerr=tc * Q.se_y, fmt="o-", color=BLUE, lw=2, ms=6, capsize=3, elinewidth=1.2)
    ax.errorbar(xq + 0.08, Q.slope_s, yerr=tc * Q.se_s, fmt="s--", color=ORANGE, lw=1.6, ms=5, capsize=3, elinewidth=1.2)
    ax.text(5.22, Q.slope_y.iloc[-1], "Fixed yield", color=BLUE, va="center", fontsize=9); ax.text(5.22, Q.slope_s.iloc[-1] - 0.1, "Current yield", color=ORANGE, va="center", fontsize=9)
    ax.set_xlim(0.6, 6.3); ax.set_xticks(xq); ax.set_xticklabels([f"Q{k}\n{m:.0f} bp" for k, m in zip(Q.quintile, Q.V_med)])
    ax.set_xlabel("Quintile of yield uncertainty at the forecast date (median uncertainty)", color=INK); ax.set_ylabel("Slope of the realised floating yield", color=INK)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    for s_ in ("left", "bottom"): ax.spines[s_].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0); ax.grid(True, axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fo = ROOT / "output" / "figures"; fig.savefig(fo / "Figure_1_v2.png"); fig.savefig(fo / "Figure_1_v2.pdf")


if __name__ == "__main__":
    main()
