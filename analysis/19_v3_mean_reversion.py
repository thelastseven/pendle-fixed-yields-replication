"""Version 3 checks: does the fixed yield add information beyond mean reversion?

    python3 -I analysis/19_v3_mean_reversion.py

Rules: letter/analysis_plan.md, Addendum 5 (written before this script produced any estimate).
Reads output/tables/v2p_panel.csv (the 403 forecasts of version 2) and the raw wrapper exchange rates.
Writes output/tables/v3_*.csv.
"""
from __future__ import annotations
import importlib.util, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "tables"
spec = importlib.util.spec_from_file_location("vp", ROOT / "analysis" / "17_v2_panel.py")
vp = importlib.util.module_from_spec(spec); spec.loader.exec_module(vp)
reg, est, ch, hd = vp.reg, vp.est, vp.ch, vp.hd
CL = ["underlying_asset", "expiry_date"]
bp = 1e4
DAY = 86400


def show(t, df):
    print(f"\n=== {t}\n{df.to_string(index=False) if isinstance(df, pd.DataFrame) else df}")


def benchmarks(A):
    """m90, m60, mAll, mAR and the lagged-window uncertainty, from the SY contract's own daily rate up to t."""
    cr = ch.chain_rates()
    ser = {k: g.set_index("ts").rate.sort_index() for k, g in cr.groupby(["chain_id", "sy_addr"])}
    rows = []
    for r in A.itertuples():
        s_ = ser[(r.chain_id, r.sy_addr)]
        t = int(pd.Timestamp(r.obs_date).timestamp())
        full = pd.Series(np.log(s_.values), index=s_.index)
        li = full[full.index <= t]
        g = lambda k: li.get(t - k * DAY, np.nan)
        o = {"syhist": (t - li.index.min()) / DAY if len(li) else np.nan, "s_chk": (g(0) - g(7)) * 365 / 7}
        for w in (60, 90):
            o[f"m{w}"] = (g(0) - g(w)) * 365 / w
        first = li.index.min()
        o["mAll"] = (g(0) - li.iloc[0]) * 365 / ((t - first) / DAY) if (t - first) / DAY >= 90 else np.nan
        # AR(1) on the last 90 daily accruals
        idx = [t - k * DAY for k in range(90, -1, -1)]
        x = li.reindex(idx).diff().dropna().values * 365
        o["ar_n"] = len(x)
        if len(x) >= 80 and np.isfinite(o["m90"]):
            mu = x.mean(); dm = x - mu
            den = (dm[:-1] ** 2).sum()
            if den <= 0:
                phi = 0.0
            else:
                phi = float(np.clip((dm[1:] * dm[:-1]).sum() / den, 0, 1))
            h = int(r.h); geo = h if phi >= 1 else (phi * (1 - phi ** h) / (1 - phi) if phi > 0 else 0.0)
            o["mAR"], o["phi"] = mu + dm[-1] * geo / h, phi
            o["zero_share"] = float((x == 0).mean())
        else:
            o["mAR"], o["phi"], o["zero_share"] = np.nan, np.nan, np.nan
        # uncertainty on the 30 changes of the seven-day yield ending at t-7
        idx = [t - k * DAY for k in range(7 + 30 + 7, 6, -1)]
        l2 = li.reindex(idx)
        s7 = (l2 - l2.shift(7)) * 365 / 7
        d7 = s7.diff().dropna()
        o["V30lag"] = d7.iloc[-30:].std() if len(d7) >= 21 else np.nan
        rows.append(o)
    return pd.concat([A.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def volumes(A):
    md = pd.read_csv(ROOT / "data" / "interim" / "pendle_market_day.csv", usecols=["chain_id", "market", "timestamp", "tradingVolume"], parse_dates=["timestamp"])
    md["d"] = md.timestamp.dt.tz_localize(None).dt.normalize()
    md = md.set_index(["chain_id", "market"]).sort_index()
    v0, v7, n7 = [], [], []
    for r in A.itertuples():
        d = md.loc[(r.chain_id, r.market)]; t = pd.Timestamp(r.obs_date)
        w = d[(d.d <= t) & (d.d > t - pd.Timedelta(days=7))]
        v0.append(float(d[d.d == t].tradingVolume.sum())); v7.append(float(w.tradingVolume.sum())); n7.append(int((w.tradingVolume > 0).sum()))
    return A.assign(vol0=v0, vol7=v7, voldays7=n7)


def gain(d, bench, f="y", loss=np.abs, extra=(), cl=CL):
    x = d.assign(dl=(loss((d.r - d[bench]) * bp) - loss((d.r - d[f]) * bp)).values).dropna(subset=["dl"])
    b, se, p, V, n, G, _ = reg(x, "dl", list(extra), cl)
    return b, se, p, n, G


def intx(d, xs, u="U", extra=(), cl=CL, tag=""):
    """r on each x in xs, U, each x times U, horizon effects and extras. Returns coefficients by name."""
    d = d.dropna(subset=["r", u] + list(xs) + list(extra)).copy()
    cols = list(xs) + [u]
    for x in xs:
        d[f"{x}_u"] = d[x] * d[u]; cols.append(f"{x}_u")
    cols += list(extra) + hd(d)
    b, se, p, V, n, G, r2 = reg(d, "r", cols, cl)
    res = {"spec": tag, "n": n, "markets": d.mk.nunique(), "clusters": G, "r2": r2}
    for i, c in enumerate(cols[: 2 * len(xs) + 1]):
        res[f"b_{c}"], res[f"se_{c}"], res[f"p_{c}"] = b[i + 1], se[i + 1], p[i + 1]
    for x in xs:
        for q in (0.1, 0.9):
            w = np.zeros(len(b)); w[1 + cols.index(x)] = 1; w[1 + cols.index(f"{x}_u")] = d[u].quantile(q)
            res[f"slope_{x}_q{int(q*100)}"], res[f"seslope_{x}_q{int(q*100)}"] = w @ b, float(np.sqrt(w @ V @ w))
    return res


def quint(d, xs, qcol="q"):
    """One regression with quintile-specific slopes on each x; returns slopes and s.e. by quintile."""
    d = d.dropna(subset=["r"] + list(xs)).copy(); cols = list(xs)
    for k in range(2, 6):
        d[f"q{k}"] = (d[qcol] == k).astype(float); cols.append(f"q{k}")
        for x in xs:
            d[f"{x}q{k}"] = d[x] * d[f"q{k}"]; cols.append(f"{x}q{k}")
    cols += hd(d)
    b, se, p, V, n, G, r2 = reg(d, "r", cols)
    out = []
    for k in range(1, 6):
        row = {"quintile": k, "n": int((d[qcol] == k).sum())}
        for x in xs:
            w = np.zeros(len(b)); w[1 + cols.index(x)] = 1
            if k > 1: w[1 + cols.index(f"{x}q{k}")] = 1
            row[f"slope_{x}"], row[f"se_{x}"] = w @ b, float(np.sqrt(w @ V @ w))
        out.append(row)
    diff = {x: (b[1 + cols.index(f"{x}q5")], se[1 + cols.index(f"{x}q5")], p[1 + cols.index(f"{x}q5")]) for x in xs}
    return pd.DataFrame(out), diff, n


def oos(A, min_markets=20, m="m90"):
    A = A.dropna(subset=[m]).sort_values("obs"); out = []
    for r in A.itertuples():
        tr = A[A.exp < r.obs]
        if tr.mk.nunique() < min_markets: continue
        ut = tr.V30.rank(pct=True).values; u0 = float((tr.V30 < r.V30).mean())
        e = (tr.r - tr[m]).values; z_ = (tr.y - tr[m]).values; one = np.ones(len(tr)); z0 = r.y - getattr(r, m)
        f = lambda X, x0: float(np.linalg.lstsq(X, e, rcond=None)[0] @ x0)
        zs = (tr.y - tr.s).values; es = (tr.r - tr.s).values
        fs = float(np.linalg.lstsq(np.column_stack([one, ut, zs, ut * zs]), es, rcond=None)[0] @ np.array([1, u0, r.y - r.s, u0 * (r.y - r.s)]))
        out.append({"idx": r.Index, "u0": u0, "ntrain": tr.mk.nunique(),
                    "P0": getattr(r, m), "P1": getattr(r, m) + f(np.column_stack([one, ut]), np.array([1, u0])),
                    "P2": getattr(r, m) + f(np.column_stack([one, z_]), np.array([1, z0])),
                    "P3": getattr(r, m) + f(np.column_stack([one, ut, z_, ut * z_]), np.array([1, u0, z0, u0 * z0])),
                    "S3": r.s + fs})
    o = pd.DataFrame(out).set_index("idx"); return A.loc[o.index].join(o)


def oos_table(c, tag):
    rows = []
    for lab, g in (("all", c), ("u >= 0.8", c[c.u0 >= 0.8]), ("u < 0.8", c[c.u0 < 0.8])):
        for name, col in (("7-day yield s", "s"), ("30-day yield", "s30"), ("Fixed yield y", "y"), ("P0: m90", "P0"), ("P1: m90 + state", "P1"), ("P2: m90 + price", "P2"), ("P3: m90 + state + price x state", "P3"), ("S3: s + state + price x state", "S3")):
            e = (g.r - g[col]) * bp
            row = {"spec": tag, "subset": lab, "forecast": name, "n": int(e.notna().sum()), "markets": g.mk.nunique(), "MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean())}
            for ref in ("P0", "P1"):
                if col != ref and len(g) > 5:
                    b, se, p, n, G = gain(g, ref, col); row[f"gain_vs_{ref}"], row[f"se_{ref}"], row[f"p_{ref}"] = b[0], se[0], p[0]
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 330); pd.set_option("display.max_columns", 80); pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
    A = pd.read_csv(OUT / "v2p_panel.csv")
    A["obs"], A["exp"] = pd.to_datetime(A.obs), pd.to_datetime(A.exp)
    mk = pd.read_csv(ROOT / "data" / "interim" / "pendle_markets.csv")[["chain_id", "market", "sy"]]
    A = A.merge(mk, on=["chain_id", "market"]); A["sy_addr"] = A.sy.str.split("-").str[1].str.lower()
    A = volumes(benchmarks(A))
    A["ym"] = A.obs.dt.strftime("%Y-%m")
    A["Ulag"] = A.groupby("h").V30lag.rank(pct=True)
    A["qlag"] = pd.cut(A.Ulag, [0, .2, .4, .6, .8, 1], labels=[1, 2, 3, 4, 5], include_lowest=True).astype(float)
    A["q5"] = (A.q == 5).astype(float)
    A["fam"] = A["name"].map({"gDAI": "Gains", "gUSDC": "Gains", "sBOLD": "BOLD", "ysyBOLD": "BOLD"}).fillna("none")
    H = hd(A)
    print("check: max |s - s from SY series| (bp):", ((A.s - A.s_chk).abs() * bp).max())

    # ---------- 0. audit
    print("\n=== 0. Audit")
    print("forecasts", len(A), "| markets", A.mk.nunique(), "| token names", A["name"].nunique(), "| asset addresses (cluster)", A.underlying_asset.nunique(), "| SY contracts", A.groupby(["chain_id", "sy_addr"]).ngroups, "| expiry dates", A.expiry_date.nunique(), "| forecast months", A.ym.nunique())
    multi = A.groupby("name").agg(addresses=("underlying_asset", "nunique"), chains=("chain_id", "nunique")); print("token names with more than one asset address:\n", multi[multi.addresses > 1].to_string())
    print("history of the market at t (days with a rate): min", A.hist_days.min(), "| under 37:", int((A.hist_days < 37).sum()), "| rows without 30-day yield:", A[A.s30.isna()][["name", "h", "hist_days"]].values.tolist())
    g5 = A[A.q == 5]; c5 = g5.dropna(subset=["s30"])
    print(f"Q5: n {len(g5)}, with s30 {len(c5)}; MAE y all {((g5.r-g5.y).abs()*bp).mean():.1f}, MAE s30 {((c5.r-c5.s30).abs()*bp).mean():.1f}, MAE y on common rows {((c5.r-c5.y).abs()*bp).mean():.1f}")
    print("Q5 groups: markets", g5.mk.nunique(), "tokens", g5["name"].nunique(), "asset clusters", g5.underlying_asset.nunique(), "expiry dates", g5.expiry_date.nunique(), "forecast months", g5.ym.nunique())
    print("Q5 forecasts by token:", g5["name"].value_counts().to_dict())
    print("asset class of forecasts:", A.asset_class.fillna("NA").value_counts().to_dict())
    cov = A.groupby("q").agg(n=("y", "size"), m90=("m90", "count"), m60=("m60", "count"), mAR=("mAR", "count"), mAll=("mAll", "count"), V30lag=("V30lag", "count"), markets_m90=("mk", lambda x: x[A.loc[x.index, "m90"].notna()].nunique())).reset_index()
    cov.to_csv(OUT / "v3_coverage.csv", index=False); show("Coverage of benchmarks by quintile", cov)
    B = A.dropna(subset=["m90"]).copy()
    print("m90 sample:", len(B), "forecasts,", B.mk.nunique(), "markets,", B["name"].nunique(), "tokens | AR phi: share 0:", (B.phi == 0).mean().round(3), "share 1:", (B.phi == 1).mean().round(3), "median", B.phi.median().round(3), "| by quintile median phi", B.groupby("q").phi.median().round(2).to_dict())

    # ---------- 1. raw accuracy
    rows = []
    for samp, D in (("m90 sample", B), ("m60 sample", A.dropna(subset=["m60"]))):
        for lab, g in (("all", D), ("Q5", D[D.q == 5]), ("Q1-Q4", D[D.q < 5])):
            for f in ("s", "s30", "m60", "m90", "mAR", "mAll", "y"):
                if f not in g or g[f].notna().sum() < 10 or (samp == "m60 sample" and f in ("m90", "mAR", "mAll")): continue
                e = ((g.r - g[f]) * bp).dropna(); row = {"sample": samp, "subset": lab, "forecast": f, "n": len(e), "markets": g.loc[e.index].mk.nunique(), "MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()), "bias": e.mean()}
                if f != "y":
                    for ln, L in (("abs", np.abs), ("sq", np.square)):
                        b, se, p, n, G = gain(g, f, "y", L); row[f"gain_y_{ln}"], row[f"se_{ln}"], row[f"p_{ln}"] = b[0], se[0], p[0]
                    row["share_y_closer"] = float(((g.r - g.y).abs() < (g.r - g[f]).abs())[g[f].notna()].mean())
                rows.append(row)
    R1 = pd.DataFrame(rows); R1.to_csv(OUT / "v3_accuracy.csv", index=False); show("1. Raw accuracy; gain = |r-bench| - |r-y| (bp), positive favours y", R1)
    rows = []
    for samp, D, bl in (("m90 sample", B, ("s", "s30", "m90", "mAR", "mAll")), ("m60 sample", A.dropna(subset=["m60"]), ("s", "s30", "m60"))):
        for f in bl:
            b, se, p, n, G = gain(D, f, "y", extra=["q5"] + hd(D)); b2, se2, p2, *_ = gain(D, f, "y", extra=["U"] + hd(D))
            rows.append({"sample": samp, "benchmark": f, "n": n, "Q5_minus_rest": b[1], "se": se[1], "p": p[1], "slope_on_U": b2[1], "se_U": se2[1], "p_U": p2[1]})
    R1b = pd.DataFrame(rows); R1b.to_csv(OUT / "v3_accuracy_state.csv", index=False); show("1b. Gain of y: Q5 minus other quintiles, and slope on U", R1b)

    # ---------- 2. placebo and horse race
    rows = [intx(A, ["s", "y"], tag="eq.(3), full sample (version 2)"), intx(B, ["s", "y"], tag="eq.(3), m90 sample"), intx(B, ["s", "m90"], tag="placebo: m90 in place of y"),
            intx(B, ["s", "mAR"], tag="placebo: mAR in place of y"), intx(B.dropna(subset=["mAll"]), ["s", "mAll"], tag="placebo: mAll in place of y"),
            intx(B, ["s", "y", "m90"], tag="horse race: s, y, m90"), intx(B, ["s", "y", "mAR"], tag="horse race: s, y, mAR"), intx(B, ["y", "m90"], tag="y and m90 only"),
            intx(A.dropna(subset=["m60"]), ["s", "m60"], tag="placebo: m60 in place of y (m60 sample)"), intx(A.dropna(subset=["m60"]), ["s", "y", "m60"], tag="horse race: s, y, m60 (m60 sample)"),
            intx(B[B.asset_class == "stable"], ["s", "y", "m90"], tag="horse race, lending and savings"), intx(B[B.fam == "none"], ["s", "y", "m90"], tag="horse race, without Gains and BOLD vaults")]
    R2 = pd.DataFrame(rows); R2.to_csv(OUT / "v3_placebo.csv", index=False)
    keep = ["spec", "n", "markets", "r2"] + [c for c in R2.columns if c.startswith(("b_", "se_")) and c.endswith("_u")] + [c for c in R2.columns if c.startswith("slope_") or c.startswith("seslope_")]
    show("2. Placebo and horse race (interactions with U; slopes at 10th and 90th percentile)", R2[keep]); show("2. p-values", R2[["spec"] + [c for c in R2.columns if c.startswith("p_") and c.endswith("_u")]])
    Qh, dh, n = quint(B, ["s", "y", "m90"]); Qh.to_csv(OUT / "v3_quintile_horse.csv", index=False); show(f"2b. Quintile slopes, s, y and m90 jointly (n={n})", Qh); print("   Q5-Q1 differences (coef, se, p):", {k: tuple(round(float(x), 3) for x in v) for k, v in dh.items()})
    Qp, dp, n = quint(B, ["s", "m90"]); show(f"2c. Quintile slopes, placebo s and m90 (n={n})", Qp); print("   Q5-Q1:", {k: tuple(round(float(x), 3) for x in v) for k, v in dp.items()})
    Qy, dy_, n = quint(B, ["s", "y"]); show(f"2d. Quintile slopes, s and y, m90 sample (n={n})", Qy); print("   Q5-Q1:", {k: tuple(round(float(x), 3) for x in v) for k, v in dy_.items()})

    # ---------- 3. incremental value out of sample
    T = []
    for mm in (20, 15, 25, 30):
        c = oos(A, mm); T.append(oos_table(c, f"min {mm} markets"))
        if mm == 20: c.to_csv(OUT / "v3_oos_forecasts.csv", index=False); print("\nOOS dates", c.obs.min().date(), c.obs.max().date(), "| share u>=0.8:", (c.u0 >= .8).mean().round(3))
    T = pd.concat(T); T.to_csv(OUT / "v3_oos.csv", index=False); show("3. Out of sample, expanding window (gain vs P0 and P1 in absolute loss, positive = row is better)", T)

    # ---------- 4. lagged state
    L = A.dropna(subset=["Ulag"])
    R4 = pd.DataFrame([intx(L, ["s", "y"], tag="eq.(3), original U, rows with lagged measure"), intx(L, ["s", "y"], u="Ulag", tag="eq.(3), U from window ending t-7"),
                       intx(L.dropna(subset=["m90"]), ["s", "y", "m90"], u="Ulag", tag="horse race, lagged U")]); R4.to_csv(OUT / "v3_lagged_state.csv", index=False)
    show("4. State measured before the current week", R4[["spec", "n", "b_y_u", "se_y_u", "p_y_u", "b_s_u", "se_s_u", "slope_y_q10", "slope_y_q90", "seslope_y_q90", "r2"] + ([c for c in ("b_m90_u", "se_m90_u") if c in R4])])
    print("   rank correlation U, Ulag:", stats.spearmanr(L.U, L.Ulag)[0].round(3))
    Ql, dl_, n = quint(L, ["s", "y"], "qlag"); Ql.to_csv(OUT / "v3_quintile_lagged.csv", index=False); show(f"4b. Quintile slopes by lagged-state quintile (n={n})", Ql); print("   Q5-Q1:", {k: tuple(round(float(x), 3) for x in v) for k, v in dl_.items()})

    # ---------- 5. fixed yield alone
    rows = []
    for k in list(range(1, 6)) + ["all"]:
        g = A if k == "all" else A[A.q == k]
        b, se, p, V, n, G, r2 = reg(g, "r", ["y"]); W = est.wald(np.array([b[0], b[1]]), V[:2, :2], np.eye(2), np.array([0.0, 1.0])); df = max(G - 1, 1)
        tc = stats.t.ppf(.975, df)
        row = {"quintile": k, "n": n, "markets": g.mk.nunique(), "tokens": g["name"].nunique(), "expiry_dates": g.expiry_date.nunique(), "a_bp": b[0] * bp, "se_a": se[0] * bp, "b": b[1], "se_b": se[1], "lo": b[1] - tc * se[1], "hi": b[1] + tc * se[1],
               "p_b1": 2 * stats.t.sf(abs((b[1] - 1) / se[1]), df), "p_joint": stats.f.sf(W / 2, 2, df), "r2": r2, "MAE_y": ((g.r - g.y).abs() * bp).mean(), "sd_r_bp": g.r.std() * bp, "sd_y_bp": g.y.std() * bp}
        for f in ("s", "m90"):
            gg = g.dropna(subset=[f]); b_, se_, p_, V_, n_, G_, r2_ = reg(gg, "r", [f]); row[f"b_{f}"], row[f"se_{f}"], row[f"r2_{f}"] = b_[1], se_[1], r2_
        rows.append(row)
    R5 = pd.DataFrame(rows); R5.to_csv(OUT / "v3_fixed_alone.csv", index=False); show("5. Fixed yield alone by quintile: r = a + b y (and s, m90 alone)", R5)
    d = A.assign(yU=A.y * A.U); b, se, p, *_ = reg(d, "r", ["y", "U", "yU"] + H); print(f"   pooled: univariate slope on y x U {b[3]:.3f} ({se[3]:.3f}, p={p[3]:.4f}); slope at U=0 {b[1]:.3f}")
    d = A.assign(k5=(A.q == 5) * 1.0); d["yk5"] = d.y * d.k5; b, se, p, *_ = reg(d[d.q.isin([1, 5])], "r", ["y", "k5", "yk5"]); print(f"   univariate slope Q5 - Q1: {b[3]:.3f} ({se[3]:.3f}, p={p[3]:.3f})")

    # ---------- 6. calendar time
    A["ter"] = pd.cut(A.U, [0, 1 / 3, 2 / 3, 1], labels=[1, 2, 3], include_lowest=True).astype(int)
    mo = A.groupby("ym").agg(n=("y", "size"), tokens=("name", "nunique"), lo=("ter", lambda x: (x == 1).sum()), hi=("ter", lambda x: (x == 3).sum()), sdU=("U", "std"))
    both = mo[(mo.lo > 0) & (mo.hi > 0)]
    print(f"\n=== 6. Calendar time: {len(mo)} forecast months; {len(both)} months hold both top- and bottom-tercile forecasts, with {int(both.n.sum())} of {len(A)} forecasts; share of variance of U within month: {1 - A.groupby('ym').U.transform('mean').var() / A.U.var():.3f}")
    ymd = pd.get_dummies(A.ym, prefix="ym", drop_first=True).astype(float); Af = pd.concat([A, ymd], axis=1); Bf = Af.dropna(subset=["m90"])
    R6 = pd.DataFrame([intx(A, ["s", "y"], tag="eq.(3)"), intx(Af, ["s", "y"], extra=list(ymd.columns), tag="with forecast-month effects"), intx(A, ["s", "y"], cl=["name", "ym"], tag="cluster token x forecast month"),
                       intx(Af, ["s", "y"], extra=list(ymd.columns), cl=["name", "ym"], tag="month effects, cluster token x forecast month"), intx(A, ["s", "y"], cl=["ym"], tag="cluster forecast month"), intx(A, ["s", "y"], cl=["name"], tag="cluster token name"),
                       intx(A[A.h == 60], ["s", "y"], tag="60-day horizon only (pooled U)"), ])
    yb = pd.get_dummies(B.ym, prefix="ym", drop_first=True).astype(float); yb = yb.loc[:, yb.sum() > 1]; Bm = pd.concat([B, yb], axis=1)
    R6 = pd.concat([R6, pd.DataFrame([intx(Bm, ["s", "y"], extra=list(yb.columns), tag="m90 sample, month effects"), intx(Bm, ["s", "m90"], extra=list(yb.columns), tag="placebo m90, month effects"), intx(Bm, ["s", "y", "m90"], extra=list(yb.columns), tag="horse race with month effects")])])
    show("6b. m90 in calendar-time specifications", R6.tail(3)[["spec", "n", "b_y_u", "se_y_u", "p_y_u", "b_m90_u", "se_m90_u", "p_m90_u", "r2"]])
    R6.to_csv(OUT / "v3_calendar.csv", index=False); show("6. Calendar-time effects and clustering", R6[["spec", "n", "clusters", "b_y_u", "se_y_u", "p_y_u", "b_s_u", "se_s_u", "slope_y_q90", "seslope_y_q90", "r2"]])

    # ---------- 7. population, families, premium
    S = A[A.asset_class == "stable"]
    rows = [intx(S, ["s", "y"], tag="lending and savings (210)"), intx(S[S.fam != "Gains"], ["s", "y"], tag="lending and savings without Gains"), intx(S[S.fam != "BOLD"], ["s", "y"], tag="lending and savings without BOLD"),
            intx(S[S.fam == "none"], ["s", "y"], tag="lending and savings without both families"), intx(A[A.fam == "none"], ["s", "y"], tag="all without both families"),
            intx(A[A.fam == "none"].assign(U=lambda x: x.groupby("h").V30.rank(pct=True)), ["s", "y"], tag="all without both families, re-ranked")]
    R7 = pd.DataFrame(rows); R7.to_csv(OUT / "v3_population.csv", index=False); show("7. Population", R7[["spec", "n", "markets", "clusters", "b_y_u", "se_y_u", "p_y_u", "b_s_u", "se_s_u", "slope_y_q10", "slope_y_q90", "seslope_y_q90", "r2"]])
    nf = A[A.fam == "none"]; print("   without both families: forecasts in original Q5:", int((nf.q == 5).sum()), "| max V (bp)", (nf.V30.max() * bp).round(0), "| 90th pct V", (nf.V30.quantile(.9) * bp).round(0), "| full-sample 90th pct", (A.V30.quantile(.9) * bp).round(0))
    print("   family of Q5 forecasts:", A[A.q == 5].fam.value_counts().to_dict(), "| class of Q5:", A[A.q == 5].asset_class.fillna('NA').value_counts().to_dict())
    d = A.copy(); qc = []
    for k in range(2, 6): d[f"q{k}"] = (d.q == k) * 1.0; qc.append(f"q{k}")
    b, se, p, V, n, G, _ = reg(d, "gap", qc + H); Rm = np.zeros((4, len(b))); Rm[np.arange(4), np.arange(1, 5)] = 1
    W = est.wald(b, V, Rm, np.zeros(4)); print(f"   premium by quintile (bp): {A.groupby('q').gap.mean().round(0).to_dict()}; joint test of equality F p = {stats.f.sf(W / 4, 4, max(G - 1, 1)):.3f}; Q2..Q5 minus Q1: {np.round(b[1:5], 0)} se {np.round(se[1:5], 0)}")
    b, se, p, *_ = reg(A, "gap", []); print(f"   mean premium {b[0]:.1f} ({se[0]:.1f}); in m90 sample y - m90 mean {((B.y - B.m90) * bp).mean():.1f} bp, r - m90 mean {((B.r - B.m90) * bp).mean():.1f} bp")

    # ---------- 8. quote freshness
    print(f"\n=== 8. Quote freshness: zero volume on the forecast date {(A.vol0 <= 0).mean():.3f}; zero volume in 7 days {(A.vol7 <= 0).mean():.3f}; fewer than 4 trading days of 7 {(A.voldays7 < 4).mean():.3f}; median 7-day volume USD {A.vol7.median():,.0f}; by quintile share zero on date {A.groupby('q').vol0.apply(lambda x: (x <= 0).mean()).round(2).to_dict()}")
    R8 = pd.DataFrame([intx(A[A.vol0 > 0], ["s", "y"], tag="volume on forecast date > 0"), intx(A[A.voldays7 == 7], ["s", "y"], tag="volume on each of 7 days"), intx(A[A.vol7 >= A.vol7.median()], ["s", "y"], tag="7-day volume above median")])
    R8.to_csv(OUT / "v3_freshness.csv", index=False); show("8. Equation (3) on forecasts with recent trading", R8[["spec", "n", "markets", "b_y_u", "se_y_u", "p_y_u", "slope_y_q90", "seslope_y_q90"]])
    A.to_csv(OUT / "v3_panel.csv", index=False)

    # ---------- 9. letter exhibits
    rows = []
    for k in list(range(1, 6)) + ["Q1-Q4", "all"]:
        g = B if k == "all" else (B[B.q < 5] if k == "Q1-Q4" else B[B.q == k])
        row = {"quintile": k, "n": len(g), "markets": g.mk.nunique(), "Vmed": g.V30.median() * bp}
        for f in ("s", "s30", "m90", "y"): row[f"MAE_{f}"] = ((g.r - g[f]).abs() * bp).mean()
        for f in ("s", "s30", "m90"):
            b, se, p, n, G = gain(g, f, "y"); row[f"gain_{f}"], row[f"se_{f}"], row[f"p_{f}"] = b[0], se[0], p[0]
        row["closer_m90"] = float(((g.r - g.y).abs() < (g.r - g.m90).abs()).mean()); row["prem"] = g.gap.mean(); row["bias_m90"] = ((g.m90 - g.r) * bp).mean()
        rows.append(row)
    R9 = pd.DataFrame(rows); R9.to_csv(OUT / "v3_quintile_accuracy.csv", index=False); show("9. Accuracy by quintile, m90 sample (gain of y over the benchmark)", R9)
    for nm, D in (("level of V", B.assign(lf=vp.z(B.V30))), ("log V", B.assign(lf=B.lnV))):
        a, c = intx(D, ["s", "y"], u="lf"), intx(D, ["s", "m90"], u="lf"); print(f"   {nm}: y x state {a['b_y_u']:.3f} ({a['se_y_u']:.3f}); placebo m90 x state {c['b_m90_u']:.3f} ({c['se_m90_u']:.3f})")
    a = intx(A.assign(lf=vp.z(A.V30)), ["s", "y"], u="lf"); print(f"   level of V, full sample: {a['b_y_u']:.3f} ({a['se_y_u']:.3f})")
    for lab, D in (("staking", B[B.asset_class == "staked"]), ("lending and savings", B[B.asset_class == "stable"])):
        a, c = intx(D, ["s", "y"]), intx(D, ["s", "m90"]); print(f"   {lab} (n={a['n']}): y x U {a['b_y_u']:.3f} ({a['se_y_u']:.3f}); placebo {c['b_m90_u']:.3f} ({c['se_m90_u']:.3f})")
    print("   m90 sample descriptives: m90 mean %.2f sd %.2f median %.2f p10 %.2f p90 %.2f" % tuple(100 * v for v in (B.m90.mean(), B.m90.std(), B.m90.median(), B.m90.quantile(.1), B.m90.quantile(.9))))
    print("   m90 sample by class markets:", B.drop_duplicates("mk").asset_class.fillna("NA").value_counts().to_dict(), "| horizons", B.groupby("h").size().to_dict(), "| expiry dates", B.expiry_date.nunique(), "| asset clusters", B.underlying_asset.nunique())
    b, se, p, *_ = reg(B, "gap", []); print(f"   m90 sample premium {b[0]:.1f} ({se[0]:.1f}); share y>r {(B.gap > 0).mean():.3f}; full-sample MAE s30 {((A.r - A.s30).abs() * bp).mean():.1f}")
    b1, se1, *_ = reg(B, "r", ["s", "y"] + hd(B))[:2]; b2, se2, *_ = reg(B, "r", ["s", "m90"] + hd(B))[:2]; b3, se3, p3, V3, n3, G3, r23 = reg(B, "r", ["s", "y", "m90"] + hd(B))
    print(f"   m90 sample, no interactions: (s,y) {b1[1]:.3f} ({se1[1]:.3f}), {b1[2]:.3f} ({se1[2]:.3f}); (s,m90) {b2[1]:.3f} ({se2[1]:.3f}), {b2[2]:.3f} ({se2[2]:.3f}); (s,y,m90) {np.round(b3[1:4], 3)} se {np.round(se3[1:4], 3)} p {np.round(p3[1:4], 4)} R2 {r23:.3f}")
    for nm, cols in (("s,y", ["s", "y"]), ("s,m90", ["s", "m90"])): print(f"   R2 {nm}: {reg(B, 'r', cols + hd(B))[6]:.3f}")

    # ---------- figure
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    INK, MUTED, GRID, BLUE, ORANGE, GREY = "#191919", "#666666", "#e6e6e6", "#257de0", "#c8641e", "#4d4d4d"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.6), dpi=300); tc = stats.t.ppf(0.975, 22); xq = np.arange(1, 6)
    ax = axs[0]; ax.axhline(0, color=MUTED, lw=0.8, ls=(0, (3, 3))); ax.axhline(1, color=MUTED, lw=0.8, ls=(0, (3, 3)))
    ax.errorbar(xq - 0.07, Qy.slope_y, yerr=tc * Qy.se_y, fmt="o-", color=BLUE, lw=2, ms=5, capsize=3, elinewidth=1.1, label="Fixed yield")
    ax.errorbar(xq + 0.07, Qp.slope_m90, yerr=tc * Qp.se_m90, fmt="s--", color=ORANGE, lw=1.6, ms=5, capsize=3, elinewidth=1.1, label="90-day trailing yield\n(in place of the fixed yield)")
    ax.set_ylabel("Slope, conditional on the seven-day yield", color=INK); ax.set_title("(a) Slopes on the realised yield", fontsize=9, color=INK, loc="left"); ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax = axs[1]; q5 = R9[R9.quintile.isin([1, 2, 3, 4, 5])]
    for col, c, m_, ls, lab in (("MAE_s", GREY, "^", ":", "Seven-day yield"), ("MAE_m90", ORANGE, "s", "--", "90-day trailing yield"), ("MAE_y", BLUE, "o", "-", "Fixed yield")):
        ax.plot(xq, q5[col], marker=m_, ls=ls, color=c, lw=1.8, ms=5, label=lab)
    ax.set_yscale("log"); ax.set_yticks([25, 50, 100, 200, 400]); ax.set_yticklabels(["25", "50", "100", "200", "400"]); ax.minorticks_off()
    ax.set_ylabel("Mean absolute error (bp, log scale)", color=INK); ax.set_title("(b) Forecast errors", fontsize=9, color=INK, loc="left"); ax.legend(frameon=False, fontsize=8, loc="upper left")
    for ax in axs:
        ax.set_xticks(xq); ax.set_xticklabels([f"Q{k}" for k in xq]); ax.set_xlabel("Quintile of recent yield volatility", color=INK)
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
        for s_ in ("left", "bottom"): ax.spines[s_].set_color(GRID)
        ax.tick_params(colors=MUTED, length=0); ax.grid(True, axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fo = ROOT / "output" / "figures"; fig.savefig(fo / "Figure_1_v3.png"); fig.savefig(fo / "Figure_1_v3.pdf")


if __name__ == "__main__":
    main()
