"""Build the test panel and estimate the analysis plan (letter/analysis_plan.md, with addendum 1).

    python3 -I projects/onchain-lab/analysis/04_estimate.py

Reads data/interim/pendle_market_day.csv and data/asset_classification.csv.
Writes data/processed/panel_h<h>.csv and output/tables/results_*.csv, and prints the tables.
All yields are log, annual. `gap` is fixed minus realised, in basis points.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "tables"
PROC = ROOT / "data" / "processed"
RNG = np.random.default_rng(20261221)
BOOT = 9999


# ---------- panel ----------
def build(h: int, spot_days: int = 7) -> pd.DataFrame:
    md = pd.read_csv(ROOT / "data" / "interim" / "pendle_market_day.csv", parse_dates=["timestamp"])
    md = md[md.days_to_expiry > 0].sort_values(["chain_id", "market", "timestamp"])
    md["A"] = md.ptPrice + md.ytPrice
    md["I"] = md.syPrice / md.A
    cls = pd.read_csv(ROOT / "data" / "asset_classification.csv", parse_dates=["expiry"])
    rows = []
    for (c, m), d in md.groupby(["chain_id", "market"]):
        d = d.reset_index(drop=True)
        k = (d.days_to_expiry - h).abs().idxmin()
        t, last = d.loc[k], d.iloc[-1]
        if abs(t.days_to_expiry - h) > 1.5 or last.days_to_expiry > 2.5 or k < 7:
            continue
        tau = t.days_to_expiry / 365
        elapsed = (last.timestamp - t.timestamp).days / 365
        prev = d[d.timestamp == t.timestamp - pd.Timedelta(days=spot_days)]
        if prev.empty or elapsed <= 0 or not np.isfinite(t.I) or t.I <= 0 or last.I <= 0:
            continue
        win = d[(d.timestamp < t.timestamp) & (d.timestamp >= t.timestamp - pd.Timedelta(days=30))]
        dl = np.log(win.I).diff().dropna()
        rows.append({
            "chain_id": c, "market": m, "obs_date": t.timestamp.date(),
            "y": -np.log(t.ptPrice / t.A) / tau,
            "r": np.log(last.I / t.I) / elapsed,
            "s": np.log(t.I / prev.I.iloc[0]) * 365 / spot_days,
            "vol": dl.std() * np.sqrt(365) if len(dl) >= 15 else np.nan,
            "tvl_obs": t.tvl, "implied_api": t.impliedApy,
        })
    p = pd.DataFrame(rows).merge(cls, on=["chain_id", "market"])
    p["dy"] = p.y - p.s          # spread: fixed minus current floating
    p["dr"] = p.r - p.s          # realised change in floating
    p["gap"] = (p.y - p.r) * 1e4
    p["flag_price"] = (p.implied_api <= 0) | (p.implied_api > 1)
    p["expiry_date"] = p.expiry.dt.date.astype(str)
    return p


# ---------- estimation ----------
def _meat(X, u, g):
    codes = pd.factorize(g)[0]
    S = np.zeros((codes.max() + 1, X.shape[1]))
    np.add.at(S, codes, X * u[:, None])
    G = codes.max() + 1
    return S.T @ S * (G / (G - 1)), G


def ols(y, X, clusters):
    """OLS with one- or two-way clustered covariance (Cameron-Gelbach-Miller)."""
    n, k = X.shape
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    u = y - X @ b
    if len(clusters) == 1:
        M, G = _meat(X, u, clusters[0])
    else:
        M1, G1 = _meat(X, u, clusters[0])
        M2, G2 = _meat(X, u, clusters[1])
        M12, _ = _meat(X, u, pd.Series(clusters[0]).astype(str).values + "|" + pd.Series(clusters[1]).astype(str).values)
        M, G = M1 + M2 - M12, min(G1, G2)
    V = XtXi @ M @ XtXi * ((n - 1) / (n - k))
    if np.any(np.diag(V) <= 0):                       # two-way matrix not positive definite: fall back
        M, G = _meat(X, u, clusters[1])
        V = XtXi @ M @ XtXi * ((n - 1) / (n - k))
    return b, V, u, G


def wald(b, V, R, q):
    d = R @ b - q
    return float(d @ np.linalg.inv(R @ V @ R.T) @ d)


def wild_p(y, X, g, R, q, b_null):
    """Wild cluster bootstrap p-value (Rademacher, null imposed) for H0: R b = q."""
    b, V, _, _ = ols(y, X, [g])
    w0 = wald(b, V, R, q)
    u0 = y - X @ b_null
    codes = pd.factorize(g)[0]
    G = codes.max() + 1
    hits = 0
    for _ in range(BOOT):
        e = RNG.choice([-1.0, 1.0], size=G)[codes]
        yb = X @ b_null + u0 * e
        bb, Vb, _, _ = ols(yb, X, [g])
        try:
            hits += wald(bb, Vb, R, q) >= w0
        except np.linalg.LinAlgError:
            pass
    return (hits + 1) / (BOOT + 1)


def h1(p: pd.DataFrame, label: str, boot: bool = False, yvar="dr", xvar="dy") -> dict:
    p = p.dropna(subset=[yvar, xvar])
    n = len(p)
    if n < 8:
        return {"sample": label, "n": n}
    y = p[yvar].values
    X = np.column_stack([np.ones(n), p[xvar].values])
    a, d = p.underlying_asset.values, p.expiry_date.values
    b, V, u, G = ols(y, X, [a, d])
    se = np.sqrt(np.diag(V))
    R, q = np.eye(2), np.array([0.0, 1.0])
    W = wald(b, V, R, q)
    df = max(G - 1, 1)
    res = {
        "sample": label, "n": n, "assets": p.underlying_asset.nunique(), "dates": p.expiry_date.nunique(),
        "alpha_bp": b[0] * 1e4, "se_alpha_bp": se[0] * 1e4, "beta": b[1], "se_beta": se[1],
        "p_beta_eq_1": 2 * stats.t.sf(abs((b[1] - 1) / se[1]), df),
        "p_beta_eq_0": 2 * stats.t.sf(abs(b[1] / se[1]), df),
        "p_joint": stats.f.sf(W / 2, 2, df),
        "r2": 1 - (u @ u) / ((y - y.mean()) @ (y - y.mean())),
        "mde_beta": 2.8 * se[1],
    }
    if boot:
        res["p_joint_wild_date"] = wild_p(y, X, d, R, q, q)
        res["p_joint_wild_asset"] = wild_p(y, X, a, R, q, q)
    return res


def h2(p: pd.DataFrame, label: str) -> dict:
    p = p.dropna(subset=["gap"])
    n = len(p)
    if n < 8:
        return {"sample": label, "n": n}
    b, V, _, G = ols(p.gap.values, np.ones((n, 1)), [p.underlying_asset.values, p.expiry_date.values])
    se = float(np.sqrt(V[0, 0]))
    return {"sample": label, "n": n, "mean_gap_bp": b[0], "se_bp": se, "p": 2 * stats.t.sf(abs(b[0] / se), max(G - 1, 1)),
            "median_gap_bp": p.gap.median(), "share_positive": (p.gap > 0).mean(),
            "mean_fixed_pct": p.y.mean() * 100, "mean_realised_pct": p.r.mean() * 100}


def h3(p: pd.DataFrame, label: str, cols: list[str]) -> pd.DataFrame:
    p = p.dropna(subset=["gap"] + cols)
    X = np.column_stack([np.ones(len(p))] + [p[c].values for c in cols])
    b, V, _, G = ols(p.gap.values, X, [p.underlying_asset.values, p.expiry_date.values])
    se = np.sqrt(np.diag(V))
    return pd.DataFrame({"sample": label, "term": ["const"] + cols, "coef_bp": b, "se_bp": se,
                         "p": 2 * stats.t.sf(np.abs(b / se), max(G - 1, 1)), "n": len(p)})


def samples(p: pd.DataFrame) -> dict[str, pd.DataFrame]:
    ok = p[~p.flag_price]
    return {
        "Main": ok[ok["sample"] == "main"],
        "Wide (main + unverified)": ok[ok["sample"].isin(["main", "wide"])],
        "Unverified only": ok[ok["sample"] == "wide"],
        "Points": ok[ok["sample"] == "points"],
        "Screen-only (plan's first main)": ok[~ok.points & (ok.reward_share <= 0.05)],
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    PROC.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
    panels = {h: build(h) for h in (30, 60, 90, 120)}
    for h, p in panels.items():
        p.to_csv(PROC / f"panel_h{h}.csv", index=False)
    p = panels[60]
    print(f"60-day panel: {len(p)} markets; price-error flags {int(p.flag_price.sum())}; by sample "
          f"{p.groupby('sample').size().to_dict()}")

    S = samples(p)
    t1 = pd.DataFrame([h1(d, k, boot=(k == "Main")) for k, d in S.items()])
    t1.to_csv(OUT / "results_h1.csv", index=False)
    print("\nH1 spread regression, 60 days\n", t1.T.to_string())
    t2 = pd.DataFrame([h2(d, k) for k, d in S.items()])
    t2.to_csv(OUT / "results_h2.csv", index=False)
    print("\nH2 mean gap (fixed minus realised), 60 days\n", t2.T.to_string())
    lv = pd.DataFrame([h1(d, k, yvar="r", xvar="y") for k, d in S.items()])
    lv.to_csv(OUT / "results_levels.csv", index=False)
    print("\nLevels regression r on y\n", lv[["sample", "n", "alpha_bp", "se_alpha_bp", "beta", "se_beta", "p_joint", "r2"]].to_string(index=False))

    # H3
    for d in S.values():
        d.insert(0, "_", 0)
    q = p[~p.flag_price].copy()
    q["log_tvl"] = np.log(q.tvl_obs.clip(lower=1))
    q["staked"] = (q.asset_class == "staked").astype(float)
    q["vol_pct"] = q.vol * 100
    q["life_100d"] = q.life_days / 100
    t3 = pd.concat([
        h3(q[q["sample"] == "main"], "Main", ["vol_pct", "life_100d", "log_tvl", "staked"]),
        h3(q[q["sample"].isin(["main", "wide"])], "Wide", ["vol_pct", "life_100d", "log_tvl"]),
        h3(q[q["sample"] == "points"], "Points", ["vol_pct", "life_100d", "log_tvl"]),
    ])
    t3.to_csv(OUT / "results_h3.csv", index=False)
    print("\nH3 gap (bp) on characteristics\n", t3.to_string(index=False))

    # horizons
    hz = []
    for h, ph in panels.items():
        for k, d in samples(ph).items():
            if k in ("Main", "Wide (main + unverified)", "Points"):
                hz.append({"horizon": h, **h1(d, k), **{f"h2_{a}": b for a, b in h2(d, k).items() if a != "sample"}})
    hz = pd.DataFrame(hz)
    hz.to_csv(OUT / "results_horizons.csv", index=False)
    print("\nHorizons\n", hz[["horizon", "sample", "n", "beta", "se_beta", "p_joint", "h2_mean_gap_bp", "h2_se_bp", "h2_share_positive"]].to_string(index=False))

    # robustness on Main and Wide, 60 days
    rb = []
    base = p[~p.flag_price]
    for k, sel in (("Main", ["main"]), ("Wide", ["main", "wide"])):
        d = base[base["sample"].isin(sel)]
        full = p[p["sample"].isin(sel)]
        w = d.copy()
        for c in ("dy", "dr"):
            w[c] = w[c].clip(w[c].quantile(.01), w[c].quantile(.99))
        p30 = build(60, spot_days=30)
        d30 = p30[~p30.flag_price & p30["sample"].isin(sel)]
        variants = {
            "baseline": d, "including price-error flags": full,
            "pool TVL at observation >= USD 1m": d[d.tvl_obs >= 1e6],
            "Ethereum only": d[d.chain_id == 1], "current yield over 30 days": d30, "winsorised 1/99": w,
        }
        for yr in sorted(d.expiry.dt.year.unique()):
            variants[f"drop expiry year {yr}"] = d[d.expiry.dt.year != yr]
        for name, dd in variants.items():
            rb.append({"sample": k, "variant": name, **{a: b for a, b in h1(dd, k).items() if a != "sample"},
                       "mean_gap_bp": h2(dd, k).get("mean_gap_bp")})
        loo = [h1(d[d.underlying_asset != a], k)["beta"] for a in d.underlying_asset.unique()]
        loo_gap = [d[d.underlying_asset != a].gap.mean() for a in d.underlying_asset.unique()]
        rb.append({"sample": k, "variant": f"leave one asset out: beta range [{min(loo):.3f}, {max(loo):.3f}], "
                                           f"mean gap range [{min(loo_gap):.0f}, {max(loo_gap):.0f}] bp"})
        # pooled monthly observations within market
        pool = pd.concat([panels[h][~panels[h].flag_price & panels[h]["sample"].isin(sel)].assign(h=h) for h in panels])
        rb.append({"sample": k, "variant": "pooled 30/60/90/120 days", **{a: b for a, b in h1(pool, k).items() if a != "sample"},
                   "mean_gap_bp": h2(pool, k).get("mean_gap_bp")})
    rb = pd.DataFrame(rb)
    rb.to_csv(OUT / "results_robustness.csv", index=False)
    print("\nRobustness\n", rb[["sample", "variant", "n", "beta", "se_beta", "p_joint", "mean_gap_bp"]].to_string(index=False))

    desc = base.groupby("sample")[["y", "r", "s", "dy", "dr", "gap", "vol", "life_days", "tvl_obs"]].describe(
        percentiles=[.25, .5, .75]).T
    desc.to_csv(OUT / "results_descriptives.csv")
    print("\nDescriptives (main)\n", base[base["sample"] == "main"][["y", "r", "s", "dy", "dr", "gap", "vol"]].describe().T.to_string())


if __name__ == "__main__":
    main()
