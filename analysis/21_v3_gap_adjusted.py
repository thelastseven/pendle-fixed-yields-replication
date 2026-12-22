"""Gap-adjusted fixed yield against the trailing yield. Rules: letter/analysis_plan.md, Addendum 6.

    python3 -I analysis/21_v3_gap_adjusted.py      (needs output/tables/v3_panel.csv from script 19)
"""
from __future__ import annotations
import importlib.util, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "output" / "tables"
spec = importlib.util.spec_from_file_location("m19", ROOT / "analysis" / "19_v3_mean_reversion.py")
m19 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m19)
reg, hd = m19.reg, m19.hd
bp = 1e4


def build(A, min_markets=20):
    A = A.sort_values("obs"); out = []
    for r in A.itertuples():
        tr = A[A.exp < r.obs]
        if tr.mk.nunique() < min_markets: continue
        g = tr.y - tr.r; u_tr = tr.V30.rank(pct=True); u0 = float((tr.V30 < r.V30).mean())
        same_h, same_c, st = g[tr.h == r.h], g[tr.asset_class == r.asset_class], g[(u_tr >= .8) == (u0 >= .8)]
        trm = tr.dropna(subset=["m90"])
        out.append({"idx": r.Index, "u0": u0, "g_mean": g.mean(), "g_median": g.median(), "g_h": same_h.mean() if len(same_h) >= 10 else np.nan,
                    "g_class": same_c.mean() if len(same_c) >= 10 else np.nan, "g_state": st.mean() if len(st) >= 10 else np.nan,
                    "gm": (trm.m90 - trm.r).mean() if len(trm) >= 10 else np.nan, "gm60": (tr.m60 - tr.r).mean()})
    o = pd.DataFrame(out).set_index("idx"); c = A.loc[o.index].join(o)
    for k in ("mean", "median", "h", "class", "state"): c[f"y_{k}"] = c.y - c[f"g_{k}"]
    c["m_adj"] = c.m90 - c.gm
    return c


def cmp(d, bench, f, lab, extra=""):
    d = d.dropna(subset=[bench, f, "r"]); rows = []
    for sub, g in (("all", d), ("high volatility", d[d.u0 >= .8]), ("other", d[d.u0 < .8])):
        if len(g) < 8: continue
        row = {"comparison": lab, "subset": sub, "n": len(g), "markets": g.mk.nunique(), "MAE_bench": ((g.r - g[bench]).abs() * bp).mean(), "MAE_f": ((g.r - g[f]).abs() * bp).mean(),
               "RMSE_bench": np.sqrt((((g.r - g[bench]) * bp) ** 2).mean()), "RMSE_f": np.sqrt((((g.r - g[f]) * bp) ** 2).mean()), "bias_f": ((g[f] - g.r) * bp).mean()}
        x = g.assign(dl=((g.r - g[bench]).abs() - (g.r - g[f]).abs()) * bp); b, se, p, V, n, G, _ = reg(x, "dl", []); tc = stats.t.ppf(.975, max(G - 1, 1))
        row.update({"gain": b[0], "se": se[0], "p": p[0], "lo": b[0] - tc * se[0], "hi": b[0] + tc * se[0], "clusters": G, "share_closer": float((x.dl > 0).mean())})
        x = g.assign(dl=((g.r - g[bench]) ** 2 - (g.r - g[f]) ** 2) * bp * bp); b, se, p, *_ = reg(x, "dl", []); row["p_sq"] = p[0]
        rows.append(row)
    x = d.assign(dl=((d.r - d[bench]).abs() - (d.r - d[f]).abs()) * bp, hi=(d.u0 >= .8) * 1.0); b, se, p, *_ = reg(x, "dl", ["hi"] + hd(x))
    rows.append({"comparison": lab, "subset": "high minus other", "n": len(d), "gain": b[1], "se": se[1], "p": p[1]})
    return rows


def main():
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40); pd.set_option("display.float_format", lambda v: f"{v:,.2f}")
    A = pd.read_csv(OUT / "v3_panel.csv"); A["obs"], A["exp"] = pd.to_datetime(A.obs), pd.to_datetime(A.exp)
    c = build(A); B = c.dropna(subset=["m90"])
    print(f"evaluation set: {len(B)} forecasts, {B.mk.nunique()} markets, {B.obs.min().date()} to {B.obs.max().date()}; high-volatility {int((B.u0 >= .8).sum())}")
    print("estimated gap g at the forecast date (bp): mean %.0f, min %.0f, max %.0f | realised gap y - r in the evaluation set: %.0f | m - r: %.0f" % (B.g_mean.mean() * bp, B.g_mean.min() * bp, B.g_mean.max() * bp, ((B.y - B.r) * bp).mean(), ((B.m90 - B.r) * bp).mean()))
    R = cmp(B, "m90", "y", "raw y vs m") + cmp(B, "m90", "y_mean", "PRIMARY: y less expanding mean gap vs m") + cmp(B, "m90", "y_median", "(i) median gap") + cmp(B, "m90", "y_h", "(ii) gap at the same horizon") + cmp(B, "m90", "y_class", "(iii) gap of the same asset class") \
        + cmp(B, "m90", "y_state", "(iv) gap of the same state") + cmp(B, "m_adj", "y_mean", "(v) both adjusted: y_adj vs m less its own mean error") + cmp(B, "s", "y_mean", "y_adj vs seven-day yield") + cmp(B, "s30", "y_mean", "y_adj vs 30-day yield")
    c30 = build(A, 30).dropna(subset=["m90"]); R += cmp(c30, "m90", "y_mean", "(vi) minimum 30 expired markets")
    R += cmp(B[B.vol0 > 0], "m90", "y_mean", "(viii) traded on the forecast date")
    c60 = c.dropna(subset=["m60"]); R += cmp(c60, "m60", "y_mean", "(ix) 60-day trailing yield as benchmark")
    R += cmp(B[B.fam == "none"], "m90", "y_mean", "without Gains and BOLD vaults (not in the addendum)")
    R = pd.DataFrame(R); R.to_csv(OUT / "v3_gap_adjusted.csv", index=False)
    print(R[["comparison", "subset", "n", "markets", "clusters", "MAE_bench", "MAE_f", "gain", "se", "p", "lo", "hi", "share_closer", "RMSE_bench", "RMSE_f", "p_sq", "bias_f"]].to_string(index=False))
    # (vii) in-sample upper bound on the 331
    D = A.dropna(subset=["m90"]).copy(); D["y_fs"] = D.y - (D.y - D.r).mean(); D["y_q"] = D.y - D.groupby("q").apply(lambda g: g.y - g.r).groupby(level=0).mean().reindex(D.q).values
    D["m_fs"] = D.m90 - (D.m90 - D.r).mean(); rows = []
    for lab, f, bench in (("y less full-sample gap vs m", "y_fs", "m90"), ("y less quintile gap vs m", "y_q", "m90"), ("y less full-sample gap vs m less its own mean error", "y_fs", "m_fs")):
        for sub, g in (("all", D), ("Q5", D[D.q == 5]), ("Q1-Q4", D[D.q < 5])):
            x = g.assign(dl=((g.r - g[bench]).abs() - (g.r - g[f]).abs()) * bp); b, se, p, V, n, G, _ = reg(x, "dl", []); tc = stats.t.ppf(.975, G - 1)
            rows.append({"comparison": lab, "subset": sub, "n": n, "MAE_bench": ((g.r - g[bench]).abs() * bp).mean(), "MAE_f": ((g.r - g[f]).abs() * bp).mean(), "gain": b[0], "se": se[0], "p": p[0], "lo": b[0] - tc * se[0], "hi": b[0] + tc * se[0]})
    I = pd.DataFrame(rows); I.to_csv(OUT / "v3_gap_adjusted_insample.csv", index=False); print("\n(vii) in-sample upper bound, 331 forecasts\n", I.to_string(index=False))
    # encompassing on the evaluation set: r - m on (y_adj - m)
    x = B.assign(e=B.r - B.m90, z=B.y_mean - B.m90); b, se, p, *_ = reg(x, "e", ["z"]); print(f"\nencompassing, evaluation set: (r - m) on (y_adj - m): slope {b[1]:.3f} ({se[1]:.3f}, p={p[1]:.3f}), intercept {b[0]*bp:.1f} bp ({se[0]*bp:.1f})")
    for lam in (0.25, 0.5, 0.75):
        f = (1 - lam) * B.m90 + lam * B.y_mean; e = ((B.r - f).abs() * bp); hi = B.u0 >= .8; print(f"   fixed-weight combination, {lam:.2f} on y_adj: MAE all {e.mean():.1f}, high volatility {e[hi].mean():.1f}, other {e[~hi].mean():.1f}")


if __name__ == "__main__":
    main()
