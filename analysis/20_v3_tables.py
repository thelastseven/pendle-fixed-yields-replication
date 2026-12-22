"""Version 3: tables of the letter and supplement as markdown, from output/tables/v3_panel.csv.

    python3 -I analysis/20_v3_tables.py      (run analysis/19_v3_mean_reversion.py first)

Writes letter/v3_tables.md. Every number in the version 3 tables comes from this file or from the v2p_*/v3_* csv files.
"""
from __future__ import annotations
import importlib.util, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "tables"
spec = importlib.util.spec_from_file_location("m19", ROOT / "analysis" / "19_v3_mean_reversion.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
reg, hd, intx, quint, gain, vp, est = m.reg, m.hd, m.intx, m.quint, m.gain, m.vp, m.est
bp = 1e4
L = []


def st(p): return "\\*\\*\\*" if p < .01 else "\\*\\*" if p < .05 else "\\*" if p < .1 else ""
def f(b, se, p=None, d=2):
    if b is None or not np.isfinite(b): return ""
    if p is None: p = 2 * stats.t.sf(abs(b / se), 20)
    return f"{b:.{d}f}{st(p)} ({se:.{d}f})".replace("-", "−")
def g0(b, se, p): return f"{b:.0f}{st(p)} ({se:.0f})".replace("-", "−")
def tab(title, head, rows, notes=""):
    L.append(f"\n**{title}**\n"); L.append("| " + " | ".join(head) + " |"); L.append("|" + "---|" * len(head))
    for r in rows: L.append("| " + " | ".join(str(x) for x in r) + " |")
    if notes: L.append("\n" + notes)
def k(res, name, d=2): return f(res.get(f"b_{name}", np.nan), res.get(f"se_{name}", np.nan), res.get(f"p_{name}", np.nan), d) if f"b_{name}" in res else ""


def main():
    A = pd.read_csv(OUT / "v3_panel.csv"); A["obs"], A["exp"] = pd.to_datetime(A.obs), pd.to_datetime(A.exp)
    B = A.dropna(subset=["m90"]).copy(); H = hd(A)
    print("corr(y, m90): all %.3f, Q5 %.3f, Q1-Q4 %.3f | corr(y, s) Q5 %.3f | corr(m90, s) Q5 %.3f" % (B.y.corr(B.m90), B[B.q == 5].y.corr(B[B.q == 5].m90), B[B.q < 5].y.corr(B[B.q < 5].m90), B[B.q == 5].y.corr(B[B.q == 5].s), B[B.q == 5].m90.corr(B[B.q == 5].s)))

    # ---- Table 1B addition
    d = {"Fixed yield y (%)": A.y * 100, "Realised floating yield r (%)": A.r * 100, "Seven-day floating yield s (%)": A.s * 100, "90-day trailing yield m (%)": B.m90 * 100, "Gap y − r (bp)": A.gap, "Recent volatility V (bp)": A.V30 * bp, "Pool size (USD million)": A.tvl_obs / 1e6, "Trading volume, seven days (USD thousand)": A.vol7 / 1e3}
    tab("Table 1, Panel B", ["", "N", "Mean", "Std.", "10th pct.", "Median", "90th pct."], [[n, int(v.notna().sum())] + [f"{x:,.2f}" if abs(x) < 100 and "bp" not in n else f"{x:,.0f}" for x in (v.mean(), v.std(), v.quantile(.1), v.median(), v.quantile(.9))] for n, v in d.items()])

    # ---- Table 2 regressions
    def base(D, xs):
        b, se, p, V, n, G, r2 = reg(D, "r", xs + hd(D)); res = {"n": n, "markets": D.mk.nunique(), "r2": r2}
        for i, x in enumerate(xs): res[f"b_{x}"], res[f"se_{x}"], res[f"p_{x}"] = b[i + 1], se[i + 1], p[i + 1]
        return res
    cols = [base(A, ["s", "y"]), intx(A, ["s", "y"]), intx(B, ["s", "y"]), intx(B, ["s", "m90"]), intx(B, ["s", "y", "m90"]), base(B, ["s", "y", "m90"])]
    names = [("Seven-day yield s", "s"), ("Fixed yield y", "y"), ("90-day trailing yield m", "m90"), ("s × U", "s_u"), ("y × U", "y_u"), ("m × U", "m90_u")]
    rows = [[lab] + [k(c, nm) for c in cols] for lab, nm in names]
    for lab, x in (("Slope on y, 90th percentile of U", "y"), ("Slope on m, 90th percentile of U", "m90")):
        rows.append([lab] + [f(c[f"slope_{x}_q90"], c[f"seslope_{x}_q90"]) if f"slope_{x}_q90" in c else "" for c in cols])
    rows += [["R²"] + [f"{c['r2']:.2f}" for c in cols], ["Forecasts"] + [c["n"] for c in cols], ["Markets"] + [c["markets"] for c in cols]]
    tab("Table 2", ["", "(1)", "(2)", "(3)", "(4)", "(5)", "(6)"], rows)

    # ---- Table 3 quintiles
    Qa, da, _ = quint(A, ["s", "y"]); Qy, dy, _ = quint(B, ["s", "y"]); Qp, dp, _ = quint(B, ["s", "m90"]); Qh, dh, _ = quint(B, ["s", "y", "m90"])
    print("Q5-Q1 full sample:", {x: tuple(np.round(v, 3)) for x, v in da.items()}, "| m90 sample y:", np.round(dy["y"], 3), "| placebo m90:", np.round(dp["m90"], 3), "| horse:", {x: tuple(np.round(v, 3)) for x, v in dh.items()})
    F = pd.read_csv(OUT / "v3_fixed_alone.csv"); R9 = pd.read_csv(OUT / "v3_quintile_accuracy.csv"); F5 = F[F.quintile != "all"]
    q = range(5)
    rA = [["Forecasts"] + [int(Qa.n[i]) for i in q], ["Median volatility V (bp)"] + [f"{A[A.q == i + 1].V30.median() * bp:.0f}" for i in q],
          ["Slope on y, with s"] + [f(Qa.slope_y[i], Qa.se_y[i]) for i in q], ["Slope on s, with y"] + [f(Qa.slope_s[i], Qa.se_s[i]) for i in q],
          ["Slope on y alone"] + [f(F5.b.iloc[i], F5.se_b.iloc[i]) for i in q], ["R², y alone"] + [f"{F5.r2.iloc[i]:.2f}" for i in q],
          ["Slope on s alone"] + [f(F5.b_s.iloc[i], F5.se_s.iloc[i]) for i in q], ["R², s alone"] + [f"{F5.r2_s.iloc[i]:.2f}" for i in q],
          ["Mean gap y − r (bp)"] + [f"{A[A.q == i + 1].gap.mean():.0f}" for i in q]]
    tab("Table 3, Panel A (403 forecasts)", ["", "Q1 (low)", "Q2", "Q3", "Q4", "Q5 (high)"], rA)
    rB = [["Forecasts"] + [int(R9.n[i]) for i in q], ["Slope on y, with s"] + [f(Qy.slope_y[i], Qy.se_y[i]) for i in q], ["Slope on m, with s (in place of y)"] + [f(Qp.slope_m90[i], Qp.se_m90[i]) for i in q],
          ["Slope on m alone"] + [f(F5.b_m90.iloc[i], F5.se_m90.iloc[i]) for i in q],
          ["MAE, seven-day yield s (bp)"] + [f"{R9.MAE_s[i]:.0f}" for i in q], ["MAE, 30-day trailing yield (bp)"] + [f"{R9.MAE_s30[i]:.0f}" for i in q], ["MAE, 90-day trailing yield m (bp)"] + [f"{R9.MAE_m90[i]:.0f}" for i in q], ["MAE, fixed yield y (bp)"] + [f"{R9.MAE_y[i]:.0f}" for i in q],
          ["Gain of y over s (bp)"] + [g0(R9.gain_s[i], R9.se_s[i], R9.p_s[i]) for i in q], ["Gain of y over m (bp)"] + [g0(R9.gain_m90[i], R9.se_m90[i], R9.p_m90[i]) for i in q],
          ["Share of forecasts in which y is closer than m"] + [f"{R9.closer_m90[i]:.2f}" for i in q]]
    tab("Table 3, Panel B (331 forecasts with a 90-day history)", ["", "Q1 (low)", "Q2", "Q3", "Q4", "Q5 (high)"], rB)

    # ---- Table 4 A: out of sample
    T = pd.read_csv(OUT / "v3_oos.csv"); T20 = T[T.spec == "min 20 markets"]
    lab = {"7-day yield s": "Seven-day yield s", "30-day yield": "30-day trailing yield", "Fixed yield y": "Fixed yield y", "P0: m90": "90-day trailing yield m", "P1: m90 + state": "m, adjusted for the state", "P2: m90 + price": "m and the fixed yield", "P3: m90 + state + price x state": "m and the fixed yield, weights depending on the state"}
    rows = []
    for name, lb in lab.items():
        a, h = T20[(T20.forecast == name) & (T20.subset == "all")].iloc[0], T20[(T20.forecast == name) & (T20.subset == "u >= 0.8")].iloc[0]
        rows.append([lb, f"{a.MAE:.0f}", f"{a.RMSE:.0f}", g0(a.gain_vs_P0, a.se_P0, a.p_P0) if np.isfinite(a.gain_vs_P0) else "", f"{h.MAE:.0f}", f"{h.RMSE:.0f}", g0(h.gain_vs_P0, h.se_P0, h.p_P0) if np.isfinite(h.gain_vs_P0) else ""])
    a = T20[T20.subset == "all"].iloc[0]; h = T20[T20.subset == "u >= 0.8"].iloc[0]
    tab(f"Table 4, Panel A: out of sample (all N = {a.n}, {a.markets} markets; high volatility N = {h.n}, {h.markets} markets)", ["Forecast", "MAE", "RMSE", "Gain over m", "MAE, high vol.", "RMSE, high vol.", "Gain over m, high vol."], rows)
    for name in ("P3: m90 + state + price x state", "P2: m90 + price"):
        for sub in ("all", "u >= 0.8"):
            x = T20[(T20.forecast == name) & (T20.subset == sub)].iloc[0]; print(f"   {name} vs P1, {sub}: {x.gain_vs_P1:.1f} ({x.se_P1:.1f}, p={x.p_P1:.3f})")

    # ---- Table 4 B: robustness
    def four(D, u="U", extra=(), mm="m90", lab=""):
        D = D.dropna(subset=[mm]); a, c, h = intx(D, ["s", "y"], u=u, extra=extra), intx(D, ["s", mm], u=u, extra=extra), intx(D, ["s", "y", mm], u=u, extra=extra)
        return [lab, a["n"], a["markets"], k(a, "y_u"), k(c, f"{mm}_u"), k(h, "y_u"), k(h, f"{mm}_u")]
    yb = pd.get_dummies(B.ym, prefix="ym", drop_first=True).astype(float); yb = yb.loc[:, yb.sum() > 1]; Bm = pd.concat([B, yb], axis=1)
    rows = [four(B, lab="Baseline"), four(Bm, extra=list(yb.columns), lab="Forecast-month effects"), four(B.dropna(subset=["Ulag"]), u="Ulag", lab="Volatility measured to t − 7"),
            four(B, u="lnV", lab="Logarithm of V"), four(B.assign(zV=vp.z(B.V30)), u="zV", lab="Level of V"), four(B[B.asset_class == "stable"], lab="Lending and savings tokens"), four(B[B.asset_class == "staked"], lab="Staking tokens"),
            four(B[B.fam == "none"], lab="Without Gains and BOLD vault tokens"), four(B[B.vol0 > 0], lab="Traded on the forecast date"), four(A, mm="m60", lab="60-day trailing yield in place of m"), four(B, mm="mAll", lab="Since-inception yield in place of m"), four(B, mm="mAR", lab="AR(1) forecast in place of m")]
    tab("Table 4, Panel B: robustness", ["Variant", "Forecasts", "Markets", "y × U, with s", "m × U, with s (in place of y)", "y × U, with s and m", "m × U, with s and m"], rows)
    for h_ in vp.HS:
        D = B[B.h == h_].assign(U=lambda x: x.V30.rank(pct=True)); a, c = intx(D, ["s", "y"]), intx(D, ["s", "m90"]); print(f"   horizon {h_}: n {a['n']} y x U {a['b_y_u']:.2f} ({a['se_y_u']:.2f}); placebo {c['b_m90_u']:.2f} ({c['se_m90_u']:.2f})")

    # ---- supplement tables
    R1 = pd.read_csv(OUT / "v3_accuracy.csv"); R1 = R1[R1["sample"] == "m90 sample"]; nm = {"s": "Seven-day yield", "s30": "30-day trailing yield", "m60": "60-day trailing yield", "m90": "90-day trailing yield", "mAR": "AR(1) forecast", "mAll": "Since-inception yield", "y": "Fixed yield"}
    rows = [[{"all": "All", "Q5": "Q5", "Q1-Q4": "Q1 to Q4"}[r.subset], nm[r.forecast], r.n, f"{r.MAE:.0f}", f"{r.RMSE:,.0f}", f"{-r.bias:.0f}", g0(r.gain_y_abs, r.se_abs, r.p_abs) if np.isfinite(r.gain_y_abs) else "", f"{r.p_sq:.2f}" if np.isfinite(r.p_sq) else "", f"{r.share_y_closer:.2f}" if np.isfinite(r.share_y_closer) else ""] for r in R1.itertuples()]
    tab("S: accuracy of benchmarks", ["Quintiles", "Forecast", "N", "MAE (bp)", "RMSE (bp)", "Mean forecast less realised (bp)", "Gain of y in absolute loss (bp)", "p, equal squared loss", "Share y closer"], rows)
    R1b = pd.read_csv(OUT / "v3_accuracy_state.csv")
    tab("S: gain of y and the state", ["Sample", "Benchmark", "N", "Q5 minus Q1 to Q4 (bp)", "Slope on U (bp)"], [[r["sample"], nm[r.benchmark], r.n, g0(r.Q5_minus_rest, r.se, r.p), g0(r.slope_on_U, r.se_U, r.p_U)] for _, r in R1b.iterrows()])
    cov = pd.read_csv(OUT / "v3_coverage.csv")
    tab("S: coverage", ["Quintile", "Forecasts", "90-day yield", "60-day yield", "AR(1)", "Since inception", "Lagged volatility", "Markets with 90-day yield"], cov.values.tolist())
    rows = [[f"Q{i + 1}", int(Qh.n[i]), f(Qh.slope_s[i], Qh.se_s[i]), f(Qh.slope_y[i], Qh.se_y[i]), f(Qh.slope_m90[i], Qh.se_m90[i])] for i in q]
    rows.append(["Q5 less Q1", "", f(*dh["s"]), f(*dh["y"]), f(*dh["m90"])]); tab("S: quintile slopes, s, y and m jointly", ["Quintile", "N", "s", "y", "m"], rows)
    rows = []
    for sp in ("min 15 markets", "min 20 markets", "min 25 markets", "min 30 markets"):
        for sub in ("all", "u >= 0.8"):
            x = T[(T.spec == sp) & (T.subset == sub)].set_index("forecast"); p3, p2 = x.loc["P3: m90 + state + price x state"], x.loc["P2: m90 + price"]
            rows.append([sp.replace("min ", "").replace(" markets", ""), "All" if sub == "all" else "High volatility", int(p3.n), int(p3.markets)] + [f"{x.loc[c].MAE:.0f}" for c in ("7-day yield s", "Fixed yield y", "P0: m90", "P1: m90 + state", "P2: m90 + price", "P3: m90 + state + price x state", "S3: s + state + price x state")] + [g0(p2.gain_vs_P0, p2.se_P0, p2.p_P0), g0(p3.gain_vs_P1, p3.se_P1, p3.p_P1)])
    tab("S: out of sample sensitivity", ["Minimum expired markets", "Forecasts", "N", "Markets", "s", "y", "m", "m, state", "m and y", "m and y, state", "s and y, state", "Gain of (m and y) over m", "Gain of (m and y, state) over (m, state)"], rows)
    R6 = pd.read_csv(OUT / "v3_calendar.csv"); R4 = pd.read_csv(OUT / "v3_lagged_state.csv"); R7 = pd.read_csv(OUT / "v3_population.csv"); R8 = pd.read_csv(OUT / "v3_freshness.csv")
    rows = [[r.spec, r.n, int(r.clusters) if "clusters" in r and np.isfinite(r.clusters) else "", f(r.b_y_u, r.se_y_u, r.p_y_u), f(r.b_s_u, r.se_s_u, r.p_s_u) if "p_s_u" in r else "", f(r.slope_y_q90, r.seslope_y_q90) if np.isfinite(r.slope_y_q90) else "", f"{r.r2:.2f}"] for R in (R6, R4, R7, R8) for r in R.itertuples() if np.isfinite(r.b_y_u)]
    tab("S: calendar time, lagged state, population, trading", ["Specification", "N", "Clusters (smaller dimension)", "y × U", "s × U", "Slope on y, 90th pct.", "R²"], rows)
    Ql = pd.read_csv(OUT / "v3_quintile_lagged.csv"); tab("S: quintiles of lagged volatility", ["", "Q1", "Q2", "Q3", "Q4", "Q5"], [["Forecasts"] + [int(x) for x in Ql.n], ["Slope on y"] + [f(Ql.slope_y[i], Ql.se_y[i]) for i in q], ["Slope on s"] + [f(Ql.slope_s[i], Ql.se_s[i]) for i in q]])
    rows = [[r.quintile, r.n, r.markets, r.tokens, r.expiry_dates, g0(r.a_bp, r.se_a, 2 * stats.norm.sf(abs(r.a_bp / r.se_a))), f(r.b, r.se_b), f"{r.p_b1:.3f}", f"{r.p_joint:.3f}", f"{r.r2:.2f}", f"{r.MAE_y:.0f}", f"{r.sd_r_bp:.0f}", f(r.b_s, r.se_s), f"{r.r2_s:.2f}", f(r.b_m90, r.se_m90), f"{r.r2_m90:.2f}"] for r in F.itertuples()]
    tab("S: fixed yield alone", ["Quintile", "N", "Markets", "Tokens", "Expiry dates", "Intercept (bp)", "Slope on y", "p, slope = 1", "p, joint", "R²", "MAE of y (bp)", "S.D. of r (bp)", "Slope on s alone", "R², s", "Slope on m alone", "R², m"], rows)
    (ROOT / "letter" / "v3_tables.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
