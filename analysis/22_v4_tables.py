"""Version 4 of the letter (restructured): liquidity check, accuracy tables with the gap-adjusted fixed yield, figure.

    python3 -I analysis/22_v4_tables.py      (after scripts 19, 20 and 21)

The liquidity check is post hoc and is in no addendum of the analysis plan. Writes letter/v4_tables.md and Figure_1_v4.
"""
from __future__ import annotations
import importlib.util, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "output" / "tables"
def load(n, f):
    spec = importlib.util.spec_from_file_location(n, ROOT / "analysis" / f); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
m19, m20, m21 = load("m19", "19_v3_mean_reversion.py"), load("m20", "20_v3_tables.py"), load("m21", "21_v3_gap_adjusted.py")
reg, hd, quint, gain = m19.reg, m19.hd, m19.quint, m19.gain
g0, f2 = m20.g0, m20.f
bp = 1e4; L = []
def tab(title, head, rows):
    L.append(f"\n**{title}**\n"); L.append("| " + " | ".join(head) + " |"); L.append("|" + "---|" * len(head)); L.extend("| " + " | ".join(str(x) for x in r) + " |" for r in rows)


def main():
    A = pd.read_csv(OUT / "v3_panel.csv"); A["obs"], A["exp"] = pd.to_datetime(A.obs), pd.to_datetime(A.exp); B = A.dropna(subset=["m90"]).copy()
    # ---- liquidity check (post hoc)
    B["g"] = ((B.r - B.m90).abs() - (B.r - B.y).abs()) * bp; B["yfs"] = B.y - (B.y - B.r).mean(); B["ga"] = ((B.r - B.m90).abs() - (B.r - B.yfs).abs()) * bp
    print("=== Liquidity check: gain of y over m (bp), raw and with the full-sample gap removed")
    for lab, d in (("pool >= USD 1m", B[B.tvl_obs >= 1e6]), ("pool < USD 1m", B[B.tvl_obs < 1e6]), ("traded on the forecast date", B[B.vol0 > 0]), ("not traded on the date", B[B.vol0 <= 0]), ("traded on each of 7 days", B[B.voldays7 == 7]),
                   ("7-day volume top third", B[B.vol7 >= B.vol7.quantile(2 / 3)]), ("7-day volume bottom third", B[B.vol7 <= B.vol7.quantile(1 / 3)]), ("Ethereum", B[B.chain_id == 1]), ("lending and savings", B[B.asset_class == "stable"]), ("staking", B[B.asset_class == "staked"])):
        b, se, p, V, n, G, _ = reg(d, "g", []); b2, se2, p2, *_ = reg(d, "ga", []); print(f"   {lab:32s} n {n:3d} markets {d.mk.nunique():2d}: raw {b[0]:6.1f} ({se[0]:.1f}, p={p[0]:.3f}); gap removed {b2[0]:6.1f} ({se2[0]:.1f}, p={p2[0]:.3f}); MAE m {((d.r-d.m90).abs()*bp).mean():.0f}, y {((d.r-d.y).abs()*bp).mean():.0f}")
    B["lpool"], B["lvol"] = np.log(B.tvl_obs), np.log1p(B.vol7)
    for v in ("lpool", "lvol"):
        for gg in ("g", "ga"):
            b, se, p, *_ = reg(B, gg, [v] + hd(B)); print(f"   {gg} on {v}: {b[1]:.1f} ({se[1]:.1f}, p={p[1]:.3f})")
    x = B.assign(e=B.r - B.m90, z=B.y - B.m90); b, se, p, *_ = reg(x, "e", ["z"] + hd(x)); print(f"   (r - m) on (y - m), 331 forecasts: slope {b[1]:.3f} ({se[1]:.3f}); sd of y - m {x.z.std()*bp:.0f} bp, sd of r - m {x.e.std()*bp:.0f} bp; mean y - m {x.z.mean()*bp:.0f}")
    for lab, d in (("traded on date", x[x.vol0 > 0]), ("not traded", x[x.vol0 <= 0]), ("pool >= 1m", x[x.tvl_obs >= 1e6]), ("pool < 1m", x[x.tvl_obs < 1e6])):
        b, se, p, *_ = reg(d, "e", ["z"] + hd(d)); print(f"      {lab}: slope {b[1]:.3f} ({se[1]:.3f}), n {len(d)}")
    print("   sd across forecasts (bp): y - r %.0f, m - r %.0f, s - r %.0f | abs dev from own mean: y %.0f, m %.0f" % (((B.y - B.r).std() * bp), ((B.m90 - B.r).std() * bp), ((B.s - B.r).std() * bp), ((B.y - B.r) - (B.y - B.r).mean()).abs().mean() * bp, ((B.m90 - B.r) - (B.m90 - B.r).mean()).abs().mean() * bp))

    # ---- Table 2A: accuracy by quintile
    R9 = pd.read_csv(OUT / "v3_quintile_accuracy.csv").set_index("quintile"); cols = ["1", "2", "3", "4", "5", "all"]
    def gq(f, bench):
        out = []
        for k in cols:
            d = B if k == "all" else B[B.q == int(k)]; b, se, p, n, G = gain(d, bench, f); out.append(g0(b[0], se[0], p[0]))
        return out
    rows = [["Forecasts"] + [int(R9.n[k]) for k in cols]] + [[lab] + [f"{R9[c][k]:.0f}" for k in cols] for lab, c in (("MAE, seven-day yield *s* (bp)", "MAE_s"), ("MAE, 30-day trailing yield (bp)", "MAE_s30"), ("MAE, 90-day trailing yield *m* (bp)", "MAE_m90"), ("MAE, fixed yield *y* (bp)", "MAE_y"))]
    rows += [["MAE, *y* less the mean gap (bp)"] + [f"{((d.r - d.yfs).abs() * bp).mean():.0f}" for d in [B[B.q == k] for k in range(1, 6)] + [B]]]
    rows += [["Gain of *y* over *s* (bp)"] + gq("y", "s"), ["Gain of *y* over *m* (bp)"] + gq("y", "m90"), ["Gain of *y* less the mean gap over *m* (bp)"] + gq("yfs", "m90"), ["Share of forecasts in which *y* is closer than *m*"] + [f"{R9.closer_m90[k]:.2f}" for k in cols], ["Mean gap *y* − *r* (bp)"] + [f"{R9.prem[k]:.0f}" for k in cols]]
    tab("Table 2A", ["Panel A: in sample, by quintile of volatility (N = 331)", "Q1 (low)", "Q2", "Q3", "Q4", "Q5 (high)", "All"], rows)
    # ---- Table 2B: out of sample incl. gap-adjusted, same state definition as script 19
    c = pd.read_csv(OUT / "v3_oos_forecasts.csv"); c["obs"], c["exp"] = pd.to_datetime(c.obs), pd.to_datetime(c.exp)
    ga = m21.build(A)[["mk", "h", "y_mean", "g_mean"]]; c = c.merge(ga, on=["mk", "h"], how="left"); assert c.y_mean.notna().all()
    lab = [("Seven-day yield *s*", "s"), ("30-day trailing yield", "s30"), ("90-day trailing yield *m*", "P0"), ("Fixed yield *y*", "y"), ("*y* less the gap on earlier markets", "y_mean"), ("*m*, adjusted for the state", "P1"), ("*m* and *y*, weight on *y* − *m* fitted", "P2"), ("*m* and *y*, weight depending on the state", "P3")]
    rows = []
    for nm, col in lab:
        r_ = [nm]
        for d in (c, c[c.u0 >= .8]):
            e = (d.r - d[col]) * bp; r_ += [f"{e.abs().mean():.0f}", f"{np.sqrt((e**2).mean()):,.0f}"]
            if col != "P0":
                b, se, p, n, G = gain(d, "P0", col); tc = stats.t.ppf(.975, G - 1); r_.append(g0(b[0], se[0], p[0]))
                if col == "y_mean": print(f"   y_adj vs m, {'all' if len(d) == len(c) else 'high'}: {b[0]:.1f} ({se[0]:.1f}), 95% {b[0]-tc*se[0]:.0f} to {b[0]+tc*se[0]:.0f}, n {n}, mean error {((d.y_mean-d.r)*bp).mean():.0f}")
            else: r_.append("")
        rows.append(r_)
    tab(f"Table 2B (N = {len(c)}, {c.mk.nunique()} markets; high volatility N = {int((c.u0 >= .8).sum())}, {c[c.u0 >= .8].mk.nunique()} markets)", ["Panel B: out of sample", "MAE, all", "RMSE, all", "Gain over *m*, all", "MAE, high volatility", "RMSE, high volatility", "Gain over *m*, high volatility"], rows)
    # ---- supplement: gap-adjusted sensitivity
    G_ = pd.read_csv(OUT / "v3_gap_adjusted.csv"); G_ = G_[G_.subset != "high minus other"]
    ren = {"raw y vs m": "Fixed yield, unadjusted", "PRIMARY: y less expanding mean gap vs m": "Less the mean gap on earlier markets (primary)", "(i) median gap": "Less the median gap", "(ii) gap at the same horizon": "Less the gap at the same horizon", "(iii) gap of the same asset class": "Less the gap of the same asset class",
           "(iv) gap of the same state": "Less the gap in the same state", "(v) both adjusted: y_adj vs m less its own mean error": "Primary, against *m* less its own mean error", "(vi) minimum 30 expired markets": "Primary, at least 30 expired markets", "(viii) traded on the forecast date": "Primary, traded on the forecast date",
           "(ix) 60-day trailing yield as benchmark": "Primary, against the 60-day trailing yield", "without Gains and BOLD vaults (not in the addendum)": "Primary, without Gains and BOLD vault tokens", "y_adj vs seven-day yield": "Primary, against the seven-day yield", "y_adj vs 30-day yield": "Primary, against the 30-day trailing yield"}
    sub = {"all": "All", "high volatility": "High volatility", "other": "Other"}
    tab("S: gap-adjusted", ["Forecast of the fixed yield", "Forecasts", "N", "Markets", "MAE, benchmark (bp)", "MAE, fixed yield (bp)", "Mean error (bp)", "Gain over the benchmark (bp)", "95% interval (bp)", "Share closer"],
        [[ren[r.comparison], sub[r.subset], r.n, int(r.markets), f"{r.MAE_bench:.0f}", f"{r.MAE_f:.0f}", f"{r.bias_f:.0f}".replace("-", "−"), g0(r.gain, r.se, r.p), f"{r.lo:.0f} to {r.hi:.0f}".replace("-", "−"), f"{r.share_closer:.2f}"] for r in G_.itertuples()])
    (ROOT / "letter" / "v4_tables.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
    # ---- figure: errors first
    Qy, _, _ = quint(B, ["s", "y"]); Qp, _, _ = quint(B, ["s", "m90"])
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    INK, MUTED, GRID, BLUE, ORANGE, GREY = "#191919", "#666666", "#e6e6e6", "#257de0", "#c8641e", "#4d4d4d"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9}); fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.6), dpi=300); tc = stats.t.ppf(0.975, 20); xq = np.arange(1, 6)
    ax = axs[0]
    for col, cc, mk_, ls, lb in (("MAE_s", GREY, "^", ":", "Seven-day yield"), ("MAE_m90", ORANGE, "s", "--", "90-day trailing yield"), ("MAE_y", BLUE, "o", "-", "Fixed yield")):
        ax.plot(xq, [R9[col][str(k)] for k in xq], marker=mk_, ls=ls, color=cc, lw=1.8, ms=5, label=lb)
    ax.set_yscale("log"); ax.set_ylim(18, 700); ax.set_yticks([25, 50, 100, 200, 400]); ax.set_yticklabels(["25", "50", "100", "200", "400"]); ax.minorticks_off()
    ax.set_ylabel("Mean absolute error (bp, log scale)", color=INK); ax.set_title("(a) Forecast errors", fontsize=9, color=INK, loc="left"); ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax = axs[1]; ax.axhline(0, color=MUTED, lw=0.8, ls=(0, (3, 3))); ax.axhline(1, color=MUTED, lw=0.8, ls=(0, (3, 3)))
    ax.errorbar(xq - 0.07, Qy.slope_y, yerr=tc * Qy.se_y, fmt="o-", color=BLUE, lw=2, ms=5, capsize=3, elinewidth=1.1, label="Fixed yield")
    ax.errorbar(xq + 0.07, Qp.slope_m90, yerr=tc * Qp.se_m90, fmt="s--", color=ORANGE, lw=1.6, ms=5, capsize=3, elinewidth=1.1, label="90-day trailing yield\n(in place of the fixed yield)")
    ax.set_ylabel("Slope, conditional on the seven-day yield", color=INK); ax.set_title("(b) Slopes on the realised yield", fontsize=9, color=INK, loc="left"); ax.legend(frameon=False, fontsize=8, loc="upper left")
    for ax in axs:
        ax.set_xticks(xq); ax.set_xticklabels([f"Q{k}" for k in xq]); ax.set_xlabel("Quintile of recent yield volatility", color=INK)
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
        for s_ in ("left", "bottom"): ax.spines[s_].set_color(GRID)
        ax.tick_params(colors=MUTED, length=0); ax.grid(True, axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout()
    for d in (ROOT / "output" / "figures", ROOT / "letter"): fig.savefig(d / "Figure_1_v4.png"); fig.savefig(d / "Figure_1_v4.pdf")


if __name__ == "__main__":
    main()
