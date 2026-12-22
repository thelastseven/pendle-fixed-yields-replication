"""Version 5 of the letter: tables and figure around the market-level offset.

    python3 -I analysis/26_v5_tables.py      (after scripts 19 to 25)

Writes letter/v5_tables.md and Figure_1_v5. The between-market slopes by pool size printed first are descriptive and in no addendum.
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
m19 = load("m19", "19_v3_mean_reversion.py"); reg, hd = m19.reg, m19.hd; bp = 1e4; L = []
st = lambda p: "\\*\\*\\*" if p < .01 else "\\*\\*" if p < .05 else "\\*" if p < .1 else ""
def f(b, se, p=None, d=2, df=20):
    if p is None: p = 2 * stats.t.sf(abs(b / se), df)
    return f"{b:.{d}f}{st(p)} ({se:.{d}f})".replace("-", "−")
def tab(title, head, rows):
    L.append(f"\n**{title}**\n"); L.append("| " + " | ".join(head) + " |"); L.append("|" + "---|" * len(head)); L.extend("| " + " | ".join(str(x) for x in r) + " |" for r in rows)

A = pd.read_csv(OUT / "v3_panel.csv"); B = A.dropna(subset=["m90"]).copy(); M = pd.read_csv(OUT / "v5_market_level.csv")
M["lpool"], M["up"] = np.log(M.pool), -M.miss
print("between-market slope of (r - m) on (y - m), market means:")
for lab, g in (("all", M), ("pool >= 1m", M[M.pool >= 1e6]), ("pool < 1m", M[M.pool < 1e6])):
    b, se, p, V, n, G, r2 = reg(g, "up", ["spread"]); print(f"   {lab}: {b[1]:.2f} ({se[1]:.2f}, p={p[1]:.3f}), n {n}, R2 {r2:.2f}")

# ---- Table 3A: decomposition
def share(d, v, by): x = d[v] - d[v].mean(); fit = d.groupby(by)[v].transform("mean") - d[v].mean(); return (fit ** 2).sum() / (x ** 2).sum()
B["gy"], B["gm"], B["sp"], B["gs"] = (B.y - B.r) * bp, (B.m90 - B.r) * bp, (B.y - B.m90) * bp, (B.s - B.r) * bp
rows = [[lab, f"{B[v].mean():.0f}", f"{B[v].std():.0f}", f"{share(B, v, 'mk'):.2f}", f"{share(B, v, 'name'):.2f}", f"{(B[v] - B.groupby('mk')[v].transform('mean')).std():.0f}"] for lab, v in (("Fixed yield less outcome, *y* − *r*", "gy"), ("Trailing yield less outcome, *m* − *r*", "gm"), ("Spread, *y* − *m*", "sp"), ("Seven-day yield less outcome, *s* − *r*", "gs"))]
tab("Table 3A", ["Panel A: forecast errors and the spread (N = 331, 57 markets)", "Mean (bp)", "S.D. (bp)", "Share of variance between markets", "Share between tokens", "S.D. within markets (bp)"], rows)
# ---- Table 3B: errors with the market mean removed
W = pd.read_csv(OUT / "v4_within_market.csv"); nm = {"all": "All", "Q1 to Q4": "Volatility Q1 to Q4", "Q5": "Volatility Q5", "pool >= 1m": "Pools of USD 1 million or more", "pool < 1m": "Pools below USD 1 million"}
rows = [[nm[r.subset], r.n, r.markets, f"{r.MAE_m_raw:.0f}", f"{r.MAE_y_raw:.0f}", f"{r.gain_raw:.0f} ({r.se_raw:.0f})".replace("-", "−"), f"{r.MAE_m_within:.0f}", f"{r.MAE_y_within:.0f}", f"{r.gain_within:.0f} ({r.se_within:.0f})".replace("-", "−"), f"{r.lo:.0f} to {r.hi:.0f}".replace("-", "−")] for r in W.itertuples()]
tab("Table 3B", ["Panel B: mean absolute errors (bp)", "Forecasts", "Markets", "*m*", "*y*", "Gain of *y* over *m*", "*m*, market mean removed", "*y*, market mean removed", "Gain of *y* over *m*, market mean removed", "95% interval"], rows)
# ---- Table 3C: market-level regressions
rows = []
for lab, yv in (("Mean gap *y* − *r*", "gap"), ("Mean spread *y* − *m*", "spread"), ("Mean error of the trailing yield, *m* − *r*", "miss")):
    r_ = [lab, f"{M[yv].mean():.0f}", f"{M[yv].std():.0f}", f"{(M[yv] > 0).mean():.2f}"]
    if yv != "spread": b, se, p, V, n, G, r2 = reg(M, yv, ["spread"]); r_.append(f(b[1], se[1], p[1]))
    else: r_.append("")
    b, se, p, V, n, G, r2 = reg(M, yv, ["lpool"]); r_.append(f(b[1], se[1], p[1], 0)); r_ += [f"{M[M.pool >= 1e6][yv].mean():.0f}", f"{M[M.pool < 1e6][yv].mean():.0f}"]; rows.append(r_)
tab(f"Table 3C ({len(M)} markets; {int((M.pool >= 1e6).sum())} with a median pool of USD 1 million or more)", ["Panel C: market means", "Mean (bp)", "S.D. across markets (bp)", "Share positive", "Slope on the mean spread", "Slope on log pool size (bp)", "Mean, larger pools (bp)", "Mean, smaller pools (bp)"], rows)
v = M.gap.var(); print(f"variance shares of the market gap: spread {M.gap.cov(M.spread)/v:.2f}, m - r {M.gap.cov(M.miss)/v:.2f}")

# ---- Table 4A: regressions of r on y and m
U = pd.read_csv(OUT / "v4_unrestricted.csv").set_index("spec"); Wr = pd.read_csv(OUT / "v5_within_regression.csv").set_index("spec")
b, se, p, V, n, G, r2 = reg(B, "r", ["y", "m90"] + hd(B)); rows = [["Pooled", 331, f(b[1], se[1], p[1]), f(b[2], se[2], p[2]), "", ""]]
u = U.loc["Baseline (primary)"]; rows += [["Pools below USD 1 million", int(u.n - u.n_big), f(u.y_small, u.se_y_small), f(u.m90_small, u.se_m90_small), "", ""], ["Pools of USD 1 million or more", int(u.n_big), f(u.y_big, u.se_y_big), f(u.m90_big, u.se_m90_big), f(u.y_diff, u.se_y_diff, u.p_y_diff), f(u.m90_diff, u.se_m90_diff)]]
for k, lab in (("Forecast-month effects (primary)", "As above, forecast-month effects"), ("Threshold USD 0.5m", "As above, threshold USD 0.5 million"), ("Threshold USD 3m", "As above, threshold USD 3 million"), ("Without Gains and BOLD vaults", "As above, without Gains and BOLD vault tokens")):
    u = U.loc[k]; rows.append([lab, int(u.n), f(u.y_big, u.se_y_big), f(u.m90_big, u.se_m90_big), f(u.y_diff, u.se_y_diff, u.p_y_diff), f(u.m90_diff, u.se_m90_diff)])
w = Wr.loc["y and m"]; rows.append(["Market fixed effects", int(w.n), f(w.b_y, w.se_y, w.p_y), f(w.b_m90, w.se_m90, w.p_m90), "", ""])
w = Wr.loc["by volatility (i = Q5)"]; rows += [["Market fixed effects, volatility Q1 to Q4", "", f(w.b_y, w.se_y, w.p_y), f(w.b_m90, w.se_m90, w.p_m90), "", ""], ["Market fixed effects, volatility Q5", "", f(w.b_y_hi, w.se_y_hi), f(w.b_m90_hi, w.se_m90_hi), f(w.b_y_i, w.se_y_i, w.p_y_i), f(w.b_m90_i, w.se_m90_i, w.p_m90_i)]]
w = Wr.loc["without Gains and BOLD vaults"]; rows.append(["Market fixed effects, without Gains and BOLD vault tokens", int(w.n), f(w.b_y, w.se_y, w.p_y), f(w.b_m90, w.se_m90, w.p_m90), "", ""])
tab("Table 4A", ["Panel A: realised yield on the fixed and the trailing yield", "Forecasts", "Coefficient on *y*", "Coefficient on *m*", "Difference in *y* from the row above", "Difference in *m*"], rows)
(ROOT / "letter" / "v5_tables.md").write_text("\n".join(L) + "\n"); print("\n".join(L))

# ---- figure
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#c8641e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9}); fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.7), dpi=300)
ax = axs[0]; lim = (-450, 720); ax.plot(lim, lim, color=MUTED, lw=0.8, ls=(0, (3, 3))); ax.axhline(0, color=GRID, lw=0.8); ax.axvline(0, color=GRID, lw=0.8)
big = M.pool >= 1e6
ax.scatter(M[~big].spread, M[~big].gap, s=22, facecolor="white", edgecolor=ORANGE, lw=1.2, label="Pool below USD 1 million", zorder=3); ax.scatter(M[big].spread, M[big].gap, s=22, color=BLUE, label="Pool of USD 1 million or more", zorder=3)
ax.set_xlim(-250, 480); ax.set_ylim(*lim); ax.set_xlabel("Market mean of fixed less trailing yield (bp)", color=INK); ax.set_ylabel("Market mean of fixed less realised yield (bp)", color=INK); ax.set_title("(a) The offset by market", fontsize=9, color=INK, loc="left"); ax.legend(frameon=False, fontsize=8, loc="lower right", handletextpad=0.2)
ax = axs[1]; W = W.set_index("subset"); grp = ["all", "Q1 to Q4", "Q5"]; x = np.arange(3); wd = 0.19
for i, (col, c, lab, hatch) in enumerate((("MAE_m_raw", ORANGE, "Trailing yield", None), ("MAE_y_raw", BLUE, "Fixed yield", None), ("MAE_m_within", ORANGE, "Trailing yield, market mean removed", "////"), ("MAE_y_within", BLUE, "Fixed yield, market mean removed", "////"))):
    vals = [W[col][g] for g in grp]; bars = ax.bar(x + (i - 1.5) * wd, vals, wd * 0.9, color=c if hatch is None else "white", edgecolor=c, hatch=hatch, lw=0.8, label=lab)
    for xx, vv in zip(x + (i - 1.5) * wd, vals): ax.text(xx, vv + 4, f"{vv:.0f}", ha="center", va="bottom", fontsize=7, color=INK)
ax.set_xticks(x); ax.set_xticklabels(["All", "Q1 to Q4", "Q5"]); ax.set_xlabel("Quintiles of recent yield volatility", color=INK); ax.set_ylabel("Mean absolute error (bp)", color=INK); ax.set_title("(b) Forecast errors", fontsize=9, color=INK, loc="left"); ax.legend(frameon=False, fontsize=7.5, loc="upper left"); ax.set_ylim(0, 400)
for ax in axs:
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    for s_ in ("left", "bottom"): ax.spines[s_].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0); ax.grid(True, axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
fig.tight_layout()
for d in (ROOT / "output" / "figures", ROOT / "letter"): fig.savefig(d / "Figure_1_v5.png"); fig.savefig(d / "Figure_1_v5.pdf")
