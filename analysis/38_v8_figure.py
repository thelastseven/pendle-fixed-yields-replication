"""Figure 1 of version 8: the premium by market (labels in the terms of the letter), and forecast errors for all forecasts and by pool size.

    python3 -I analysis/38_v8_figure.py
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "output" / "tables"
M = pd.read_csv(OUT / "v5_market_level.csv"); W = pd.read_csv(OUT / "v4_within_market.csv").set_index("subset")
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#c8641e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9}); fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.7), dpi=300)
ax = axs[0]; lim = (-450, 720); ax.plot(lim, lim, color=MUTED, lw=0.8, ls=(0, (3, 3))); ax.axhline(0, color=GRID, lw=0.8); ax.axvline(0, color=GRID, lw=0.8); big = M.pool >= 1e6
ax.scatter(M[~big].spread, M[~big].gap, s=22, facecolor="white", edgecolor=ORANGE, lw=1.2, label="Pool below USD 1 million", zorder=3); ax.scatter(M[big].spread, M[big].gap, s=22, color=BLUE, label="Pool of USD 1 million or more", zorder=3)
ax.set_xlim(-250, 480); ax.set_ylim(*lim); ax.set_xlabel("Market average of implied less trailing yield (bp)", color=INK); ax.set_ylabel("Market average of implied less realised yield (bp)", color=INK); ax.set_title("(a) The premium by market", fontsize=9, color=INK, loc="left"); ax.legend(frameon=False, fontsize=8, loc="lower right", handletextpad=0.2)
ax = axs[1]; grp = ["all", "pool < 1m", "pool >= 1m"]; x = np.arange(3); wd = 0.19
for i, (col, c, lab, hatch) in enumerate((("MAE_m_raw", ORANGE, "Trailing yield", None), ("MAE_y_raw", BLUE, "Implied yield", None), ("MAE_m_within", ORANGE, "Trailing yield, market average removed", "////"), ("MAE_y_within", BLUE, "Implied yield, market average removed", "////"))):
    vals = [W[col][g] for g in grp]; ax.bar(x + (i - 1.5) * wd, vals, wd * 0.9, color=c if hatch is None else "white", edgecolor=c, hatch=hatch, lw=0.8, label=lab)
    for xx, vv in zip(x + (i - 1.5) * wd, vals): ax.text(xx, vv + 3, f"{vv:.0f}", ha="center", va="bottom", fontsize=7, color=INK)
ax.set_xticks(x); ax.set_xticklabels(["All", "Pools below\nUSD 1 million", "Pools of USD 1\nmillion or more"]); ax.set_ylabel("Mean absolute error (bp)", color=INK); ax.set_title("(b) Forecast errors", fontsize=9, color=INK, loc="left"); ax.legend(frameon=False, fontsize=7.5, loc="upper left"); ax.set_ylim(0, 290)
for ax in axs:
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    for s_ in ("left", "bottom"): ax.spines[s_].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0); ax.grid(True, axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
fig.tight_layout()
for d in (ROOT / "output" / "figures", ROOT / "letter"): fig.savefig(d / "Figure_1_v8.png"); fig.savefig(d / "Figure_1_v8.pdf")
print(W.loc[grp, ["n", "markets", "MAE_m_raw", "MAE_y_raw", "MAE_m_within", "MAE_y_within"]])
