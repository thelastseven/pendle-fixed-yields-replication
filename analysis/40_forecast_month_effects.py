"""Forecast-month effects in the within-market results. Rules: letter/analysis_plan.md, Addendum 16.

    python3 -I analysis/40_forecast_month_effects.py      -> output/tables/v10_month_regression.csv, v10_month_accuracy.csv
"""
from __future__ import annotations
import importlib.util, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "output" / "tables"; bp = 1e4
spec = importlib.util.spec_from_file_location("m19", ROOT / "analysis" / "19_v3_mean_reversion.py"); m19 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m19); reg, hd = m19.reg, m19.hd
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40); pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
A = pd.read_csv(OUT / "v3_panel.csv"); B = A.dropna(subset=["m90"]).reset_index(drop=True).copy(); B["month"] = B.obs_date.str[:7]
nm = B.groupby("month").mk.nunique(); print(f"forecasts {len(B)}, markets {B.mk.nunique()}, forecast months {len(nm)}, months with one market {int((nm == 1).sum())}")

def resid(d, cols, sets):
    """Residuals of each column on the stated sets of indicators (plus a constant)."""
    D = np.column_stack([np.ones(len(d))] + [pd.get_dummies(d[s], drop_first=True).values.astype(float) for s in sets])
    out = d.copy()
    for c in cols: out[c] = d[c].values - D @ np.linalg.lstsq(D, d[c].values, rcond=None)[0]
    return out, np.linalg.matrix_rank(D)

rows = []
for lab, xs in (("y and m", ["y", "m90"]), ("y alone", ["y"]), ("m alone", ["m90"])):
    for fe_lab, sets in (("market, horizon", ["mk", "h"]), ("market, horizon, forecast month", ["mk", "h", "month"])):
        w, rk = resid(B, ["r"] + xs, sets)
        for cl_lab, cl in (("asset and maturity date", ["underlying_asset", "expiry_date"]), ("asset and forecast month", ["underlying_asset", "month"])):
            b, se, p, V, n, G, r2 = reg(w, "r", xs, cl); o = {"regressors": lab, "effects": fe_lab, "clusters": cl_lab, "n": n, "rank_effects": rk, "r2_within": r2}
            for i, x in enumerate(xs): o[f"b_{x}"], o[f"se_{x}"], o[f"p_{x}"] = b[1 + i], se[1 + i], p[1 + i]
            rows.append(o)
W = pd.DataFrame(rows); W.to_csv(OUT / "v10_month_regression.csv", index=False); print("\n=== A. Regressions of r"); print(W.to_string(index=False))

def acc(d, mode):
    d = d.copy()
    for v in ("y", "m90"):
        e = (d[v] - d.r) * bp
        if mode == "none": d[f"d_{v}"] = e
        elif mode == "market": d[f"d_{v}"] = e - e.groupby(d.mk).transform("mean")
        elif mode == "forecast month": d[f"d_{v}"] = e - e.groupby(d.month).transform("mean")
        elif mode == "other markets, same forecast month":
            sd_, nd_ = e.groupby(d.month).transform("sum"), e.groupby(d.month).transform("size"); k = d.month + "|" + d.mk; sm, nm_ = e.groupby(k).transform("sum"), e.groupby(k).transform("size")
            d[f"d_{v}"] = e - (sd_ - sm) / (nd_ - nm_).replace(0, np.nan)
        else: d["_e"] = e; d[f"d_{v}"] = resid(d, ["_e"], ["mk", "month"])[0]["_e"]
    d = d.dropna(subset=["d_y", "d_m90"]); out = []
    for sub, g in (("all", d), ("Q1 to Q4", d[d.q < 5]), ("Q5", d[d.q == 5])):
        x = g.assign(dl=g.d_m90.abs() - g.d_y.abs()); b, se, p, V_, n, G_, _ = reg(x, "dl", []); tc = stats.t.ppf(.975, max(G_ - 1, 1))
        out.append({"removed": mode, "subset": sub, "n": n, "markets": g.mk.nunique(), "MAE_m": g.d_m90.abs().mean(), "MAE_y": g.d_y.abs().mean(), "gain": b[0], "se": se[0], "p": p[0], "lo": b[0] - tc * se[0], "hi": b[0] + tc * se[0]})
    return out
R = pd.DataFrame(sum((acc(B, m) for m in ("none", "market", "forecast month", "other markets, same forecast month", "market and forecast month")), []))
R.to_csv(OUT / "v10_month_accuracy.csv", index=False); print("\n=== B. Absolute errors (bp); gain > 0: implied yield more accurate than m"); print(R.to_string(index=False))
def share(v, key): e = (B[v] - B.r) * bp; return 1 - ((e - e.groupby(B[key]).transform("mean")) ** 2).sum() / ((e - e.mean()) ** 2).sum()
print("\nvariance share between forecast months: y - r %.2f, m - r %.2f | between markets: %.2f, %.2f" % (share("y", "month"), share("m90", "month"), share("y", "mk"), share("m90", "mk")))
