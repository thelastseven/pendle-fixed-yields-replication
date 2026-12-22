"""Addendum 2: out-of-sample comparison of forecasts of the realised floating yield.

    python3 -I analysis/06_forecast_comparison.py            # API index (addendum 2 as first run)
    python3 -I analysis/06_forecast_comparison.py chain      # on-chain index (addendum 3, primary), main sample

Reads data/processed/panel_h<h>.csv (built by 04_estimate.py). Writes
output/tables/results_forecast.csv and results_forecast_tests.csv. Errors in basis points.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("est", ROOT / "analysis" / "04_estimate.py")
est = importlib.util.module_from_spec(spec); spec.loader.exec_module(est)
MIN_TRAIN = 20
SAMPLES = {"Main": ["main"], "Unverified": ["wide"], "Points": ["points"]}


def forecasts(d: pd.DataFrame) -> pd.DataFrame:
    d = d.dropna(subset=["r", "s", "y"]).copy()
    d["obs_date"] = pd.to_datetime(d.obs_date)
    d["exp"] = pd.to_datetime(d.expiry).dt.tz_localize(None)
    d["F1"], d["F2"], d["F3b"] = d.s, d.y, (d.s + d.y) / 2
    f2b, f3 = [], []
    for row in d.itertuples():
        tr = d[d.exp < row.obs_date]
        if len(tr) < MIN_TRAIN:
            f2b.append(np.nan); f3.append(np.nan); continue
        f2b.append(row.y - (tr.y - tr.r).mean())
        X = np.column_stack([np.ones(len(tr)), tr.s, tr.y])
        b = np.linalg.lstsq(X, tr.r.values, rcond=None)[0]
        f3.append(b[0] + b[1] * row.s + b[2] * row.y)
    d["F2b"], d["F3"] = f2b, f3
    return d


def table(d: pd.DataFrame, label: str, h: int, cols, subset: str):
    acc, tests = [], []
    for c in cols:
        e = (d.r - d[c]) * 1e4
        acc.append({"sample": label, "horizon": h, "subset": subset, "forecast": c, "n": len(d),
                    "MAE_bp": e.abs().mean(), "RMSE_bp": np.sqrt((e ** 2).mean()), "median_AE_bp": e.abs().median(),
                    "mean_error_bp": e.mean()})
        if c == "F1":
            continue
        e1 = (d.r - d.F1) * 1e4
        for loss, f in (("absolute", np.abs), ("squared", np.square)):
            diff = (f(e1) - f(e)).values              # positive: forecast c beats no-change
            b, V, _, G = est.ols(diff, np.ones((len(d), 1)), [d.underlying_asset.values, d.expiry_date.values])
            se = float(np.sqrt(V[0, 0]))
            tests.append({"sample": label, "horizon": h, "subset": subset, "forecast": c, "loss": loss, "n": len(d),
                          "gain_vs_F1": b[0], "se": se, "p": 2 * stats.t.sf(abs(b[0] / se), max(G - 1, 1)),
                          "share_markets_better": float((diff > 0).mean())})
    return acc, tests


def main() -> None:
    chain = len(sys.argv) > 1 and sys.argv[1] == "chain"
    stem, tag = ("panel_chain_h", "_chain") if chain else ("panel_h", "")
    A, T = [], []
    for h in (60, 30, 90, 120):
        p = pd.read_csv(ROOT / "data" / "processed" / f"{stem}{h}.csv")
        p = p[~p.flag_price]
        for label, sel in SAMPLES.items():
            if not p["sample"].isin(sel).any():
                continue
            d = forecasts(p[p["sample"].isin(sel)])
            a, t = table(d, label, h, ["F1", "F2", "F3b"], "all")
            A += a; T += t
            c = d.dropna(subset=["F2b", "F3"])
            if len(c) >= 10:
                a, t = table(c, label, h, ["F1", "F2", "F2b", "F3", "F3b"], "common out-of-sample")
                A += a; T += t
    A, T = pd.DataFrame(A), pd.DataFrame(T)
    A.to_csv(ROOT / "output" / "tables" / f"results_forecast{tag}.csv", index=False)
    T.to_csv(ROOT / "output" / "tables" / f"results_forecast_tests{tag}.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
    print("Accuracy, 60 days\n", A[A.horizon == 60].drop(columns="horizon").to_string(index=False))
    print("\nTests against no-change, 60 days (gain in bp for absolute loss, bp^2 for squared)\n",
          T[T.horizon == 60].drop(columns="horizon").to_string(index=False))
    o = A[(A.horizon != 60) & (A.subset == "all") & (A["sample"] == "Main")]
    print("\nMain sample, other horizons\n", o.to_string(index=False))
    print(T[(T.horizon != 60) & (T.subset == "all") & (T["sample"] == "Main")].to_string(index=False))


if __name__ == "__main__":
    main()
