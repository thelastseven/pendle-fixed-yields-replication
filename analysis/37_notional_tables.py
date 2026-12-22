"""Notional tables for version 7: Addendum 15. Reads output/tables/notional_borrow_panel.csv.

    python3 -I analysis/37_notional_tables.py        -> output/tables/notional_v7_tables.csv, notional_v7_sample.csv
"""
import importlib.util, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "output" / "tables"; bp = 1e4
spec = importlib.util.spec_from_file_location("m19", ROOT / "analysis" / "19_v3_mean_reversion.py"); m19 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m19); reg = m19.reg; CL = ["asset", "exp"]
pd.set_option("display.width", 300); pd.set_option("display.float_format", lambda v: f"{v:,.2f}")
P = pd.read_csv(OUT / "notional_borrow_panel.csv"); P = P[P.main].copy(); res = []
for nm, R, M in (("deposit", P.r, P.m90), ("midpoint", (P.r + P.rb) / 2, (P.m90 + P.mb) / 2), ("borrowing", P.rb, P.mb)):
    x = P.assign(R=R, M=M); x["ey"], x["em"] = (x.y - x.R) * bp, (x.M - x.R) * bp; g = x.groupby("mk"); o = {"outcome": nm, "forecasts": len(x), "markets": x.mk.nunique()}
    o.update(mean_y=x.y.mean() * 100, mean_R=x.R.mean() * 100, mean_M=x.M.mean() * 100, between_y=1 - ((x.ey - g.ey.transform("mean")) ** 2).sum() / ((x.ey - x.ey.mean()) ** 2).sum(), between_m=1 - ((x.em - g.em.transform("mean")) ** 2).sum() / ((x.em - x.em.mean()) ** 2).sum())
    o["mae_y_dm"], o["mae_m_dm"] = (x.ey - g.ey.transform("mean")).abs().mean(), (x.em - g.em.transform("mean")).abs().mean()
    Mk = x.groupby("mk").agg(gap=("ey", "mean"), miss=("em", "mean"), size=("size_usd", "median"), asset=("asset", "first"), exp=("exp", "first")).reset_index(); Mk["spread"] = Mk.gap - Mk.miss; Mk["ls"] = np.log(Mk["size"]); Mk["big"] = (Mk["size"] >= 1e6).astype(float)
    o.update(mkt_gap=Mk.gap.mean(), mkt_gap_sd=Mk.gap.std(), mkt_spread=Mk.spread.mean(), mkt_miss=Mk.miss.mean(), n_small=int((Mk.big == 0).sum()), n_big=int(Mk.big.sum()), spread_small=Mk[Mk.big == 0].spread.mean(), spread_big=Mk[Mk.big == 1].spread.mean())
    for yv in ("gap", "miss"): b, se, *_ = reg(Mk, yv, ["spread"], CL); o[f"{yv}_on_spread"], o[f"{yv}_on_spread_se"] = b[1], se[1]
    b, se, *_ = reg(Mk, "spread", ["ls"], CL); o["spread_on_lsize"], o["spread_on_lsize_se"] = b[1], se[1]
    b, se, *_ = reg(Mk, "spread", ["big"], CL); o["spread_big_minus_small"], o["spread_big_minus_small_se"] = b[1], se[1]
    res.append(o)
R = pd.DataFrame(res); R.to_csv(OUT / "notional_v7_tables.csv", index=False); print(R.set_index("outcome").T.to_string())
S = P.groupby(["version", "chain", "currency"]).agg(markets=("mk", "nunique"), forecasts=("y", "size"), first=("maturity", "min"), last=("maturity", "max"), size_median_usd_m=("size_usd", lambda s: s.median() / 1e6), y=("y", lambda s: s.mean() * 100), r=("r", lambda s: s.mean() * 100), rb=("rb", lambda s: s.mean() * 100)).reset_index()
S.to_csv(OUT / "notional_v7_sample.csv", index=False); print(S.to_string(index=False))
print("all:", P.mk.nunique(), len(P), P.currency.nunique(), P.maturity.nunique(), P.maturity.min(), P.maturity.max(), "size p10/p50/p90 USD m", (P.groupby("mk").size_usd.median().quantile([.1, .5, .9]) / 1e6).round(2).tolist(), "days since trade median", P.days_since_trade.median())
print(P.groupby("h").size().to_dict())
