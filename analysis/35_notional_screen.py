"""Screened Notional sample: Addendum 13 (letter/analysis_plan.md).

    python3 -I analysis/35_notional_screen.py

Reads output/tables/notional_panel.csv. Writes notional_panel_screened.csv (main sample) and
notional_panel_screened_with_arb.csv (same screen without the incentive exclusion), and
notional_screen_counts.csv. Then run 33 and 34 with --screened (or --screened-with-arb).

Incentive exclusion (sources in decisions.md, 2026-12-22): the ARB points programme of Notional on Arbitrum
paid lenders, at fixed or variable rates, of USDC, ETH, USDT, DAI, FRAX and wstETH from 24 June 2024 for
twelve weeks (to 16 September 2024). A forecast on Arbitrum in one of these currencies is excluded if the
period from its forecast date to maturity overlaps the programme.
"""
from pathlib import Path
import pandas as pd
OUT = Path(__file__).resolve().parents[1] / "output" / "tables"
STABLE = ["DAI", "USDC", "USDT", "FRAX", "GHO"]; ARB_CUR = ["USDC", "ETH", "USDT", "DAI", "FRAX", "wstETH"]; ARB_START, ARB_END = "2024-06-24", "2024-09-16"
N = pd.read_csv(OUT / "notional_panel.csv"); c = {}
N = N[(N.liquidity > 0) & (N.y > 0)].dropna(subset=["r", "m90"]).copy(); c["comparison sample of Addendum 11: forecasts"], c["markets"] = len(N), N.mk.nunique()
fill = N.size_usd.isna() & N.currency.isin(STABLE); c["forecasts with size set at USD 1 per unit (stablecoin, no price)"] = int(fill.sum()); N.loc[fill, "size_usd"] = N.fcash[fill]
c["forecasts left without a size (not a stablecoin)"] = int(N.size_usd.isna().sum())
med = N.groupby("mk").size_usd.transform("median"); keep = med >= 0.14e6
c["markets with median size >= USD 0.14m"], c["their forecasts"] = int(N[keep].mk.nunique()), int(keep.sum()); N = N[keep]
tr = N.days_since_trade <= 30; c["forecasts with a trade in the previous 30 days"], c["markets after trade rule"] = int(tr.sum()), int(N[tr].mk.nunique()); N = N[tr]
N.to_csv(OUT / "notional_panel_screened_with_arb.csv", index=False)
arb = (N.dep == "arb_v3") & N.currency.isin(ARB_CUR) & (N.obs_date <= ARB_END) & (N.maturity >= ARB_START)
c["forecasts excluded: ARB points programme for lenders"], c["markets touched by it"] = int(arb.sum()), int(N[arb].mk.nunique()); N = N[~arb]
c["main screened sample: forecasts"], c["main screened sample: markets"] = len(N), N.mk.nunique()
N.to_csv(OUT / "notional_panel_screened.csv", index=False); pd.Series(c).to_csv(OUT / "notional_screen_counts.csv", header=["n"]); print(pd.Series(c).to_string())
print(N.groupby(["dep", "currency"]).agg(forecasts=("y", "size"), markets=("mk", "nunique"), first=("maturity", "min"), last=("maturity", "max"), size_med=("size_usd", "median")).to_string())
