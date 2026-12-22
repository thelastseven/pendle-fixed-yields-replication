"""Sample support for the expectations-hypothesis test. No test is estimated here.

    python3 -I projects/onchain-lab/analysis/02_pendle_feasibility.py

Reads data/raw/pendle/. Writes
  data/interim/pendle_markets.csv       one row per market
  data/interim/pendle_market_day.csv    one row per market-day
  output/tables/feasibility_*.csv
and prints the counts. The implied and realised yields are described separately;
the regression of one on the other waits for the analysis plan.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "pendle"
INTERIM = ROOT / "data" / "interim"
TABLES = ROOT / "output" / "tables"


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for f in sorted(RAW.glob("markets_*_*.json")):
        _, chain, state = f.stem.split("_")
        for m in json.loads(f.read_text())["markets"]:
            cats = m.get("categoryIds") or []
            rows.append({
                "chain_id": int(chain), "market": m["address"], "name": m["name"],
                "listed_state": state, "expiry": m["expiry"], "created": m["timestamp"],
                "underlying_asset": m["underlyingAsset"], "sy": m["sy"],
                "categories": "|".join(cats), "points": any(c.startswith("points") for c in cats),
            })
    mk = pd.DataFrame(rows).drop_duplicates(["chain_id", "market"])
    for c in ("expiry", "created"):
        mk[c] = pd.to_datetime(mk[c], utc=True)
    days = []
    for r in mk.itertuples():
        f = RAW / "history" / f"{r.chain_id}-{r.market}.json"
        if not f.exists():
            continue
        d = pd.DataFrame(json.loads(f.read_text()).get("results", []))
        if d.empty:
            continue
        d.insert(0, "market", r.market)
        d.insert(0, "chain_id", r.chain_id)
        days.append(d)
    md = pd.concat(days, ignore_index=True)
    md["timestamp"] = pd.to_datetime(md["timestamp"], utc=True)
    return mk, md


def main() -> None:
    INTERIM.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    mk, md = load()
    pulled = pd.Timestamp(max(json.loads(l)["pulled_utc"] for l in (RAW / "manifest.jsonl").open()))
    md = md.merge(mk[["chain_id", "market", "expiry"]], on=["chain_id", "market"])
    md["days_to_expiry"] = (md["expiry"] - md["timestamp"]).dt.total_seconds() / 86400
    pre = md[md["days_to_expiry"] > 0].copy()            # trading life only
    both = pre["impliedApy"].notna() & pre["underlyingApy"].notna()
    pre["both"] = both
    g = pre.groupby(["chain_id", "market"])
    stats = g.agg(
        first_day=("timestamp", "min"), last_day=("timestamp", "max"), n_days=("timestamp", "size"),
        n_both=("both", "sum"), tvl_median=("tvl", "median"),
        implied_median=("impliedApy", "median"), underlying_median=("underlyingApy", "median"),
        underlying_sd=("underlyingApy", "std"),
        implied_zero_share=("impliedApy", lambda s: float((s.fillna(0) == 0).mean())),
        underlying_zero_share=("underlyingApy", lambda s: float((s.fillna(0) == 0).mean())),
    ).reset_index()
    mk = mk.merge(stats, on=["chain_id", "market"], how="left")
    mk["has_history"] = mk["n_days"].notna()
    mk["matured"] = mk["expiry"] < pulled
    mk["life_days"] = (mk["expiry"] - mk["first_day"]).dt.total_seconds() / 86400
    mk["coverage"] = mk["n_both"] / mk["life_days"].clip(lower=1)
    mk.to_csv(INTERIM / "pendle_markets.csv", index=False)
    md.to_csv(INTERIM / "pendle_market_day.csv", index=False)

    print(f"pulled {pulled:%Y-%m-%d}; markets {len(mk)}; with history {int(mk.has_history.sum())}; "
          f"market-days {len(md)}")

    # sample funnel
    steps = [
        ("all markets", pd.Series(True, index=mk.index)),
        ("matured", mk.matured),
        ("has daily history", mk.has_history),
        ("life >= 60 days", mk.life_days >= 60),
        ("both yields on >= 90% of days", mk.coverage >= 0.9),
        ("underlying yield not zero on >= 90% of days", mk.underlying_zero_share <= 0.1),
        ("median pool TVL >= USD 100k", mk.tvl_median >= 1e5),
        ("median pool TVL >= USD 1m", mk.tvl_median >= 1e6),
    ]
    keep = pd.Series(True, index=mk.index)
    funnel = []
    for label, cond in steps:
        keep &= cond.fillna(False)
        funnel.append({
            "step": label, "markets": int(keep.sum()),
            "no_points": int((keep & ~mk.points).sum()), "points": int((keep & mk.points).sum()),
            "underlying_assets_no_points": int(mk.loc[keep & ~mk.points, "underlying_asset"].nunique()),
        })
        if label == "median pool TVL >= USD 100k":
            core = keep.copy()
    funnel = pd.DataFrame(funnel)
    funnel.to_csv(TABLES / "feasibility_funnel.csv", index=False)
    print("\nFunnel (cumulative)\n", funnel.to_string(index=False))

    c = mk[core].copy()
    c["expiry_year"] = c.expiry.dt.year
    by_year = c.pivot_table(index="expiry_year", columns="points", values="market", aggfunc="count", fill_value=0)
    by_year.to_csv(TABLES / "feasibility_by_expiry_year.csv")
    print("\nCore sample by expiry year (columns: points tag)\n", by_year.to_string())
    by_chain = c.pivot_table(index="chain_id", columns="points", values="market", aggfunc="count", fill_value=0)
    print("\nCore sample by chain\n", by_chain.to_string())

    np_ = c[~c.points]
    cats = np_.categories.str.split("|").explode().replace("", "<none>").value_counts()
    cats.to_csv(TABLES / "feasibility_categories_no_points.csv")
    print("\nCore, no points: category tags\n", cats.to_string())
    print("\nCore, no points: life in days\n", np_.life_days.describe().round(0).to_string())
    names = np_.name.value_counts()
    names.to_csv(TABLES / "feasibility_names_no_points.csv")
    print(f"\nCore, no points: {names.size} distinct asset names; top 40\n", names.head(40).to_string())

    # dispersion of each side, described separately (no regression)
    desc = c.groupby("points")[["implied_median", "underlying_median", "underlying_sd", "tvl_median"]].describe(
        percentiles=[.05, .25, .5, .75, .95]).T.round(4)
    desc.to_csv(TABLES / "feasibility_yield_dispersion.csv")
    print("\nCore: market-level medians, by points tag\n", desc.to_string())
    np_.sort_values("tvl_median", ascending=False).to_csv(TABLES / "feasibility_core_no_points.csv", index=False)


if __name__ == "__main__":
    main()
