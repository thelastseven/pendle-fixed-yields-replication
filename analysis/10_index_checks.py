"""Checks on the on-chain index before it becomes primary (analysis plan, addendum 3).

    python3 -I analysis/10_index_checks.py

1. Cross-provider: re-request a random sample of stored values from a different free endpoint.
2. Stepwise rates: share of days on which each wrapper's rate does not change.
3. Window length: difference between API and on-chain annualised index growth, by window.
Writes output/tables/index_check_*.csv.
"""
from __future__ import annotations

import importlib.util
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "tables"


def load(name):
    s = importlib.util.spec_from_file_location(name, ROOT / "analysis" / f"{name}.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


ci, ec = load("08_chain_index"), load("09_estimate_chain")


def cross_provider(n: int = 40) -> pd.DataFrame:
    random.seed(20261221)
    rows = []
    for c in ci.LLAMA:
        recs = [json.loads(l) for l in (ci.RAW / "exchange_rate" / f"{c}.jsonl").open()]
        recs = random.sample([r for r in recs if r["result"]], n)
        for r in recs:
            others = [(u.split("//")[1], u) for u in ci.PUBLIC[c] if u.split("//")[1] != r["provider"]]
            if not others:
                rows.append({"chain_id": c, "status": "no second endpoint"})
                continue
            res, label, err = ci.call(others, r["sy"], r["block"])
            rows.append({"chain_id": c, "sy": r["sy"], "block": r["block"], "first": r["provider"], "second": label,
                         "status": "no answer" if res is None else ("identical" if int(res, 16) == int(r["result"], 16) else "different")})
            time.sleep(0.25)
    return pd.DataFrame(rows)


def main() -> None:
    pd.set_option("display.width", 220)
    x = cross_provider()
    x.to_csv(OUT / "index_check_cross_provider.csv", index=False)
    print("Cross-provider check\n", x.groupby(["chain_id", "status"]).size().unstack(fill_value=0).to_string())

    md = ec.market_days()
    cls = pd.read_csv(ROOT / "data" / "asset_classification.csv")[["chain_id", "market", "name", "sample"]]
    md = md.merge(cls, on=["chain_id", "market"])
    md = md[md["sample"] == "main"].dropna(subset=["I_chain"])
    sy = md.drop_duplicates(["chain_id", "sy_addr", "ts"]).sort_values(["chain_id", "sy_addr", "ts"])
    sy["chg"] = sy.groupby(["chain_id", "sy_addr"]).I_chain.diff()
    st = sy.dropna(subset=["chg"]).groupby(["chain_id", "sy_addr"]).agg(
        name=("name", "first"), days=("chg", "size"), share_unchanged=("chg", lambda v: (v == 0).mean()),
        share_down=("chg", lambda v: (v < 0).mean())).reset_index()
    sy["run"] = sy.groupby(["chain_id", "sy_addr"]).chg.transform(lambda v: v.ne(0).cumsum())
    longest = sy[sy.chg == 0].groupby(["chain_id", "sy_addr", "run"]).size().groupby(["chain_id", "sy_addr"]).max().rename("longest_flat_days")
    st = st.merge(longest, on=["chain_id", "sy_addr"], how="left").fillna({"longest_flat_days": 0})
    st.to_csv(OUT / "index_check_stepwise.csv", index=False)
    print("\nWrappers whose rate is unchanged on more than 5% of days, or flat for 3+ days in a row\n",
          st[(st.share_unchanged > .05) | (st.longest_flat_days >= 3)].sort_values("share_unchanged", ascending=False).to_string(index=False))
    print(f"\n{len(st)} wrappers; median share of unchanged days {st.share_unchanged.median():.3f}")

    md = md[md.I_api > 0].sort_values(["chain_id", "market", "ts"])
    g = md.groupby(["chain_id", "market"])
    rows = []
    for w in (1, 7, 14, 30, 60, 90):
        d = ((np.log(md.I_api) - np.log(md.I_chain)) - g.apply(lambda v: (np.log(v.I_api) - np.log(v.I_chain)).shift(w), include_groups=False)
             .reset_index(level=[0, 1], drop=True)) * 365 / w * 1e4
        d = d.dropna()
        rows.append({"window_days": w, "n": len(d), "median_abs_bp": d.abs().median(), "p90_abs_bp": d.abs().quantile(.9),
                     "p99_abs_bp": d.abs().quantile(.99), "sd_bp": d.std(), "mean_bp": d.mean()})
    wl = pd.DataFrame(rows)
    wl["p90_times_window"] = wl.p90_abs_bp * wl.window_days
    wl.to_csv(OUT / "index_check_window_length.csv", index=False)
    print("\nAPI minus on-chain annualised growth by window\n", wl.round(2).to_string(index=False))
    e = np.log(md.I_api) - np.log(md.I_chain)
    e = e - e.groupby([md.chain_id, md.market]).transform("median")
    ac = pd.concat([e, e.groupby([md.chain_id, md.market]).shift(1), e.groupby([md.chain_id, md.market]).shift(7)], axis=1).dropna()
    print(f"\nLog level gap (API minus chain, market median removed): sd {e.std() * 1e4:.2f} bp, median abs {e.abs().median() * 1e4:.2f} bp; "
          f"autocorrelation 1 day {ac.corr().iloc[0, 1]:.2f}, 7 days {ac.corr().iloc[0, 2]:.2f}")


if __name__ == "__main__":
    main()
