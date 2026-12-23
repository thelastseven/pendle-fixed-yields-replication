"""List of the tokens and blockchains in the sample (Supplementary Table S44).
Reads output/tables/v3_panel.csv (403 forecasts, 62 markets); writes output/tables/sample_tokens.csv."""
from pathlib import Path
import pandas as pd
OUT = Path("output/tables")
CH = {1: "Ethereum", 42161: "Arbitrum", 8453: "Base", 56: "BNB Chain", 10: "Optimism"}
TY = {"stable": "Lending or savings", "staked": "Staking", "other": "Other"}
A = pd.read_csv(OUT / "v3_panel.csv")
A["chain"] = A.chain_id.map(CH); A["type"] = A.asset_class.map(TY).fillna("Admitted on documentation")
assert A.chain.notna().all() and A.type.notna().all()
A["mat"] = A.expiry_date.str[:7]
order = list(CH.values())
rows = []
for name, g in A.groupby("name"):
    rows.append(dict(token=name, issuer="; ".join(sorted(g.protocol.unique())), type="; ".join(sorted(g.type.unique())),
        blockchains=", ".join(c for c in order if c in set(g.chain)), markets=g.mk.nunique(), forecasts=len(g),
        forecasts_m90=int(g.m90.notna().sum()), first_maturity=g.mat.min(), last_maturity=g.mat.max()))
T = pd.DataFrame(rows).sort_values(["type", "token"], key=lambda s: s.str.lower()).reset_index(drop=True)
T.to_csv(OUT / "sample_tokens.csv", index=False)
print(T.to_string(index=False))
M = A.drop_duplicates("mk")
print("\ntokens", len(T), "markets", M.mk.nunique(), "forecasts", len(A), "with m90", int(A.m90.notna().sum()))
print("markets by chain", M.chain.value_counts().to_dict())
print("forecasts by chain", A.chain.value_counts().to_dict())
print("markets by type", M.type.value_counts().to_dict())
print("underlying assets", A.underlying_asset.nunique(), "maturity dates", A.expiry_date.nunique())
