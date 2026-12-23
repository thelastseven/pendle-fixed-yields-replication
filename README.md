# Replication package

**Do implied yields forecast realised yields? Evidence from decentralised finance**

Archived release v1.0.0: https://doi.org/10.5281/zenodo.25551582 (all versions: https://doi.org/10.5281/zenodo.25551581)

This package holds the raw records and the code of the letter and its supplementary material. The processed panels and the result tables are not included; the code rebuilds every table and the figure from the raw records without network access.

## How to run

Requirements: Python 3.11 and the four libraries in `requirements.txt` (numpy, pandas, scipy, matplotlib).

```
pip install -r requirements.txt
sh run_all.sh
```

The run takes about seven minutes on a laptop. It writes the intermediate panels to `data/interim` and `data/processed`, the result tables to `output/tables`, the figure to `output/figures`, and one log per script to `output/logs`. The scripts also print their results to the logs.

## Contents

| Folder | Content |
|---|---|
| `data/raw/pendle/` | Answers of the Pendle interface (`api-v2.pendle.finance`), stored as received: the market lists of every chain and the daily history of 870 markets. `manifest.jsonl` lists each of the 897 requests with its address, time, status and SHA-256 hash. |
| `data/raw/pendle_metadata/` | The interface's full market list with protocol names, reward tokens and points fields, used when the markets were classified. It was retrieved outside the scripts, so the request is not in the manifest. |
| `data/raw/chain/` | `exchangeRate()` of each wrapper contract at the first block of every day, read from archive nodes on Ethereum, Arbitrum, Base, BNB Chain and Optimism; the block numbers used; the reward tokens reported by the contracts. One line per call, with the contract, block, answer, endpoint and time. Calls that failed stay in the files. |
| `data/raw/notional/` | Answers of the Notional contracts on Ethereum and Arbitrum at the forecast dates (markets, rates, deposit and borrowing indices), block numbers, and token prices from DefiLlama. |
| `data/asset_classification.csv` | The classification of the 471 screened markets: sample, asset class, and the basis and source of each decision. This file was compiled by hand from the sources named in it and is an input of the code. |
| `data/promotion_check.csv` | The documentation check of the markets whose reward status was first unresolved, with the sources and the decision for each. Also compiled by hand. |
| `analysis/` | The scripts, numbered in the order in which they run. |
| `OUT_OF_SAMPLE_PLAN.md` | The plan, fixed on 23 December 2026, for testing the findings on markets that mature after the sample. |
| `LICENSE-CODE`, `LICENSE-DATA` | MIT licence for the code; CC BY 4.0 for the data. |

A run creates `data/interim` and `data/processed` (panels), `output/tables` (result tables in CSV), `output/figures` (Figure 1 of the letter is `Figure_1_v8`) and `letter` (formatted tables written by scripts 20, 22 and 26).

## Scripts

Scripts 01, 03, 08, 10, 31, 32 and 36 collected the raw records from public sources. They are included to document the collection and are not needed to reproduce the results. Run again, they request only records that are missing from `data/raw`.

| Script | Purpose |
|---|---|
| 01 | Downloads market lists and daily histories from the Pendle interface. |
| 02 | Builds the market and market-day tables from the raw answers. |
| 03, 10 | Checks of the exchange-rate data: the price-based index against contract readings, repeated readings from a second provider, and the measurement window. |
| 04, 09 | Build the forecast panels; the functions for the baseline tests. 09 uses the contract exchange rates. |
| 06, 07, 11–13 | Baseline tests by horizon, forecast comparisons over the whole sample, and the sample with and without the markets admitted by documentation. |
| 08 | Reads the daily contract exchange rates from archive nodes. |
| 14–17 | Recent volatility: the panel of 403 forecasts in 62 markets and the regressions of Supplementary Part B. |
| 19–21 | Trailing-yield benchmarks, forecast accuracy and the out-of-sample comparisons. `v3_panel.csv` is the forecast panel used by all later scripts. |
| 22–24 | Pool size and trading, the unrestricted regressions, the decomposition of the gap and the within-market comparison. |
| 25–27 | The market-level offset, simulated yields and expiry-date effects. |
| 28 | Returns outside the exchange rate, and the results without particular groups of tokens. |
| 29, 38 | Figure 1 of the letter; 38 draws it with the labels used in the letter. |
| 40 | Forecast-month effects in the within-market results (Supplementary Section S8). |
| 41 | List of tokens and blockchains in the sample (Supplementary Table S44). |
| 31, 32 | Notional: the list of markets, and the readings at the forecast dates. 32 also builds the Notional panel from the stored readings. |
| 33, 35–37 | Notional: the sample screen, the estimates under the three floating benchmarks and the tables of Supplementary Part C. |

In the code and its output the implied yield of the letter is called the fixed yield, the maturity date the expiry, and the market-specific premium the offset or level. Later scripts import functions from earlier ones, so the folder layout and the file names must be kept. Some scripts write tables that the letter and the supplement do not report.

## Reproducibility check

The package was run from `data/raw` alone on 22 December 2026 (Python 3.11.15 and the library versions in `requirements.txt`). Of the 103 result tables rebuilt, 98 were identical byte for byte to those used for the letter. Four (`state_dependence_model2`, `_model3`, `_model4` and `_terciles`) differed by rounding at the tenth decimal place or beyond. One (`state_dependence_panel_h60`) carried an added indicator column and was otherwise unchanged. The intermediate panels and Figure 1 were identical.

Scripts 03, 10 and 31 need network access and are not part of `run_all.sh`. They produce the checks of the exchange-rate data and the list of Notional markets (`index_validation`, `index_check_cross_provider`, `index_check_stepwise`, `index_check_window_length` and `feasibility_notional_markets`).

## Data sources and dates

All records are public and were collected on 21 and 22 December 2026: the Pendle interface; archive nodes operated by dRPC, Tenderly, Blast API and the Base and Optimism public endpoints; the Notional contracts read through the same nodes; block numbers and token prices from DefiLlama. The Pendle sample contains every market that matured by 17 December 2026.
