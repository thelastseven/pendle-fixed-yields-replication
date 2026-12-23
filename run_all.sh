#!/bin/sh
# Rebuilds every table and the figure from the raw records in data/raw. No network access is needed.
# Run from the package folder:  sh run_all.sh
set -e
PY="${PYTHON:-python3}"
mkdir -p data/interim data/processed output/tables output/figures output/logs letter
run() { echo ">> $*"; n=$(echo "$*" | tr ' /' '__'); $PY -I "$@" > "output/logs/$n.log" 2>&1; }
run analysis/02_pendle_feasibility.py
run analysis/04_estimate.py
run analysis/06_forecast_comparison.py
run analysis/07_brief_checks.py
run analysis/09_estimate_chain.py
run analysis/06_forecast_comparison.py chain
run analysis/11_letter_tables.py
run analysis/12_promotion_robustness.py
run analysis/13_premium_table.py
run analysis/14_state_dependence_checks.py
run analysis/14_state_dependence_checks.py all
run analysis/15_v2_tables.py
run analysis/16_v2_robustness_extra.py
run analysis/17_v2_panel.py
run analysis/19_v3_mean_reversion.py
run analysis/20_v3_tables.py
run analysis/21_v3_gap_adjusted.py
run analysis/22_v4_tables.py
run analysis/23_v4_liquidity.py
run analysis/24_v4_unrestricted_gap.py
run analysis/25_v5_offset.py
run analysis/26_v5_tables.py
run analysis/27_v5_simulation_dates.py
run analysis/28_v6_unrecorded_vaults.py --no-rpc
run analysis/29_v6_figure.py
run analysis/38_v8_figure.py
run analysis/40_forecast_month_effects.py
run analysis/41_sample_tokens.py
run analysis/32_notional_collect.py
run analysis/35_notional_screen.py
run analysis/33_notional_estimates.py
run analysis/33_notional_estimates.py --screened
run analysis/33_notional_estimates.py --screened-with-arb
run analysis/36_notional_borrow.py
run analysis/37_notional_tables.py
echo "done"
