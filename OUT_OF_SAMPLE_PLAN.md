# Out-of-sample test: plan fixed on 23 December 2026

This plan fixes, before the outcomes exist, how the findings of the letter "Do implied yields forecast realised yields? Evidence from decentralised finance" will be tested on Pendle markets that mature after its sample. The commit date of this file in the repository is the record that the plan precedes the outcomes.

## Population

The 85 Pendle markets that were listed in the data collected on 21 December 2026 and had not matured by that date (4 mature in the rest of December 2026, 53 in the first quarter of 2027, 18 in the second, 10 later). The test uses the markets among them that mature by 30 June 2027. Markets listed after 21 December 2026 are not used. None of these markets is in the sample of the letter.

## Sample rules

The rules of the letter apply unchanged, and none of them uses the realised yield.

1. Screens: a life of at least 67 days, daily data on at least 90% of days, a non-zero underlying yield on at least 90% of days, and a median pool size of at least USD 100,000.
2. Exclusions: a points tag or points record; a reward yield reported by the Pendle interface on more than 5% of days; a token that is not a staking, lending or savings claim; a documented incentive programme for holders of the token. The classification of each market, with its sources, is recorded before any realised yield is computed.
3. Forecast dates: 30, 45, 60, 75, 90, 105 and 120 days before maturity.

## Measurement

As in the letter. The implied yield *y* comes from principal- and yield-token prices (equation 1). The realised yield *r* and the trailing 90-day yield *m* come from the exchange rate of the wrapper contract, read from archive nodes at the first block of each day (equations 2 and 3). Yields are annual and continuously compounded. Standard errors are clustered by underlying asset and by maturity date.

## Tests and predictions

1. **Accuracy.** The mean difference in absolute error between *m* and *y* on the forecasts with a trailing yield. Prediction: the implied yield is the less accurate forecast (in the letter, by 53 basis points).
2. **Bias-corrected accuracy.** The same after subtracting from *y* the mean forecast error *y* − *r* of all markets that matured before the forecast date, including the 62 markets of the letter. Prediction: the implied yield remains less accurate.
3. **Net of market effects.** The same after subtracting each market's mean error from its errors. The estimate and its 95% interval are reported and set beside the interval of the letter (−15 to 26 basis points). Prediction: no significant disadvantage of the implied yield.
4. **The spread.** Across market means, the regression of *m* − *r* on *y* − *m* (equation 5). Prediction: a slope closer to 0 than to −1.
5. **Pool size.** The mean spread *y* − *m* in markets with a median pool below USD 1 million and in larger ones, and the slope of the market's mean spread on the logarithm of its median pool size. Prediction: a larger spread in smaller pools and a negative slope.

## Reporting

All five results are reported whichever way they come out, with the number of markets and forecasts that pass each rule. If fewer than 20 markets pass, the results are reported as descriptive. Any departure from this plan is stated with its reason. No other test on these markets is presented as part of the out-of-sample test.
