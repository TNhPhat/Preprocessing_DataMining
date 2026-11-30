# Comparative discussion

## Bike rentals

- **Gap filling.** Linear interpolation had the lowest MAE (663.67 rentals) and RMSE (944.99 rentals) on one shared mask of 29 out of 584 training days. Use it for retrospective repair when observations are available on both sides of a gap. Forward fill remains an option for a real-time gap with only past values.
- **Stationarity.** ADF and Phillips–Perron gave different decisions on the raw level, while KPSS rejected level stationarity. After first differencing, both unit-root tests rejected and KPSS was consistent with level stationarity. Use first differences for analyses that require stationarity and retain rental counts as the forecast target.
- **Weekly decomposition.** The additive fit had the smallest in-sample residual variance ratio (16.48%). The corresponding ratios were 16.63% for the multiplicative fit and 18.15% for robust STL. Keep the STL components for descriptive anomaly analysis. Evaluate forecast features separately using only information available at each prediction cutoff.

The reconstruction scores come from one randomly masked training sample and the variance ratios measure in-sample fit. Next-day forecast quality will be assessed on the separate chronological holdout using MAE and RMSE.

## IMDb reviews

For movie reviews, the comparison evaluates how cleaning changes vocabulary coverage and whether different representations retain information about sentiment. Classifier comparisons will use consistent splits and metrics.
