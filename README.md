# Evaluation of SWPC F10.7 Forecast Skill over Three Decades

Analysis code for evaluating three decades (1996–2025) of operational F10.7 solar radio flux forecasts issued by NOAA's Space Weather Prediction Center (SWPC).

## Overview

The scripts assess F10.7 forecast skill across:

- **Three decades** — D1 (1996–2005), D2 (2006–2015), D3 (2016–2025)
- **Three activity levels** — low (<70 sfu), medium (70–120 sfu), high (>120 sfu)
- **Three lead times** — 1, 2, and 3 days ahead

## Workflow

1. Run solarflux_extract_all_years.py to extract the observed values and 3-day forecasts for all years, and save them to solarflux_XXXX_XXXX.csv.
At the same time, generate a missing_dates.txt file that records which dates are completely missing.


2. Run fill_missing_dates.py to fill in the missing data in solarflux_XXXX_XXXX.csv and output the solarflux_XXXX_XXXX_filled.csv file. At the same time, generate a missing_dates_filled.txt file that records which data are missing.

3. Run process_solarflux_csv.py to split the solarflux_XXXX_XXXX_filled.csv file and output four files, corresponding to the daily observed values and the 1-day-, 2-day-, and 3-day-ahead forecast values.

## Metrics

- Point-forecast accuracy: MAPE, MAE, RMSE
- "Steady" forecast misclassification: share of cases where the forecast stays unchanged but F10.7 changes by more than 5 sfu
- Class-specific bias: over- and under-prediction of the increasing, decreasing, and steady categories

## Key results

- Error grows with both activity level and lead time.
- "Steady" misclassification rises in each successive decade, most severely at high activity.
- Class-specific biases reverse sign with activity level, motivating regime-aware calibration.

## Requirements

Python 3, numpy, pandas, matplotlib

## Citation

If you use this code, please cite: [paper DOI]

## License

MIT
