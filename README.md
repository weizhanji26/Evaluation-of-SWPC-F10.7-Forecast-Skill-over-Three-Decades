# Evaluation of SWPC F10.7 Forecast Skill over Three Decades

Analysis code for evaluating three decades (1996–2025) of operational F10.7 solar radio flux forecasts issued by NOAA's Space Weather Prediction Center (SWPC).

## Overview

The scripts assess F10.7 forecast skill across:

- **Three decades** — D1 (1996–2005), D2 (2006–2015), D3 (2016–2025)
- **Three activity levels** — low (<70 sfu), medium (70–120 sfu), high (>120 sfu)
- **Three lead times** — 1, 2, and 3 days ahead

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

