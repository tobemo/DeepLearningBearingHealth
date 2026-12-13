# Proximity-to-Failure Forecasting on the IMS Bearing Dataset

A deep-forest model that forecasts bearing proximity to failure as a probability distribution.
It bases this on features derived from the vibration of a bearing and outputs a value in the range ]0, 1[, no failure - immediate failure.

![Predicted distributions over time](assets/ridges.gif)

*Predicted failure score over the life of a bearing. Each curve is the model's prediction at one moment*
- At first the bearings are healthy and the corresponding vibration measurements are uninformative: the model is uncertain, indicated by a wider prediction, but predicts closer to 0: no failure.
- Near failure the forecast becomes more confident (more narrow), and shifts toward 1 ("failing now").

## Overview

This project forecasts **proximity to failure** from vibration data as a full probability distribution rather than a single point estimate. The model pairs:

- a **NODE-style differentiable deep forest** (ODST) over tabular vibration features, with
- a **SHASH** (sinh-arcsinh) head that predicts four distribution parameters: location, scale, skew, and tail weight.

The fitted distribution can be reduced to a point estimate (center point) or queried for quantiles, such as "75% likely to fail within 10 days".

![Early vs late distribution](assets/comparison.png)

*For this distribution fitted using a horizon of 10 days we can say:*
- healthy forecast is closer to 0
- faulty forecast is near 1
- healthy forecast is wider, meaning more uncertain
- faulty forecast is narrower, meaning more certain
- healthy bearing has a 75% chance failure is at least 6 days away (0.4 of 10 days)
- faulty bearing has a 25% chance it will not yet reach failure within 1 day (1-0.9=0.1 of 10 days)

## Dataset

The IMS bearing run-to-failure dataset (University of Cincinnati / NASA Prognostics Center of Excellence) contains vibration measurements from a test rig that runs continuously until bearing failure.

- Four bearings per test set, under a constant radial load.
- A 1-second vibration snapshot every 10 minutes.
- Each snapshot is sampled at 20 kHz, giving 20,480 samples per channel.

![faulty bearing](assets/faulty_bearing.png)

Only bearings that actually ran to failure are used:

| Test set | Failed bearings |
|----------|-----------------|
| `1st_test` | 2, 3 |
| `2nd_test` | 0 |
| `4th_test` | 2 |

### Features
Each snapshot is summarized into 15 time- and frequency-domain features: mean, standard deviation, RMS, peak, peak-to-peak, crest factor, impulse factor, clearance factor, shape factor, skewness, kurtosis, spectral centroid, spectral spread, spectral RMS, and spectral entropy.


### Target

Instead of predicting raw time-to-failure (e.g. number of hours remaining from each sample, or each point in time) time-to-failure is clipped and scaled in [0, 1].  Early in life, vibration features change very little while the true remaining life can still be weeks away, so many near-identical samples would get very different targets while having similar features.
To prevent this confusion a configurable horizon parameter is used which dictates that any sample this far away from failure is reduced to just 'healthy', i.e. 0.

For a selected horizon `H` (10 days by default), the target is

```text
y = 1 - min(TTF, H) / H
```

where `TTF` is the time to failure. `y = 1` at failure, and `y = 0` away from failure.

![ttf](assets/ttf.png)

### Quirks
Healthy recordings are mostly noise. Long before failure the vibration signal carries little information about when the bearing will eventually fail, so two healthy samples can have almost identical features but very different true times to failure. The model cannot resolve that from the inputs, which is why healthy predictions are wide and sit near, but not at, zero.

---
## Method

### Model: NODE / ODST

`src/models/components/node/` implements NODE's Oblivious Differentiable Sparsemax Trees.
Which is basically a deep learning equivalent of a random forest, developed by the team behind catboost.

### Output: SHASH
The model outputs a SHASH distribution.
A SHASH distribution consists of four values per sample:

- `loc` — location, or center (can be used as a point estimate),
- `scale` — spread,
- `skew` — asymmetry,
- `tail` — tail weight.

### Healthy/faulty imbalance
There are many more healthy samples than near-failure samples. To solve this imbalance near-failure samples are over-sampled, i.e. they are repeated in the dataset.

---
## Results

![Prediction heatmap](assets/heatmap.png)

*Held-out predictions over time. Two clear breaks are visible.*

- 2 breakpoints can be identified, in 2004-04-15 and in 2004-04-17.
  - It is not a clear drift upwards, which would indicate a slow deterioration, the bearings progressively getting worn away.
  - Instead it seems to be more like a two stage failure.
- The predicted distribution typically narrows as failure approaches.
- Near failure, the model concentrates probability mass at high `y`, producing confident failure warnings.
- The model almost never predicts exactly 0. This was not further explored.

## References

- Popov, S., Morozov, S., & Babenko, A. (2020). *Neural Oblivious Decision Ensembles for Deep Learning on Tabular Data.* ICLR. [arXiv:1909.06312](https://arxiv.org/abs/1909.06312) · [code](https://github.com/Qwicen/node)
- Jones, M. C., & Pewsey, A. (2009). Sinh-arcsinh distributions. *Biometrika*, 96(4), 761–780. https://doi.org/10.1093/biomet/asp053
- Qiu, H., Lee, J., Lin, J., & Yu, G. (2006). Wavelet filter-based weak signature detection method and its application on rolling element bearing prognostics. *Journal of Sound and Vibration*, 289(4–5), 1066–1090.
- IMS bearing dataset, University of Cincinnati / NASA Prognostics Center of Excellence.
