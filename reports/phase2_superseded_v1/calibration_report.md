# Calibration report (Phase 2, diagnostics only)

No recalibration is applied in Phase 2. Platt scaling and isotonic regression are Phase 4 and will be fitted on validation only.

Calibration-in-the-large: mean predicted vs observed rate. A positive gap means over-prediction.

Calibration intercept and slope come from the recalibration regression logit(y) ~ intercept + slope × logit(p). Perfect calibration is intercept 0, slope 1. Slope below 1 means predictions are too spread out.

| Window | Mean predicted | Observed rate | Intercept | Slope |
|---|---|---|---|---|
| development | 13.02% | 13.02% | 0.0037 | 1.0024 |
| validation | 20.15% | 5.78% | -2.0242 | 0.5300 |
| test | 21.77% | 3.55% | -2.5504 | 0.5847 |
| stress | 21.49% | 4.24% | -2.3899 | 0.5447 |

## Reliability tables (quantile bins of predicted probability)

Bins are equal-count quantiles, so each bin has about the same number of loans. Bin width is not constant and the plot is not a formal test. Binning affects ECE estimates; Phase 4 treats this in detail.

### development

| Mean predicted | Observed rate | Wilson 95% | Rows |
|---|---|---|---|
| 0.0019 | 0.0084 | [0.0078, 0.0090] | 85,851 |
| 0.0117 | 0.0283 | [0.0272, 0.0294] | 85,850 |
| 0.0371 | 0.0255 | [0.0245, 0.0266] | 85,851 |
| 0.0577 | 0.0302 | [0.0290, 0.0313] | 85,850 |
| 0.0768 | 0.0459 | [0.0445, 0.0473] | 85,852 |
| 0.1003 | 0.0716 | [0.0699, 0.0734] | 85,906 |
| 0.1303 | 0.1087 | [0.1066, 0.1108] | 85,793 |
| 0.1750 | 0.2076 | [0.2049, 0.2104] | 85,855 |
| 0.2558 | 0.3361 | [0.3330, 0.3393] | 85,847 |
| 0.4556 | 0.4402 | [0.4369, 0.4435] | 85,850 |

### validation

| Mean predicted | Observed rate | Wilson 95% | Rows |
|---|---|---|---|
| 0.0058 | 0.0084 | [0.0069, 0.0102] | 12,000 |
| 0.0358 | 0.0203 | [0.0180, 0.0230] | 12,000 |
| 0.0806 | 0.0277 | [0.0249, 0.0308] | 12,000 |
| 0.1149 | 0.0394 | [0.0361, 0.0430] | 12,000 |
| 0.1482 | 0.0468 | [0.0432, 0.0508] | 12,000 |
| 0.1869 | 0.0712 | [0.0668, 0.0760] | 12,000 |
| 0.2355 | 0.0739 | [0.0694, 0.0787] | 12,000 |
| 0.2938 | 0.0773 | [0.0727, 0.0822] | 12,000 |
| 0.3734 | 0.0858 | [0.0809, 0.0909] | 12,000 |
| 0.5404 | 0.1268 | [0.1209, 0.1328] | 12,000 |

### test

| Mean predicted | Observed rate | Wilson 95% | Rows |
|---|---|---|---|
| 0.0062 | 0.0042 | [0.0032, 0.0056] | 12,046 |
| 0.0322 | 0.0110 | [0.0093, 0.0131] | 12,046 |
| 0.0879 | 0.0195 | [0.0172, 0.0221] | 12,046 |
| 0.1287 | 0.0221 | [0.0196, 0.0249] | 12,046 |
| 0.1649 | 0.0248 | [0.0222, 0.0278] | 12,046 |
| 0.2072 | 0.0398 | [0.0364, 0.0434] | 12,046 |
| 0.2609 | 0.0469 | [0.0433, 0.0508] | 12,046 |
| 0.3220 | 0.0462 | [0.0426, 0.0501] | 12,046 |
| 0.4013 | 0.0510 | [0.0472, 0.0550] | 12,046 |
| 0.5653 | 0.0896 | [0.0846, 0.0948] | 12,046 |

### stress

| Mean predicted | Observed rate | Wilson 95% | Rows |
|---|---|---|---|
| 0.0064 | 0.0029 | [0.0020, 0.0041] | 10,440 |
| 0.0413 | 0.0174 | [0.0151, 0.0201] | 10,440 |
| 0.0944 | 0.0236 | [0.0208, 0.0266] | 10,443 |
| 0.1290 | 0.0305 | [0.0273, 0.0339] | 10,436 |
| 0.1633 | 0.0340 | [0.0307, 0.0376] | 10,442 |
| 0.2002 | 0.0540 | [0.0499, 0.0585] | 10,437 |
| 0.2540 | 0.0592 | [0.0548, 0.0639] | 10,440 |
| 0.3152 | 0.0561 | [0.0519, 0.0607] | 10,439 |
| 0.3936 | 0.0524 | [0.0483, 0.0568] | 10,440 |
| 0.5518 | 0.0943 | [0.0888, 0.1000] | 10,440 |

