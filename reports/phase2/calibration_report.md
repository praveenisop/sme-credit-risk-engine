# Calibration report (Phase 2, diagnostics only)

No recalibration is applied in Phase 2. Platt scaling and isotonic regression are Phase 4 and will be fitted on validation only.

Calibration-in-the-large: mean predicted vs observed rate. A positive gap means over-prediction.

Calibration intercept and slope come from the recalibration regression logit(y) ~ intercept + slope × logit(p). Perfect calibration is intercept 0, slope 1. Slope below 1 means predictions are too spread out.

| Window | Mean predicted | Observed rate | Intercept | Slope |
|---|---|---|---|---|
| development | 13.02% | 13.02% | -0.0007 | 0.9996 |
| validation | 12.15% | 5.78% | -0.9714 | 0.9420 |
| test | 10.91% | 3.55% | -1.3328 | 0.9639 |
| stress | 10.93% | 4.24% | -1.1428 | 0.9614 |

## Reliability tables (quantile bins of predicted probability)

Bins are equal-count quantiles, so each bin has about the same number of loans. Bin width is not constant and the plot is not a formal test. Binning affects ECE estimates; Phase 4 treats this in detail.

### development

| Mean predicted | Observed rate | Wilson 95% | Rows |
|---|---|---|---|
| 0.0023 | 0.0141 | [0.0134, 0.0150] | 85,851 |
| 0.0136 | 0.0314 | [0.0303, 0.0326] | 85,850 |
| 0.0449 | 0.0320 | [0.0308, 0.0332] | 85,851 |
| 0.0702 | 0.0440 | [0.0426, 0.0454] | 85,850 |
| 0.0925 | 0.0641 | [0.0624, 0.0657] | 85,851 |
| 0.1172 | 0.0840 | [0.0821, 0.0859] | 85,852 |
| 0.1449 | 0.1119 | [0.1098, 0.1140] | 85,848 |
| 0.1820 | 0.1818 | [0.1792, 0.1844] | 85,872 |
| 0.2436 | 0.3413 | [0.3382, 0.3445] | 85,829 |
| 0.3911 | 0.3979 | [0.3946, 0.4012] | 85,851 |

### validation

| Mean predicted | Observed rate | Wilson 95% | Rows |
|---|---|---|---|
| 0.0019 | 0.0076 | [0.0062, 0.0093] | 12,000 |
| 0.0190 | 0.0182 | [0.0159, 0.0207] | 12,000 |
| 0.0476 | 0.0161 | [0.0140, 0.0185] | 12,000 |
| 0.0706 | 0.0250 | [0.0224, 0.0279] | 12,001 |
| 0.0934 | 0.0334 | [0.0303, 0.0368] | 11,999 |
| 0.1160 | 0.0358 | [0.0327, 0.0393] | 12,000 |
| 0.1379 | 0.0374 | [0.0342, 0.0410] | 12,000 |
| 0.1642 | 0.0588 | [0.0548, 0.0632] | 12,000 |
| 0.2100 | 0.1322 | [0.1262, 0.1383] | 12,000 |
| 0.3544 | 0.2132 | [0.2059, 0.2206] | 12,000 |

### test

| Mean predicted | Observed rate | Wilson 95% | Rows |
|---|---|---|---|
| 0.0017 | 0.0025 | [0.0017, 0.0036] | 12,046 |
| 0.0144 | 0.0109 | [0.0092, 0.0129] | 12,047 |
| 0.0440 | 0.0132 | [0.0113, 0.0154] | 12,045 |
| 0.0638 | 0.0170 | [0.0149, 0.0195] | 12,048 |
| 0.0844 | 0.0291 | [0.0263, 0.0323] | 12,046 |
| 0.1075 | 0.0238 | [0.0213, 0.0267] | 12,045 |
| 0.1302 | 0.0233 | [0.0208, 0.0262] | 12,045 |
| 0.1546 | 0.0282 | [0.0254, 0.0313] | 12,137 |
| 0.1872 | 0.0533 | [0.0494, 0.0575] | 11,984 |
| 0.3038 | 0.1541 | [0.1478, 0.1607] | 12,017 |

### stress

| Mean predicted | Observed rate | Wilson 95% | Rows |
|---|---|---|---|
| 0.0018 | 0.0024 | [0.0016, 0.0035] | 10,440 |
| 0.0203 | 0.0108 | [0.0090, 0.0130] | 10,440 |
| 0.0470 | 0.0192 | [0.0168, 0.0220] | 10,454 |
| 0.0653 | 0.0336 | [0.0303, 0.0372] | 10,425 |
| 0.0865 | 0.0409 | [0.0372, 0.0448] | 10,475 |
| 0.1091 | 0.0297 | [0.0266, 0.0331] | 10,404 |
| 0.1311 | 0.0242 | [0.0214, 0.0273] | 10,446 |
| 0.1540 | 0.0328 | [0.0295, 0.0364] | 10,433 |
| 0.1851 | 0.0523 | [0.0482, 0.0568] | 10,527 |
| 0.2935 | 0.1795 | [0.1722, 0.1870] | 10,353 |

