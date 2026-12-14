# Model comparison (Phase 2, validation)

Every candidate is fitted on DEVELOPMENT rows only and scored on VALIDATION rows. The
selection criterion is the lowest validation log loss. Test and stress outcomes were not
used to choose the model. Development ROC-AUC is shown for context only (training data).

`alpha` is the L2 regularisation strength in scikit-learn (alpha = 1/C; alpha = 0 is unpenalised).
`class_weight = balanced` reweights defaults to about half the training weight. It changes
the intercept, so it is expected to hurt probability calibration.

| Model | Val ROC-AUC | Val PR-AUC | Val Brier | Val log loss | Cal. intercept | Cal. slope | Val mean predicted | Val observed rate | Dev ROC-AUC (train) | Converged |
|---|---|---|---|---|---|---|---|---|---|---|
| **alpha=0,class_weight=none** (selected) | 0.6757 | 0.1045 | 0.08995 | 0.31222 | -2.0242 | 0.5300 | 20.15% | 5.78% | 0.8222 | yes |
| alpha=0,class_weight=balanced | 0.6450 | 0.0935 | 0.36621 | 0.99795 | -3.0547 | 0.4266 | 56.55% | 5.78% | 0.8219 | yes |
| alpha=1,class_weight=none | 0.6754 | 0.1044 | 0.09022 | 0.31285 | -2.0276 | 0.5286 | 20.20% | 5.78% | 0.8223 | yes |
| alpha=1,class_weight=balanced | 0.6450 | 0.0935 | 0.36681 | 0.99930 | -3.0571 | 0.4279 | 56.62% | 5.78% | 0.8219 | yes |
| alpha=10,class_weight=none | 0.6764 | 0.1045 | 0.09042 | 0.31340 | -2.0242 | 0.5352 | 20.30% | 5.78% | 0.8222 | yes |
| alpha=10,class_weight=balanced | 0.6429 | 0.0932 | 0.36715 | 0.99953 | -3.0546 | 0.4254 | 56.66% | 5.78% | 0.8218 | yes |
| alpha=100,class_weight=none | 0.6732 | 0.1033 | 0.09078 | 0.31488 | -2.0287 | 0.5377 | 20.48% | 5.78% | 0.8220 | yes |
| alpha=100,class_weight=balanced | 0.6421 | 0.0925 | 0.37261 | 1.01288 | -3.0716 | 0.4317 | 57.30% | 5.78% | 0.8218 | yes |

