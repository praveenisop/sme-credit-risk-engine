# Model comparison (Phase 2, validation)

Every candidate is fitted on DEVELOPMENT rows only and scored on VALIDATION rows. The
selection criterion is the lowest validation log loss. Test and stress outcomes were not
used to choose the model. Development ROC-AUC is shown for context only (training data).

`alpha` is the L2 regularisation strength in scikit-learn (alpha = 1/C; alpha = 0 is unpenalised).
`class_weight = balanced` reweights defaults to about half the training weight. It changes
the intercept, so it is expected to hurt probability calibration.

| Model | Val ROC-AUC | Val PR-AUC | Val Brier | Val log loss | Cal. intercept | Cal. slope | Val mean predicted | Val observed rate | Dev ROC-AUC (train) | Converged |
|---|---|---|---|---|---|---|---|---|---|---|
| **alpha=0,class_weight=none** (selected) | 0.7699 | 0.1667 | 0.05744 | 0.22273 | -0.9714 | 0.9420 | 12.15% | 5.78% | 0.7942 | yes |
| alpha=0,class_weight=balanced | 0.7755 | 0.1662 | 0.20558 | 0.58661 | -2.7714 | 0.9786 | 41.06% | 5.78% | 0.7949 | yes |
| alpha=1,class_weight=none | 0.7741 | 0.1680 | 0.05791 | 0.22402 | -0.9911 | 0.9469 | 12.41% | 5.78% | 0.7941 | yes |
| alpha=1,class_weight=balanced | 0.7750 | 0.1663 | 0.20513 | 0.58552 | -2.7682 | 0.9817 | 41.02% | 5.78% | 0.7950 | yes |
| alpha=10,class_weight=none | 0.7736 | 0.1676 | 0.05781 | 0.22382 | -0.9816 | 0.9504 | 12.38% | 5.78% | 0.7942 | yes |
| alpha=10,class_weight=balanced | 0.7747 | 0.1663 | 0.20519 | 0.58568 | -2.7690 | 0.9857 | 41.05% | 5.78% | 0.7948 | yes |
| alpha=100,class_weight=none | 0.7691 | 0.1664 | 0.05741 | 0.22323 | -0.9320 | 0.9713 | 12.24% | 5.78% | 0.7936 | yes |
| alpha=100,class_weight=balanced | 0.7735 | 0.1665 | 0.20603 | 0.58737 | -2.7748 | 1.0123 | 41.27% | 5.78% | 0.7949 | yes |

