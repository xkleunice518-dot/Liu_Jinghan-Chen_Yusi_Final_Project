# Final Tables for Report

## Table 1. Modality ablation on GLEAM

| Model         |   Test Accuracy |   Test Balanced Acc |   Test Macro-F1 |   Test Macro-AUROC |
|:--------------|----------------:|--------------------:|----------------:|-------------------:|
| SLO           |           0.504 |               0.385 |           0.378 |              0.664 |
| Thickness     |           0.579 |               0.469 |           0.453 |              0.752 |
| VF            |           0.725 |               0.646 |           0.669 |              0.882 |
| SLO+Thickness |           0.567 |               0.421 |           0.429 |              0.769 |
| SLO+VF        |           0.754 |               0.694 |           0.711 |              0.904 |
| Thickness+VF  |           0.758 |               0.688 |           0.707 |              0.910 |
| Full          |           0.688 |               0.710 |           0.693 |              0.888 |


## Table 2. Multiseed robustness

| Model        |   Seeds | Test Macro-F1   | Test Balanced Acc   | Test AUROC    |
|:-------------|--------:|:----------------|:--------------------|:--------------|
| Full         |       3 | 0.701 ± 0.019   | 0.707 ± 0.020       | 0.903 ± 0.013 |
| SLO+VF       |       3 | 0.692 ± 0.025   | 0.683 ± 0.013       | 0.893 ± 0.014 |
| Thickness+VF |       3 | 0.692 ± 0.046   | 0.692 ± 0.023       | 0.911 ± 0.006 |
| VF           |       3 | 0.684 ± 0.024   | 0.679 ± 0.032       | 0.888 ± 0.009 |


## Table 3. Paired bootstrap comparisons

| Comparison           | Metric            |   Observed Diff | 95% CI          |   Approx. p |
|:---------------------|:------------------|----------------:|:----------------|------------:|
| SLO+VF - VF          | macro_f1          |           0.042 | [-0.009, 0.094] |       0.106 |
| SLO+VF - VF          | balanced_accuracy |           0.048 | [-0.004, 0.100] |       0.072 |
| Thickness+VF - VF    | macro_f1          |           0.038 | [-0.021, 0.095] |       0.204 |
| Thickness+VF - VF    | balanced_accuracy |           0.042 | [-0.017, 0.100] |       0.163 |
| Full - SLO+VF        | macro_f1          |          -0.017 | [-0.087, 0.047] |       0.597 |
| Full - SLO+VF        | balanced_accuracy |           0.017 | [-0.058, 0.084] |       0.671 |
| Full - Thickness+VF  | macro_f1          |          -0.013 | [-0.084, 0.060] |       0.739 |
| Full - Thickness+VF  | balanced_accuracy |           0.023 | [-0.053, 0.098] |       0.512 |
| Full - SLO+Thickness | macro_f1          |           0.264 | [0.184, 0.345]  |       0.000 |
| Full - SLO+Thickness | balanced_accuracy |           0.290 | [0.208, 0.370]  |       0.000 |


## Table 4. Selected reduced-workflow policies, tolerance = 0.02

| Policy                           | Pathway                           | Thresholds   |   Test Macro-F1 |   Test Balanced Acc |   Test Accuracy |   Avg Cost |   Cost Saving vs Full |   Macro-F1 Drop vs Full |   Full Workflow Rate |
|:---------------------------------|:----------------------------------|:-------------|----------------:|--------------------:|----------------:|-----------:|----------------------:|------------------------:|---------------------:|
| SLO_to_SLOThickness_to_Full      | SLO -> SLO+Thickness -> Full      | 0.9,0.95     |           0.656 |               0.658 |           0.683 |      6.942 |                 0.229 |                   0.038 |                0.633 |
| SLO_to_SLOVF_to_Full             | SLO -> SLO+VF -> Full             | 0.775,0.45   |           0.650 |               0.642 |           0.717 |      4.912 |                 0.454 |                   0.043 |                0.013 |
| Thickness_to_ThicknessVF_to_Full | Thickness -> Thickness+VF -> Full | 0.875,0.575  |           0.722 |               0.710 |           0.762 |      6.200 |                 0.311 |                  -0.029 |                0.179 |
| VF_to_SLOVF_to_Full              | VF -> SLO+VF -> Full              | 0.25,0.25    |           0.669 |               0.646 |           0.725 |      5.000 |                 0.444 |                   0.024 |                0.000 |
| VF_to_ThicknessVF_to_Full        | VF -> Thickness+VF -> Full        | 0.25,0.25    |           0.669 |               0.646 |           0.725 |      5.000 |                 0.444 |                   0.024 |                0.000 |
| SLOThickness_to_Full             | SLO+Thickness -> Full             | 0.95         |           0.693 |               0.692 |           0.708 |      7.354 |                 0.183 |                   0.001 |                0.671 |
| VF_to_Full                       | VF -> Full                        | 0.25         |           0.669 |               0.646 |           0.725 |      5.000 |                 0.444 |                   0.024 |                0.000 |

