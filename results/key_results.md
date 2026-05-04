# Key results

## GLEAM baseline

- SLO-only test macro-F1: 0.378
- Thickness-only test macro-F1: 0.453
- VF-only test macro-F1: 0.669
- SLO+VF test macro-F1: 0.711
- Thickness+VF test macro-F1: 0.707
- Full test macro-F1: 0.693

## Reduced workflow

- Conservative SLO+Thickness -> Full: macro-F1 0.693, average cost 7.354.
- Aggressive Thickness -> Thickness+VF -> Full: macro-F1 0.722, average cost 6.2.

## Harvard-GDP

- RNFLT -> glaucoma test AUROC: 0.887.
- RNFLT -> VF MD regression test MAE: 2.577, R2: 0.454.

## AIROGS

- AIROGS referable glaucoma test AUROC: 0.915.
- Full ResNet50 AIROGS transfer macro-F1 improvement: +0.068.
