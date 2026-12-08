# Covertype Forest Cover Type Classification

A 7-class classification task using the UCI Covertype dataset: predict the tree species that dominates a plot of land from environmental conditions such as elevation, topography, and soil type.

## Validation

- Split the full dataset into train 80% / test 20% with stratification (fixed with seed=42)
- Run 5-fold CV on train with StratifiedKFold
- Predict test by averaging the predicted probabilities of the 5 fold models
- Primary metric: accuracy; secondary metric: macro F1

## Results

The code for each experiment is preserved as a tag and can be reproduced with `git checkout <tag>`.

| Model | CV accuracy | test accuracy | test macro F1 | Code |
|---|---|---|---|---|
| LightGBM baseline (Q1) | 0.8549 ± 0.0033 | 0.8601 | 0.8503 | [LGBM_Baseline](https://github.com/YShunT/Covertype/tree/LGBM_Baseline) |
| + Regularization | 0.8577 ± 0.0008 | 0.8597 | 0.8479 | [LGBM_Reg](https://github.com/YShunT/Covertype/tree/LGBM_Reg) |
| + Early stopping | 0.9673 ± 0.0002 | 0.9694 | 0.9457 | [LGBM_RegES](https://github.com/YShunT/Covertype/tree/LGBM_RegES) |
| + Feature engineering | 0.9706 ± 0.0003 | 0.9724 | 0.9501 | [LGBM_FE](https://github.com/YShunT/Covertype/tree/LGBM_FE) |
