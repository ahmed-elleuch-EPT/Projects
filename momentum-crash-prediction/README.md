# Interpretable prediction of momentum crashes

Can a black-box classifier anticipate crashes of the momentum factor, and can its signal be turned into readable "if… then" rules? Financial Machine Learning project, École Polytechnique de Tunisie (EPT), 2026. The full report (51 pages, in French) is [report_fr.pdf](report_fr.pdf).

## Question and data

- **Target:** a momentum crash, defined as a monthly momentum return below −10% (−8% as a robustness check).
- **Six predictors:** 12- and 24-month market returns, market and momentum volatility, recent momentum beta and cross-sectional dispersion.
- **Data:** United States 1928–2026 (Kenneth French data library) and 40 other markets (Jensen, Kelly and Pedersen global factor data).
- **No look-ahead:** chronological train, validation and test split, with the test period after 2013 left untouched until the end, plus an explicit check that no future information enters the features.

## Method

1. **Baselines:** a hidden Markov model with Student-t distributions, L1 logistic regression, linear discriminant analysis and a shallow decision tree.
2. **Black box:** gradient boosting, tuned on the validation period.
3. **Rules:** the Anchors algorithm extracts high-precision "if… then" rules from the gradient boosting model.
4. **Explanations:** TreeSHAP global and local attributions, compared with the rules.
5. **Trading test:** a momentum portfolio switched off when an alert fires, with 10 and 25 basis-point transaction costs, Ledoit–Wolf Sharpe ratio tests and Holm correction.
6. **Transfer:** US rules applied without retraining to the 40 other markets, against locally learned rules.

## Results

The results are mixed, and the report says so plainly.

- **Validation:** at the same 10% false-alarm rate, gradient boosting catches **5 of 6 crashes, against 2 of 6 for the HMM** (AUC 0.91 against 0.86).
- **Sealed US test (after 2013):** neither gradient boosting nor the rules raise an alert before the 3 test crashes, so no statistical conclusion is possible.
- **Mechanism:** the rules recover the known crash conditions (24-month bear market, negative momentum beta, high volatility), and they largely agree with TreeSHAP.
- **International transfer:** US rules reach an average precision of only 0.17 outside the US, and no market is above 0.8.
- **Portfolio:** the equal-weighted portfolio switched off by the rules reaches a net Sharpe ratio of 0.95, against 0.98 for the HMM (difference not significant) and 0.80 for always-on momentum.

![Cumulative momentum and crashes](figures/figure_01_momentum_cumule_krachs.png)
![SHAP importance against rules](figures/figure_07_shap_vs_regles.png)

## Run it

```bash
pip install numpy pandas scipy scikit-learn matplotlib openpyxl joblib shap
jupyter nbconvert --to notebook --execute momentum_crash_rules.ipynb
```

Run it from this folder: the notebook reads the data files next to it and writes `figures/`, `tables/` and `processed/`. Check section 1 of the notebook for the exact library versions.

## Files

| Path | Content |
| :-- | :-- |
| `momentum_crash_rules.ipynb` | Full executed pipeline, sections 1 to 8 |
| `report_fr.pdf` | Project report (French) |
| `figures/`, `tables/` | 13 figures and 31 tables produced by the notebook |
| `results/report_numbers.json` | Key numbers quoted in the report |
| `ff_*.csv`, `US_features_target.csv` | US factor and feature data (Kenneth French data library) |
| `jkp_features_target.xlsx` | International data (Jensen, Kelly and Pedersen) |
