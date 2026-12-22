# Portfolio management on the Tunis Stock Exchange (BVMT)

Management of a simulated 1,000,000 TND equity fund on the Tunisian market, from 2 January 2025 to 17 June 2026, comparing Markowitz optimisation, risk parity and machine-learning allocation against the TUNINDEX. Portfolio Management project, École Polytechnique de Tunisie (EPT), 2026. The report and slides are in French.

## Method

- **No look-ahead:** 2024 is the estimation and training period. From January 2025, the fund is rebalanced at each month end using only information available at that close.
- **Universe:** 8 sector indices (banks, insurance, financial services, food and beverages, household products, distribution, construction materials, basic materials). The data contains index histories, not individual stocks, so each sector index is treated as an investable basket. A 20% pocket is held in bond funds.
- **Strategies compared:** market, equal weight, maximum Sharpe (static and dynamic), dynamic minimum variance, equal risk contribution, random-forest allocation (with and without transaction-cost control), and an adaptive rule that switches between strategies.
- **Machine learning:** logistic regression, random forest and gradient boosting, selected by cross-validation on 2024 and then evaluated out of sample (AUC, rank information coefficient).
- **Evaluation:** Sharpe, Sortino, Calmar, Jensen alpha and its t-statistic, beta, tracking error, VaR and CVaR, drawdowns, sub-period analysis and sensitivity to risk aversion and transaction costs.

## Results (out of sample, 366 trading days)

| Strategy | Final value (TND) | Annualised return | Volatility | Sharpe | Jensen alpha | t(alpha) |
| :-- | --: | --: | --: | --: | --: | --: |
| Adaptive switching | 1,716,090 | 44.5% | 5.6% | **5.39** | 9.2% | 3.28 |
| Dynamic minimum variance | 1,676,201 | 42.2% | 5.4% | 5.26 | 8.1% | 3.02 |
| Dynamic maximum Sharpe | 1,706,655 | 43.9% | 5.7% | 5.23 | 8.9% | 3.00 |
| Random forest with cost control | 1,689,068 | 42.9% | 6.0% | 4.86 | 7.6% | 2.36 |
| Market (TUNINDEX) | 1,839,398 | 51.5% | 7.6% | 4.60 | – | – |

- The optimised strategies earn less than the market in absolute terms but carry less risk, with significant alpha for the best three.
- The random forest's out-of-sample AUC is 0.55: a weak but positive ranking signal.
- **Caveat:** the Sharpe ratios are very high for every strategy, including the market. Sector-index returns are smoothed and autocorrelated (first-order autocorrelation of about 0.30), which understates volatility. The ratios are useful for comparing strategies, not as absolute numbers.

![Fund value](figures/fig_valeur_fonds.png)
![Drawdowns](figures/fig_drawdowns.png)

## Run it

```bash
pip install numpy pandas scipy scikit-learn matplotlib openpyxl jupyter
jupyter nbconvert --to notebook --execute --inplace projet_portefeuille.ipynb
python make_tables.py
```

Then compile `rapport/rapport.tex` and `presentation/presentation.tex` with `pdflatex` (two passes).

## Files

| Path | Content |
| :-- | :-- |
| `projet_portefeuille.ipynb` | Commented, executed notebook with all analyses |
| `src_notebook.py` | Notebook source in percent format |
| `make_tables.py` | Builds the LaTeX tables from the results |
| `rapport/` | Full report (PDF and LaTeX, in French) |
| `presentation/` | Beamer slides (PDF and LaTeX, in French) |
| `data/` | Daily BVMT index histories, 2024–2026 |
| `figures/`, `resultats/` | Figures and result tables (CSV, JSON) |
