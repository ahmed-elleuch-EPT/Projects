# Projects – Ahmed Elleuch

Projects in stochastic simulation, quantitative finance and machine learning, built in Python during my engineering degree at **École Polytechnique de Tunisie (EPT)**, EGES option (applied mathematics for economics and finance).

| Project | What it does | Stack |
| :-- | :-- | :-- |
| [Bermudan option pricer](bermudan-option-pricer) | Prices European, Bermudan and American options on a binomial tree, checked against Black–Scholes and a Longstaff–Schwartz Monte Carlo (200,000 paths, 95% confidence intervals); 13 unit tests | Python, NumPy, pytest |
| [Agent-based market lab](agent-based-market-lab) | Simulated limit order book where the price emerges from market makers, momentum, mean-reversion and informed traders; multi-seed experiments on liquidity and adverse selection | Python, pandas |
| [Momentum crash prediction](momentum-crash-prediction) | Gradient boosting, Anchors "if… then" rules and TreeSHAP to anticipate momentum crashes, against a hidden Markov model, on the US (1928–2026) and 40 other markets, with a sealed test period and cost-adjusted backtests | Python, scikit-learn, SHAP |
| [Portfolio management on the Tunis Stock Exchange](portfolio-management-bvmt) | 1,000,000 TND fund over 366 out-of-sample days: Markowitz, risk parity and random-forest allocation against the TUNINDEX | Python, scikit-learn, LaTeX |
| [Maritime accident severity prediction](maritime-accident-severity) | 4-class severity prediction on 4,068 accidents using only pre-incident data: leakage audit, 7 models compared by cross-validation, tuned LightGBM (macro AUC 0.81) | Python, LightGBM, XGBoost |

Each folder has its own README with the method, results and run instructions.

**Contact:** [LinkedIn](https://www.linkedin.com/in/ahmed-elleuch-372b73342) · ahmed.elleuch@ept.ucar.tn
