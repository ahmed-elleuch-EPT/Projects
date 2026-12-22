# Bermudan option pricer (CRR binomial tree + Longstaff–Schwartz Monte Carlo)

A Python pricing engine for options that can be exercised only on fixed dates (Bermudan), with European and American exercise as special cases. Financial Engineering project, École Polytechnique de Tunisie (EPT), 2026. A French version of this README is in [README_fr.md](README_fr.md).

## What it does

- **One backward-induction engine** on a Cox–Ross–Rubinstein tree. The exercise style is a boolean vector "exercise allowed at step i", so European, Bermudan and American options share the same code.
- **Vectorised with NumPy:** a 2,000-step tree (about 2 million nodes) is priced in a few tens of milliseconds.
- **Two independent checks:** convergence to the Black–Scholes price for the European put, and a Longstaff–Schwartz least-squares Monte Carlo (200,000 paths, antithetic variates, standard errors and 95% confidence intervals).
- **Risk outputs:** delta, gamma and theta from the tree, and the optimal exercise boundary at each exercise date.
- **13 unit tests** with pytest.

## Results

Put on a non-dividend stock: S = 50, K = 52, r = 10%, σ = 30%, T = 1 year. The Bermudan put can be exercised at 6 and 12 months.

| Method | European | Bermudan | American |
| :-- | :--: | :--: | :--: |
| Tree, n = 4 | 4.3635 | **4.8593** | 5.1270 |
| Tree, n = 2,000 | 4.4288 | **4.8358** | 5.1725 |
| Black–Scholes | 4.4292 | – | – |
| Longstaff–Schwartz, 200,000 paths | – | 4.8297 ± 0.016 | – |

- Prices respect European ≤ Bermudan ≤ American.
- One intermediate exercise date already captures about 55% of the American early-exercise premium, and monthly exercise captures more than 90%.
- The Bermudan exercise boundary sits above the American one: at 6 months the Bermudan put is exercised when S ≤ 45.47, against S ≤ 41.36 for the American put.
- The Monte Carlo estimate is slightly below the tree price. This is expected, because the regression-based exercise rule is a little worse than the optimal rule.

![Exercise boundary](figures/fig6_frontiere_exercice.png)
![Longstaff–Schwartz convergence](figures/fig4_lsm.png)

## Run it

```bash
pip install -r requirements.txt
python main.py            # prints all results and writes the figures to figures/
python -m pytest tests    # runs the 13 unit tests
```

```python
from bermudan_pricer import prix_binomial, prix_lsm

res = prix_binomial(S=50, K=52, rf=0.10, sigma=0.30, T=1.0, n=4,
                    type_option="put", style="bermudien",
                    dates_exercice=[0.5, 1.0])
print(res.prix)  # 4.8593

price, std_error = prix_lsm(50, 52, 0.10, 0.30, 1.0, [0.5, 1.0], "put")
```

Function and variable names are in French (`prix` = price, `dates_exercice` = exercise dates).

## Files

| File | Role |
| :-- | :-- |
| `bermudan_pricer.py` | Engine: CRR parameters, generic binomial pricer, Black–Scholes, Greeks, exercise boundary, Longstaff–Schwartz |
| `main.py` | Full numerical study: 4-step example, convergence, number of exercise dates, Monte Carlo benchmark, Greeks, boundary |
| `tests/test_pricer.py` | 13 pytest unit tests |
| `figures/` | Figures produced by `main.py` |

## References

- Cox, Ross and Rubinstein (1979), *Option Pricing: A Simplified Approach*, Journal of Financial Economics.
- Longstaff and Schwartz (2001), *Valuing American Options by Simulation: A Simple Least-Squares Approach*, Review of Financial Studies.
- Hull, *Options, Futures, and Other Derivatives*.
