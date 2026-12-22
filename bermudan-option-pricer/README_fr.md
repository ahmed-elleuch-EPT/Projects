# Option bermudienne : moteur d'évaluation binomial (CRR) en Python

> **EN summary.** A small Python pricing engine for Bermudan options. One backward-induction routine on a Cox-Ross-Rubinstein tree prices European, Bermudan and American exercise styles. Includes a Black-Scholes benchmark, a Longstaff-Schwartz Monte Carlo cross-check, tree Greeks (delta, gamma, theta), the optimal exercise boundary, and a pytest test suite.

Projet individuel d'ingénierie financière : valorisation d'une **option bermudienne** (exerçable uniquement à des dates fixées à l'avance) par le **modèle binomial de Cox, Ross et Rubinstein**.

## Contenu

| Fichier | Rôle |
|:--|:--|
| `bermudan_pricer.py` | Moteur : paramètres CRR, pricer binomial générique (européen / bermudien / américain), Black-Scholes, grecques, frontière d'exercice, Monte Carlo de Longstaff-Schwartz |
| `main.py` | Application numérique complète : exemple à 4 périodes, convergence, effet du nombre de dates, benchmark LSM, grecques, frontière ; enregistre les figures dans `figures/` |
| `tests/test_pricer.py` | 13 tests unitaires (pytest) |
| `figures/` | Figures générées par `main.py` |

## Installation et exécution

```bash
pip install -r requirements.txt
python main.py            # affiche tous les résultats et génère les figures
python -m pytest tests    # lance les tests
```

## Utilisation

```python
from bermudan_pricer import prix_binomial, prix_lsm, grecques_arbre

# Put bermudien exerçable à 6 mois et à 12 mois
res = prix_binomial(S=50, K=52, rf=0.10, sigma=0.30, T=1.0, n=4,
                    type_option="put", style="bermudien",
                    dates_exercice=[0.5, 1.0], garder_arbre=True)
print(res.prix)            # 4.8593
print(res.exerce[2])       # nœuds où l'exercice est optimal à t = 0,5

prix, erreur = prix_lsm(50, 52, 0.10, 0.30, 1.0, [0.5, 1.0], "put")
g = grecques_arbre(50, 52, 0.10, 0.30, 1.0, 500, "put", "bermudien", [0.5, 1.0])
```

Le style d'exercice est représenté par un vecteur booléen « exercice autorisé à l'étape i » : un seul algorithme couvre les trois styles.

## Notations

| Symbole | Signification |
|:--|:--|
| `S`, `K` | cours actuel du sous-jacent, prix d'exercice |
| `rf`, `sigma`, `T` | taux sans risque continu, volatilité, échéance (années) |
| `n`, `dt = T/n` | nombre de périodes de l'arbre, pas de temps |
| `u = exp(sigma*sqrt(dt))`, `d = 1/u` | coefficients de hausse et de baisse |
| `r = exp(rf*dt)` | facteur de capitalisation sur une période |
| `p = (r - d)/(u - d)` | probabilité neutre au risque |

## Résultats principaux (S = 50, K = 52, rf = 10 %, σ = 30 %, T = 1 an)

| | Européen | Bermudien (6 et 12 mois) | Américain |
|:--|:--:|:--:|:--:|
| Arbre n = 4 | 4,3635 | **4,8593** | 5,1270 |
| Arbre n = 2 000 | 4,4288 | **4,8358** | 5,1725 |
| Black-Scholes | 4,4292 | – | – |
| Longstaff-Schwartz (200 000 trajectoires) | – | 4,8297 ± 0,016 | – |

* Une seule date d'exercice intermédiaire capte environ 55 % de la prime d'exercice anticipé de l'option américaine ; un exercice mensuel en capte plus de 90 %.
* La frontière d'exercice de l'option bermudienne est plus haute que celle de l'option américaine : à 6 mois, exercice dès S ≤ 45,47 contre S ≤ 41,36.

![Arbre](figures/fig1_arbre_bermudien.png)
![Frontière](figures/fig6_frontiere_exercice.png)

## Références

* Cox, Ross et Rubinstein (1979), *Option Pricing: A Simplified Approach*, Journal of Financial Economics.
* Longstaff et Schwartz (2001), *Valuing American Options by Simulation: A Simple Least-Squares Approach*, Review of Financial Studies.
* Hull, *Options, futures et autres actifs dérivés*.
