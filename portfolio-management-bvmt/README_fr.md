# Projet Gestion de portefeuille — BVMT (2025–2026)

- `projet_portefeuille.ipynb` : notebook commenté et exécuté (toutes les analyses)
- `src_notebook.py` : source du notebook (format percent) ; `make_tables.py` : tableaux LaTeX
- `rapport/rapport.tex` + `rapport/rapport.pdf` : rapport détaillé
- `presentation/presentation.tex` + `presentation/presentation.pdf` : présentation Beamer
- `data/` : données fournies ; `figures/` : figures PDF/PNG ; `resultats/` : résultats CSV/JSON

Reproduire : `jupyter nbconvert --to notebook --execute --inplace projet_portefeuille.ipynb`, puis `python make_tables.py`, puis `pdflatex` (2 passes) dans `rapport/` et `presentation/`.
