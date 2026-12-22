# %% [markdown]
# # Projet de Gestion de Portefeuille — Bourse de Tunis (BVMT)
#
# **Objet.** Gérer un fonds de **1 000 000 TND** investi sur le marché actions tunisien du
# **02/01/2025 au 17/06/2026**, en utilisant :
# 1. un choix motivé de l'univers d'investissement (types de firmes / secteurs) ;
# 2. une poche de **20 % en SICAV obligataires** ;
# 3. l'optimisation de **Markowitz** (et des stratégies alternatives justifiées) ;
# 4. un **modèle de machine learning** pour la prise de décision ;
# 5. une mesure de performance multi-indicateurs et une comparaison au marché (**TUNINDEX**).
#
# **Protocole (anti « look-ahead »).**
# * **2024** = période d'estimation / apprentissage (in-sample). Toutes les décisions initiales
#   (choix de l'univers, sélection du modèle ML, poids statiques) utilisent uniquement 2024.
# * **02/01/2025 → 17/06/2026** = période d'investissement (hors échantillon).
#   À chaque date de rebalancement *t* (dernière séance du mois), les décisions n'utilisent
#   que l'information disponible à la clôture de *t*.
#
# **Nature des données.** Les fichiers fournis contiennent l'historique quotidien de
# **14 indices** BVMT (TUNINDEX, TUNINDEX20 et indices sectoriels), et non les cours
# individuels des sociétés. Les « titres » investissables sont donc les **paniers sectoriels**
# représentés par ces indices (équivalent d'un investissement indiciel / ETF sectoriel).
# Cette limite est discutée dans le rapport.

# %%
# ---------------------------------------------------------------------------
# Imports et paramètres globaux
# ---------------------------------------------------------------------------
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

ROOT = Path(".").resolve()
DATA, FIG, RES = ROOT / "data", ROOT / "figures", ROOT / "resultats"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)

# --- Hypothèses du fonds -----------------------------------------------------
CAPITAL     = 1_000_000      # TND
W_SICAV     = 0.20           # part allouée aux SICAV obligataires (plafond autorisé : 20 %)
SICAV_RATE  = 0.07           # rendement annuel supposé des SICAV obligataires (hypothèse, cf. rapport)
RF          = 0.07           # taux sans risque annuel (proxy TMM / BTA court terme ~7-8 %)
TC          = 0.004          # coûts de transaction : 0,4 % du montant négocié (courtage + frais BVMT)
W_MAX       = 0.30           # plafond par secteur dans la poche actions (diversification, réglementation OPCVM)
WINDOW      = 250            # fenêtre glissante d'estimation (≈ 1 an de séances)
H           = 21             # horizon de prédiction ML (≈ 1 mois de séances)
ANN         = 250            # séances par an à la BVMT
RF_D        = (1 + RF) ** (1 / ANN) - 1
SICAV_D     = (1 + SICAV_RATE) ** (1 / ANN) - 1
START_INVEST = pd.Timestamp("2024-12-31")   # 1re décision à la clôture du 31/12/2024

# --- Style graphique (palette catégorielle validée, ordre fixe) ------------------
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "font.size": 10, "legend.frameon": False,
})

def savefig(fig, name):
    fig.savefig(FIG / f"{name}.pdf"); fig.savefig(FIG / f"{name}.png")

# %% [markdown]
# ## 1. Chargement et nettoyage des données
# Les fichiers 2024 et 2025 sont des CSV séparés par `;` avec des champs complétés par des
# espaces ; le fichier 2026 est un classeur Excel. On les harmonise puis on construit une
# matrice *dates × indices* des clôtures (`INDICE_JOUR`), plus-hauts et plus-bas.

# %%
def load_csv(path):
    d = pd.read_csv(path, sep=";", dtype=str)
    d.columns = d.columns.str.strip()
    d = d.apply(lambda s: s.str.strip())
    d["SEANCE"] = pd.to_datetime(d["SEANCE"], format="%d/%m/%Y")
    for c in ["INDICE_JOUR", "INDICE_VEILLE", "VARIATION_VEILLE", "INDICE_PLUS_HAUT", "INDICE_PLUS_BAS"]:
        d[c] = pd.to_numeric(d[c])
    return d

def load_xlsx(path):
    d = pd.read_excel(path)
    d.columns = d.columns.str.strip()
    d["LIB_INDICE"] = d["LIB_INDICE"].astype(str).str.strip()
    d["SEANCE"] = pd.to_datetime(d["SEANCE"])
    return d

raw = pd.concat([load_csv(DATA / "histo_indice_2024.csv"),
                 load_csv(DATA / "histo_indice_2025.csv"),
                 load_xlsx(DATA / "histo_indice_2026.xlsx")], ignore_index=True)
raw = raw.drop_duplicates(["SEANCE", "LIB_INDICE"]).sort_values(["SEANCE", "LIB_INDICE"])

close = raw.pivot(index="SEANCE", columns="LIB_INDICE", values="INDICE_JOUR")
high  = raw.pivot(index="SEANCE", columns="LIB_INDICE", values="INDICE_PLUS_HAUT")
low   = raw.pivot(index="SEANCE", columns="LIB_INDICE", values="INDICE_PLUS_BAS")

# Contrôles de qualité
print("Période :", close.index.min().date(), "→", close.index.max().date(), "|", len(close), "séances")
print("Valeurs manquantes :", int(close.isna().sum().sum()))
chk = (raw["VARIATION_VEILLE"] - 100 * (raw["INDICE_JOUR"] / raw["INDICE_VEILLE"] - 1)).abs().max()
print(f"Écart max entre VARIATION_VEILLE publiée et variation recalculée : {chk:.4f} pt de %")
print("Séances par année :", close.groupby(close.index.year).size().to_dict())
close.tail(3)

# %% [markdown]
# ## 2. Choix de l'univers d'investissement (types de firmes)
#
# ### 2.1 Élimination des indices redondants
# La nomenclature sectorielle de la BVMT (ICB) est hiérarchique :
# *Sociétés financières* = Banques + Assurances + Services financiers ;
# *Biens de consommation* ⊃ Agroalimentaire & boissons, Produits ménagers & soins ;
# *Services aux consommateurs* ⊃ Distribution ; *Industries* ⊃ Bâtiment & matériaux.
# TUNINDEX et TUNINDEX20 sont des indices de marché (ils servent de **benchmark**).
# Garder un indice parent et ses enfants reviendrait à compter deux fois les mêmes sociétés
# et rendrait la matrice de covariance quasi singulière. On vérifie cette redondance par les
# corrélations (calculées sur **2024 uniquement**).

# %%
ret = close.pct_change().dropna()
ret24 = ret.loc["2024"]

pairs = [("STES FINANCIERES", "BANQUES"), ("BIENS CONSOMMATION", "AGROALIMENT BOISSO"),
         ("SERVICES AUX CONSO", "DISTRIBUTION"), ("INDUSTRIES", "BATIM MATE CONSTRU"),
         ("TUNINDEX", "TUNINDEX20"), ("TUNINDEX", "BANQUES")]
print(pd.Series({f"{a} / {b}": ret24[a].corr(ret24[b]) for a, b in pairs}, name="corr 2024").round(3))

AGGREGATS = ["TUNINDEX", "TUNINDEX20", "STES FINANCIERES", "BIENS CONSOMMATION",
             "SERVICES AUX CONSO", "INDUSTRIES"]
SECTEURS = ["BANQUES", "ASSURANCES", "SERVICES FINANCIER", "AGROALIMENT BOISSO",
            "PROD MENAGER SOIN", "DISTRIBUTION", "BATIM MATE CONSTRU", "MATERIAUX DE BASE"]
LABELS = {"BANQUES": "Banques", "ASSURANCES": "Assurances", "SERVICES FINANCIER": "Serv. financiers",
          "AGROALIMENT BOISSO": "Agroalim. & boissons", "PROD MENAGER SOIN": "Prod. ménagers & soins",
          "DISTRIBUTION": "Distribution", "BATIM MATE CONSTRU": "Bâtiment & mat. constr.",
          "MATERIAUX DE BASE": "Matériaux de base", "TUNINDEX": "TUNINDEX"}
COLOR = dict(zip(SECTEURS, PALETTE))          # la couleur suit le secteur dans toutes les figures
assert len(SECTEURS) <= len(PALETTE)

# %% [markdown]
# ### 2.2 Profil rendement / risque / liquidité des secteurs en 2024 (in-sample)
# Critères retenus pour motiver le choix :
# * **rentabilité** et **Sharpe** 2024 (au-delà du taux sans risque de 7 %) ;
# * **risque** : volatilité, perte maximale (*max drawdown*) ;
# * **pouvoir de diversification** : corrélation avec le TUNINDEX et corrélation moyenne avec les autres secteurs ;
# * **liquidité** (proxy) : part des séances à variation nulle (un indice qui ne bouge pas signale des titres peu échangés).

# %%
def max_drawdown(r):
    w = (1 + r).cumprod()
    return (w / w.cummax() - 1).min()

def profile(r, mkt):
    out = {}
    cm = r.corr()
    for s in r.columns:
        x = r[s]
        out[LABELS.get(s, s)] = {
            "Rendement": (1 + x).prod() - 1,
            "Volatilité": x.std() * np.sqrt(ANN),
            "Sharpe": (x.mean() - RF_D) / x.std() * np.sqrt(ANN),
            "Max DD": max_drawdown(x),
            "Corr. TUNINDEX": x.corr(mkt),
            "Corr. moy. secteurs": (cm[s].drop(s)).mean(),
            "% séances à 0": (x == 0).mean(),
        }
    return pd.DataFrame(out).T

prof24 = profile(ret24[SECTEURS], ret24["TUNINDEX"])
prof24.loc["TUNINDEX"] = profile(ret24[["TUNINDEX"]], ret24["TUNINDEX"]).iloc[0]
prof24.loc["TUNINDEX", "Corr. moy. secteurs"] = np.nan
display(prof24.style.format("{:.2%}", subset=["Rendement", "Volatilité", "Max DD", "% séances à 0"])
        .format("{:.2f}", subset=["Sharpe", "Corr. TUNINDEX", "Corr. moy. secteurs"]))
prof24.to_csv(RES / "profil_secteurs_2024.csv")

# %%
# Matrice de corrélation 2024 (palette divergente : bleu = corrélation positive, gris = nulle)
from matplotlib.colors import LinearSegmentedColormap
div = LinearSegmentedColormap.from_list("div", ["#ec4647", "#f4f4f4", "#257de0"])
C = ret24[SECTEURS + ["TUNINDEX"]].corr()
fig, ax = plt.subplots(figsize=(7.2, 6))
im = ax.imshow(C.values, cmap=div, vmin=-1, vmax=1)
lab = [LABELS[s] for s in C.columns]
ax.set_xticks(range(len(lab))); ax.set_xticklabels(lab, rotation=45, ha="right")
ax.set_yticks(range(len(lab))); ax.set_yticklabels(lab); ax.grid(False)
for i in range(len(lab)):
    for j in range(len(lab)):
        ax.text(j, i, f"{C.values[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color=INK)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Corrélation (rendements quotidiens 2024)")
ax.set_title("Corrélations des rendements sectoriels — 2024", loc="left")
savefig(fig, "fig_correlations_2024"); plt.show()

avg_corr = C.loc[SECTEURS, SECTEURS].values[np.triu_indices(len(SECTEURS), 1)].mean()
print(f"Corrélation moyenne inter-sectorielle 2024 : {avg_corr:.3f}")

# %% [markdown]
# **Lecture.** Les corrélations inter-sectorielles sont faibles (moyenne ≈ 0,1–0,2),
# caractéristique d'un marché étroit où chaque secteur dépend de quelques sociétés et de
# facteurs idiosyncratiques. C'est l'argument central du choix : **un univers multi-sectoriel
# permet une réduction de risque importante** par diversification de Markowitz.
# Les Banques sont très liées au TUNINDEX (poids prépondérant de la capitalisation bancaire),
# alors que Distribution, Services financiers, Assurances ou Bâtiment sont peu corrélés au marché.
#
# **Décision.** L'univers retenu comprend les **8 secteurs « feuilles »** : Banques, Assurances,
# Services financiers (leasing, intermédiation), Agroalimentaire & boissons, Produits ménagers
# & soins, Distribution, Bâtiment & matériaux de construction, Matériaux de base.
# On n'exclut **pas** a priori un secteur sur la seule base de son rendement 2024 : un an
# de rendement moyen est une estimation très bruitée (erreur-type ≈ σ/√1 ≈ 10–15 %),
# l'allocation est laissée à l'optimisation (qui pénalisera les secteurs peu rémunérateurs)
# et au modèle ML (qui pourra les sous-pondérer dynamiquement).

# %%
# Évolution 2024 (base 100) des secteurs retenus
fig, ax = plt.subplots(figsize=(9, 4.5))
b100 = close.loc["2024", SECTEURS] / close.loc["2024", SECTEURS].iloc[0] * 100
for s in SECTEURS:
    ax.plot(b100.index, b100[s], color=COLOR[s], lw=1.6, label=LABELS[s])
ax.plot(b100.index, close.loc["2024", "TUNINDEX"] / close.loc["2024", "TUNINDEX"].iloc[0] * 100,
        color=INK, lw=2.2, ls="--", label="TUNINDEX")
ax.set_ylabel("Base 100 au 02/01/2024"); ax.legend(ncol=3, fontsize=8, loc="upper left")
ax.set_title("Performance des secteurs en 2024 (période d'estimation)", loc="left")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
savefig(fig, "fig_secteurs_2024"); plt.show()

# %% [markdown]
# ## 3. Optimisation de Markowitz (estimation sur 2024)
#
# Programme moyenne-variance sur la **poche actions** (80 % du fonds) :
#
# $$\min_w \; w^\top \Sigma w \quad \text{s.c.} \quad \mathbf 1^\top w = 1,\; 0 \le w_i \le 30\,\%,\; \mu^\top w = \mu^*$$
#
# * **Σ** est estimée par **Ledoit-Wolf** (rétrécissement vers une cible structurée) pour
#   réduire l'erreur d'estimation, importante avec 250 observations et 8 actifs.
# * **μ** : moyenne historique annualisée **rétrécie** de 50 % vers la moyenne
#   transversale (estimateur de type James-Stein) — les moyennes historiques sont la
#   principale source d'instabilité de Markowitz (Michaud, 1989 ; Chopra & Ziemba, 1993).
# * Contraintes : vente à découvert interdite (non praticable à la BVMT) et plafond de 30 %
#   par secteur (diversification minimale, inspirée des ratios d'emprise des OPCVM).

# %%
def estimate(r_window, shrink_mu=0.5):
    """Retourne (mu annualisé rétréci, Sigma annualisée Ledoit-Wolf)."""
    mu = r_window.mean().values * ANN
    mu = (1 - shrink_mu) * mu + shrink_mu * mu.mean()
    S = LedoitWolf().fit(r_window.values).covariance_ * ANN
    return mu, S

N = len(SECTEURS)
BOUNDS = [(0.0, W_MAX)] * N
CONS_SUM = {"type": "eq", "fun": lambda w: w.sum() - 1}
W0 = np.full(N, 1 / N)

def min_variance(S):
    res = minimize(lambda w: w @ S @ w, W0, bounds=BOUNDS, constraints=[CONS_SUM], method="SLSQP")
    return res.x

def max_sharpe(mu, S, rf=RF):
    if np.all(mu <= rf):
        return min_variance(S)
    f = lambda w: -(w @ mu - rf) / np.sqrt(w @ S @ w)
    res = minimize(f, W0, bounds=BOUNDS, constraints=[CONS_SUM], method="SLSQP")
    return res.x

def target_return(mu, S, m):
    cons = [CONS_SUM, {"type": "eq", "fun": lambda w: w @ mu - m}]
    res = minimize(lambda w: w @ S @ w, W0, bounds=BOUNDS, constraints=cons, method="SLSQP")
    return res.x if res.success else None

def mean_variance(alpha, S, gamma):
    """max alpha'w - gamma/2 w'Sw (utilisé avec les alphas issus du ML)."""
    f = lambda w: -(w @ alpha - 0.5 * gamma * w @ S @ w)
    res = minimize(f, W0, bounds=BOUNDS, constraints=[CONS_SUM], method="SLSQP")
    return res.x

def mean_variance_tc(alpha, S, gamma, w_prev, tc=TC):
    """Variante avec pénalité de rotation : max alpha'w - gamma/2 w'Sw - 12*tc*|w - w_prev|_1.
    Les alphas étant annuels et le rebalancement mensuel, le coût d'un aller-retour est annualisé (x12).
    |x| est lissé par sqrt(x^2 + eps) pour l'optimiseur SLSQP."""
    f = lambda w: -(w @ alpha - 0.5 * gamma * w @ S @ w - 12 * tc * np.sqrt((w - w_prev) ** 2 + 1e-8).sum())
    res = minimize(f, w_prev, bounds=BOUNDS, constraints=[CONS_SUM], method="SLSQP")
    return res.x

def risk_parity(S):
    """Equal Risk Contribution : chaque secteur contribue également au risque total."""
    def f(w):
        rc = w * (S @ w); return ((rc - rc.mean()) ** 2).sum() * 1e4
    res = minimize(f, W0, bounds=[(0, 1)] * N, constraints=[CONS_SUM], method="SLSQP")
    return res.x

mu24, S24 = estimate(ret24[SECTEURS])
w_mv24, w_ms24 = min_variance(S24), max_sharpe(mu24, S24)
perf = lambda w: (w @ mu24, np.sqrt(w @ S24 @ w))

# Frontière efficiente contrainte
grid = np.linspace(perf(w_mv24)[0], max(mu24.max(), perf(w_ms24)[0]) * 0.999, 40)
front = [perf(w) for m in grid if (w := target_return(mu24, S24, m)) is not None]

poids_2024 = pd.DataFrame({"Min-Variance": w_mv24, "Max-Sharpe (tangent)": w_ms24, "1/N": W0},
                          index=[LABELS[s] for s in SECTEURS])
display(poids_2024.style.format("{:.1%}"))
for name, w in [("Min-Variance", w_mv24), ("Max-Sharpe", w_ms24), ("1/N", W0)]:
    m, s = perf(w); print(f"{name:12s} μ={m:.2%}  σ={s:.2%}  Sharpe={(m - RF) / s:.2f}")
poids_2024.to_csv(RES / "poids_markowitz_2024.csv")

# %%
fig, ax = plt.subplots(figsize=(8, 5))
fv = np.array(front)
ax.plot(fv[:, 1], fv[:, 0], color=INK, lw=2, label="Frontière efficiente (contrainte)")
for i, s in enumerate(SECTEURS):
    ax.scatter(np.sqrt(S24[i, i]), mu24[i], s=60, color=COLOR[s], edgecolor="white", lw=1.5, zorder=3)
    ax.annotate(LABELS[s], (np.sqrt(S24[i, i]), mu24[i]), xytext=(5, 3), textcoords="offset points", fontsize=8, color=INK2)
pts = {"Min-Variance": w_mv24, "Max-Sharpe": w_ms24, "1/N": W0}
mk = {"Min-Variance": "D", "Max-Sharpe": "*", "1/N": "s"}
for k, w in pts.items():
    m, s = perf(w); ax.scatter(s, m, marker=mk[k], s=140 if k == "Max-Sharpe" else 70, color=INK, zorder=4)
    off = {"Min-Variance": (-75, -4), "1/N": (8, -4), "Max-Sharpe": (8, -12)}[k]
    ax.annotate(k, (s, m), xytext=off, textcoords="offset points", fontsize=9, color=INK)
m_t, s_t = perf(w_ms24)
xs = np.linspace(0, fv[:, 1].max() * 1.1, 10)
ax.plot(xs, RF + (m_t - RF) / s_t * xs, color=INK2, ls=":", lw=1.2, label="Droite de marché des capitaux (rf = 7 %)")
ax.set_xlabel("Volatilité annualisée"); ax.set_ylabel("Rendement espéré annualisé (μ rétréci)")
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
ax.yaxis.set_major_locator(plt.MultipleLocator(0.02))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
ax.set_xlim(0, None); ax.legend(loc="lower right", fontsize=8)
ax.set_title("Frontière efficiente de Markowitz — estimation 2024", loc="left")
savefig(fig, "fig_frontiere_2024"); plt.show()

# %% [markdown]
# **Lecture.** Grâce aux faibles corrélations, le portefeuille de variance minimale a une
# volatilité nettement inférieure à celle de chaque secteur pris isolément : c'est l'effet
# de diversification. Le portefeuille tangent maximise le ratio de Sharpe *ex ante* mais
# dépend fortement de μ, très incertain : d'où l'intérêt de comparer plusieurs stratégies.

# %% [markdown]
# ## 4. Modèle de machine learning pour la décision d'allocation
#
# ### 4.1 Formulation
# * **Question posée au modèle** : *le secteur i va-t-il battre la moyenne des 8 secteurs
#   sur le mois suivant (21 séances) ?* — classification binaire en **coupe transversale**.
#   Ce choix est cohérent avec la décision à prendre (répartir 80 % du fonds entre secteurs)
#   et neutralise la tendance de marché (difficile à prévoir), le modèle se concentrant sur
#   le classement relatif des secteurs.
# * **Variables explicatives** (calculées avec l'information disponible en *t*) et justification :
#
# | Variable | Justification économique |
# |---|---|
# | `mom_5`, `mom_21`, `mom_63` | Momentum / inertie (Jegadeesh & Titman, 1993) ; renforcé sur les marchés peu liquides à seuils de réservation comme la BVMT (autocorrélation des rendements) |
# | `rel_21` | Force relative vs TUNINDEX |
# | `vol_21`, `vol_63` | Anomalie de faible volatilité (Ang et al., 2006) ; risque |
# | `rsi_14` | Retour à la moyenne de court terme (sur-achat / sur-vente) |
# | `dist_ma50` | Écart à la tendance (moyenne mobile 50 séances) |
# | `dd_63` | Distance au plus-haut récent (drawdown) |
# | `range_21` | Amplitude intrajournalière moyenne (plus-haut/plus-bas) : proxy de volatilité intrajournalière et d'activité |
# | `zero_21` | Part de séances à variation nulle : proxy d'illiquidité (Lesmond et al., 1999) |
# | `mkt_mom_21`, `mkt_vol_21` | Contexte de marché (régime) |
#
# ### 4.2 Sélection du modèle (sur 2024 uniquement)
# Trois classifieurs sont comparés par validation croisée temporelle **purgée** (écart de 21
# séances entre apprentissage et test pour éviter la fuite d'information due au recouvrement
# des cibles) : régression logistique régularisée (modèle linéaire, interprétable),
# forêt aléatoire et gradient boosting (non linéaires, interactions). Profondeur et taille
# des feuilles sont limitées : avec ~1 500 observations fortement autocorrélées, le risque
# principal est le **sur-apprentissage**.

# %%
def rsi(p, n=14):
    d = p.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)

r_all = close.pct_change()
mkt = close["TUNINDEX"]
feat_frames = {}
for s in SECTEURS:
    p, r = close[s], r_all[s]
    f = pd.DataFrame(index=close.index)
    f["mom_5"] = p.pct_change(5)
    f["mom_21"] = p.pct_change(21)
    f["mom_63"] = p.pct_change(63)
    f["rel_21"] = p.pct_change(21) - mkt.pct_change(21)
    f["vol_21"] = r.rolling(21).std() * np.sqrt(ANN)
    f["vol_63"] = r.rolling(63).std() * np.sqrt(ANN)
    f["rsi_14"] = rsi(p)
    f["dist_ma50"] = p / p.rolling(50).mean() - 1
    f["dd_63"] = p / p.rolling(63).max() - 1
    f["range_21"] = ((high[s] - low[s]) / p).rolling(21).mean()
    f["zero_21"] = (r == 0).astype(float).rolling(21).mean()
    f["mkt_mom_21"] = mkt.pct_change(21)
    f["mkt_vol_21"] = mkt.pct_change().rolling(21).std() * np.sqrt(ANN)
    # Cible : rendement futur sur H séances (t+1 → t+H)
    f["fwd"] = p.shift(-H) / p - 1
    f["secteur"] = s
    feat_frames[s] = f
panel = pd.concat(feat_frames.values()).reset_index().rename(columns={"SEANCE": "date"})
# rendement futur relatif à la moyenne des secteurs à la même date
panel["fwd_rel"] = panel["fwd"] - panel.groupby("date")["fwd"].transform("mean")
panel["y"] = (panel["fwd_rel"] > 0).astype(int)
FEATS = ["mom_5", "mom_21", "mom_63", "rel_21", "vol_21", "vol_63", "rsi_14", "dist_ma50",
         "dd_63", "range_21", "zero_21", "mkt_mom_21", "mkt_vol_21"]
panel = panel.dropna(subset=FEATS).sort_values(["date", "secteur"]).reset_index(drop=True)
dates = close.index
pos = pd.Series(np.arange(len(dates)), index=dates)
panel["pos"] = panel["date"].map(pos)
print("Observations utilisables :", len(panel), "| première date :", panel.date.min().date())

def make_models():
    return {
        "Logistique (L2)": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
        "Forêt aléatoire": RandomForestClassifier(n_estimators=300, max_depth=3, min_samples_leaf=40,
                                                  max_features=0.5, random_state=SEED, n_jobs=-1),
        "Gradient boosting": GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.03,
                                                        subsample=0.7, min_samples_leaf=40, random_state=SEED),
    }

# Données 2024 avec cible connue au 31/12/2024 (t + H ≤ dernière séance 2024)
last24 = pos[START_INVEST]
p24 = panel[(panel.pos + H <= last24)]
udates = np.sort(p24.date.unique())
K = 4
fold_edges = np.linspace(0, len(udates), K + 2).astype(int)   # 1er bloc = apprentissage initial
cv_rows, cv_preds = [], []
for k in range(1, K + 1):
    test_d = udates[fold_edges[k]:fold_edges[k + 1]]
    train_end = pos[pd.Timestamp(test_d[0])] - H            # purge : pas de chevauchement des cibles
    tr = p24[p24.pos < train_end]; te = p24[p24.date.isin(test_d)]
    for name, m in make_models().items():
        m.fit(tr[FEATS], tr.y)
        pr = m.predict_proba(te[FEATS])[:, 1]
        cv_rows.append({"modèle": name, "pli": k, "AUC": roc_auc_score(te.y, pr),
                        "Accuracy": accuracy_score(te.y, pr > 0.5),
                        "IC": spearmanr(pr, te.fwd_rel).correlation})
        cv_preds.append(pd.DataFrame({"modèle": name, "date": te.date.values, "p": pr, "fwd_rel": te.fwd_rel.values}))
cv = pd.DataFrame(cv_rows)
cv_summary = cv.groupby("modèle")[["AUC", "Accuracy", "IC"]].agg(["mean", "std"])
display(cv_summary.round(3))
best_model = cv.groupby("modèle")["AUC"].mean().idxmax()
print("Modèle retenu (meilleure AUC moyenne en validation 2024) :", best_model)
cv_summary.to_csv(RES / "ml_validation_2024.csv")
ic_2024 = cv[cv["modèle"] == best_model]["IC"].mean()
print(f"IC moyen en validation 2024 du modèle retenu : {ic_2024:.3f}")

# %% [markdown]
# ### 4.3 Intégration dans la décision : alpha de Grinold + Markowitz
# La probabilité prédite n'est pas un rendement. On la convertit en rendement anticipé
# relatif avec la **règle de Grinold** (Grinold & Kahn, *Active Portfolio Management*) :
#
# $$\alpha_i^{(H)} = IC \times \sigma_i^{(H)} \times z_i,\qquad \alpha_i^{\text{ann}} = \alpha_i^{(H)}\,\tfrac{250}{H} = IC\,\sigma_i\,z_i\sqrt{250/H},$$
#
# où $z_i$ est le score standardisé (en coupe) de la probabilité, $\sigma_i$ la volatilité annuelle
# du secteur, $\sigma_i^{(H)}=\sigma_i\sqrt{H/250}$ la volatilité à l'horizon de prévision (H = 21 séances) et **IC** (*information coefficient*) la corrélation de rang observée **hors
# échantillon** entre prédictions passées et rendements réalisés. Propriété essentielle :
# si le modèle n'a pas de pouvoir prédictif (IC ≤ 0), α = 0 et le portefeuille retombe
# sur la **variance minimale** — le ML ne peut dégrader l'allocation que dans la mesure où
# son IC passé était positif.
#
# Les α alimentent ensuite $\max_w \; \alpha^\top w - \tfrac{\gamma}{2} w^\top\Sigma w$
# (mêmes contraintes ; γ = 1, analyse de sensibilité plus bas).
#
# Le modèle est **ré-entraîné chaque mois** (fenêtre croissante) uniquement sur des
# observations dont la cible est connue à la date de décision.

# %%
class MLAllocator:
    """Walk-forward : ré-entraînement mensuel, prédictions hors échantillon, IC glissant."""
    def __init__(self, model_name, gamma=1.0, tc_aware=False):
        self.model_name, self.gamma, self.tc_aware = model_name, gamma, tc_aware
        self.w_prev = None
        self.oos = []                       # prédictions quotidiennes hors échantillon
        self.model = None; self.prev_t = None
        self.log = []
        base = pd.concat(cv_preds)
        self.ic_hist = base[base["modèle"] == model_name][["date", "p", "fwd_rel"]].copy()

    def fit(self, t):
        tr = panel[panel.pos + H <= pos[t]]
        self.model = make_models()[self.model_name].fit(tr[FEATS], tr.y)

    def predict_until(self, t0, t1):
        """Prédit pour les dates ]t0, t1] avec le modèle entraîné en t0 (hors échantillon)."""
        te = panel[(panel.date > t0) & (panel.date <= t1)]
        if len(te):
            self.oos.append(pd.DataFrame({"date": te.date.values, "secteur": te.secteur.values,
                                          "p": self.model.predict_proba(te[FEATS])[:, 1],
                                          "y": te.y.values, "fwd_rel": te.fwd_rel.values,
                                          "pos": te.pos.values}))

    def current_ic(self, t):
        hist = [self.ic_hist]
        if self.oos:
            o = pd.concat(self.oos); hist.append(o[o.pos + H <= pos[t]][["date", "p", "fwd_rel"]])
        h = pd.concat(hist)
        h = h.dropna()
        return float(np.clip(spearmanr(h.p, h.fwd_rel).correlation, 0, 0.2)), len(h)

    def weights(self, t, S):
        # 1) prédictions hors échantillon du modèle précédent sur ]t_précédent, t] (servent à mesurer l'IC)
        if self.model is not None:
            self.predict_until(self.prev_t, t)
        # 2) ré-entraînement sur toutes les observations dont la cible est connue en t
        self.fit(t); self.prev_t = t
        x = panel[panel.date == t].set_index("secteur").loc[SECTEURS]
        p = self.model.predict_proba(x[FEATS])[:, 1]
        z = (p - p.mean()) / (p.std() + 1e-12)
        ic, n = self.current_ic(t)
        sig = np.sqrt(np.diag(S))
        # Grinold : alpha à l'horizon H = IC * sigma_H * z, avec sigma_H = sigma_ann * sqrt(H/ANN) ;
        # annualisé (x ANN/H) pour être homogène avec Sigma : alpha = IC * sigma_ann * z * sqrt(ANN/H)
        alpha = ic * sig * z * np.sqrt(ANN / H)
        if self.tc_aware and self.w_prev is not None:
            w = mean_variance_tc(alpha, S, self.gamma, self.w_prev)
        else:
            w = mean_variance(alpha, S, self.gamma)
        self.w_prev = w
        self.log.append({"date": t, "IC": ic, "n_ic": n, **{f"p_{s}": v for s, v in zip(SECTEURS, p)}})
        return w

# %% [markdown]
# ## 5. Moteur de backtest
# * Décisions à la **clôture de la dernière séance de chaque mois** (de 12/2024 à 05/2026).
# * Entre deux rebalancements, les poids **dérivent** avec les prix (buy-and-hold).
# * Au rebalancement : coût = 0,4 % × volume négocié sur la poche actions (achat initial inclus).
# * Poche SICAV : capitalisation quotidienne au taux de 7 %/an, ramenée à 20 % à chaque rebalancement.
#
# ### Stratégies comparées
# | Code | Stratégie | Motivation |
# |---|---|---|
# | **MKT** | TUNINDEX (100 % actions, sans frais) | Le marché, référence demandée |
# | **MKT 80/20** | 80 % TUNINDEX + 20 % SICAV | Référence à structure de risque identique au fonds |
# | **EW** | 1/N | Robuste, sans estimation (DeMiguel et al., 2009) |
# | **MS-S** | Markowitz Max-Sharpe **statique** (2024) | Markowitz « manuel » |
# | **MV-D** | Markowitz variance minimale dynamique (250 j glissants) | Ne dépend pas de μ |
# | **MS-D** | Markowitz Max-Sharpe dynamique | Markowitz réestimé chaque mois |
# | **ERC** | Parité de risque | Diversification du risque, sans μ |
# | **ML** | ML (Grinold) + Markowitz | Stratégie proposée |
# | **ML-TC** | ML + Markowitz avec pénalité de coûts | Variante ajoutée après diagnostic du turnover |
| **ADAPT** | Choix mensuel de la meilleure stratégie (Sharpe 63 j) | Changement de stratégie au cours du temps |

# %%
reb_dates = [d for d in close.groupby(close.index.to_period("M")).apply(lambda x: x.index.max())
             if START_INVEST <= d < close.index[-1]]
print(f"{len(reb_dates)} dates de rebalancement : {reb_dates[0].date()} … {reb_dates[-1].date()}")

R = r_all[SECTEURS]
invest_days = close.index[close.index > START_INVEST]

def backtest(weight_fn, name, tc=TC, w_sicav=W_SICAV):
    """weight_fn(t) -> poids de la poche actions (somme = 1). Renvoie (rendements quotidiens, poids, turnover)."""
    V = float(CAPITAL); h = np.zeros(N); hs = 0.0
    out, wlog, turn = [], {}, {}
    reb_set = set(reb_dates)
    # décision initiale au 31/12/2024
    def rebalance(t, V, h, hs):
        w = weight_fn(t)
        target = (1 - w_sicav) * V * w
        traded = np.abs(target - h).sum()
        cost = tc * traded
        V2 = V - cost
        h = (1 - w_sicav) * V2 * w; hs = w_sicav * V2
        wlog[t] = w; turn[t] = traded / V
        return V2, h, hs
    V, h, hs = rebalance(START_INVEST, V, np.zeros(N), 0.0)
    prev = V + 0  # valeur avant coûts initiaux = CAPITAL
    prev = CAPITAL
    for t in invest_days:
        h = h * (1 + R.loc[t].values); hs *= (1 + SICAV_D)
        V = h.sum() + hs
        if t in reb_set:
            V, h, hs = rebalance(t, V, h, hs)
        out.append(V / prev - 1); prev = V
    return (pd.Series(out, index=invest_days, name=name),
            pd.DataFrame(wlog, index=SECTEURS).T, pd.Series(turn, name=name))

def window(t):
    return R.loc[:t].iloc[-WINDOW:]

STRATS = {}
STRATS["EW"]   = backtest(lambda t: W0, "EW")
STRATS["MS-S"] = backtest(lambda t: w_ms24, "MS-S")
STRATS["MV-D"] = backtest(lambda t: min_variance(estimate(window(t))[1]), "MV-D")
STRATS["MS-D"] = backtest(lambda t: max_sharpe(*estimate(window(t))), "MS-D")
STRATS["ERC"]  = backtest(lambda t: risk_parity(estimate(window(t))[1]), "ERC")

ml = MLAllocator(best_model, gamma=1.0)
_last = {"t": None}
def ml_fn(t):
    S = estimate(window(t))[1]
    w = ml.weights(t, S)
    return w
STRATS["ML"] = backtest(ml_fn, "ML")

# Variante ML-TC : même signal, mais les coûts de transaction sont intégrés dans l'optimisation.
# Transparence : cette variante a été ajoutée APRÈS avoir constaté le turnover élevé de la
# stratégie ML (diagnostic de la section 6). Elle est donc moins « hors échantillon » que les autres.
ml_tc = MLAllocator(best_model, gamma=1.0, tc_aware=True)
STRATS["ML-TC"] = backtest(lambda t: ml_tc.weights(t, estimate(window(t))[1]), "ML-TC")
# prédictions hors échantillon (évaluation du modèle) : modèle entraîné en t, appliqué sur ]t, t_suivant]
ml_eval = MLAllocator(best_model)
edges = reb_dates + [close.index[-1]]
for a, b in zip(edges[:-1], edges[1:]):
    ml_eval.fit(a); ml_eval.predict_until(a, b)
oos = pd.concat(ml_eval.oos).dropna(subset=["fwd_rel"])   # cible inconnue sur les 21 dernières séances
print("Stratégies simulées :", list(STRATS))

# %% [markdown]
# ### Stratégie adaptative (changement de stratégie au cours du temps)
# À chaque rebalancement, on adopte pour le mois suivant les poids de la stratégie
# (parmi EW, MV-D, MS-D, ERC, ML) ayant le **meilleur ratio de Sharpe sur les 63 dernières
# séances** de la période d'investissement (momentum de stratégies). Avant d'avoir 63
# séances d'historique, la stratégie par défaut est la variance minimale (la plus prudente).

# %%
CANDS = ["EW", "MV-D", "MS-D", "ERC", "ML"]
cand_ret = pd.DataFrame({k: STRATS[k][0] for k in CANDS})
choice_log = {}
def adapt_fn(t):
    hist = cand_ret.loc[:t]
    if len(hist) < 63:
        k = "MV-D"
    else:
        h = hist.iloc[-63:]
        k = ((h.mean() - RF_D) / h.std()).idxmax()
    choice_log[t] = k
    return STRATS[k][1].loc[t].values
STRATS["ADAPT"] = backtest(adapt_fn, "ADAPT")
print(pd.Series(choice_log).value_counts())

# %% [markdown]
# ## 6. Mesure de performance
# Indicateurs : rendement cumulé et annualisé, volatilité, **Sharpe**, **Sortino**,
# **max drawdown**, **Calmar**, **bêta**, **alpha de Jensen** (avec t-stat), **Treynor**,
# **tracking error**, **ratio d'information**, **M² de Modigliani**, **VaR / CVaR 95 %**
# historiques (1 jour), taux de mois gagnants vs marché, valeur finale du fonds.

# %%
mkt_r = r_all["TUNINDEX"].loc[invest_days].rename("MKT")
mix_r = (0.8 * mkt_r + 0.2 * SICAV_D).rename("MKT 80/20")   # rebalancé quotidiennement (approximation)

def metrics(rp, rm=mkt_r):
    T = len(rp); yrs = T / ANN
    cum = (1 + rp).prod() - 1; cagr = (1 + cum) ** (1 / yrs) - 1
    vol = rp.std() * np.sqrt(ANN)
    ex, exm = rp - RF_D, rm - RF_D
    sharpe = ex.mean() / rp.std() * np.sqrt(ANN)
    dd = np.sqrt((np.minimum(ex, 0) ** 2).mean()) * np.sqrt(ANN)
    sortino = ex.mean() * ANN / dd
    mdd = max_drawdown(rp)
    beta = np.cov(rp, rm)[0, 1] / rm.var()
    resid = ex - beta * exm
    a_d = resid.mean(); alpha = a_d * ANN
    # t-stat de l'alpha (régression MCO ex = a + b exm + e)
    X = np.column_stack([np.ones(T), exm.values]); coef, *_ = np.linalg.lstsq(X, ex.values, rcond=None)
    e = ex.values - X @ coef; s2 = e @ e / (T - 2); cov = s2 * np.linalg.inv(X.T @ X)
    t_alpha = coef[0] / np.sqrt(cov[0, 0]) if e.std() > 1e-9 else np.nan   # non défini si résidus nuls (MKT, MKT 80/20)
    act = rp - rm; te = act.std() * np.sqrt(ANN); ir = act.mean() * ANN / te if te > 0 else np.nan
    sig_m = rm.std() * np.sqrt(ANN)
    m2 = sharpe * sig_m + RF
    # Les indices BVMT présentent une forte autocorrélation quotidienne (cotation peu liquide) :
    # la volatilité quotidienne annualisée sous-estime le risque. On calcule aussi la volatilité
    # à partir des rendements hebdomadaires (5 séances), moins sensible à ce biais (Lo, 2002).
    rw = (1 + rp).groupby(np.arange(T) // 5).prod() - 1
    vol_w = rw.std() * np.sqrt(ANN / 5)
    sharpe_w = (cagr - RF) / vol_w
    rho1 = rp.autocorr(1)
    var95 = -np.percentile(rp, 5); cvar95 = -rp[rp <= np.percentile(rp, 5)].mean()
    mp = (1 + rp).groupby(rp.index.to_period("M")).prod(); mm = (1 + rm).groupby(rm.index.to_period("M")).prod()
    return {"Valeur finale (TND)": CAPITAL * (1 + cum), "Rendement cumulé": cum, "Rendement annualisé": cagr,
            "Volatilité": vol, "Sharpe": sharpe, "Sortino": sortino, "Max drawdown": mdd,
            "Calmar": cagr / abs(mdd), "Bêta": beta, "Alpha de Jensen": alpha, "t(alpha)": t_alpha,
            "Treynor": (cagr - RF) / beta, "Tracking error": te, "Ratio d'information": ir,
            "M²": m2, "VaR 95% (1j)": var95, "CVaR 95% (1j)": cvar95,
            "% mois > marché": (mp > mm).mean(), "Autocorr. 1j": rho1,
            "Volatilité (hebdo)": vol_w, "Sharpe (hebdo)": sharpe_w}

all_r = pd.DataFrame({"MKT": mkt_r, "MKT 80/20": mix_r, **{k: v[0] for k, v in STRATS.items()}})
table = pd.DataFrame({k: metrics(all_r[k]) for k in all_r}).T
table["Turnover moyen / mois"] = [np.nan, np.nan] + [STRATS[k][2].iloc[1:].mean() for k in STRATS]
pct = ["Rendement cumulé", "Rendement annualisé", "Volatilité", "Max drawdown", "Alpha de Jensen",
       "Treynor", "Tracking error", "M²", "VaR 95% (1j)", "CVaR 95% (1j)", "% mois > marché", "Turnover moyen / mois", "Volatilité (hebdo)"]
display(table.style.format("{:.2%}", subset=pct).format("{:,.0f}", subset=["Valeur finale (TND)"])
        .format("{:.2f}", subset=["Sharpe", "Sortino", "Calmar", "Bêta", "t(alpha)", "Ratio d'information", "Autocorr. 1j", "Sharpe (hebdo)"]))
table.to_csv(RES / "performance_globale.csv")

# %%
# Décomposition par sous-période
def sub_table(start, end):
    sl = all_r.loc[start:end]
    return pd.DataFrame({k: {"Rendement": (1 + sl[k]).prod() - 1,
                             "Volatilité": sl[k].std() * np.sqrt(ANN),
                             "Sharpe": (sl[k].mean() - RF_D) / sl[k].std() * np.sqrt(ANN),
                             "Max DD": max_drawdown(sl[k])} for k in sl}).T
sub25, sub26 = sub_table("2025-01-01", "2025-12-31"), sub_table("2026-01-01", "2026-12-31")
display(pd.concat({"2025": sub25, "2026 (au 17/06)": sub26}, axis=1).round(3))
pd.concat({"2025": sub25, "2026": sub26}, axis=1).to_csv(RES / "performance_sous_periodes.csv")

# %%
# Courbes de valeur du fonds
STYLE = {"MKT": (INK, "-", 2.4), "MKT 80/20": (INK2, "--", 1.8), "EW": (PALETTE[3], "-", 1.4),
         "MS-S": (PALETTE[4], "-", 1.4), "MV-D": (PALETTE[2], "-", 1.6), "MS-D": (PALETTE[1], "-", 1.6),
         "ERC": (PALETTE[6], "-", 1.4), "ML": (PALETTE[0], "-", 2.4), "ADAPT": (PALETTE[7], "-", 1.6),
         "ML-TC": (PALETTE[5], "-", 2.0)}
val = CAPITAL * (1 + all_r).cumprod()
fig, ax = plt.subplots(figsize=(10, 5.2))
for k in val:
    c, ls, lw = STYLE[k]
    ax.plot(val.index, val[k] / 1e6, color=c, ls=ls, lw=lw, label=f"{k} : {val[k].iloc[-1] / 1e6:.3f} M")
# légende triée par valeur finale (valeurs finales en millions de TND)
hl = sorted(zip(*ax.get_legend_handles_labels()), key=lambda x: -float(x[1].split(": ")[1][:-2]))
ax.legend([h for h, _ in hl], [l for _, l in hl], ncol=2, fontsize=8, loc="upper left", title="Valeur finale", title_fontsize=8)
ax.set_ylabel("Valeur du fonds (millions TND)")
ax.set_xlim(val.index[0], val.index[-1])
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
ax.set_title("Évolution d'un fonds de 1 000 000 TND — 02/01/2025 au 17/06/2026", loc="left")
savefig(fig, "fig_valeur_fonds"); plt.show()

# %%
# Drawdowns
fig, ax = plt.subplots(figsize=(10, 3.6))
for k in ["MKT", "MKT 80/20", "MV-D", "ML", "ML-TC"]:
    c, ls, lw = STYLE[k]; w = (1 + all_r[k]).cumprod()
    ax.plot(w.index, (w / w.cummax() - 1), color=c, ls=ls, lw=1.6, label=k)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1%}"))
ax.set_ylabel("Drawdown"); ax.legend(ncol=5, fontsize=8, loc="lower left")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
ax.set_title("Pertes depuis le plus-haut (drawdowns)", loc="left")
savefig(fig, "fig_drawdowns"); plt.show()

# %%
# Rendement / risque réalisés
fig, ax = plt.subplots(figsize=(7.5, 5))
for k in table.index:
    c, _, _ = STYLE[k]
    ax.scatter(table.loc[k, "Volatilité"], table.loc[k, "Rendement annualisé"], s=80, color=c, edgecolor="white", lw=1.5, zorder=3)
    ax.annotate(k, (table.loc[k, "Volatilité"], table.loc[k, "Rendement annualisé"]), xytext=(6, 3), textcoords="offset points", fontsize=8.5)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1%}"))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
ax.set_xlabel("Volatilité annualisée réalisée"); ax.set_ylabel("Rendement annualisé réalisé")
ax.set_title("Couple rendement / risque réalisé (hors échantillon)", loc="left")
savefig(fig, "fig_rendement_risque"); plt.show()

# %%
# Allocation dans le temps : stratégie ML (part du fonds total, SICAV incluse)
def plot_weights(key, fname, title):
    W = STRATS[key][1] * (1 - W_SICAV)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(W)); bottom = np.zeros(len(W))
    for s in SECTEURS:
        ax.bar(x, W[s], bottom=bottom, color=COLOR[s], width=0.85, edgecolor="white", lw=1, label=LABELS[s])
        bottom += W[s].values
    ax.bar(x, W_SICAV, bottom=bottom, color="#d9d9d9", width=0.85, edgecolor="white", lw=1, label="SICAV obligataires")
    ax.set_xticks(x); ax.set_xticklabels([d.strftime("%m/%y") for d in W.index], rotation=45, fontsize=8)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}")); ax.set_ylim(0, 1)
    ax.legend(ncol=5, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.18)); ax.grid(axis="x")
    ax.set_title(title, loc="left"); ax.set_ylabel("Part du fonds")
    savefig(fig, fname); plt.show()
plot_weights("ML", "fig_poids_ml", "Allocation décidée à chaque rebalancement — stratégie ML")
plot_weights("ML-TC", "fig_poids_mltc", "Allocation décidée à chaque rebalancement — stratégie ML-TC (coûts intégrés)")
plot_weights("MV-D", "fig_poids_mvd", "Allocation décidée à chaque rebalancement — Markowitz variance minimale dynamique")

# %% [markdown]
# ## 7. Évaluation du modèle de machine learning hors échantillon

# %%
ml_log = pd.DataFrame(ml.log).set_index("date")
oos_auc = roc_auc_score(oos.y, oos.p)
oos_acc = accuracy_score(oos.y, oos.p > 0.5)
oos_ic = spearmanr(oos.p, oos.fwd_rel).correlation
# IC mensuel (date de rebalancement uniquement, observations indépendantes)
ic_m = oos[oos.date.isin(reb_dates)].groupby("date").apply(lambda g: spearmanr(g.p, g.fwd_rel).correlation)
# Rendement relatif moyen à 21 j des secteurs prédits « gagnants » vs « perdants »
oos["rang"] = oos.groupby("date")["p"].rank(ascending=False)
top = oos[oos.rang <= 3].fwd_rel.mean(); bot = oos[oos.rang >= 6].fwd_rel.mean()
ml_eval_tab = pd.Series({"AUC hors échantillon": oos_auc, "Accuracy hors échantillon": oos_acc,
                         "IC (Spearman) quotidien poolé": oos_ic, "IC mensuel moyen": ic_m.mean(),
                         "% mois IC > 0": (ic_m > 0).mean(),
                         "Rdt rel. 21j top-3 prédits": top, "Rdt rel. 21j bottom-3 prédits": bot,
                         "Nb observations": len(oos)})
display(ml_eval_tab.round(4))
ml_eval_tab.to_csv(RES / "ml_evaluation_oos.csv")
# comparaison des 3 modèles hors échantillon (information non utilisée pour le choix)
cmp = {}
for name in make_models():
    a = MLAllocator(name)
    for x0, x1 in zip(edges[:-1], edges[1:]):
        a.fit(x0); a.predict_until(x0, x1)
    o = pd.concat(a.oos).dropna(subset=["fwd_rel"])
    cmp[name] = {"AUC OOS": roc_auc_score(o.y, o.p), "IC OOS": spearmanr(o.p, o.fwd_rel).correlation}
cmp = pd.DataFrame(cmp).T; display(cmp.round(3)); cmp.to_csv(RES / "ml_comparaison_oos.csv")

# %%
# Importance des variables (permutation, modèle final entraîné sur toute l'histoire disponible au dernier rebalancement)
final_tr = panel[panel.pos + H <= pos[reb_dates[-1]]]
fm = make_models()[best_model].fit(final_tr[FEATS], final_tr.y)
pi = permutation_importance(fm, final_tr[FEATS], final_tr.y, scoring="roc_auc", n_repeats=10, random_state=SEED)
imp = pd.Series(pi.importances_mean, index=FEATS).sort_values()
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.barh(imp.index, imp.values, color=PALETTE[0], height=0.6)
ax.set_xlabel("Baisse d'AUC quand la variable est permutée"); ax.grid(axis="y")
ax.set_title(f"Importance des variables — {best_model}", loc="left")
savefig(fig, "fig_importance_variables"); plt.show()
imp.to_csv(RES / "ml_importance.csv")

fig, ax = plt.subplots(figsize=(9, 3.2))
ax.bar(ic_m.index, ic_m.values, width=18, color=[PALETTE[0] if v > 0 else PALETTE[7] for v in ic_m.values])
ax.plot(ml_log.index, ml_log.IC, color=INK, lw=1.6, label="IC utilisé dans la règle de Grinold (borné [0 ; 0,2])")
ax.axhline(0, color=INK2, lw=0.8); ax.legend(fontsize=8, loc="lower left")
ax.set_ylabel("IC de Spearman"); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
ax.set_title("Pouvoir prédictif mensuel du modèle (barres) et IC utilisé", loc="left")
savefig(fig, "fig_ic_mensuel"); plt.show()

# %% [markdown]
# ## 8. Analyses de sensibilité (robustesse)
# Les résultats d'un backtest dépendent des hypothèses. On fait varier :
# l'aversion au risque γ de la stratégie ML, les coûts de transaction et le rendement des SICAV.

# %%
sens = []
for g in [0.5, 1, 2, 5]:
    a = MLAllocator(best_model, gamma=g)
    r_, _, t_ = backtest(lambda t: a.weights(t, estimate(window(t))[1]), f"ML γ={g}")
    m = metrics(r_); sens.append({"Test": f"ML, γ = {g}", "Rendement cumulé": m["Rendement cumulé"],
                                  "Sharpe": m["Sharpe"], "Alpha de Jensen": m["Alpha de Jensen"], "Max drawdown": m["Max drawdown"]})
for tc in [0.0, 0.008]:
    a = MLAllocator(best_model)
    r_, _, _ = backtest(lambda t: a.weights(t, estimate(window(t))[1]), "ML", tc=tc)
    m = metrics(r_); sens.append({"Test": f"ML, coûts = {tc:.1%}", "Rendement cumulé": m["Rendement cumulé"],
                                  "Sharpe": m["Sharpe"], "Alpha de Jensen": m["Alpha de Jensen"], "Max drawdown": m["Max drawdown"]})
sens = pd.DataFrame(sens).set_index("Test")
display(sens.round(4)); sens.to_csv(RES / "sensibilite.csv")
# Impact du rendement SICAV (approximation linéaire : 20 % × écart de taux × durée)
yrs = len(invest_days) / ANN
for rate in [0.06, 0.08]:
    print(f"SICAV à {rate:.0%} : impact ≈ {W_SICAV * ((1 + rate) ** yrs - (1 + SICAV_RATE) ** yrs):+.2%} sur le rendement cumulé du fonds")

# %% [markdown]
# ## 9. Avons-nous fait mieux que le marché ?

# %%
mk = table.loc["MKT"]
verdict = pd.DataFrame({
    "Rdt cumulé": table["Rendement cumulé"], "Écart vs MKT": table["Rendement cumulé"] - mk["Rendement cumulé"],
    "Sharpe": table["Sharpe"], "Sharpe > MKT": table["Sharpe"] > mk["Sharpe"],
    "Alpha": table["Alpha de Jensen"], "t(alpha)": table["t(alpha)"],
    "Max DD": table["Max drawdown"], "DD moins profond": table["Max drawdown"] > mk["Max drawdown"]})
display(verdict.round(3)); verdict.to_csv(RES / "verdict.csv")

# Export des résultats clés pour le rapport
key = {"table": table.to_dict(orient="index"), "sub25": sub25.to_dict(orient="index"),
       "sub26": sub26.to_dict(orient="index"), "best_model": best_model, "ic_2024": ic_2024,
       "cv": cv_summary.round(4).to_dict(), "ml_oos": ml_eval_tab.to_dict(), "cmp": cmp.to_dict(orient="index"),
       "sens": sens.to_dict(orient="index"), "choice": pd.Series(choice_log).astype(str).to_dict(),
       "w_2024": poids_2024.to_dict(), "prof24": prof24.to_dict(orient="index"), "avg_corr": avg_corr,
       "ml_weights": (STRATS["ML"][1]).round(4).astype(float).to_dict(orient="index"),
       "mltc_weights": (STRATS["ML-TC"][1]).round(4).astype(float).to_dict(orient="index"),
       "mvd_weights": (STRATS["MV-D"][1]).round(4).astype(float).to_dict(orient="index"),
       "importance": imp.to_dict(), "ic_m": ic_m.to_dict(), "n_reb": len(reb_dates)}
def jsonable(o):
    if isinstance(o, dict):
        return {(" | ".join(map(str, k)) if isinstance(k, tuple) else str(k)): jsonable(v) for k, v in o.items()}
    return o
with open(RES / "resultats_cles.json", "w") as f:
    json.dump(jsonable(key), f, default=str, indent=1, ensure_ascii=False)
print("Résultats exportés dans", RES)

# %% [markdown]
# ## 10. Conclusion
# Voir le rapport LaTeX pour l'interprétation détaillée. Points de méthode à retenir :
# * toutes les décisions sont prises avec l'information disponible à la date de décision
#   (fenêtres glissantes, ré-entraînement mensuel, validation purgée) ;
# * la comparaison au marché doit tenir compte de la poche SICAV imposée : le bêta du fonds
#   est structurellement < 1, d'où l'importance des mesures ajustées du risque (Sharpe, alpha, M²)
#   et du benchmark 80/20 ;
# * la durée d'évaluation (≈ 18 mois) est courte : les t-statistiques de l'alpha indiquent si
#   les écarts sont statistiquement significatifs ou non.
