"""
bermudan_pricer.py
==================

Moteur d'évaluation d'options vanilles à exercice européen, bermudien ou
américain dans le modèle binomial de Cox, Ross et Rubinstein (CRR).

Notations (identiques à celles du rapport) :
    S      : cours actuel du sous-jacent (S0)
    K      : prix d'exercice
    rf     : taux sans risque annuel (composition continue)
    sigma  : volatilité annuelle du sous-jacent
    T      : maturité (en années)
    n      : nombre de sous-périodes, dt = T / n
    u, d   : coefficients multiplicateurs de hausse et de baisse
             u = exp(sigma * sqrt(dt)),  d = 1 / u
    r      : facteur de capitalisation sur une période, r = exp(rf * dt)
    p      : probabilité neutre au risque, p = (r - d) / (u - d)

Un seul algorithme d'induction arrière traite les trois styles d'exercice :
seul change l'ensemble des dates auxquelles le détenteur peut exercer.

    européen  : exercice uniquement à l'échéance (étape n)
    bermudien : exercice aux dates t_1 < t_2 < ... < t_m = T fixées au contrat
    américain : exercice à toutes les étapes 0, 1, ..., n

Le module contient aussi :
    - la formule de Black et Scholes (référence pour la convergence) ;
    - un estimateur Monte Carlo de Longstaff-Schwartz (LSM) pour les
      options bermudiennes ;
    - les grecques (delta, gamma, thêta) lues directement dans l'arbre ;
    - la frontière d'exercice optimal.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import erf, exp, log, sqrt
from typing import Iterable, Sequence

import numpy as np

__all__ = [
    "ParametresCRR",
    "parametres_crr",
    "etapes_exercice",
    "payoff",
    "ResultatArbre",
    "prix_binomial",
    "black_scholes",
    "grecques_arbre",
    "frontiere_exercice",
    "prix_lsm",
]


# ---------------------------------------------------------------------------
# 1. Paramètres du modèle CRR
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ParametresCRR:
    dt: float  # longueur d'une sous-période
    u: float   # coefficient de hausse
    d: float   # coefficient de baisse
    r: float   # facteur de capitalisation sur dt : exp(rf * dt)
    p: float   # probabilité neutre au risque


def parametres_crr(rf: float, sigma: float, T: float, n: int, q: float = 0.0) -> ParametresCRR:
    """Calcule dt, u, d, r et p selon Cox-Ross-Rubinstein.

    q est un éventuel taux de dividende continu (0 par défaut) :
    p = (exp((rf - q) dt) - d) / (u - d).
    """
    if n < 1:
        raise ValueError("n doit être >= 1")
    if sigma <= 0 or T <= 0:
        raise ValueError("sigma et T doivent être strictement positifs")
    dt = T / n
    u = exp(sigma * sqrt(dt))
    d = 1.0 / u
    r = exp(rf * dt)
    p = (exp((rf - q) * dt) - d) / (u - d)
    if not 0.0 < p < 1.0:
        raise ValueError(f"p = {p:.4f} hors de ]0,1[ : opportunité d'arbitrage, augmenter n")
    return ParametresCRR(dt, u, d, r, p)


def payoff(S, K: float, type_option: str):
    """Valeur intrinsèque : max(0, S - K) pour un call, max(0, K - S) pour un put."""
    S = np.asarray(S, dtype=float)
    if type_option == "call":
        return np.maximum(S - K, 0.0)
    if type_option == "put":
        return np.maximum(K - S, 0.0)
    raise ValueError("type_option doit valoir 'call' ou 'put'")


def etapes_exercice(
    style: str,
    n: int,
    T: float,
    dates_exercice: Iterable[float] | None = None,
) -> np.ndarray:
    """Renvoie un vecteur booléen de taille n+1 : True si l'exercice est
    autorisé à l'étape i (date t_i = i * dt).

    Pour le style bermudien, chaque date d'exercice (en années) est placée sur
    l'étape la plus proche de l'arbre ; l'échéance T est toujours incluse.
    """
    autorise = np.zeros(n + 1, dtype=bool)
    style = style.lower()
    if style in ("europeen", "européen", "european"):
        autorise[n] = True
    elif style in ("americain", "américain", "american"):
        autorise[:] = True
    elif style in ("bermudien", "bermudan"):
        if dates_exercice is None:
            raise ValueError("une option bermudienne exige des dates d'exercice")
        dt = T / n
        for t in dates_exercice:
            if not 0.0 <= t <= T + 1e-12:
                raise ValueError(f"date d'exercice {t} hors de [0, T]")
            autorise[int(round(t / dt))] = True  # nœud le plus proche
        autorise[n] = True
    else:
        raise ValueError("style doit valoir 'europeen', 'bermudien' ou 'americain'")
    return autorise


# ---------------------------------------------------------------------------
# 2. Pricer binomial générique (induction arrière)
# ---------------------------------------------------------------------------
@dataclass
class ResultatArbre:
    prix: float
    params: ParametresCRR
    exercice_autorise: np.ndarray            # booléen, taille n+1
    S: list[np.ndarray] | None = None        # S[i][j] = S0 u^j d^(i-j)
    V: list[np.ndarray] | None = None        # valeur de l'option au nœud (i, j)
    continuation: list[np.ndarray] | None = None  # valeur de détention
    exerce: list[np.ndarray] | None = None   # True si exercice optimal au nœud


def prix_binomial(
    S: float,
    K: float,
    rf: float,
    sigma: float,
    T: float,
    n: int,
    type_option: str = "put",
    style: str = "bermudien",
    dates_exercice: Sequence[float] | None = None,
    q: float = 0.0,
    garder_arbre: bool = False,
) -> ResultatArbre:
    """Évalue une option européenne, bermudienne ou américaine par l'arbre CRR.

    À chaque nœud (i, j) on calcule la valeur de continuation
        V_cont(i, j) = (1/r) [ p V(i+1, j+1) + (1 - p) V(i+1, j) ]
    puis, si l'exercice est autorisé à l'étape i,
        V(i, j) = max( payoff(S(i, j)), V_cont(i, j) ).
    """
    par = parametres_crr(rf, sigma, T, n, q)
    autorise = etapes_exercice(style, n, T, dates_exercice)
    actu = 1.0 / par.r

    j = np.arange(n + 1)
    S_n = S * par.u ** j * par.d ** (n - j)
    V = payoff(S_n, K, type_option)

    if garder_arbre:
        arbre_S = [None] * (n + 1)
        arbre_V = [None] * (n + 1)
        arbre_C = [None] * (n + 1)
        arbre_X = [None] * (n + 1)
        arbre_S[n], arbre_V[n] = S_n, V.copy()
        arbre_C[n] = np.full(n + 1, np.nan)
        arbre_X[n] = (V > 0) & autorise[n]

    for i in range(n - 1, -1, -1):
        j = np.arange(i + 1)
        S_i = S * par.u ** j * par.d ** (i - j)
        cont = actu * (par.p * V[1 : i + 2] + (1.0 - par.p) * V[0 : i + 1])
        if autorise[i]:
            intr = payoff(S_i, K, type_option)
            exerce = intr > cont
            V = np.where(exerce, intr, cont)
        else:
            exerce = np.zeros(i + 1, dtype=bool)
            V = cont
        if garder_arbre:
            arbre_S[i], arbre_V[i], arbre_C[i], arbre_X[i] = S_i, V.copy(), cont, exerce

    res = ResultatArbre(prix=float(V[0]), params=par, exercice_autorise=autorise)
    if garder_arbre:
        res.S, res.V, res.continuation, res.exerce = arbre_S, arbre_V, arbre_C, arbre_X
    return res


# ---------------------------------------------------------------------------
# 3. Black et Scholes (référence européenne)
# ---------------------------------------------------------------------------
def _N(x: float) -> float:
    """Fonction de répartition de la loi normale centrée réduite."""
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def black_scholes(S: float, K: float, rf: float, sigma: float, T: float,
                  type_option: str = "put", q: float = 0.0) -> float:
    """c = S e^{-qT} N(d1) - K e^{-rf T} N(d2) ; p = K e^{-rf T} N(-d2) - S e^{-qT} N(-d1)."""
    d1 = (log(S / K) + (rf - q + 0.5 * sigma**2) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    if type_option == "call":
        return S * exp(-q * T) * _N(d1) - K * exp(-rf * T) * _N(d2)
    return K * exp(-rf * T) * _N(-d2) - S * exp(-q * T) * _N(-d1)


# ---------------------------------------------------------------------------
# 4. Grecques lues dans l'arbre
# ---------------------------------------------------------------------------
def grecques_arbre(S: float, K: float, rf: float, sigma: float, T: float, n: int,
                   type_option: str = "put", style: str = "bermudien",
                   dates_exercice: Sequence[float] | None = None) -> dict:
    """Delta, gamma et thêta estimés à partir des nœuds des étapes 1 et 2.

        Delta = (V_u - V_d) / (S u - S d)
        Gamma = [ (V_uu - V_ud)/(S_uu - S_ud) - (V_ud - V_dd)/(S_ud - S_dd) ] / h,
                h = (S_uu - S_dd) / 2
        Thêta = (V_ud - V_0) / (2 dt)     (par an ; ud = 1 donc S_ud = S0)
    """
    res = prix_binomial(S, K, rf, sigma, T, n, type_option, style, dates_exercice,
                        garder_arbre=True)
    Sv, Vv, dt = res.S, res.V, res.params.dt
    delta = (Vv[1][1] - Vv[1][0]) / (Sv[1][1] - Sv[1][0])
    delta_haut = (Vv[2][2] - Vv[2][1]) / (Sv[2][2] - Sv[2][1])
    delta_bas = (Vv[2][1] - Vv[2][0]) / (Sv[2][1] - Sv[2][0])
    h = 0.5 * (Sv[2][2] - Sv[2][0])
    gamma = (delta_haut - delta_bas) / h
    theta = (Vv[2][1] - Vv[0][0]) / (2.0 * dt)
    return {"prix": res.prix, "delta": float(delta), "gamma": float(gamma), "theta": float(theta)}


# ---------------------------------------------------------------------------
# 5. Frontière d'exercice optimal
# ---------------------------------------------------------------------------
def frontiere_exercice(S: float, K: float, rf: float, sigma: float, T: float, n: int,
                       type_option: str = "put", style: str = "americain",
                       dates_exercice: Sequence[float] | None = None):
    """Pour chaque étape où l'exercice est autorisé, renvoie le cours critique S*(t) :
    le plus grand cours (put) ou le plus petit cours (call) pour lequel exercer est optimal.

    Renvoie deux tableaux (t, S*) ; S* vaut NaN si aucun nœud n'est exercé.
    """
    res = prix_binomial(S, K, rf, sigma, T, n, type_option, style, dates_exercice,
                        garder_arbre=True)
    t, s_crit = [], []
    for i in range(n):  # l'échéance est traitée à part (S* = K)
        if not res.exercice_autorise[i]:
            continue
        ex = res.exerce[i]
        t.append(i * res.params.dt)
        if ex.any():
            s_crit.append(res.S[i][ex].max() if type_option == "put" else res.S[i][ex].min())
        else:
            s_crit.append(np.nan)
    t.append(T)
    s_crit.append(K)
    return np.array(t), np.array(s_crit)


# ---------------------------------------------------------------------------
# 6. Monte Carlo de Longstaff-Schwartz (benchmark)
# ---------------------------------------------------------------------------
def prix_lsm(S: float, K: float, rf: float, sigma: float, T: float,
             dates_exercice: Sequence[float], type_option: str = "put",
             nb_chemins: int = 100_000, degre: int = 3, graine: int | None = 42,
             q: float = 0.0) -> tuple[float, float]:
    """Prix d'une option bermudienne par la méthode de Longstaff-Schwartz (2001).

    1. Simulation de chemins du mouvement brownien géométrique, sous la
       probabilité neutre au risque, aux seules dates d'exercice (variables
       antithétiques).
    2. Induction arrière : à chaque date, régression des flux futurs actualisés
       sur un polynôme en S/K (chemins dans la monnaie uniquement), ce qui
       estime la valeur de continuation ; on exerce si payoff > estimation.
    3. Prix = moyenne des flux actualisés obtenus avec cette règle d'exercice.

    Renvoie (prix, erreur standard).
    """
    rng = np.random.default_rng(graine)
    dates = np.array(sorted(set(float(t) for t in dates_exercice) | {float(T)}))
    dates = dates[dates > 0]
    m = len(dates)
    pas = np.diff(np.concatenate(([0.0], dates)))

    moitie = nb_chemins // 2
    Z = rng.standard_normal((moitie, m))
    Z = np.vstack([Z, -Z])  # antithétiques
    incr = (rf - q - 0.5 * sigma**2) * pas + sigma * np.sqrt(pas) * Z
    chemins = S * np.exp(np.cumsum(incr, axis=1))  # shape (N, m)

    flux = payoff(chemins[:, -1], K, type_option)  # flux à la date de sortie
    t_sortie = np.full(len(flux), dates[-1])

    for k in range(m - 2, -1, -1):
        S_k = chemins[:, k]
        intr = payoff(S_k, K, type_option)
        itm = intr > 0
        if itm.sum() <= degre + 1:
            continue
        actu = np.exp(-rf * (t_sortie[itm] - dates[k]))
        y = flux[itm] * actu
        x = S_k[itm] / K
        coeffs = np.polyfit(x, y, degre)
        cont = np.polyval(coeffs, x)
        exerce = intr[itm] > cont
        idx = np.where(itm)[0][exerce]
        flux[idx] = intr[idx]
        t_sortie[idx] = dates[k]

    valeurs = flux * np.exp(-rf * t_sortie)
    # erreur standard en tenant compte de l'appariement antithétique
    paires = 0.5 * (valeurs[:moitie] + valeurs[moitie:])
    return float(valeurs.mean()), float(paires.std(ddof=1) / sqrt(moitie))
