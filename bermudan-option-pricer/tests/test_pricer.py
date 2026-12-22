"""Tests unitaires du moteur d'évaluation (pytest)."""
import os
import sys
from math import exp

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bermudan_pricer import (black_scholes, etapes_exercice, frontiere_exercice,  # noqa: E402
                             grecques_arbre, parametres_crr, prix_binomial, prix_lsm)

S0, K, RF, SIGMA, T = 50.0, 52.0, 0.10, 0.30, 1.0


def test_parametres_crr():
    par = parametres_crr(RF, SIGMA, T, 4)
    assert par.u * par.d == pytest.approx(1.0)
    assert par.p == pytest.approx((par.r - par.d) / (par.u - par.d))
    assert 0 < par.p < 1


def test_exemple_numerique_rapport():
    """Valeurs de l'arbre à 4 périodes présentées dans le rapport."""
    assert prix_binomial(S0, K, RF, SIGMA, T, 4, "put", "europeen").prix == pytest.approx(4.3635, abs=1e-4)
    assert prix_binomial(S0, K, RF, SIGMA, T, 4, "put", "bermudien", [0.5, 1]).prix == pytest.approx(4.8593, abs=1e-4)
    assert prix_binomial(S0, K, RF, SIGMA, T, 4, "put", "americain").prix == pytest.approx(5.1270, abs=1e-4)


def test_exemple_put_americain_arbre_deux_periodes():
    """Put américain S=50, K=52, u=1.2, d=0.8, rf=5 %, deux périodes d'un an : 5.0894.
    (u = 1.2 n'est pas exactement CRR ; on vérifie avec un arbre construit à la main.)"""
    u, d, r = 1.2, 0.8, exp(0.05)
    p = (r - d) / (u - d)
    Puu, Pud, Pdd = max(52 - 72, 0), max(52 - 48, 0), max(52 - 32, 0)
    Pu = max((p * Puu + (1 - p) * Pud) / r, 52 - 60)
    Pd = max((p * Pud + (1 - p) * Pdd) / r, 52 - 40)
    P0 = max((p * Pu + (1 - p) * Pd) / r, 52 - 50)
    assert P0 == pytest.approx(5.0894, abs=1e-3)


@pytest.mark.parametrize("type_option", ["call", "put"])
def test_convergence_black_scholes(type_option):
    prix = prix_binomial(S0, K, RF, SIGMA, T, 2000, type_option, "europeen").prix
    assert prix == pytest.approx(black_scholes(S0, K, RF, SIGMA, T, type_option), abs=5e-3)


def test_parite_call_put_europeenne():
    c = prix_binomial(S0, K, RF, SIGMA, T, 500, "call", "europeen").prix
    p = prix_binomial(S0, K, RF, SIGMA, T, 500, "put", "europeen").prix
    assert c - p == pytest.approx(S0 - K * exp(-RF * T), abs=1e-10)


def test_ordre_europeen_bermudien_americain():
    for n in (4, 50, 400):
        e = prix_binomial(S0, K, RF, SIGMA, T, n, "put", "europeen").prix
        b = prix_binomial(S0, K, RF, SIGMA, T, n, "put", "bermudien", [0.5, 1]).prix
        a = prix_binomial(S0, K, RF, SIGMA, T, n, "put", "americain").prix
        assert e <= b + 1e-12 <= a + 2e-12


def test_bermudien_cas_limites():
    n = 12
    dates_toutes = [i * T / n for i in range(n + 1)]
    a = prix_binomial(S0, K, RF, SIGMA, T, n, "put", "americain").prix
    b = prix_binomial(S0, K, RF, SIGMA, T, n, "put", "bermudien", dates_toutes).prix
    e = prix_binomial(S0, K, RF, SIGMA, T, n, "put", "europeen").prix
    b_ech = prix_binomial(S0, K, RF, SIGMA, T, n, "put", "bermudien", [T]).prix
    assert b == pytest.approx(a)
    assert b_ech == pytest.approx(e)


def test_call_sans_dividende_jamais_exerce_avant_echeance():
    e = prix_binomial(S0, K, RF, SIGMA, T, 300, "call", "europeen").prix
    a = prix_binomial(S0, K, RF, SIGMA, T, 300, "call", "americain").prix
    assert a == pytest.approx(e)


def test_etapes_exercice():
    m = etapes_exercice("bermudien", 4, 1.0, [0.5])
    assert m.tolist() == [False, False, True, False, True]
    with pytest.raises(ValueError):
        etapes_exercice("bermudien", 4, 1.0, None)


def test_grecques_signes_put():
    g = grecques_arbre(S0, K, RF, SIGMA, T, 300, "put", "bermudien", [0.5, 1])
    assert -1 < g["delta"] < 0
    assert g["gamma"] > 0


def test_frontiere_americaine_croissante():
    t, s = frontiere_exercice(S0, K, RF, SIGMA, T, 400, "put", "americain")
    s = s[~np.isnan(s)]
    # la frontière discrète est en escalier : on vérifie la tendance croissante
    assert s[0] < s[len(s) // 2] < s[-1] == K


def test_lsm_proche_de_l_arbre():
    arbre = prix_binomial(S0, K, RF, SIGMA, T, 1000, "put", "bermudien", [0.5, 1]).prix
    v, se = prix_lsm(S0, K, RF, SIGMA, T, [0.5, 1], "put", nb_chemins=200_000, graine=1)
    assert abs(v - arbre) < 4 * se + 0.01
