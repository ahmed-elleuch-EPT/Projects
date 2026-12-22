"""
main.py : application numérique complète du projet « Option bermudienne ».

Exécution :  python main.py
Produit dans le terminal toutes les valeurs citées dans le rapport et
enregistre les figures dans le dossier ./figures.
"""

from __future__ import annotations

import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bermudan_pricer import (black_scholes, frontiere_exercice, grecques_arbre,
                             prix_binomial, prix_lsm)

# ---------------------------------------------------------------------------
# Données de l'exemple (put bermudien)
# ---------------------------------------------------------------------------
S0 = 50.0        # cours actuel de l'action
K = 52.0         # prix d'exercice
RF = 0.10        # taux sans risque annuel continu
SIGMA = 0.30     # volatilité annuelle
T = 1.0          # maturité : 1 an
N_EX = 4         # arbre de l'exemple manuel : 4 périodes de 3 mois
DATES = [0.5, 1.0]  # dates d'exercice bermudiennes : dans 6 mois et à l'échéance
TYPE = "put"

DOSSIER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(DOSSIER, exist_ok=True)

# Style graphique sobre (palette catégorielle validée, encre de texte neutre)
BLEU, ORANGE, VERT_EAU = "#257de0", "#f47230", "#00b894"
TEXTE, TEXTE2, GRILLE = "#191919", "#666666", "#e6e6e6"
COULEURS = {"europeen": BLEU, "bermudien": ORANGE, "americain": VERT_EAU}
NOMS = {"europeen": "Européenne", "bermudien": "Bermudienne", "americain": "Américaine"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": TEXTE, "xtick.color": TEXTE2, "ytick.color": TEXTE2,
    "axes.grid": True, "grid.color": GRILLE, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def sauver(fig, nom):
    chemin = os.path.join(DOSSIER, nom)
    fig.savefig(chemin, facecolor="white")
    plt.close(fig)
    print(f"   -> figure enregistrée : figures/{nom}")


def titre(txt):
    print("\n" + "=" * 78 + f"\n{txt}\n" + "=" * 78)


# ---------------------------------------------------------------------------
# 1. Exemple numérique : arbre à 4 périodes
# ---------------------------------------------------------------------------
def exemple_numerique():
    titre("1. EXEMPLE NUMÉRIQUE : put bermudien, arbre CRR à 4 périodes")
    res = {st: prix_binomial(S0, K, RF, SIGMA, T, N_EX, TYPE, st,
                             DATES if st == "bermudien" else None, garder_arbre=True)
           for st in ("europeen", "bermudien", "americain")}
    par = res["bermudien"].params
    print(f"dt = {par.dt:.4f}  u = {par.u:.4f}  d = {par.d:.4f}  "
          f"r = e^(rf dt) = {par.r:.4f}  p = {par.p:.4f}  1-p = {1 - par.p:.4f}")

    b = res["bermudien"]
    print("\nArbre du sous-jacent S(i,j) et du put bermudien V(i,j)  (* = exercice)")
    for i in range(N_EX + 1):
        lig = []
        for j in range(i, -1, -1):
            mark = "*" if b.exerce[i][j] and (i < N_EX) else ""
            cont = b.continuation[i][j]
            txt = f"S={b.S[i][j]:7.4f} V={b.V[i][j]:7.4f}{mark}"
            if b.exercice_autorise[i] and i < N_EX:
                txt += f" (cont={cont:.4f}, exer={max(K - b.S[i][j], 0):.4f})"
            lig.append(txt)
        dat = "date d'exercice" if b.exercice_autorise[i] else ""
        print(f" t={i * par.dt:4.2f} {dat}")
        for l in lig:
            print("     " + l)

    print("\nComparaison des trois styles (même arbre, n = 4) :")
    for st, r in res.items():
        print(f"   {NOMS[st]:<12}: {r.prix:.4f}")
    print(f"   Black-Scholes (put européen) : {black_scholes(S0, K, RF, SIGMA, T, TYPE):.4f}")
    print(f"   Prime de l'option bermudienne sur l'européenne : "
          f"{res['bermudien'].prix - res['europeen'].prix:.4f}")
    dessiner_arbre(res["bermudien"], res["europeen"])
    return res


def dessiner_arbre(b, e):
    """Arbre binomial annoté : S, valeur bermudienne, nœuds exercés."""
    n, dt = len(b.S) - 1, b.params.dt
    fig, ax = plt.subplots(figsize=(11, 6.6))
    ax.grid(False)
    ax.set_axis_off()
    for i in range(n + 1):
        if b.exercice_autorise[i] and i > 0:
            ax.axvspan(i - 0.42, i + 0.42, color=ORANGE, alpha=0.08, lw=0)
            ax.text(i, n + 1.05, "date d'exercice", ha="center", color=ORANGE,
                    fontsize=10, fontweight="bold")
        ax.text(i, -n - 1.25, f"t = {i * dt:.2f}", ha="center", color=TEXTE2, fontsize=10)
    for i in range(n):
        for j in range(i + 1):
            y = 2 * j - i
            for dj in (0, 1):
                ax.plot([i, i + 1], [y, 2 * (j + dj) - (i + 1)], color="#c8c8c8",
                        lw=1.2, zorder=1)
    for i in range(n + 1):
        for j in range(i + 1):
            y = 2 * j - i
            ex = bool(b.exerce[i][j]) and i < n
            diff = abs(b.V[i][j] - e.V[i][j]) > 1e-9
            fc = "#fde3d5" if ex else "white"
            ec = ORANGE if ex else "#9a9a9a"
            ax.add_patch(plt.matplotlib.patches.FancyBboxPatch(
                (i - 0.36, y - 0.52), 0.72, 1.04, boxstyle="round,pad=0.02,rounding_size=0.08",
                fc=fc, ec=ec, lw=1.6 if ex else 1.0, zorder=2))
            ax.text(i, y + 0.2, f"S = {b.S[i][j]:.2f}", ha="center", va="center",
                    fontsize=9.5, color=TEXTE2, zorder=3)
            ax.text(i, y - 0.2, f"V = {b.V[i][j]:.4f}", ha="center", va="center",
                    fontsize=10, color=TEXTE, fontweight="bold" if diff else "normal",
                    zorder=3)
    ax.set_xlim(-0.6, n + 0.6)
    ax.set_ylim(-n - 1.5, n + 2.2)
    ax.text(-0.55, n + 1.85, "Put bermudien — exercice possible à 6 mois et à 12 mois",
            fontsize=12, color=TEXTE, fontweight="bold", ha="left")
    ax.text(-0.55, -n - 0.6, "Case orange : exercice anticipé optimal.  Gras : valeur "
            "supérieure à celle du put européen.", fontsize=9.5, color=TEXTE2)
    sauver(fig, "fig1_arbre_bermudien.png")


# ---------------------------------------------------------------------------
# 2. Convergence de l'arbre
# ---------------------------------------------------------------------------
def convergence():
    titre("2. CONVERGENCE : arbre CRR vs Black-Scholes, et prix bermudien limite")
    bs = black_scholes(S0, K, RF, SIGMA, T, TYPE)
    ns = np.arange(2, 402, 2)  # n pair : la date t = 0,5 tombe sur un nœud
    eu = np.array([prix_binomial(S0, K, RF, SIGMA, T, n, TYPE, "europeen").prix for n in ns])
    be = np.array([prix_binomial(S0, K, RF, SIGMA, T, n, TYPE, "bermudien", DATES).prix
                   for n in ns])
    am = np.array([prix_binomial(S0, K, RF, SIGMA, T, n, TYPE, "americain").prix for n in ns])
    print(f"   Black-Scholes : {bs:.4f}")
    print(f"   {'n':>5} {'Européen':>10} {'Écart BS':>10} {'Bermudien':>10} {'Américain':>10}")
    for n in (4, 10, 20, 50, 100, 200, 400):
        k = np.where(ns == n)[0][0]
        print(f"   {n:>5} {eu[k]:>10.4f} {eu[k] - bs:>+10.4f} {be[k]:>10.4f} {am[k]:>10.4f}")
    ref = prix_binomial(S0, K, RF, SIGMA, T, 2000, TYPE, "bermudien", DATES).prix
    ref_am = prix_binomial(S0, K, RF, SIGMA, T, 2000, TYPE, "americain").prix
    print(f"   Référence n = 2000 : bermudien = {ref:.4f}, américain = {ref_am:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ax = axes[0]
    ax.plot(ns, eu, color=BLEU, lw=1.5, label="Arbre CRR (européen)")
    ax.axhline(bs, color=TEXTE, lw=1.2, ls="--")
    ax.text(ns[-1], bs + 0.004, f"Black-Scholes = {bs:.4f}", ha="right", va="bottom",
            color=TEXTE, fontsize=10)
    ax.set_ylim(bs - 0.06, bs + 0.06)
    ax.set_xlabel("Nombre de périodes n")
    ax.set_ylabel("Prix du put")
    ax.set_title("Put européen : l'arbre converge vers Black-Scholes", loc="left", fontsize=11.5)
    ax.legend(loc="lower right")
    ax = axes[1]
    for st, y in (("europeen", eu), ("bermudien", be), ("americain", am)):
        ax.plot(ns, y, color=COULEURS[st], lw=1.8)
        ax.text(ns[-1] + 6, y[-1], NOMS[st], color=TEXTE, va="center", fontsize=10)
    ax.set_xlim(0, ns[-1] + 70)
    ax.set_xlabel("Nombre de périodes n")
    ax.set_ylabel("Prix du put")
    ax.set_title("Les trois styles convergent, dans l'ordre E ≤ B ≤ A", loc="left",
                 fontsize=11.5)
    sauver(fig, "fig2_convergence.png")
    return bs, ref, ref_am


# ---------------------------------------------------------------------------
# 3. Effet du nombre de dates d'exercice
# ---------------------------------------------------------------------------
def nombre_de_dates():
    titre("3. DU EUROPÉEN À L'AMÉRICAIN : effet du nombre de dates d'exercice")
    n = 1008  # multiple de 1, 2, 4, 12, 24, 52 (approx.) et 252 (approx.)
    eu = prix_binomial(S0, K, RF, SIGMA, T, n, TYPE, "europeen").prix
    am = prix_binomial(S0, K, RF, SIGMA, T, n, TYPE, "americain").prix
    freqs = [(1, "annuelle"), (2, "semestrielle"), (4, "trimestrielle"), (12, "mensuelle"),
             (52, "hebdomadaire"), (252, "quotidienne")]
    m_list, prix = [], []
    print(f"   Européen = {eu:.4f}   Américain = {am:.4f}   (n = {n})")
    print(f"   {'Dates':>6} {'Fréquence':<14} {'Prix':>8} {'Part de la prime américaine':>30}")
    for m, nom in freqs:
        dates = [T * k / m for k in range(1, m + 1)]
        v = prix_binomial(S0, K, RF, SIGMA, T, n, TYPE, "bermudien", dates).prix
        m_list.append(m)
        prix.append(v)
        print(f"   {m:>6} {nom:<14} {v:>8.4f} {100 * (v - eu) / (am - eu):>29.1f}%")

    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    x = np.arange(len(m_list))
    ax.axhline(eu, color=BLEU, lw=1.5, ls="--")
    ax.axhline(am, color=VERT_EAU, lw=1.5, ls="--")
    ax.text(x[-1] + 0.35, eu + 0.012, f"Européenne {eu:.3f}", ha="right", va="bottom",
            color=TEXTE, fontsize=10)
    ax.text(0, am - 0.012, f"Américaine {am:.3f}", ha="left", va="top", color=TEXTE,
            fontsize=10)
    ax.plot(x, prix, color=ORANGE, marker="o", ms=8, mec="white", mew=2)
    for xi, v in zip(x, prix):
        ax.annotate(f"{v:.3f}", (xi, v), textcoords="offset points", xytext=(10, -14),
                    ha="left", fontsize=9, color=TEXTE2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m}\n{nom}" for m, (_, nom) in zip(m_list, freqs)], fontsize=9)
    ax.set_xlim(-0.3, x[-1] + 0.4)
    ax.set_xlabel("Nombre de dates d'exercice par an")
    ax.set_ylabel("Prix du put bermudien")
    ax.set_title("Plus il y a de dates d'exercice, plus l'option bermudienne vaut cher",
                 loc="left", fontsize=11.5)
    sauver(fig, "fig3_nombre_dates.png")
    return eu, am, list(zip(m_list, prix))


# ---------------------------------------------------------------------------
# 4. Benchmark Monte Carlo Longstaff-Schwartz
# ---------------------------------------------------------------------------
def benchmark_lsm():
    titre("4. BENCHMARK : arbre binomial vs Monte Carlo Longstaff-Schwartz")
    cas = [("2 dates (6 et 12 mois)", DATES),
           ("4 dates (trimestrielle)", [0.25, 0.5, 0.75, 1.0]),
           ("12 dates (mensuelle)", [k / 12 for k in range(1, 13)])]
    lignes = []
    print(f"   {'Contrat':<26} {'Arbre (n=1200)':>14} {'LSM':>9} {'Erreur std':>10} "
          f"{'IC 95 %':>20} {'Temps LSM':>10}")
    for nom, dates in cas:
        arbre = prix_binomial(S0, K, RF, SIGMA, T, 1200, TYPE, "bermudien", dates).prix
        t0 = time.perf_counter()
        v, se = prix_lsm(S0, K, RF, SIGMA, T, dates, TYPE, nb_chemins=200_000, graine=2026)
        dt = time.perf_counter() - t0
        ic = (v - 1.96 * se, v + 1.96 * se)
        lignes.append((nom, arbre, v, se, ic))
        print(f"   {nom:<26} {arbre:>14.4f} {v:>9.4f} {se:>10.4f} "
              f"[{ic[0]:.4f} ; {ic[1]:.4f}] {dt:>9.2f}s")

    # Convergence de LSM avec le nombre de chemins (contrat de l'exemple)
    ref = prix_binomial(S0, K, RF, SIGMA, T, 1200, TYPE, "bermudien", DATES).prix
    nbs = [1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000, 500_000]
    est = [prix_lsm(S0, K, RF, SIGMA, T, DATES, TYPE, nb_chemins=m, graine=7) for m in nbs]
    v = np.array([e[0] for e in est])
    se = np.array([e[1] for e in est])
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.fill_between(nbs, v - 1.96 * se, v + 1.96 * se, color=ORANGE, alpha=0.18, lw=0)
    ax.plot(nbs, v, color=ORANGE, marker="o", ms=7, mec="white", mew=2,
            label="Monte Carlo LSM (intervalle de confiance à 95 %)")
    ax.axhline(ref, color=TEXTE, lw=1.2, ls="--", label=f"Arbre binomial n = 1200 : {ref:.4f}")
    ax.set_xscale("log")
    ax.set_xlabel("Nombre de trajectoires simulées")
    ax.set_ylabel("Prix du put bermudien")
    ax.set_title("Longstaff-Schwartz retrouve le prix de l'arbre", loc="left", fontsize=11.5)
    ax.legend(loc="upper right")
    sauver(fig, "fig4_lsm.png")
    return lignes


# ---------------------------------------------------------------------------
# 5. Grecques
# ---------------------------------------------------------------------------
def grecques():
    titre("5. GRECQUES calculées dans l'arbre (n = 500)")
    n = 500
    print(f"   Au cours S0 = {S0} :")
    print(f"   {'Style':<12} {'Prix':>8} {'Delta':>8} {'Gamma':>8} {'Thêta/an':>10}")
    point = {}
    for st in ("europeen", "bermudien", "americain"):
        g = grecques_arbre(S0, K, RF, SIGMA, T, n, TYPE, st,
                           DATES if st == "bermudien" else None)
        point[st] = g
        print(f"   {NOMS[st]:<12} {g['prix']:>8.4f} {g['delta']:>8.4f} {g['gamma']:>8.4f} "
              f"{g['theta']:>10.4f}")

    grille = np.linspace(30, 75, 91)
    courbes = {st: [grecques_arbre(s, K, RF, SIGMA, T, n, TYPE, st,
                                   DATES if st == "bermudien" else None) for s in grille]
               for st in ("europeen", "bermudien", "americain")}
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, cle, nom in zip(axes, ("delta", "gamma", "theta"), ("Delta", "Gamma", "Thêta (par an)")):
        for st in ("europeen", "bermudien", "americain"):
            ax.plot(grille, [g[cle] for g in courbes[st]], color=COULEURS[st], label=NOMS[st])
        ax.axvline(K, color="#bbbbbb", lw=1, ls=":")
        ax.set_title(nom, loc="left", fontsize=11.5)
        ax.set_xlabel("Cours du sous-jacent S0")
    axes[0].legend(loc="lower right")
    sauver(fig, "fig5_grecques.png")
    return point


# ---------------------------------------------------------------------------
# 6. Frontière d'exercice
# ---------------------------------------------------------------------------
def frontiere():
    titre("6. FRONTIÈRE D'EXERCICE OPTIMAL (n = 1000)")
    n = 1000
    t_am, s_am = frontiere_exercice(S0, K, RF, SIGMA, T, n, TYPE, "americain")
    dates_trim = [0.25, 0.5, 0.75, 1.0]
    t_b2, s_b2 = frontiere_exercice(S0, K, RF, SIGMA, T, n, TYPE, "bermudien", DATES)
    t_b4, s_b4 = frontiere_exercice(S0, K, RF, SIGMA, T, n, TYPE, "bermudien", dates_trim)
    print("   Cours critique S*(t) : exercer le put dès que S(t) <= S*(t)")
    print(f"   {'t':>6} {'Américain':>10} {'Berm. 2 dates':>14} {'Berm. 4 dates':>14}")
    for t in dates_trim:
        k = np.argmin(abs(t_am - t))
        k2 = np.where(np.isclose(t_b2, t))[0]
        k4 = np.where(np.isclose(t_b4, t))[0]
        f = lambda a, k: f"{a[k[0]]:.2f}" if len(k) else "-"
        print(f"   {t:>6.2f} {s_am[k]:>10.2f} {f(s_b2, k2):>14} {f(s_b4, k4):>14}")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ok = ~np.isnan(s_am)
    ax.fill_between(t_am[ok], 20, s_am[ok], color=VERT_EAU, alpha=0.10, lw=0)
    ax.plot(t_am[ok], s_am[ok], color=VERT_EAU, lw=1.6, label="Américaine : exercice à tout instant")
    ax.plot(t_b4[:-1], s_b4[:-1], ls="none", marker="s", ms=9, color=BLEU, mec="white", mew=2,
            label="Bermudienne trimestrielle")
    ax.plot(t_b2[:-1], s_b2[:-1], ls="none", marker="o", ms=10, color=ORANGE, mec="white",
            mew=2, label="Bermudienne semestrielle (exemple)")
    ax.axhline(K, color="#bbbbbb", lw=1, ls=":")
    ax.text(0.01, K + 0.4, f"K = {K:g}", color=TEXTE2, fontsize=9.5)
    ax.text(0.03, 31, "Région d'exercice", color=TEXTE, fontsize=10.5)
    ax.text(0.03, 49, "Région de continuation (on garde l'option)", color=TEXTE, fontsize=10.5)
    ax.set_ylim(28, 54)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Temps t (années)")
    ax.set_ylabel("Cours critique S*(t)")
    ax.set_title("Frontière d'exercice optimal du put", loc="left", fontsize=11.5)
    ax.legend(loc="lower right")
    sauver(fig, "fig6_frontiere_exercice.png")


# ---------------------------------------------------------------------------
# 7. Schéma : calendrier d'exercice des trois styles
# ---------------------------------------------------------------------------
def schema_styles():
    fig, ax = plt.subplots(figsize=(9, 2.9))
    ax.grid(False)
    ax.set_axis_off()
    lignes = [("Européenne", BLEU, []), ("Bermudienne", ORANGE, [0.25, 0.5, 0.75]),
              ("Américaine", VERT_EAU, None)]
    for k, (nom, c, dates) in enumerate(lignes):
        y = 2 - k
        ax.plot([0, 1], [y, y], color="#cfcfcf", lw=2, zorder=1)
        ax.text(-0.03, y, nom, ha="right", va="center", fontsize=11, color=TEXTE)
        if dates is None:
            ax.plot([0, 1], [y, y], color=c, lw=6, solid_capstyle="round", zorder=2)
        else:
            ax.plot(dates + [1.0], [y] * (len(dates) + 1), ls="none", marker="o", ms=11,
                    color=c, mec="white", mew=2, zorder=3)
    for t, lab in ((0, "0"), (0.25, "T/4"), (0.5, "T/2"), (0.75, "3T/4"), (1, "T")):
        ax.text(t, -0.65, lab, ha="center", color=TEXTE2, fontsize=10)
    ax.set_xlim(-0.25, 1.05)
    ax.set_ylim(-0.9, 2.5)
    ax.text(-0.25, 2.45, "Quand le détenteur peut-il exercer ?", fontsize=11.5,
            fontweight="bold", color=TEXTE, va="bottom")
    sauver(fig, "fig0_styles_exercice.png")


if __name__ == "__main__":
    schema_styles()
    exemple_numerique()
    convergence()
    nombre_de_dates()
    benchmark_lsm()
    grecques()
    frontiere()
    print("\nTerminé.")
