"""Génère les tableaux LaTeX du rapport et de la présentation à partir de resultats/."""
import json, pandas as pd, numpy as np
R = "resultats/"; T = "rapport/tables/"
k = json.load(open(R + "resultats_cles.json"))
pc = lambda x, d=1: "--" if pd.isna(x) else f"{100*x:.{d}f}\\,\\%".replace(".", ",")
nb = lambda x, d=2: "--" if pd.isna(x) else f"{x:.{d}f}".replace(".", ",")
tnd = lambda x: f"{x:,.0f}".replace(",", "\\,")
def write(name, s): open(T + name, "w").write(s.replace("& -", "& $-$"))

t = pd.read_csv(R + "performance_globale.csv", index_col=0)
order = ["MKT", "MKT 80/20", "EW", "MS-S", "MV-D", "MS-D", "ERC", "ML", "ML-TC", "ADAPT"]
t = t.loc[order]
def bold_best(col, fn, higher=True, skip=("MKT", "MKT 80/20")):
    sub = t.drop(list(skip))[col]; best = sub.idxmax() if higher else sub.idxmin()
    return lambda k_, v: f"\\textbf{{{fn(v)}}}" if k_ == best else fn(v)

rows = []
for s in order:
    r = t.loc[s]
    rows.append(f"{s} & {tnd(r['Valeur finale (TND)'])} & {pc(r['Rendement cumulé'])} & {pc(r['Rendement annualisé'])} & "
                f"{pc(r['Volatilité'])} & {nb(r['Sharpe'])} & {nb(r['Sortino'])} & {pc(r['Max drawdown'])} & {nb(r['Calmar'],1)} \\\\")
write("perf1.tex", "\\begin{tabular}{lrrrrrrrr}\n\\toprule\nStratégie & Valeur finale (TND) & Rdt cumulé & Rdt annualisé & Volatilité & Sharpe & Sortino & Max DD & Calmar \\\\\n\\midrule\n"
      + "\n".join(rows[:2]) + "\n\\midrule\n" + "\n".join(rows[2:]) + "\n\\bottomrule\n\\end{tabular}\n")
rows = []
for s in order:
    r = t.loc[s]
    rows.append(f"{s} & {nb(r['Bêta'])} & {pc(r['Alpha de Jensen'])} & {nb(r['t(alpha)'])} & {pc(r['Treynor'])} & {pc(r['Tracking error'])} & "
                f"{nb(r['Ratio d\'information'])} & {pc(r['M²'])} & {pc(r['VaR 95% (1j)'],2)} & {pc(r['CVaR 95% (1j)'],2)} & {nb(r['Sharpe (hebdo)'])} & {pc(r['Turnover moyen / mois'])} \\\\")
write("perf2.tex", "\\begin{tabular}{lrrrrrrrrrrr}\n\\toprule\nStratégie & Bêta & Alpha & $t(\\alpha)$ & Treynor & TE & IR & M$^2$ & VaR95 & CVaR95 & Sharpe hebdo & Turnover/mois \\\\\n\\midrule\n"
      + "\n".join(rows[:2]) + "\n\\midrule\n" + "\n".join(rows[2:]) + "\n\\bottomrule\n\\end{tabular}\n")

# sous-périodes
s25, s26 = pd.DataFrame(k["sub25"]).T.loc[order], pd.DataFrame(k["sub26"]).T.loc[order]
rows = [f"{s} & {pc(s25.loc[s,'Rendement'])} & {nb(s25.loc[s,'Sharpe'])} & {pc(s25.loc[s,'Max DD'])} & {pc(s26.loc[s,'Rendement'])} & {nb(s26.loc[s,'Sharpe'])} & {pc(s26.loc[s,'Max DD'])} \\\\" for s in order]
write("souspériodes.tex".replace("é", "e"), "\\begin{tabular}{lrrrrrr}\n\\toprule\n & \\multicolumn{3}{c}{2025} & \\multicolumn{3}{c}{2026 (au 17/06)} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nStratégie & Rdt & Sharpe & Max DD & Rdt & Sharpe & Max DD \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# profil 2024
p = pd.read_csv(R + "profil_secteurs_2024.csv", index_col=0)
rows = [f"{i.replace('&', '\\&')} & {pc(r['Rendement'])} & {pc(r['Volatilité'])} & {nb(r['Sharpe'])} & {pc(r['Max DD'])} & {nb(r['Corr. TUNINDEX'])} & {nb(r['Corr. moy. secteurs'])} & {pc(r['% séances à 0'])} \\\\" for i, r in p.iterrows()]
write("profil2024.tex", "\\begin{tabular}{lrrrrrrr}\n\\toprule\nSecteur & Rdt 2024 & Volatilité & Sharpe & Max DD & Corr. TUNINDEX & Corr. moy. & \\% séances à 0 \\\\\n\\midrule\n"
      + "\n".join(rows[:-1]) + "\n\\midrule\n" + rows[-1] + "\n\\bottomrule\n\\end{tabular}\n")

# poids 2024
w = pd.read_csv(R + "poids_markowitz_2024.csv", index_col=0)
rows = [f"{i.replace('&', '\\&')} & {pc(r.iloc[0])} & {pc(r.iloc[1])} & {pc(r.iloc[2])} \\\\" for i, r in w.iterrows()]
write("poids2024.tex", "\\begin{tabular}{lrrr}\n\\toprule\nSecteur & Min-Variance & Max-Sharpe & 1/N \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ML
cv = pd.read_csv(R + "ml_validation_2024.csv", header=[0, 1], index_col=0)
cmp = pd.DataFrame(k["cmp"]).T
rows = [f"{m} & {nb(cv.loc[m,('AUC','mean')],3)} ({nb(cv.loc[m,('AUC','std')],3)}) & {nb(cv.loc[m,('Accuracy','mean')],3)} & {nb(cv.loc[m,('IC','mean')],3)} & {nb(cmp.loc[m,'AUC OOS'],3)} & {nb(cmp.loc[m,'IC OOS'],3)} \\\\" for m in cv.index]
write("ml_models.tex", "\\begin{tabular}{lrrrrr}\n\\toprule\n & \\multicolumn{3}{c}{Validation purgée 2024 (sélection)} & \\multicolumn{2}{c}{Hors échantillon 2025--26} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\nModèle & AUC (é.-t.) & Accuracy & IC & AUC & IC \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
mo = k["ml_oos"]
write("ml_oos.tex", "\\begin{tabular}{lr}\n\\toprule\nIndicateur (forêt aléatoire, walk-forward) & Valeur \\\\\n\\midrule\n"
      + f"AUC hors échantillon & {nb(mo['AUC hors échantillon'],3)} \\\\\nAccuracy hors échantillon & {pc(mo['Accuracy hors échantillon'])} \\\\\n"
      + f"IC de Spearman (quotidien, poolé) & {nb(mo['IC (Spearman) quotidien poolé'],3)} \\\\\nIC moyen aux dates de rebalancement & {nb(mo['IC mensuel moyen'],3)} \\\\\n"
      + f"Part des mois avec IC $>0$ & {pc(mo['% mois IC > 0'],0)} \\\\\nRdt relatif à 21 j des 3 secteurs les mieux notés & {pc(mo['Rdt rel. 21j top-3 prédits'],2)} \\\\\n"
      + f"Rdt relatif à 21 j des 3 secteurs les moins bien notés & {pc(mo['Rdt rel. 21j bottom-3 prédits'],2)} \\\\\nNombre d'observations & {int(mo['Nb observations'])} \\\\\n\\bottomrule\n\\end{{tabular}}\n")
se = pd.DataFrame(k["sens"]).T
rows = [f"{i.replace('γ','$\\gamma$').replace('%','\\%').replace('.', ',')} & {pc(r['Rendement cumulé'])} & {nb(r['Sharpe'])} & {pc(r['Alpha de Jensen'])} & {pc(r['Max drawdown'])} \\\\" for i, r in se.iterrows()]
write("sens.tex", "\\begin{tabular}{lrrrr}\n\\toprule\nVariante & Rdt cumulé & Sharpe & Alpha & Max DD \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
print("ok"); print(open(T+"perf1.tex").read()); print(open(T+"ml_oos.tex").read())
