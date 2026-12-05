"""Analyse détaillée (TOUTES disciplines, v2) : significativité de l'écart de log-loss vs marché,
ROI des paris valeur par seuil avec intervalle de confiance (bootstrap par journée)."""
import sys
import numpy as np, pandas as pd
from features import construire
from model import ModeleHippique
from backtest import table_rapports

marche = sys.argv[1] if len(sys.argv) > 1 else "final"
brut = pd.read_parquet("data/partants.parquet"); rap = pd.read_parquet("data/rapports.parquet")
df, feats = construire(brut)
df = df[df.cote_ok]
if marche == "matin":
    df = df[df.ref_ok].copy(); df["log_p_marche"] = df["log_p_ref"]; df["p_marche"] = np.exp(df["log_p_ref"])
df = df.reset_index(drop=True)
dates = np.sort(df["date"].unique()); d1, d2 = dates[int(len(dates)*.6)], dates[int(len(dates)*.8)]
tr, ca, te = df[df.date < d1], df[(df.date >= d1) & (df.date < d2)], df[df.date >= d2]
m = ModeleHippique(feats, extra_combi=["mouvement"] if marche == "final" else [], stern=True).fit(tr, ca)
p = m.predire(te).join(te[["date", "gagne", "place_num", "specialite", "cote_ref"]])
p.to_parquet(f"data/pred_test_{marche}.parquet")
w = p[p.gagne == 1]
dl = (-np.log(w.p_modele.clip(1e-6)) + np.log(w.p_marche.clip(1e-6)))
jours = w.groupby("date").apply(lambda x: (-np.log(x.p_modele) + np.log(x.p_marche)).sum(), include_groups=False)
n = w.groupby("date").size()
rng = np.random.default_rng(0); idx = np.arange(len(jours))
bs = [jours.iloc[s].sum() / n.iloc[s].sum() for s in (rng.choice(idx, len(idx)) for _ in range(2000))]
print(f"Δ log-loss modèle − marché : {dl.mean():+.4f}  IC95 [{np.percentile(bs,2.5):+.4f}, {np.percentile(bs,97.5):+.4f}]")
tab = table_rapports(rap)
p["div_sg"] = [tab.get((c, "SIMPLE_GAGNANT"), {}).get((int(k),), 0.0) for c, k in zip(p.course_id, p.num)]
cote_dec = p.cote if marche == "final" else p.cote_ref
p["v"] = p.p_modele * cote_dec
print("\nSimple gagnant « valeur » : on joue 1 € quand p_modèle × cote > seuil")
print("| Seuil | Paris | Gagnants | ROI | IC95 ROI |\n|---|---|---|---|---|")
for s in (1.0, 1.05, 1.1, 1.2, 1.3, 1.5):
    b = p[(p.v > s) & (p.p_modele > 0.02)]
    if len(b) < 30: continue
    g = b.groupby("date").agg(m=("div_sg", "size"), r=("div_sg", "sum"))
    ix = np.arange(len(g))
    bo = [(g.r.iloc[x].sum() - g.m.iloc[x].sum()) / g.m.iloc[x].sum() for x in (rng.choice(ix, len(ix)) for _ in range(2000))]
    print(f"| {s} | {len(b)} | {(b.div_sg>0).sum()} | {(b.div_sg.sum()-len(b))/len(b):+.1%} | [{np.percentile(bo,2.5):+.1%}, {np.percentile(bo,97.5):+.1%}] |")
# ROI par tranche de cote (biais favori/outsider), pari systématique
p["tranche"] = pd.cut(p.cote, [1, 2, 4, 8, 15, 30, 1000])
print("\nROI d'un simple gagnant systématique par tranche de cote (marché) :")
print(p.groupby("tranche", observed=True).agg(paris=("div_sg", "size"), roi=("div_sg", lambda x: x.mean() - 1)).round(3).to_string())
