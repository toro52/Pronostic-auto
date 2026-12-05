"""Garde-fou hebdomadaire (accord de l'utilisateur, 09/11/2026) : on réentraîne l'ancienne formule et la refonte
sur le passé, on les compare sur les 4 dernières semaines (courses jamais vues), et on garde la refonte
seulement si elle fait au moins aussi bien (log-vraisemblance du gagnant). Résultat : data/formule.json
(lu par pronostic_jour.py) et une ligne dans data/garde_fou.csv.
    python garde_fou.py [--jusqu_a AAAA-MM-JJ]"""
import argparse, json
from datetime import date, timedelta
import numpy as np, pandas as pd
from features import construire
from model import ModeleHippique
import nouvelles_vars as nv

ap = argparse.ArgumentParser(); ap.add_argument("--jusqu_a", default=(date.today() - timedelta(days=1)).isoformat())
fin = pd.Timestamp(ap.parse_args().jusqu_a); debut = fin - pd.Timedelta(days=27); cal0 = debut - pd.Timedelta(days=150)
hist = pd.read_parquet("data/partants.parquet"); hist = hist[pd.to_datetime(hist.date) <= fin]
df, feats = construire(hist); df = nv.ajouter(df)
passe = df[df.cote_ok]
tr, ca = passe[passe.date < cal0], passe[(passe.date >= cal0) & (passe.date < debut)]
te = passe[(passe.date >= debut) & (passe.date <= fin) & (passe.pays == "FRA") & passe.place_num.notna()]
res = {}
for nom, cols in (("ancienne", feats), ("refonte", feats + nv.NOUVELLES + nv.MARCHE)):
    p = ModeleHippique(cols, extra_combi=["mouvement"], pertinence="top5").fit(tr, ca).predire(te)
    p = p.join(te[["gagne", "place_num", "nb_partants"]])
    p["p"] = p.p_modele / p.groupby("course_id").p_modele.transform("sum")
    p = p[p.groupby("course_id").gagne.transform("sum") == 1]
    top = p.loc[p.groupby("course_id").p.idxmax()]
    res[nom] = dict(ll=float(np.log(p.loc[p.gagne == 1, "p"].clip(1e-6)).mean()), courses=int(p.course_id.nunique()),
                    g1=float(top.gagne.mean()), p1=float((top.place_num <= np.where(pd.to_numeric(top.nb_partants) >= 8, 3, 2)).mean()))
choix = "refonte" if res["refonte"]["ll"] >= res["ancienne"]["ll"] else "ancienne"
out = dict(formule=choix, date=(fin + pd.Timedelta(days=1)).date().isoformat(), periode=f"{debut.date()} → {fin.date()}", **{k: v for k, v in res.items()})
nv.FORMULE.write_text(json.dumps(out, ensure_ascii=False, indent=1))
ligne = pd.DataFrame([{"date": date.today().isoformat(), "choix": choix, **{f"{k}_{m}": v[m] for k, v in res.items() for m in v}}])
f = nv.FORMULE.parent / "garde_fou.csv"
pd.concat([pd.read_csv(f), ligne] if f.exists() else [ligne]).to_csv(f, index=False)
print(json.dumps(out, ensure_ascii=False))
