"""Pronostics d'une journée à partir du modèle entraîné sur l'historique.

    python pronostics.py --date 2026-11-02 [--seuil 1.10]

Sortie : data/pronostics_AAAA-MM-JJ.md avec, pour chaque course, la probabilité de victoire
de chaque cheval, sa cote, l'indice de valeur (proba × cote) et, pour les quintés, les
combinaisons les plus probables. Relancer peu avant le départ : les cotes bougent.
"""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from collect import jour
from features import construire
from model import ModeleHippique, harville_desordre

ROOT = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=date.today().isoformat())
    ap.add_argument("--seuil", type=float, default=1.10)
    a = ap.parse_args()
    d = date.fromisoformat(a.date)
    hist = pd.read_parquet(ROOT / "data" / "partants.parquet")
    hist = hist[pd.to_datetime(hist["date"]) < pd.Timestamp(d)]
    lignes, _ = jour(d, avec_arrivee=False, use_cache=False)
    if not lignes:
        raise SystemExit("Aucune course trouvée pour cette date.")
    jourdf = pd.DataFrame(lignes)
    jourdf["place"] = np.nan
    df, feats = construire(pd.concat([hist, jourdf], ignore_index=True))
    passe, auj = df[df.date < pd.Timestamp(d)], df[df.date == pd.Timestamp(d)]
    coupe = np.sort(passe.date.unique())[int(passe.date.nunique() * 0.8)]
    m = ModeleHippique(feats).fit(passe[passe.date < coupe], passe[passe.date >= coupe])
    pred = m.predire(auj).join(auj[["specialite", "quinte", "hippodrome", "heure"]])

    out = [f"# Pronostics du {d.isoformat()}",
           "Valeur = probabilité × cote. Au-dessus de "
           f"{a.seuil:.2f}, le modèle estime le cheval sous-coté. Ce n'est pas une garantie.\n"]
    for cid, c in pred.groupby("course_id", sort=False):
        c = c.sort_values("p_modele", ascending=False)
        tag = " — QUINTÉ" if c["quinte"].iloc[0] else ""
        out.append(f"## {cid.split('_')[1]} {c['hippodrome'].iloc[0]} ({c['specialite'].iloc[0]}){tag}")
        out.append("| N° | Cheval | Proba modèle | Proba marché | Cote | Valeur |\n|---|---|---|---|---|---|")
        for h in c.itertuples():
            flag = " ⭐" if h.valeur > a.seuil and h.p_modele > 0.03 else ""
            out.append(f"| {h.num} | {h.nom} | {h.p_modele:.1%} | {h.p_marche:.1%} | {h.cote:.1f} | {h.valeur:.2f}{flag} |")
        p = dict(zip(c["num"].astype(int), c["p_modele"]))
        if c["quinte"].iloc[0] and len(p) >= 8:
            for k, nom in ((3, "Tiercé/Trio"), (5, "Quinté")):
                top = harville_desordre(p, k, 3)
                out.append(f"\n{nom} désordre, combinaisons les plus probables : " +
                           "; ".join(f"{'-'.join(map(str, cb))} ({pr:.2%})" for cb, pr in top))
        out.append("")
    f = ROOT / "data" / f"pronostics_{d.isoformat()}.md"
    f.write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
