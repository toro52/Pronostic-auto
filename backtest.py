"""Backtest honnête : apprentissage sur le passé, test sur une période jamais vue.

    python backtest.py [--seuil 1.10]

Découpage chronologique : 60 % des dates pour apprendre, 20 % pour calibrer/combiner avec
le marché, 20 % (les plus récentes) pour le test. Résultats dans data/backtest.md.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from features import construire
from model import ModeleHippique, harville, harville_desordre

ROOT = Path(__file__).parent


def _nums(s) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", str(s)))


def table_rapports(rap: pd.DataFrame) -> dict:
    """{(course_id, type_simplifié): {combinaison triée: dividende pour 1 €}}"""
    out: dict = {}
    if rap is None or rap.empty:
        return out
    for r in rap.itertuples():
        brut = str(r.type_pari)
        t = brut[2:] if brut.startswith("E_") else brut
        div = r.dividende_1e
        if pd.isna(div):
            continue
        # Vérifié le 31/10/2026 : dividendePourUnEuro est en centimes pour 1 € misé (1330 = 13,30 €).
        div = float(div) / 100
        cle = tuple(sorted(_nums(r.combinaison)))
        tab = out.setdefault((r.course_id, t), {})
        if brut.startswith("E_") and cle in tab:
            continue  # on garde le rapport du pari national s'il existe
        tab[cle] = div
    return out


def logloss(p, gagne, course):
    d = pd.DataFrame({"p": p, "g": gagne, "c": course})
    pw = d[d.g == 1].groupby("c")["p"].first()
    return float(-np.log(pw.clip(1e-6)).mean())


NOUVELLES = ["rk_rel_prec", "rk_rel_moy3", "rk_rel_best5", "rk_adj_prec", "rk_adj_moy3", "rk_adj_best5",
             "jk_tx60", "jk_n60", "ent_tx60", "ent_n60"]


def loglik_places(d: pd.DataFrame, lambdas) -> float:
    """-log P(2e et 3e observés | 1er) sous Harville/Stern : plus bas = mieux."""
    tot, n = 0.0, 0
    for _, c in d.groupby("course_id", sort=False):
        pl = c["place_num"].to_numpy()
        if (pl == 1).sum() != 1 or (pl == 2).sum() != 1 or (pl == 3).sum() != 1:
            continue
        p = np.clip(c["p_modele"].to_numpy(), 1e-9, 1)
        ll = 0.0
        for rang, lam in ((2, lambdas[0]), (3, lambdas[1])):
            w = p ** lam
            restant = ~(pl < rang)
            ll += np.log(w[pl == rang][0] / w[restant].sum())
        tot -= ll
        n += 1
    return tot / max(n, 1)


def evaluer(pred: pd.DataFrame, test: pd.DataFrame, rapports: dict, seuil: float, lambdas=(1.0, 1.0)) -> dict:
    d = pred.join(test[["place_num", "gagne", "top3", "nb"]])
    res = {"ll_places_harville": loglik_places(d, (1.0, 1.0)), "ll_places_modele": loglik_places(d, lambdas),
           "lambdas": lambdas}
    for col in ("p_marche", "p_fond", "p_modele"):
        res[f"logloss_{col}"] = logloss(d[col], d["gagne"], d["course_id"])
        top = d.loc[d.groupby("course_id")[col].idxmax()]
        res[f"reussite_1er_{col}"] = float(top["gagne"].mean())

    paris = {k: [0.0, 0.0, 0] for k in (  # mise, gain, nb gagnants
        "SG valeur", "SG favori modèle", "SG favori marché", "SP favori modèle",
        "Couplé gagnant (top Harville)", "Couplé placé (top 2 modèle)", "2 sur 4 (top 2 modèle)",
        "Trio (top Harville)")}
    hits = {f"{k} désordre": [0, 0] for k in ("Tiercé", "Quarté", "Quinté")}

    def jouer(nom, cid, typ, combi, fallback=None):
        paris[nom][0] += 1
        arr = d_c["place_num"]
        gain = 0.0
        table = rapports.get((cid, typ))
        if table is not None:
            gain = table.get(tuple(sorted(combi)), 0.0)
        elif fallback is not None:
            gain = fallback
        paris[nom][1] += gain
        paris[nom][2] += gain > 0

    for cid, d_c in d.groupby("course_id", sort=False):
        if d_c["gagne"].sum() != 1:
            continue
        gagnant = int(d_c.loc[d_c["gagne"] == 1, "num"].iloc[0])
        for _, h in d_c[(d_c["valeur"] > seuil) & (d_c["p_modele"] > 0.03)].iterrows():
            jouer("SG valeur", cid, "SIMPLE_GAGNANT", (int(h.num),), h.cote if h.num == gagnant else 0.0)
        fm = d_c.loc[d_c["p_modele"].idxmax()]
        jouer("SG favori modèle", cid, "SIMPLE_GAGNANT", (int(fm.num),), fm.cote if fm.num == gagnant else 0.0)
        fk = d_c.loc[d_c["p_marche"].idxmax()]
        jouer("SG favori marché", cid, "SIMPLE_GAGNANT", (int(fk.num),), fk.cote if fk.num == gagnant else 0.0)
        if (cid, "SIMPLE_PLACE") in rapports:
            jouer("SP favori modèle", cid, "SIMPLE_PLACE", (int(fm.num),))
        p = dict(zip(d_c["num"].astype(int), d_c["p_modele"]))
        if len(p) >= 4 and (cid, "COUPLE_GAGNANT") in rapports:
            jouer("Couplé gagnant (top Harville)", cid, "COUPLE_GAGNANT", harville_desordre(p, 2, 1, lambdas)[0][0])
        top2 = tuple(sorted(p, key=p.get, reverse=True)[:2])
        if len(p) >= 8 and (cid, "COUPLE_PLACE") in rapports:
            jouer("Couplé placé (top 2 modèle)", cid, "COUPLE_PLACE", top2)
        if len(p) >= 8 and (cid, "DEUX_SUR_QUATRE") in rapports:
            jouer("2 sur 4 (top 2 modèle)", cid, "DEUX_SUR_QUATRE", top2)
        if len(p) >= 5 and (cid, "TRIO") in rapports:
            jouer("Trio (top Harville)", cid, "TRIO", harville_desordre(p, 3, 1, lambdas)[0][0])
        arrivee = d_c.sort_values("place_num")["num"].astype(int).tolist()
        for k, nom in ((3, "Tiercé"), (4, "Quarté"), (5, "Quinté")):
            if len(p) >= k + 3:
                hits[f"{nom} désordre"][0] += 1
                # « base » : les k chevaux les plus probables selon le modèle
                choix = set(sorted(p, key=p.get, reverse=True)[:k])
                hits[f"{nom} désordre"][1] += choix == set(arrivee[:k])
    res["paris"] = {k: dict(mises=v[0], gains=round(v[1], 2), gagnants=v[2],
                            roi=(v[1] - v[0]) / v[0] if v[0] else None) for k, v in paris.items()}
    res["combinaisons"] = {k: dict(courses=v[0], reussite=v[1] / v[0] if v[0] else None) for k, v in hits.items()}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seuil", type=float, default=1.10)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--marche", choices=["final", "matin"], default="final",
                    help="final : dernière cote (connue seulement au départ) ; matin : cote de référence")
    ap.add_argument("--sortie", default="backtest.md")
    ap.add_argument("--version", choices=["base", "v2"], default="v2",
                    help="base : modèle d'origine ; v2 : vitesses trot, forme récente, mouvement des cotes, Stern")
    a = ap.parse_args()
    data = Path(a.data)
    brut = pd.read_parquet(data / "partants.parquet")
    rap = pd.read_parquet(data / "rapports.parquet") if (data / "rapports.parquet").exists() else None
    df, feats = construire(brut)
    # le marché sert de référence : on ne garde que les courses où toutes les cotes sont connues
    df = df[df["cote_ok"]]
    if a.marche == "matin":
        df = df[df["ref_ok"]].copy()
        df["log_p_marche"] = df["log_p_ref"]
        df["p_marche"] = np.exp(df["log_p_ref"])
    df = df.reset_index(drop=True)
    dates = np.sort(df["date"].unique())
    d1, d2 = dates[int(len(dates) * 0.6)], dates[int(len(dates) * 0.8)]
    train, calib, test = df[df.date < d1], df[(df.date >= d1) & (df.date < d2)], df[df.date >= d2]

    rapports = table_rapports(rap)
    lignes = [f"# Backtest {a.version} (marché : cote {a.marche}) — test du {pd.Timestamp(d2).date()} au {pd.Timestamp(dates[-1]).date()}",
              f"Apprentissage : {train.course_id.nunique()} courses, calibration : {calib.course_id.nunique()}, "
              f"test : {test.course_id.nunique()}\n"]
    for spe, sous in [("TOUTES", None)] + [(s, s) for s in sorted(df["specialite"].dropna().unique())]:
        sel = (lambda x: x) if sous is None else (lambda x, s=sous: x[x.specialite == s])
        tr, ca, te = sel(train), sel(calib), sel(test)
        if te.course_id.nunique() < 50 or tr.course_id.nunique() < 200:
            continue
        if a.version == "base":
            m = ModeleHippique([f for f in feats if not any(f.startswith(n) for n in NOUVELLES)])
        else:
            m = ModeleHippique(feats, extra_combi=["mouvement"] if a.marche == "final" else [], stern=True)
        m.fit(tr, ca)
        pred = m.predire(te)
        if a.marche == "matin":  # on décide sur la cote du matin, on est payé au rapport définitif
            pred["valeur"] = pred["p_modele"] * pd.to_numeric(te["cote_ref"], errors="coerce").to_numpy()
        r = evaluer(pred, te, rapports, a.seuil, m.lambdas)
        lignes.append(f"## {spe} ({te.course_id.nunique()} courses test)")
        lignes.append("| Probabilités | log-loss (plus bas = mieux) | 1er choix gagnant |\n|---|---|---|")
        for c, lib in (("p_marche", "Cotes PMU"), ("p_fond", "Modèle seul (sans cotes)"), ("p_modele", "Modèle + cotes")):
            lignes.append(f"| {lib} | {r['logloss_' + c]:.4f} | {r['reussite_1er_' + c]:.1%} |")
        lignes.append(f"\nPlaces (2e et 3e sachant le 1er), -log-vraisemblance : Harville {r['ll_places_harville']:.4f}"
                      f" → modèle {r['ll_places_modele']:.4f} (λ2={r['lambdas'][0]:.2f}, λ3={r['lambdas'][1]:.2f})")
        lignes.append("\n| Pari (1 € par mise) | Mises | Gagnants | ROI |\n|---|---|---|---|")
        for k, v in r["paris"].items():
            if v["mises"]:
                lignes.append(f"| {k} | {v['mises']} | {v['gagnants']} | {v['roi']:+.1%} |")
        lignes.append("\n| Combinaison (top modèle) | Courses | Réussite |\n|---|---|---|")
        for k, v in r["combinaisons"].items():
            if v["courses"]:
                lignes.append(f"| {k} | {v['courses']} | {v['reussite']:.1%} |")
        if sous is None:
            lignes.append("\nVariables les plus utilisées : " + ", ".join(m.importances().head(12).index))
        lignes.append("")
    txt = "\n".join(lignes)
    (data / a.sortie).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
